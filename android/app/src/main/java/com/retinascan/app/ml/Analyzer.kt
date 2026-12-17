package com.retinascan.app.ml

import ai.onnxruntime.OrtEnvironment
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix

enum class ScanType(val label: String) { AUTO("Auto"), FUNDUS("Fundus"), OCT("OCT") }

/** lowData = the model saw fewer than 50 training examples of this condition, so treat it with extra caution. */
data class Prediction(val name: String, val prob: Float, val threshold: Float, val lowData: Boolean = false) {
    val positive get() = prob >= threshold
}

data class AnalysisResult(
    val detectedType: String,          // "fundus", "oct", "other", or "unknown"
    val typeConfidence: Float?,        // null if the router model isn't installed
    val usedType: ScanType,
    val diagnoses: List<Prediction>,
    val drGrade: List<Prediction>,
    val findings: List<FindingItem>,
    val overlay: Bitmap?,
    val legend: List<Pair<String, String>>,   // display name, hex colour
    val notes: List<String>,
)

/** Loads whichever models are bundled in assets/models and runs the two-stage pipeline. */
class Analyzer(private val context: Context) {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val cache = mutableMapOf<String, OnnxModel?>()

    val tasks = listOf("router", "fundus_cls", "fundus_seg", "oct_cls", "oct_seg")

    fun installed(task: String): Boolean = try {
        context.assets.list("models")?.contains("$task.onnx") == true
    } catch (e: Exception) {
        false
    }

    @Synchronized
    private fun model(task: String): OnnxModel? = cache.getOrPut(task) {
        if (!installed(task)) return@getOrPut null
        val meta = ModelMeta.parse(context.assets.open("models/$task.json").bufferedReader().use { it.readText() })
        val bytes = context.assets.open("models/$task.onnx").use { it.readBytes() }
        OnnxModel(env, bytes, meta)
    }

    // ---- test-time averaging: analyse a few slightly different views and average them.
    // Makes results steadier on glare, blur and imperfect crops of monitor photos.
    private fun flipH(b: Bitmap): Bitmap =
        Bitmap.createBitmap(b, 0, 0, b.width, b.height, Matrix().apply { preScale(-1f, 1f) }, true)

    private fun centerCrop(b: Bitmap, f: Float): Bitmap {
        val w = (b.width * f).toInt().coerceAtLeast(1)
        val h = (b.height * f).toInt().coerceAtLeast(1)
        return Bitmap.createBitmap(b, (b.width - w) / 2, (b.height - h) / 2, w, h)
    }

    /** Classifiers: original + mirrored + slightly zoomed view, outputs averaged. */
    private fun runAveraged(model: OnnxModel, image: Bitmap): Map<String, TensorOut> {
        val outs = listOf(image, flipH(image), centerCrop(image, 0.92f)).map { model.run(it) }
        return outs[0].mapValues { (key, first) ->
            val avg = FloatArray(first.data.size)
            for (o in outs) {
                val d = o.getValue(key).data
                for (i in avg.indices) avg[i] += d[i] / outs.size
            }
            TensorOut(avg, first.shape)
        }
    }

    /** Segmentation: original + mirrored (mirrored masks flipped back before averaging). */
    private fun runSegAveraged(model: OnnxModel, image: Bitmap): TensorOut {
        val a = model.run(image).getValue("masks")
        val b = model.run(flipH(image)).getValue("masks")
        val c = a.shape[1].toInt()
        val h = a.shape[2].toInt()
        val w = a.shape[3].toInt()
        val avg = FloatArray(a.data.size)
        for (ch in 0 until c) for (y in 0 until h) {
            val row = (ch * h + y) * w
            for (x in 0 until w) avg[row + x] = (a.data[row + x] + b.data[row + (w - 1 - x)]) / 2f
        }
        return TensorOut(avg, a.shape)
    }

    fun analyze(image: Bitmap, forced: ScanType): AnalysisResult {
        val notes = mutableListOf<String>()
        var detected = "unknown"
        var conf: Float? = null

        model("router")?.let { r ->
            val probs = runAveraged(r, image).getValue("probs").data
            val spec = r.meta.outputs.getValue("probs")
            val best = probs.indices.maxBy { probs[it] }
            detected = spec.labels[best]
            conf = probs[best]
        }

        val use = when {
            forced != ScanType.AUTO -> forced
            detected == "fundus" -> ScanType.FUNDUS
            detected == "oct" -> ScanType.OCT
            else -> null
        }
        if (use == null) {
            if (detected == "unknown") notes += "The image-type model isn't installed. Choose Fundus or OCT manually."
            else notes += "This doesn't look like a fundus photo or OCT B-scan. Re-crop tighter, or choose the type manually."
            return AnalysisResult(detected, conf, ScanType.AUTO, emptyList(), emptyList(), emptyList(), null, emptyList(), notes)
        }
        val c = conf
        if (forced == ScanType.AUTO && c != null && c < 0.7f) {
            notes += "Image type uncertain (${(c * 100).toInt()}%). If it's wrong, pick the type manually."
        }
        if (forced != ScanType.AUTO && detected != "unknown" && detected != forced.name.lowercase()) {
            notes += "You chose ${forced.label}; the model thought this looked like '$detected'."
        }

        val prefix = if (use == ScanType.FUNDUS) "fundus" else "oct"
        val diagnoses = mutableListOf<Prediction>()
        val grades = mutableListOf<Prediction>()
        val cls = model("${prefix}_cls")
        if (cls == null) {
            notes += "Diagnosis model (${prefix}_cls) not installed."
        } else {
            val out = runAveraged(cls, image)
            val spec = cls.meta.outputs.getValue("findings")
            val p = out.getValue("findings").data
            spec.display.forEachIndexed { i, name ->
                val n = spec.trainPositives.getOrNull(i)
                // Never show a condition the model had no training examples of: its output is meaningless.
                if (n != null && n == 0) return@forEachIndexed
                diagnoses += Prediction(name, p[i], spec.thresholds.getOrElse(i) { 0.5f }, lowData = n != null && n < 50)
            }
            diagnoses.sortByDescending { it.prob / it.threshold }
            out["dr_grade"]?.let { g ->
                val gs = cls.meta.outputs.getValue("dr_grade")
                gs.display.forEachIndexed { i, name -> grades += Prediction(name, g.data[i], 0.5f) }
            }
        }

        var overlay: Bitmap? = null
        val findings = mutableListOf<FindingItem>()
        val legend = mutableListOf<Pair<String, String>>()
        val seg = model("${prefix}_seg")
        if (seg == null) {
            notes += "Findings model (${prefix}_seg) not installed."
        } else {
            val out = runSegAveraged(seg, image)
            val spec = seg.meta.outputs.getValue("masks")
            val h = out.shape[2].toInt()
            val w = out.shape[3].toInt()
            val (bmp, items) = Findings.interpret(out.data, w, h, spec)
            overlay = bmp
            findings += items
            spec.display.forEachIndexed { i, d -> legend += d to spec.colors.getOrElse(i) { "#FF00FF" } }
            if (items.isEmpty()) findings += FindingItem("No lesions segmented", "Nothing passed the detection threshold", null)
        }
        return AnalysisResult(detected, conf, use, diagnoses, grades, findings, overlay, legend, notes)
    }
}
