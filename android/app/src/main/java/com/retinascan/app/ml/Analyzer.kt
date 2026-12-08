package com.retinascan.app.ml

import ai.onnxruntime.OrtEnvironment
import android.content.Context
import android.graphics.Bitmap

enum class ScanType(val label: String) { AUTO("Auto"), FUNDUS("Fundus"), OCT("OCT") }

data class Prediction(val name: String, val prob: Float, val threshold: Float) {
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

    fun analyze(image: Bitmap, forced: ScanType): AnalysisResult {
        val notes = mutableListOf<String>()
        var detected = "unknown"
        var conf: Float? = null

        model("router")?.let { r ->
            val probs = r.run(image).getValue("probs").data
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
            val out = cls.run(image)
            val spec = cls.meta.outputs.getValue("findings")
            val p = out.getValue("findings").data
            spec.display.forEachIndexed { i, name ->
                diagnoses += Prediction(name, p[i], spec.thresholds.getOrElse(i) { 0.5f })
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
            val out = seg.run(image).getValue("masks")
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
