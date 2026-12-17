package com.retinascan.app.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.graphics.Bitmap
import org.json.JSONObject
import java.nio.FloatBuffer

/** One output head as described by the JSON sidecar written by export_onnx.py. */
data class OutputSpec(
    val type: String,
    val labels: List<String>,
    val display: List<String>,
    val thresholds: List<Float>,
    val colors: List<String>,
    val trainPositives: List<Int>,
)

data class ModelMeta(
    val task: String,
    val inputH: Int,
    val inputW: Int,
    val mean: FloatArray,
    val std: FloatArray,
    val outputOrder: List<String>,
    val outputs: Map<String, OutputSpec>,
) {
    companion object {
        fun parse(text: String): ModelMeta {
            val o = JSONObject(text)
            val size = o.getJSONArray("input_size")
            val outs = o.getJSONObject("outputs")
            val specs = mutableMapOf<String, OutputSpec>()
            for (key in outs.keys()) {
                val s = outs.getJSONObject(key)
                fun strList(name: String): List<String> =
                    s.optJSONArray(name)?.let { a -> List(a.length()) { a.getString(it) } } ?: emptyList()
                val labels = strList("labels")
                val th = s.optJSONArray("thresholds")
                specs[key] = OutputSpec(
                    type = s.getString("type"),
                    labels = labels,
                    display = strList("display").ifEmpty { labels },
                    thresholds = if (th != null) List(th.length()) { th.getDouble(it).toFloat() } else List(labels.size) { 0.5f },
                    colors = strList("colors"),
                    trainPositives = s.optJSONArray("train_positives")?.let { a -> List(a.length()) { a.getInt(it) } }
                        ?: emptyList(),
                )
            }
            val order = o.getJSONArray("output_order")
            fun floats(name: String): FloatArray {
                val a = o.getJSONArray(name)
                return FloatArray(a.length()) { a.getDouble(it).toFloat() }
            }
            return ModelMeta(
                task = o.getString("task"),
                inputH = size.getInt(0),
                inputW = size.getInt(1),
                mean = floats("mean"),
                std = floats("std"),
                outputOrder = List(order.length()) { order.getString(it) },
                outputs = specs,
            )
        }
    }
}

class TensorOut(val data: FloatArray, val shape: LongArray)

class OnnxModel(private val env: OrtEnvironment, modelBytes: ByteArray, val meta: ModelMeta) : AutoCloseable {
    private val session: OrtSession = env.createSession(
        modelBytes,
        OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(4)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        },
    )

    /** Resize (plain stretch, same as training), normalise, run, return outputs by name. */
    fun run(bitmap: Bitmap): Map<String, TensorOut> {
        val w = meta.inputW
        val h = meta.inputH
        val scaled = Bitmap.createScaledBitmap(bitmap, w, h, true)
        val px = IntArray(w * h)
        scaled.getPixels(px, 0, w, 0, 0, w, h)
        if (scaled !== bitmap) scaled.recycle()
        val buf = FloatBuffer.allocate(3 * w * h)
        val plane = w * h
        val arr = buf.array()
        for (i in 0 until plane) {
            val p = px[i]
            arr[i] = (((p shr 16) and 0xFF) / 255f - meta.mean[0]) / meta.std[0]
            arr[plane + i] = (((p shr 8) and 0xFF) / 255f - meta.mean[1]) / meta.std[1]
            arr[2 * plane + i] = ((p and 0xFF) / 255f - meta.mean[2]) / meta.std[2]
        }
        val input = OnnxTensor.createTensor(env, buf, longArrayOf(1, 3, h.toLong(), w.toLong()))
        return input.use {
            session.run(mapOf("input" to input)).use { result ->
                val out = mutableMapOf<String, TensorOut>()
                meta.outputOrder.forEachIndexed { i, name ->
                    val t = result.get(i) as OnnxTensor
                    val fb = t.floatBuffer
                    val data = FloatArray(fb.remaining())
                    fb.get(data)
                    out[name] = TensorOut(data, (t.info as TensorInfo).shape)
                }
                out
            }
        }
    }

    override fun close() = session.close()
}
