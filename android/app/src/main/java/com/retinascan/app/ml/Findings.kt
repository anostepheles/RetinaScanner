package com.retinascan.app.ml

import android.graphics.Bitmap
import android.graphics.Color

/** A connected region of one mask channel, in model-input pixel coordinates. */
data class Region(val size: Int, val minX: Int, val maxX: Int, val minY: Int, val maxY: Int) {
    val height get() = maxY - minY + 1
    val width get() = maxX - minX + 1
}

data class FindingItem(val title: String, val detail: String, val color: Int?, val flag: Boolean = false)

object Findings {

    fun binarize(masks: FloatArray, channel: Int, w: Int, h: Int, threshold: Float): BooleanArray {
        val off = channel * w * h
        return BooleanArray(w * h) { masks[off + it] >= threshold }
    }

    /** 4-connected components with an explicit stack (no recursion limits). */
    fun regions(bin: BooleanArray, w: Int, h: Int, minSize: Int): List<Region> {
        val seen = BooleanArray(bin.size)
        val stack = IntArray(bin.size)
        val out = mutableListOf<Region>()
        for (start in bin.indices) {
            if (!bin[start] || seen[start]) continue
            var sp = 0
            stack[sp++] = start
            seen[start] = true
            var n = 0
            var x0 = w; var x1 = 0; var y0 = h; var y1 = 0
            while (sp > 0) {
                val p = stack[--sp]
                n++
                val x = p % w
                val y = p / w
                if (x < x0) x0 = x
                if (x > x1) x1 = x
                if (y < y0) y0 = y
                if (y > y1) y1 = y
                if (x > 0 && bin[p - 1] && !seen[p - 1]) { seen[p - 1] = true; stack[sp++] = p - 1 }
                if (x < w - 1 && bin[p + 1] && !seen[p + 1]) { seen[p + 1] = true; stack[sp++] = p + 1 }
                if (y > 0 && bin[p - w] && !seen[p - w]) { seen[p - w] = true; stack[sp++] = p - w }
                if (y < h - 1 && bin[p + w] && !seen[p + w]) { seen[p + w] = true; stack[sp++] = p + w }
            }
            if (n >= minSize) out += Region(n, x0, x1, y0, y1)
        }
        return out
    }

    private fun parseColor(s: String?, fallback: Int) = try {
        if (s == null) fallback else Color.parseColor(s)
    } catch (e: IllegalArgumentException) {
        fallback
    }

    private fun pct(x: Double) = if (x < 0.001) "<0.1%" else String.format("%.1f%%", x * 100)

    /**
     * Turn segmentation output into an overlay bitmap plus a readable list of findings.
     * Optic disc / cup are drawn as outlines so lesions stay visible.
     */
    fun interpret(masks: FloatArray, w: Int, h: Int, spec: OutputSpec): Pair<Bitmap, List<FindingItem>> {
        val pixels = IntArray(w * h)
        val items = mutableListOf<FindingItem>()
        var disc: Region? = null
        var cup: Region? = null
        val total = (w * h).toDouble()

        spec.labels.forEachIndexed { c, label ->
            val thr = spec.thresholds.getOrElse(c) { 0.5f }
            val bin = binarize(masks, c, w, h, thr)
            val color = parseColor(spec.colors.getOrNull(c), Color.MAGENTA)
            val outline = label == "optic_disc" || label == "optic_cup"
            val fill = Color.argb(if (label == "fluid_any") 90 else 150, Color.red(color), Color.green(color), Color.blue(color))
            for (i in bin.indices) {
                if (!bin[i]) continue
                if (outline) {
                    val x = i % w
                    val y = i / w
                    val edge = x == 0 || y == 0 || x == w - 1 || y == h - 1 ||
                        !bin[i - 1] || !bin[i + 1] || !bin[i - w] || !bin[i + w]
                    if (edge) pixels[i] = color or (0xFF shl 24)
                } else {
                    pixels[i] = fill
                }
            }
            val minSize = when (label) {
                "microaneurysm" -> 2
                "optic_disc", "optic_cup" -> 30
                else -> 6
            }
            val regs = regions(bin, w, h, minSize)
            if (regs.isEmpty()) return@forEachIndexed
            val area = regs.sumOf { it.size } / total
            val name = spec.display.getOrElse(c) { label }
            when (label) {
                "optic_disc" -> disc = regs.maxBy { it.size }
                "optic_cup" -> cup = regs.maxBy { it.size }
                "microaneurysm" -> items += FindingItem(name, "${regs.size} detected", color)
                "fluid_any" -> items += FindingItem(name, "${regs.size} pocket(s), ${pct(area)} of scan", color, flag = true)
                "irf", "srf", "ped" -> items += FindingItem(name, "${regs.size} region(s), ${pct(area)} of scan", color, flag = true)
                else -> items += FindingItem(name, "${regs.size} area(s), ${pct(area)} of image", color)
            }
        }

        val d = disc
        if (d != null) {
            val c = cup
            if (c != null && d.height > 10 && c.size < d.size &&
                c.minX >= d.minX - 3 && c.maxX <= d.maxX + 3 && c.minY >= d.minY - 3 && c.maxY <= d.maxY + 3
            ) {
                val vcdr = c.height.toFloat() / d.height
                val hcdr = c.width.toFloat() / d.width
                items += FindingItem(
                    "Cup-to-disc ratio",
                    String.format("vertical ≈ %.2f, horizontal ≈ %.2f", vcdr, hcdr) +
                        if (vcdr >= 0.6f) " (enlarged cup)" else "",
                    parseColor(spec.colors.getOrNull(spec.labels.indexOf("optic_cup")), Color.CYAN),
                    flag = vcdr >= 0.6f,
                )
            } else {
                items += FindingItem("Optic disc", "located; cup not clearly segmented", null)
            }
        }
        return Bitmap.createBitmap(pixels, w, h, Bitmap.Config.ARGB_8888) to items
    }
}
