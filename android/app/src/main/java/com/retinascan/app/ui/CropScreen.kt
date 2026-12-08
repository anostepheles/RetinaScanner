package com.retinascan.app.ui

import android.graphics.Bitmap
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Button
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ClipOp
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.retinascan.app.ml.ScanType
import com.retinascan.app.util.Images
import kotlin.math.min

private enum class Handle { TL, TR, BL, BR, MOVE, NONE }

@Composable
fun CropScreen(image: Bitmap, onAnalyze: (Bitmap, ScanType) -> Unit, onBack: () -> Unit) {
    // crop rectangle as fractions of the image
    var crop by remember(image) { mutableStateOf(Rect(0.05f, 0.05f, 0.95f, 0.95f)) }
    var mode by remember { mutableStateOf(ScanType.AUTO) }
    var box by remember { mutableStateOf(IntSize.Zero) }
    val imageBitmap = remember(image) { image.asImageBitmap() }

    // where the image is drawn inside the box (ContentScale.Fit)
    fun drawn(): Rect {
        if (box.width == 0) return Rect.Zero
        val s = min(box.width / image.width.toFloat(), box.height / image.height.toFloat())
        val w = image.width * s
        val h = image.height * s
        val l = (box.width - w) / 2
        val t = (box.height - h) / 2
        return Rect(l, t, l + w, t + h)
    }

    Column(Modifier.fillMaxSize()) {
        Text(
            "Drag the corners to fit just the fundus photo or OCT B-scan",
            modifier = Modifier.padding(16.dp), fontSize = 14.sp, color = Color(0xFFB8BEC6),
        )
        Box(
            Modifier.fillMaxWidth().weight(1f).onSizeChanged { box = it },
        ) {
            Image(imageBitmap, null, Modifier.fillMaxSize(), contentScale = ContentScale.Fit)
            var handle by remember { mutableStateOf(Handle.NONE) }
            Canvas(
                Modifier.fillMaxSize().pointerInput(image) {
                    detectDragGestures(
                        onDragStart = { pos ->
                            val d = drawn()
                            val r = Rect(
                                d.left + crop.left * d.width, d.top + crop.top * d.height,
                                d.left + crop.right * d.width, d.top + crop.bottom * d.height,
                            )
                            val tol = 70f
                            handle = when {
                                (pos - r.topLeft).getDistance() < tol -> Handle.TL
                                (pos - r.topRight).getDistance() < tol -> Handle.TR
                                (pos - r.bottomLeft).getDistance() < tol -> Handle.BL
                                (pos - r.bottomRight).getDistance() < tol -> Handle.BR
                                r.contains(pos) -> Handle.MOVE
                                else -> Handle.NONE
                            }
                        },
                        onDragEnd = { handle = Handle.NONE },
                        onDrag = { change, drag ->
                            change.consume()
                            val d = drawn()
                            if (d.width <= 0f) return@detectDragGestures
                            val dx = drag.x / d.width
                            val dy = drag.y / d.height
                            val minF = 0.08f
                            var (l, t, r, b) = listOf(crop.left, crop.top, crop.right, crop.bottom)
                            when (handle) {
                                Handle.TL -> { l = (l + dx).coerceIn(0f, r - minF); t = (t + dy).coerceIn(0f, b - minF) }
                                Handle.TR -> { r = (r + dx).coerceIn(l + minF, 1f); t = (t + dy).coerceIn(0f, b - minF) }
                                Handle.BL -> { l = (l + dx).coerceIn(0f, r - minF); b = (b + dy).coerceIn(t + minF, 1f) }
                                Handle.BR -> { r = (r + dx).coerceIn(l + minF, 1f); b = (b + dy).coerceIn(t + minF, 1f) }
                                Handle.MOVE -> {
                                    val mx = dx.coerceIn(-l, 1f - r)
                                    val my = dy.coerceIn(-t, 1f - b)
                                    l += mx; r += mx; t += my; b += my
                                }
                                Handle.NONE -> {}
                            }
                            crop = Rect(l, t, r, b)
                        },
                    )
                },
            ) {
                val d = drawn()
                if (d.width <= 0f) return@Canvas
                val r = Rect(
                    d.left + crop.left * d.width, d.top + crop.top * d.height,
                    d.left + crop.right * d.width, d.top + crop.bottom * d.height,
                )
                clipRect(r.left, r.top, r.right, r.bottom, clipOp = ClipOp.Difference) {
                    drawRect(Color.Black.copy(alpha = 0.6f))
                }
                drawRect(Color.White, r.topLeft, r.size, style = Stroke(3f))
                val hs = 44f
                listOf(r.topLeft, r.topRight, r.bottomLeft, r.bottomRight).forEach { c ->
                    drawRect(Color(0xFFFF9F6B), Offset(c.x - hs / 4, c.y - hs / 4), Size(hs / 2, hs / 2))
                }
                // rule-of-thirds lines help align a tilted screen
                for (k in 1..2) {
                    val x = r.left + r.width * k / 3
                    val y = r.top + r.height * k / 3
                    drawLine(Color.White.copy(alpha = 0.35f), Offset(x, r.top), Offset(x, r.bottom), 1.5f)
                    drawLine(Color.White.copy(alpha = 0.35f), Offset(r.left, y), Offset(r.right, y), 1.5f)
                }
            }
        }
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                ScanType.values().forEach { t ->
                    if (t == mode) {
                        Button(onClick = { mode = t }, modifier = Modifier.weight(1f)) { Text(t.label) }
                    } else {
                        OutlinedButton(onClick = { mode = t }, modifier = Modifier.weight(1f)) { Text(t.label) }
                    }
                }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                TextButton(onClick = onBack) { Text("Retake") }
                Button(
                    onClick = { onAnalyze(Images.cropFraction(image, crop.left, crop.top, crop.right, crop.bottom), mode) },
                    modifier = Modifier.weight(1f).height(52.dp),
                ) { Text("Analyze", fontSize = 17.sp) }
            }
        }
    }
}
