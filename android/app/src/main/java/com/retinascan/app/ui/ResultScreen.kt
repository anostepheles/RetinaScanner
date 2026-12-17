package com.retinascan.app.ui

import android.content.Intent
import android.graphics.Bitmap
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.retinascan.app.ml.AnalysisResult
import com.retinascan.app.ml.Analyzer
import com.retinascan.app.ml.Prediction
import com.retinascan.app.ml.ScanType
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

private val Muted = Color(0xFF8A9099)
private val Flag = Color(0xFFFFB340)

@Composable
fun ResultScreen(analyzer: Analyzer, crop: Bitmap, mode: ScanType, onRecrop: () -> Unit, onNew: () -> Unit) {
    val context = LocalContext.current
    var result by remember(crop, mode) { mutableStateOf<AnalysisResult?>(null) }
    var error by remember(crop, mode) { mutableStateOf<String?>(null) }
    var showOverlay by remember { mutableStateOf(true) }
    val cropBitmap = remember(crop) { crop.asImageBitmap() }

    LaunchedEffect(crop, mode) {
        try {
            result = withContext(Dispatchers.Default) { analyzer.analyze(crop, mode) }
        } catch (t: Throwable) {
            error = t.message ?: t.toString()
        }
    }

    Column(
        Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        val r = result
        Box(Modifier.fillMaxWidth().aspectRatio(crop.width.toFloat() / crop.height)) {
            Image(cropBitmap, null, Modifier.fillMaxSize(), contentScale = ContentScale.FillBounds)
            val ov = r?.overlay
            if (ov != null && showOverlay) {
                Image(remember(ov) { ov.asImageBitmap() }, null, Modifier.fillMaxSize(), contentScale = ContentScale.FillBounds)
            }
            if (r == null && error == null) CircularProgressIndicator(Modifier.align(Alignment.Center))
        }
        if (r?.overlay != null) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(checked = showOverlay, onCheckedChange = { showOverlay = it })
                Text("  Show findings overlay", fontSize = 14.sp)
            }
        }

        error?.let {
            Text("Analysis failed: $it", color = Color(0xFFFF6B6B))
        }

        if (r != null) {
            val typeName = when (r.usedType) {
                ScanType.FUNDUS -> "Fundus photograph"
                ScanType.OCT -> "OCT B-scan"
                ScanType.AUTO -> when (r.detectedType) {
                    "other" -> "Not a retinal image"
                    else -> "Unknown"
                }
            }
            Section("Scan type") {
                Text(typeName, fontSize = 20.sp, fontWeight = FontWeight.SemiBold)
                r.typeConfidence?.let {
                    Text("model confidence ${(it * 100).toInt()}%" + if (mode != ScanType.AUTO) " • type set manually" else "",
                        color = Muted, fontSize = 13.sp)
                }
            }
            r.notes.forEach { Text("• $it", color = Flag, fontSize = 13.sp) }

            if (r.drGrade.isNotEmpty()) {
                val best = r.drGrade.maxBy { it.prob }
                Section("Diabetic retinopathy grade") {
                    Text(best.name, fontSize = 18.sp, fontWeight = FontWeight.SemiBold)
                    r.drGrade.forEach { ProbBar(it, highlight = it == best) }
                }
            }
            if (r.diagnoses.isNotEmpty()) {
                Section("Possible diagnoses") {
                    val pos = r.diagnoses.filter { it.positive }
                    if (pos.isEmpty()) Text("Nothing above threshold", color = Muted)
                    pos.forEach { ProbBar(it, highlight = true) }
                    val rest = r.diagnoses.filter { !it.positive }.take(4)
                    if (rest.isNotEmpty()) {
                        Text("Less likely", color = Muted, fontSize = 12.sp, modifier = Modifier.padding(top = 6.dp))
                        rest.forEach { ProbBar(it, highlight = false) }
                    }
                }
            }
            if (r.findings.isNotEmpty()) {
                Section("Findings") {
                    r.findings.forEach { f ->
                        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(vertical = 3.dp)) {
                            Box(Modifier.size(12.dp).background(f.color?.let { Color(it) } ?: Color.Transparent, RoundedCornerShape(3.dp)))
                            Spacer(Modifier.width(10.dp))
                            Column {
                                Text(f.title, fontWeight = FontWeight.Medium, color = if (f.flag) Flag else Color.White)
                                Text(f.detail, color = Muted, fontSize = 13.sp)
                            }
                        }
                    }
                }
            }

            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedButton(onClick = onRecrop) { Text("Re-crop") }
                OutlinedButton(onClick = {
                    val send = Intent(Intent.ACTION_SEND).apply {
                        type = "text/plain"
                        putExtra(Intent.EXTRA_TEXT, summary(r, typeName))
                    }
                    context.startActivity(Intent.createChooser(send, "Share summary"))
                }) { Text("Share text") }
                Button(onClick = onNew) { Text("New scan") }
            }
            Text(
                "AI output for education only — not a diagnosis. Accuracy on photos of screens is lower than on original files.",
                color = Muted, fontSize = 12.sp,
            )
            Spacer(Modifier.height(24.dp))
        }
    }
}

@Composable
private fun Section(title: String, content: @Composable () -> Unit) {
    Card(colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant)) {
        Column(Modifier.fillMaxWidth().padding(14.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Text(title.uppercase(), color = MaterialTheme.colorScheme.primary, fontSize = 12.sp, fontWeight = FontWeight.Bold)
            content()
        }
    }
}

@Composable
private fun ProbBar(p: Prediction, highlight: Boolean) {
    Column {
        Row {
            Text(
                p.name + if (p.lowData) "  · limited data" else "",
                modifier = Modifier.weight(1f), fontSize = 14.sp, color = if (highlight) Color.White else Muted,
            )
            Text("${(p.prob * 100).toInt()}%", fontSize = 14.sp, color = if (highlight) Color.White else Muted)
        }
        LinearProgressIndicator(
            progress = { p.prob.coerceIn(0f, 1f) },
            modifier = Modifier.fillMaxWidth().height(5.dp),
            color = if (highlight) MaterialTheme.colorScheme.primary else Color(0xFF4A4F55),
            trackColor = Color(0xFF2A2E33),
        )
    }
}

private fun summary(r: AnalysisResult, typeName: String): String = buildString {
    appendLine("RetinaScan by RMaganMD (AI, education only — not a diagnosis)")
    appendLine("Scan type: $typeName")
    if (r.drGrade.isNotEmpty()) {
        val b = r.drGrade.maxBy { it.prob }
        appendLine("DR grade: ${b.name} (${(b.prob * 100).toInt()}%)")
    }
    val pos = r.diagnoses.filter { it.positive }
    if (pos.isNotEmpty()) appendLine("Possible: " + pos.joinToString {
        "${it.name} ${(it.prob * 100).toInt()}%" + if (it.lowData) " (limited data)" else ""
    })
    r.findings.forEach { appendLine("${it.title}: ${it.detail}") }
}
