package com.retinascan.app.ui

import android.graphics.Bitmap
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.background
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.retinascan.app.ml.Analyzer
import com.retinascan.app.util.Images

private val TASK_NAMES = mapOf(
    "router" to "Image type (fundus / OCT)",
    "fundus_cls" to "Fundus diagnosis + DR grade",
    "fundus_seg" to "Fundus findings (lesions, disc/cup)",
    "oct_cls" to "OCT diagnosis",
    "oct_seg" to "OCT findings (fluid)",
)

@Composable
fun HomeScreen(analyzer: Analyzer, onCamera: () -> Unit, onPicked: (Bitmap) -> Unit) {
    val context = LocalContext.current
    val status = remember { analyzer.tasks.associateWith { analyzer.installed(it) } }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) {
            val bmp = Images.decode(context, uri)
            if (bmp != null) onPicked(bmp) else Toast.makeText(context, "Couldn't open that image", Toast.LENGTH_SHORT).show()
        }
    }

    Column(
        Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(20.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        Spacer(Modifier.height(12.dp))
        Text("RetinaScan", fontSize = 32.sp, fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary)
        Text("by RMaganMD", fontSize = 14.sp, color = Color(0xFFB8BEC6))
        Text(
            "Photograph a fundus photo or OCT B-scan on a monitor. The app identifies the scan type, " +
                "suggests diagnoses and marks findings.",
            color = Color(0xFFB8BEC6),
        )
        Button(onClick = onCamera, modifier = Modifier.fillMaxWidth().height(56.dp)) {
            Text("Photograph a monitor", fontSize = 17.sp)
        }
        OutlinedButton(
            onClick = { picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) },
            modifier = Modifier.fillMaxWidth().height(52.dp),
        ) { Text("Choose from gallery") }

        Card(colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant)) {
            Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("Installed models", fontWeight = FontWeight.SemiBold)
                analyzer.tasks.forEach { t ->
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        val ok = status[t] == true
                        Spacer(
                            Modifier.size(10.dp).background(if (ok) Color(0xFF30D158) else Color(0xFF5A5F66), CircleShape),
                        )
                        Text(
                            "  ${TASK_NAMES[t]}" + if (ok) "" else " — not installed",
                            color = if (ok) Color.White else Color(0xFF8A9099),
                            fontSize = 14.sp,
                        )
                    }
                }
                if (status.values.none { it }) {
                    Text(
                        "No models yet. Train them with the Colab notebook, attach models.zip to a GitHub Release, " +
                            "then rebuild the APK.",
                        color = Color(0xFFFFD60A),
                        fontSize = 13.sp,
                    )
                }
            }
        }

        Card(colors = CardDefaults.cardColors(containerColor = Color(0xFF2A1D10))) {
            Text(
                "For education and research only. Not a medical device and not for diagnosis or treatment " +
                    "decisions. Always confirm with a full clinical examination.",
                modifier = Modifier.padding(16.dp),
                color = Color(0xFFFFCC80),
                fontSize = 13.sp,
            )
        }
        Text(
            "RetinaScan © RMaganMD",
            modifier = Modifier.fillMaxWidth().padding(top = 8.dp, bottom = 16.dp),
            color = Color(0xFF6E747C),
            fontSize = 12.sp,
            textAlign = TextAlign.Center,
        )
    }
}
