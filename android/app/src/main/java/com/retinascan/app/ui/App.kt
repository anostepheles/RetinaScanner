package com.retinascan.app.ui

import android.graphics.Bitmap
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import com.retinascan.app.ml.Analyzer
import com.retinascan.app.ml.ScanType

sealed interface Screen {
    data object Home : Screen
    data object Camera : Screen
    data class Crop(val image: Bitmap) : Screen
    data class Result(val crop: Bitmap, val mode: ScanType, val source: Bitmap) : Screen
}

private val Colors = darkColorScheme(
    primary = Color(0xFFFF9F6B),
    onPrimary = Color(0xFF2A1205),
    secondary = Color(0xFF64D2FF),
    background = Color(0xFF101214),
    surface = Color(0xFF101214),
    surfaceVariant = Color(0xFF1C1F23),
)

@Composable
fun RetinaScanApp() {
    val context = LocalContext.current
    val analyzer = remember { Analyzer(context.applicationContext) }
    var screen by remember { mutableStateOf<Screen>(Screen.Home) }

    MaterialTheme(colorScheme = Colors) {
        Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
            BackHandler(enabled = screen != Screen.Home) {
                screen = when (val s = screen) {
                    is Screen.Result -> Screen.Crop(s.source)
                    else -> Screen.Home
                }
            }
            when (val s = screen) {
                Screen.Home -> HomeScreen(
                    analyzer = analyzer,
                    onCamera = { screen = Screen.Camera },
                    onPicked = { screen = Screen.Crop(it) },
                )
                Screen.Camera -> CameraScreen(
                    onCaptured = { screen = Screen.Crop(it) },
                    onBack = { screen = Screen.Home },
                )
                is Screen.Crop -> CropScreen(
                    image = s.image,
                    onAnalyze = { crop, mode -> screen = Screen.Result(crop, mode, s.image) },
                    onBack = { screen = Screen.Home },
                )
                is Screen.Result -> ResultScreen(
                    analyzer = analyzer,
                    crop = s.crop,
                    mode = s.mode,
                    onRecrop = { screen = Screen.Crop(s.source) },
                    onNew = { screen = Screen.Home },
                )
            }
        }
    }
}
