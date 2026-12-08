package com.retinascan.app.util

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import androidx.exifinterface.media.ExifInterface
import kotlin.math.max
import kotlin.math.roundToInt

object Images {
    const val MAX_SIDE = 2048

    fun rotate(src: Bitmap, degrees: Int): Bitmap {
        if (degrees % 360 == 0) return src
        val m = Matrix().apply { postRotate(degrees.toFloat()) }
        return Bitmap.createBitmap(src, 0, 0, src.width, src.height, m, true)
    }

    fun limit(src: Bitmap, maxSide: Int = MAX_SIDE): Bitmap {
        val s = max(src.width, src.height)
        if (s <= maxSide) return src
        val f = maxSide.toFloat() / s
        return Bitmap.createScaledBitmap(src, (src.width * f).roundToInt(), (src.height * f).roundToInt(), true)
    }

    /** Decode a gallery image with sub-sampling and EXIF rotation applied. */
    fun decode(context: Context, uri: Uri): Bitmap? {
        val cr = context.contentResolver
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        cr.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
        if (bounds.outWidth <= 0) return null
        var sample = 1
        while (max(bounds.outWidth, bounds.outHeight) / (sample * 2) >= MAX_SIDE) sample *= 2
        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val bmp = cr.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, opts) } ?: return null
        val orientation = try {
            cr.openInputStream(uri)?.use { ExifInterface(it).getAttributeInt(ExifInterface.TAG_ORIENTATION, 1) } ?: 1
        } catch (e: Exception) {
            1
        }
        val deg = when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> 90
            ExifInterface.ORIENTATION_ROTATE_180 -> 180
            ExifInterface.ORIENTATION_ROTATE_270 -> 270
            else -> 0
        }
        return limit(rotate(bmp, deg))
    }

    /** Crop with a rectangle given as fractions (0..1) of the bitmap. */
    fun cropFraction(src: Bitmap, l: Float, t: Float, r: Float, b: Float): Bitmap {
        val x0 = (l * src.width).roundToInt().coerceIn(0, src.width - 1)
        val y0 = (t * src.height).roundToInt().coerceIn(0, src.height - 1)
        val x1 = (r * src.width).roundToInt().coerceIn(x0 + 1, src.width)
        val y1 = (b * src.height).roundToInt().coerceIn(y0 + 1, src.height)
        return Bitmap.createBitmap(src, x0, y0, x1 - x0, y1 - y0)
    }
}
