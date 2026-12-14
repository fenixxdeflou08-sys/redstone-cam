package com.redstone.cam

import android.app.Activity
import android.app.AlertDialog
import android.content.Intent
import androidx.core.content.FileProvider
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL

/**
 * Busca la última versión publicada en GitHub (Releases de redstone-cam),
 * la descarga y abre el instalador de Android.
 */
class UpdateChecker(private val activity: Activity, private val onStatus: (String) -> Unit) {

    companion object {
        private const val LATEST = "https://api.github.com/repos/fenixxdeflou08-sys/redstone-cam/releases/latest"
    }

    data class Release(val code: Int, val name: String, val apkUrl: String)

    @Volatile
    private var busy = false

    /** silent = true: al abrir la app, solo avisa si hay algo nuevo. */
    fun check(silent: Boolean) {
        if (busy) return
        busy = true
        if (!silent) onStatus("Buscando actualización…")
        Thread {
            try {
                val rel = fetchLatest()
                activity.runOnUiThread {
                    busy = false
                    when {
                        rel == null -> if (!silent) onStatus("No se pudo revisar (¿sin internet?)")
                        rel.code > BuildConfig.VERSION_CODE -> askInstall(rel)
                        else -> if (!silent) onStatus("Ya tienes la última versión (${BuildConfig.VERSION_NAME})")
                    }
                }
            } catch (e: Exception) {
                busy = false
                if (!silent) onStatus("No se pudo revisar: ${e.message}")
            }
        }.start()
    }

    private fun fetchLatest(): Release? {
        val conn = URL(LATEST).openConnection() as HttpURLConnection
        conn.connectTimeout = 8000
        conn.readTimeout = 8000
        conn.setRequestProperty("Accept", "application/vnd.github+json")
        try {
            if (conn.responseCode != 200) return null
            val json = JSONObject(conn.inputStream.bufferedReader().use { it.readText() })
            val tag = json.optString("tag_name")
            val code = tag.filter { it.isDigit() }.toIntOrNull() ?: return null
            val assets = json.optJSONArray("assets") ?: return null
            for (i in 0 until assets.length()) {
                val a = assets.getJSONObject(i)
                if (a.optString("name").endsWith(".apk")) {
                    return Release(code, json.optString("name", tag), a.optString("browser_download_url"))
                }
            }
            return null
        } finally {
            conn.disconnect()
        }
    }

    private fun askInstall(rel: Release) {
        AlertDialog.Builder(activity)
            .setTitle("Nueva versión disponible")
            .setMessage("${rel.name}\n\nTienes la ${BuildConfig.VERSION_NAME} (compilación ${BuildConfig.VERSION_CODE}). ¿Descargar e instalar?")
            .setPositiveButton("Actualizar") { _, _ -> download(rel) }
            .setNegativeButton("Después", null)
            .show()
    }

    private fun download(rel: Release) {
        busy = true
        onStatus("Descargando actualización…")
        Thread {
            try {
                val dir = File(activity.cacheDir, "updates")
                dir.mkdirs()
                dir.listFiles()?.forEach { it.delete() }
                val file = File(dir, "RedstoneCam-${rel.code}.apk")
                var url = URL(rel.apkUrl)
                var conn: HttpURLConnection
                var redirects = 0
                while (true) {
                    conn = url.openConnection() as HttpURLConnection
                    conn.instanceFollowRedirects = true
                    conn.connectTimeout = 15000
                    conn.readTimeout = 30000
                    val code = conn.responseCode
                    if (code in 300..399 && redirects < 5) {
                        val loc = conn.getHeaderField("Location") ?: break
                        conn.disconnect()
                        url = URL(url, loc)
                        redirects++
                        continue
                    }
                    break
                }
                val total = conn.contentLengthLong
                conn.inputStream.use { input ->
                    file.outputStream().use { out ->
                        val buf = ByteArray(64 * 1024)
                        var read: Int
                        var done = 0L
                        var lastPct = -1
                        while (input.read(buf).also { read = it } >= 0) {
                            out.write(buf, 0, read)
                            done += read
                            if (total > 0) {
                                val pct = (done * 100 / total).toInt()
                                if (pct != lastPct && pct % 10 == 0) {
                                    lastPct = pct
                                    onStatus("Descargando actualización… $pct%")
                                }
                            }
                        }
                    }
                }
                conn.disconnect()
                activity.runOnUiThread {
                    busy = false
                    install(file)
                }
            } catch (e: Exception) {
                busy = false
                onStatus("Error al descargar: ${e.message}")
            }
        }.start()
    }

    private fun install(file: File) {
        val uri = FileProvider.getUriForFile(activity, activity.packageName + ".files", file)
        val intent = Intent(Intent.ACTION_VIEW)
        intent.setDataAndType(uri, "application/vnd.android.package-archive")
        intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_ACTIVITY_NEW_TASK)
        onStatus("Abriendo instalador…")
        activity.startActivity(intent)
    }
}
