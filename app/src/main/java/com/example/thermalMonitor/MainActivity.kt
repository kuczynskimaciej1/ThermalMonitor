package com.example.thermalMonitor

import android.os.Bundle
import android.widget.Button
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import io.grpc.ManagedChannelBuilder
import kotlinx.coroutines.*
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

class MainActivity : AppCompatActivity() {

    private lateinit var odtManager: CifarODTManager
    private lateinit var thermalMonitor: SystemThermalMonitor
    private lateinit var txtLogs: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        txtLogs = findViewById(R.id.txtLogs)
        odtManager = CifarODTManager(this)
        thermalMonitor = SystemThermalMonitor(this)

        val btnStart = findViewById<Button>(R.id.btnStart)

        btnStart.setOnClickListener {
            btnStart.isEnabled = false
            logToConsole("Ładowanie zbioru CIFAR-10 do pamięci...")

            CoroutineScope(Dispatchers.IO).launch {
                try {
                    // Ładujemy dokładnie 1000 obrazków (zgodnie ze skryptem Python)
                    // 1 obrazek = 3072 wartości, 1 etykieta = 10 wartości
                    val expectedXSize = 1000 * 3072
                    val expectedYSize = 1000 * 10

                    val dataX = loadCifarBinary("cifar_x.bin", expectedXSize)
                    val dataY = loadCifarBinary("cifar_y.bin", expectedYSize)

                    withContext(Dispatchers.Main) {
                        logToConsole("Dane załadowane! Łączenie z serwerem FL...")
                    }

                    startFederatedLearning(dataX, dataY)

                } catch (e: Exception) {
                    withContext(Dispatchers.Main) {
                        logToConsole("BŁĄD: ${e.message}")
                        btnStart.isEnabled = true // Odblokowanie przycisku w razie błędu
                    }
                    e.printStackTrace()
                }
            }
        }
    }

    private fun startFederatedLearning(dataX: FloatArray, dataY: FloatArray) {
        try {
            // PAMIĘTAJ: Zmień na IP komputera/serwera, na którym odpalisz serwer Flower!
            val channel = ManagedChannelBuilder.forAddress("192.168.1.172", 8080)
                .usePlaintext()
                .build()

            val flLoop = CifarFlLoop(channel, odtManager, thermalMonitor, dataX, dataY)

            flLoop.start { message ->
                runOnUiThread { logToConsole(message) }
            }
        } catch (e: Exception) {
            runOnUiThread { logToConsole("BŁĄD SIECI: ${e.message}") }
        }
    }

    // Uniwersalna i bezpieczna pamięciowo funkcja do ładowania .bin z folderu assets
    private fun loadCifarBinary(fileName: String, expectedFloats: Int): FloatArray {
        val byteCount = expectedFloats * 4 // 1 Float = 4 bajty
        val inputStream: InputStream = assets.open(fileName)
        val byteArray = ByteArray(byteCount)

        var bytesRead = 0
        while (bytesRead < byteCount) {
            val read = inputStream.read(byteArray, bytesRead, byteCount - bytesRead)
            if (read == -1) break
            bytesRead += read
        }
        inputStream.close()

        if (bytesRead != byteCount) {
            throw Exception("Plik $fileName jest za krótki. Wczytano $bytesRead z $byteCount bajtów.")
        }

        val buffer = ByteBuffer.wrap(byteArray).order(ByteOrder.nativeOrder())
        val floatArray = FloatArray(expectedFloats)
        buffer.asFloatBuffer().get(floatArray)

        return floatArray
    }

    private fun logToConsole(msg: String) {
        txtLogs.append("\n> $msg")
        // Opcjonalnie można dodać automatyczne scrollowanie w dół dla wygody
    }

    override fun onDestroy() {
        super.onDestroy()
        odtManager.close()
    }
}