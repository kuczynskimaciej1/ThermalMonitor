package com.example.thermalMonitor

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import java.io.RandomAccessFile

class SystemThermalMonitor(private val context: Context) {

    // Zgodnie z abstraktem: próg krytyczny to 45°C. Wznawiamy np. przy 40°C.
    private val CRITICAL_TEMP = 45.0f
    private val RESUME_TEMP = 40.0f

    fun getTemperature(): Float {
        val intent = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val tempInt = intent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) ?: 0
        return tempInt / 10f
    }

    fun getBatteryLevel(): Int {
        val intent = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val level = intent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val scale = intent?.getIntExtra(BatteryManager.EXTRA_SCALE, -1) ?: -1
        return if (level != -1 && scale != -1) (level * 100 / scale) else 100
    }

    fun getCpuUsage(): Float {
        return try {
            val reader = RandomAccessFile("/proc/stat", "r")
            val load = reader.readLine()
            val toks = load.split(" +".toRegex()).toTypedArray()
            val idle1 = toks[4].toLong()
            val cpu1 = toks[1].toLong() + toks[2].toLong() + toks[3].toLong() + toks[5].toLong() + toks[6].toLong() + toks[7].toLong()
            Thread.sleep(300) // Krótkie okno pomiarowe
            reader.seek(0)
            val load2 = reader.readLine()
            reader.close()
            val toks2 = load2.split(" +".toRegex()).toTypedArray()
            val idle2 = toks2[4].toLong()
            val cpu2 = toks2[1].toLong() + toks2[2].toLong() + toks2[3].toLong() + toks2[5].toLong() + toks2[6].toLong() + toks2[7].toLong()
            ((cpu2 - cpu1).toFloat() / ((cpu2 + idle2) - (cpu1 + idle1))) * 100
        } catch (ex: Exception) {
            -1f
        }
    }

    /**
     * Główny mechanizm THERMAL GUARD.
     * Zatrzymuje wątek (pauza treningu), dopóki sprzęt nie ostygnie.
     */
    fun enforceThermalGuard(onLog: (String) -> Unit) {
        var currentTemp = getTemperature()

        if (currentTemp >= CRITICAL_TEMP) {
            onLog("🔥 THERMAL GUARD: Temperatura ${currentTemp}°C! Wstrzymuję obliczenia...")

            // Pętla blokująca trening - procesor "odpoczywa"
            while (currentTemp > RESUME_TEMP) {
                Thread.sleep(5000) // Sprawdzaj co 5 sekund
                currentTemp = getTemperature()
                onLog("⏳ Chłodzenie... Aktualna temp: ${currentTemp}°C")
            }

            onLog("❄️ THERMAL GUARD: Sprzęt schłodzony do ${currentTemp}°C. Wznawiam FML.")
        }
    }
}