package com.example.thermalMonitor

import android.content.Context
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

class CifarODTManager(context: Context) {
    private var interpreter: Interpreter? = null

    // Stałe dla CIFAR-10
    private val BATCH_SIZE = 64
    private val IMAGE_SIZE = 32 * 32 * 3
    private val NUM_CLASSES = 10

    init {
        val modelBuffer = loadModelFile(context, "cifar10_mlp_odt.tflite")
        val options = Interpreter.Options()
        interpreter = Interpreter(modelBuffer, options)
    }

    private fun loadModelFile(context: Context, filename: String): MappedByteBuffer {
        val fileDescriptor = context.assets.openFd(filename)
        val inputStream = FileInputStream(fileDescriptor.fileDescriptor)
        return inputStream.channel.map(FileChannel.MapMode.READ_ONLY, fileDescriptor.startOffset, fileDescriptor.declaredLength)
    }

    fun trainBatch(x: FloatArray, y: FloatArray): Float {
        // Wymiary wymagane przez C++
        val expectedXSize = 64 * 3072
        val expectedYSize = 64 * 10

        // 1. Alokacja "twardej" pamięci dla X (4 bajty na 1 Float)
        val xBuffer = ByteBuffer.allocateDirect(expectedXSize * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
        xBuffer.put(x, 0, minOf(x.size, expectedXSize))
        xBuffer.rewind() // Cofa "kursor" na początek przed czytaniem przez C++

        // 2. Alokacja "twardej" pamięci dla Y
        val yBuffer = ByteBuffer.allocateDirect(expectedYSize * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
        yBuffer.put(y, 0, minOf(y.size, expectedYSize))
        yBuffer.rewind()

        val inputs = mapOf(
            "x" to xBuffer,
            "y" to yBuffer
        )

        // 3. Twarda pamięć dla pojedynczego wyniku Loss
        val lossBuffer = ByteBuffer.allocateDirect(4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
        val outputs = mapOf("loss" to lossBuffer)

        // Strzał do C++ (teraz adresy pamięci są nienaruszalne)
        interpreter?.runSignature(inputs, outputs, "train")

        return lossBuffer.get(0)
    }

    fun inferBatch(batchX: FloatArray): Array<FloatArray> {
        val shapedX = Array(BATCH_SIZE) { i -> batchX.copyOfRange(i * IMAGE_SIZE, (i + 1) * IMAGE_SIZE) }
        val inputs = mapOf("x" to shapedX)
        val predictionsArray = Array(BATCH_SIZE) { FloatArray(NUM_CLASSES) }
        val outputs = mapOf("predictions" to predictionsArray)

        interpreter?.runSignature(inputs, outputs, "infer")
        return predictionsArray
    }

    // UWAGA: Rozmiary tablic (w1, b1, w2, b2...) musisz dostosować do dokładnej
    // architektury swojej sieci CNN po jej wyeksportowaniu z Pythona!
    fun getWeights(): List<FloatArray> {
        // Alokacja bezpośrednia dla wszystkich wag wychodzących
        val w1Buffer = ByteBuffer.allocateDirect(3072 * 256 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        val b1Buffer = ByteBuffer.allocateDirect(256 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        val w2Buffer = ByteBuffer.allocateDirect(256 * 128 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        val b2Buffer = ByteBuffer.allocateDirect(128 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        val w3Buffer = ByteBuffer.allocateDirect(128 * 10 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        val b3Buffer = ByteBuffer.allocateDirect(10 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()

        // Puste (dummy) wejście dla TFLite, by uniknąć błędu "empty inputs"
        val dummyBuffer = ByteBuffer.allocateDirect(4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        val inputs = mapOf("dummy" to dummyBuffer)

        val outputs = mapOf(
            "w1" to w1Buffer, "b1" to b1Buffer,
            "w2" to w2Buffer, "b2" to b2Buffer,
            "w3" to w3Buffer, "b3" to b3Buffer
        )

        interpreter?.runSignature(inputs, outputs, "get_weights")

        // Zrzucanie z twardej pamięci C++ z powrotem do czystych tablic Kotlina (by odesłać do Flwr)
        val outW1 = FloatArray(3072 * 256)
        w1Buffer.rewind()
        w1Buffer.get(outW1)

        val outB1 = FloatArray(256)
        b1Buffer.rewind()
        b1Buffer.get(outB1)

        val outW2 = FloatArray(256 * 128)
        w2Buffer.rewind()
        w2Buffer.get(outW2)

        val outB2 = FloatArray(128)
        b2Buffer.rewind()
        b2Buffer.get(outB2)

        val outW3 = FloatArray(128 * 10)
        w3Buffer.rewind()
        w3Buffer.get(outW3)

        val outB3 = FloatArray(10)
        b3Buffer.rewind()
        b3Buffer.get(outB3)

        return listOf(outW1, outB1, outW2, outB2, outW3, outB3)
    }

    fun setWeights(weights: List<FloatArray>) {
        val inputs = mapOf(
            "w1" to weights[0], "b1" to weights[1],
            "w2" to weights[2], "b2" to weights[3],
            "w3" to weights[4], "b3" to weights[5]
        )

        // Tworzymy "wiaderko" na status, który zwraca Python (FloatArray o rozmiarze 1)
        val statusBuffer = java.nio.FloatBuffer.allocate(1)
        val outputs = mapOf("status" to statusBuffer)

        interpreter?.runSignature(inputs, outputs, "set_weights")
    }

    fun close() {
        interpreter?.close()
    }
}