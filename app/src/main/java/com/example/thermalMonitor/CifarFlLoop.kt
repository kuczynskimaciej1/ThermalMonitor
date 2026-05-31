package com.example.thermalMonitor

import dev.flwr.android.grpc.*
import com.google.protobuf.ByteString
import io.grpc.ManagedChannel
import io.grpc.stub.StreamObserver
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CountDownLatch

class CifarFlLoop(
    private val channel: ManagedChannel,
    private val odtManager: CifarODTManager,
    private val thermalMonitor: SystemThermalMonitor,
    private val dataX: FloatArray,
    private val dataY: FloatArray
) {
    private fun decodeWeights(parameters: Parameters): List<FloatArray> {
        return parameters.tensorsList.map { byteString ->
            val buffer = byteString.asReadOnlyByteBuffer().order(ByteOrder.LITTLE_ENDIAN)
            buffer.position(8)
            val headerLen = buffer.short.toInt()
            buffer.position(10 + headerLen)
            val floatArray = FloatArray((buffer.limit() - buffer.position()) / 4)
            buffer.asFloatBuffer().get(floatArray)
            floatArray
        }
    }

    private fun encodeWeights(weights: List<FloatArray>): Parameters {
        val tensors = weights.map { floatArray ->
            val dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (${floatArray.size},), }"
            var headerLen = dict.length + 1
            val padding = 64 - ((10 + headerLen) % 64)
            val paddedDict = dict.padEnd(dict.length + padding, ' ') + "\n"
            headerLen = paddedDict.length

            val buffer = ByteBuffer.allocate(10 + headerLen + floatArray.size * 4).order(ByteOrder.LITTLE_ENDIAN)
            buffer.put(0x93.toByte()).put("NUMPY".toByteArray(Charsets.US_ASCII))
            buffer.put(1.toByte()).put(0.toByte()).putShort(headerLen.toShort())
            buffer.put(paddedDict.toByteArray(Charsets.US_ASCII))
            buffer.asFloatBuffer().put(floatArray)
            buffer.position(buffer.capacity()).rewind()
            ByteString.copyFrom(buffer)
        }
        return Parameters.newBuilder().setTensorType("NDArray").addAllTensors(tensors).build()
    }

    fun start(onLog: (String) -> Unit) {
        val finishLatch = CountDownLatch(1)
        val asyncStub = FlowerServiceGrpc.newStub(channel)
        lateinit var requestObserver: StreamObserver<ClientMessage>
        val statusOk = ClientStatus.newBuilder().setCode(0).setMessage("OK").build()

        requestObserver = asyncStub.join(object : StreamObserver<ServerMessage> {
            override fun onNext(msg: ServerMessage) {
                try {
                    when (msg.msgCase) {
                        ServerMessage.MsgCase.GET_PARAMETERS_INS -> {
                            val reply = ClientMessage.newBuilder()
                                .setGetParametersRes(GetParametersRes.newBuilder()
                                    .setStatus(statusOk)
                                    .setParameters(encodeWeights(odtManager.getWeights())).build()
                                ).build()
                            requestObserver.onNext(reply)
                        }

                        ServerMessage.MsgCase.FIT_INS -> {
                            CoroutineScope(Dispatchers.Default).launch {
                                val serverRound = msg.fitIns.configMap["server_round"]?.double?.toLong() ?: 1L
                                onLog("--- RUNDA $serverRound ---")

                                // 1. Odbiór globalnych wag
                                odtManager.setWeights(decodeWeights(msg.fitIns.parameters))

                                var totalLoss = 0.0f
                                val batchesPerRound = 150
                                var sumTemp = 0.0f
                                var sumCpu = 0.0f

                                // 2. Lokalny Trening z Thermal Guard
                                for (b in 0 until batchesPerRound) {
                                    thermalMonitor.enforceThermalGuard(onLog)

                                    val (batchX, batchY) = getRandomBatch(dataX, dataY, 64)
                                    totalLoss += odtManager.trainBatch(batchX, batchY)

                                    if (b % 25 == 0) {
                                        val temp = thermalMonitor.getTemperature()
                                        val cpu = thermalMonitor.getCpuUsage()
                                        sumTemp += temp
                                        sumCpu += cpu
                                        onLog("Batch $b/150 | Temp: ${temp}°C | CPU: ${cpu.toInt()}%")
                                    }
                                }

                                val numMeasurements = batchesPerRound / 25
                                val avgTemp = if (numMeasurements > 0) sumTemp / numMeasurements else thermalMonitor.getTemperature()
                                val avgCpu = if (numMeasurements > 0) sumCpu / numMeasurements else thermalMonitor.getCpuUsage()
                                val finalLoss = totalLoss / batchesPerRound

                                onLog("✅ Koniec rundy. Śr. Temp: ${avgTemp}°C | Strata: $finalLoss")

                                // 3. Pakowanie telemetrii
                                val metricsMap = mapOf(
                                    "temperature" to Scalar.newBuilder().setDouble(avgTemp.toDouble()).build(),
                                    "cpu_load"    to Scalar.newBuilder().setDouble(avgCpu.toDouble()).build(),
                                    "battery"     to Scalar.newBuilder().setDouble(thermalMonitor.getBatteryLevel().toDouble()).build(),
                                    "loss"        to Scalar.newBuilder().setDouble(finalLoss.toDouble()).build()
                                )

                                val reply = ClientMessage.newBuilder()
                                    .setFitRes(FitRes.newBuilder()
                                        .setStatus(statusOk)
                                        .setParameters(encodeWeights(odtManager.getWeights()))
                                        .setNumExamples((batchesPerRound * 64).toLong())
                                        .putAllMetrics(metricsMap).build()
                                    ).build()
                                requestObserver.onNext(reply)
                            }
                        }

                        ServerMessage.MsgCase.EVALUATE_INS -> {
                            // Uproszczona odpowiedź dla ewaluacji (można rozbudować o inferBatch)
                            val reply = ClientMessage.newBuilder()
                                .setEvaluateRes(EvaluateRes.newBuilder()
                                    .setStatus(statusOk)
                                    .setLoss(0.0f)
                                    .setNumExamples(100L).build()
                                ).build()
                            requestObserver.onNext(reply)
                        }

                        ServerMessage.MsgCase.RECONNECT_INS -> {
                            val reply = ClientMessage.newBuilder().setDisconnectRes(DisconnectRes.newBuilder().setReason("Koniec").build()).build()
                            requestObserver.onNext(reply)
                            requestObserver.onCompleted()
                            finishLatch.countDown()
                        }
                        else -> {}
                    }
                } catch (e: Exception) { onLog("Błąd: ${e.message}") }
            }
            override fun onError(t: Throwable) { finishLatch.countDown() }
            override fun onCompleted() { finishLatch.countDown() }
        })
        finishLatch.await()
    }

    private fun getRandomBatch(x: FloatArray, y: FloatArray, batchSize: Int): Pair<FloatArray, FloatArray> {
        val totalImages = x.size / (32 * 32 * 3)
        val batchX = FloatArray(batchSize * 32 * 32 * 3)
        val batchY = FloatArray(batchSize * 10)

        for (i in 0 until batchSize) {
            val randomIdx = (Math.random() * totalImages).toInt()
            System.arraycopy(x, randomIdx * (32*32*3), batchX, i * (32*32*3), 32*32*3)
            System.arraycopy(y, randomIdx * 10, batchY, i * 10, 10)
        }
        return Pair(batchX, batchY)
    }
}