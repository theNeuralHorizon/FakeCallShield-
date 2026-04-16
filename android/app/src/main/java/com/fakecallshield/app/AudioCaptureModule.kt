package com.fakecallshield.app

import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.util.Base64
import android.util.Log
import com.facebook.react.bridge.*
import com.facebook.react.modules.core.DeviceEventManagerModule
import java.nio.ByteBuffer
import java.nio.ByteOrder

class AudioCaptureModule(reactContext: ReactApplicationContext) :
    ReactContextBaseJavaModule(reactContext) {

    companion object {
        private const val TAG = "AudioCaptureModule"
        private const val SAMPLE_RATE = 16000
        private const val CHANNEL = AudioFormat.CHANNEL_IN_MONO
        private const val ENCODING = AudioFormat.ENCODING_PCM_16BIT
        private const val CHUNK_SAMPLES = SAMPLE_RATE * 3  // 3 seconds
    }

    private var audioRecord: AudioRecord? = null
    private var captureThread: Thread? = null
    @Volatile private var isCapturing = false
    private var activeSource = "none"

    override fun getName(): String = "AudioCaptureModule"

    @ReactMethod
    fun startCapture(promise: Promise) {
        if (isCapturing) { promise.resolve(activeSource); return }

        val bufferSize = maxOf(
            AudioRecord.getMinBufferSize(SAMPLE_RATE, CHANNEL, ENCODING),
            CHUNK_SAMPLES * 4
        )

        val sources = listOf(
            Pair(MediaRecorder.AudioSource.VOICE_CALL, "VOICE_CALL"),
            Pair(MediaRecorder.AudioSource.VOICE_DOWNLINK, "VOICE_DOWNLINK"),
            Pair(MediaRecorder.AudioSource.MIC, "MIC"),
        )

        var recorder: AudioRecord? = null
        var sourceName = "none"

        for ((source, name) in sources) {
            try {
                val ar = AudioRecord(source, SAMPLE_RATE, CHANNEL, ENCODING, bufferSize)
                if (ar.state == AudioRecord.STATE_INITIALIZED) {
                    recorder = ar; sourceName = name; break
                } else { ar.release() }
            } catch (e: Exception) { Log.d(TAG, "Source $name: ${e.message}") }
        }

        if (recorder == null) { promise.reject("NO_SOURCE", "No audio source available"); return }

        audioRecord = recorder
        activeSource = sourceName
        isCapturing = true

        captureThread = Thread({
            android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_URGENT_AUDIO)
            val buffer = ShortArray(CHUNK_SAMPLES)
            try {
                recorder.startRecording()
                while (isCapturing) {
                    var totalRead = 0
                    var aborted = false
                    while (totalRead < CHUNK_SAMPLES && isCapturing) {
                        val read = recorder.read(buffer, totalRead, CHUNK_SAMPLES - totalRead)
                        if (read > 0) {
                            totalRead += read
                        } else {
                            // Negative read = recorder was stopped externally; abort
                            aborted = true
                            break
                        }
                    }
                    if (aborted || !isCapturing) break
                    if (totalRead > 0 && isCapturing) {
                        val byteBuffer = ByteBuffer.allocate(totalRead * 2)
                        byteBuffer.order(ByteOrder.LITTLE_ENDIAN)
                        for (i in 0 until totalRead) byteBuffer.putShort(buffer[i])
                        val base64Data = Base64.encodeToString(byteBuffer.array(), Base64.NO_WRAP)
                        val params = Arguments.createMap().apply {
                            putString("audioData", base64Data)
                            putInt("sampleCount", totalRead)
                            putInt("sampleRate", SAMPLE_RATE)
                            putString("source", sourceName)
                            putDouble("timestamp", System.currentTimeMillis().toDouble())
                        }
                        sendEvent("onAudioChunk", params)
                    }
                }
            } catch (e: Exception) { Log.d(TAG, "Capture ended: ${e.message}") }
            finally {
                try { recorder.stop() } catch (e: Exception) {}
                try { recorder.release() } catch (e: Exception) {}
            }
        }, "AudioCapture")
        captureThread?.start()
        promise.resolve(sourceName)
    }

    @ReactMethod
    fun stopCapture(promise: Promise) {
        isCapturing = false
        // Force-stop the recorder to unblock any pending read() call.
        // Without this, AudioRecord.read() may block until the next 3-second
        // chunk completes, delaying or freezing the stop response.
        try {
            audioRecord?.stop()
        } catch (e: Exception) {
            Log.d(TAG, "stop() ignored: ${e.message}")
        }
        captureThread?.interrupt()
        captureThread?.join(1000)
        captureThread = null
        try {
            audioRecord?.release()
        } catch (e: Exception) {}
        audioRecord = null
        activeSource = "none"
        promise.resolve(true)
    }

    @ReactMethod
    fun isCapturing(promise: Promise) { promise.resolve(isCapturing) }

    @ReactMethod
    fun getActiveSource(promise: Promise) { promise.resolve(activeSource) }

    override fun invalidate() {
        isCapturing = false
        captureThread?.join(2000)
        audioRecord?.release()
        super.invalidate()
    }

    private fun sendEvent(eventName: String, params: WritableMap) {
        try {
            reactApplicationContext.getJSModule(DeviceEventManagerModule.RCTDeviceEventEmitter::class.java)
                .emit(eventName, params)
        } catch (e: Exception) { Log.e(TAG, "Error sending event", e) }
    }
}
