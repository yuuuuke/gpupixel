package com.pixpark.GPUPixelApp;

import android.content.Context;
import android.content.res.AssetManager;
import android.util.Log;

import org.tensorflow.lite.Interpreter;

import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Skin segmentation using Qualcomm-optimized MediaPipe Selfie Segmenter (Uint8).
 *
 * <p>Model: mediapipe_selfie.tflite (Uint8 quantized, ~230 KB)
 *    Input:  [1, 256, 256, 3] uint8 RGB
 *    Output: [1, 256, 256, 1] uint8 binary mask (person/skin)
 */
public class MediaPipeSkinSegmenter {
    public interface Listener {
        void onSkinMaskReady(byte[] mask, int width, int height, long timestampMs);
        void onError(String message, Throwable throwable);
    }

    private static final String TAG = "MediaPipeSkinSeg";
    private static final String MODEL_ASSET = "mediapipe_selfie.tflite";
    private static final int INPUT_SIZE = 256;
    private static final int OUTPUT_CHANNELS = 1;
    private static final int BATCH_SIZE = 1;

    // -----------------------------------------------------------------
    // Threading: producer-consumer with latest-frame semantics
    // -----------------------------------------------------------------
    private final ExecutorService mExecutor = Executors.newSingleThreadExecutor();
    private final AtomicBoolean mProcessing = new AtomicBoolean(false);
    private final Listener mListener;

    private byte[] mFrameBuffer1;
    private byte[] mFrameBuffer2;
    private boolean mUseBuffer1 = true;

    private volatile int mPendingWidth;
    private volatile int mPendingHeight;
    private volatile long mPendingTimestamp;

    // -----------------------------------------------------------------
    // TFLite Interpreter
    // -----------------------------------------------------------------
    private ByteBuffer mModelBuffer;
    private Interpreter mInterpreter;

    // -----------------------------------------------------------------
    // Pre-allocated buffers (reused per frame)
    // -----------------------------------------------------------------
    private ByteBuffer mInputBuffer;
    private byte[][][][] mOutputArray;

    // -----------------------------------------------------------------
    // Diagnostics
    // -----------------------------------------------------------------
    private long mLastFpsLogTime = 0;
    private int mFrameCounter = 0;
    private long mLastTotalNs = 0;

    // =================================================================
    // Constructor — load model & create Interpreter
    // =================================================================

    public MediaPipeSkinSegmenter(Context context, Listener listener) {
        mListener = listener;

        try {
            mModelBuffer = loadModelFile(context);
        } catch (IOException e) {
            notifyError("Failed to read model asset: " + MODEL_ASSET, e);
            return;
        }

        // Pre-allocate reusable buffers (Uint8)
        mInputBuffer = ByteBuffer.allocateDirect(BATCH_SIZE * INPUT_SIZE * INPUT_SIZE * 3);
        mInputBuffer.order(ByteOrder.nativeOrder());

        mOutputArray = new byte[BATCH_SIZE][INPUT_SIZE][INPUT_SIZE][OUTPUT_CHANNELS];
    }

    // =================================================================
    // Public API
    // =================================================================

    public boolean isReady() {
        return mModelBuffer != null;
    }

    /**
     * Submit a camera frame for skin segmentation.
     * Uses producer-consumer with latest-frame semantics.
     */
    public void segmentAsync(byte[] rgbaData, int width, int height, long timestampMs) {
        if (mModelBuffer == null || rgbaData == null || width <= 0 || height <= 0) {
            return;
        }

        // Lazy allocate buffers
        int size = width * height * 4;
        if (mFrameBuffer1 == null || mFrameBuffer1.length != size) {
            mFrameBuffer1 = new byte[size];
            mFrameBuffer2 = new byte[size];
        }

        // Copy to the "back" buffer
        byte[] target = mUseBuffer1 ? mFrameBuffer1 : mFrameBuffer2;
        System.arraycopy(rgbaData, 0, target, 0, size);

        mPendingWidth = width;
        mPendingHeight = height;
        mPendingTimestamp = timestampMs;

        if (mProcessing.compareAndSet(false, true)) {
            mExecutor.execute(this::consumeLatestFrame);
        }
    }

    // =================================================================
    // Consumer loop
    // =================================================================

    private void consumeLatestFrame() {
        if (mModelBuffer == null) {
            mProcessing.set(false);
            return;
        }

        // Initialize interpreter on the background thread (Required for GPU Delegate)
        if (mInterpreter == null) {
            try {
                // Plan A: GPU Delegate
                try {
                    Interpreter.Options options = new Interpreter.Options();
                    options.setNumThreads(1);
                    org.tensorflow.lite.gpu.GpuDelegate.Options gpuOptions = 
                            new org.tensorflow.lite.gpu.GpuDelegate.Options();
                    gpuOptions.setPrecisionLossAllowed(true);
                    gpuOptions.setInferencePreference(
                            org.tensorflow.lite.gpu.GpuDelegate.Options.INFERENCE_PREFERENCE_SUSTAINED_SPEED);
                    org.tensorflow.lite.gpu.GpuDelegate gpuDelegate = 
                            new org.tensorflow.lite.gpu.GpuDelegate(gpuOptions);
                    options.addDelegate(gpuDelegate);
                    mInterpreter = new Interpreter(mModelBuffer, options);
                    Log.i(TAG, "Interpreter created successfully with GPU delegate on thread: " + Thread.currentThread().getName());
                } catch (Throwable t1) {
                    Log.w(TAG, "GPU delegate failed, trying NNAPI: " + t1.getMessage());
                    // Plan B: NNAPI Delegate
                    try {
                        Interpreter.Options options = new Interpreter.Options();
                        options.setNumThreads(4);
                        org.tensorflow.lite.nnapi.NnApiDelegate nnapiDelegate =
                                new org.tensorflow.lite.nnapi.NnApiDelegate();
                        options.addDelegate(nnapiDelegate);
                        mInterpreter = new Interpreter(mModelBuffer, options);
                        Log.i(TAG, "Interpreter created successfully with NNAPI delegate on thread: " + Thread.currentThread().getName());
                    } catch (Throwable t2) {
                        Log.w(TAG, "NNAPI failed, falling back to CPU: " + t2.getMessage());
                        // Plan C: CPU
                        Interpreter.Options options = new Interpreter.Options();
                        options.setNumThreads(4);
                        mInterpreter = new Interpreter(mModelBuffer, options);
                        Log.i(TAG, "Interpreter created successfully with CPU on thread: " + Thread.currentThread().getName());
                    }
                }
            } catch (Throwable t) {
                notifyError("Failed to initialize Interpreter on background thread", t);
                mProcessing.set(false);
                return;
            }
        }

        final byte[] frameData = mUseBuffer1 ? mFrameBuffer1 : mFrameBuffer2;
        mUseBuffer1 = !mUseBuffer1; // Swap for next frame

        final int frameW = mPendingWidth;
        final int frameH = mPendingHeight;
        final long frameTs = mPendingTimestamp;

        try {
            long t0 = System.nanoTime();

            // 1. Pre-process: RGBA byte[] → 256×256 RGB float32 buffer
            //    Uses fast nearest-neighbor downscale — no interpolation.
            nearestPreprocess(frameData, frameW, frameH);

            // 2. Run inference
            mInterpreter.run(mInputBuffer, mOutputArray);
            long t1 = System.nanoTime();
            mLastTotalNs = t1 - t0;

            // 3. Post-process: extract body-skin & face-skin → merged byte mask
            byte[] mergedMask = postprocessOutput();

            // 4. Callback
            if (mergedMask != null && mListener != null) {
                mFrameCounter++;
                long now = System.nanoTime();
                if (now - mLastFpsLogTime > 3_000_000_000L) {
                    long elapsedMs = (now - mLastFpsLogTime) / 1_000_000;
                    float fps = elapsedMs > 0 ? mFrameCounter * 1000.0f / elapsedMs : 0;
                    Log.i(TAG, String.format("FPS: %.1f | total=%dms | frames=%d",
                            fps, mLastTotalNs / 1_000_000, mFrameCounter));
                    mFrameCounter = 0;
                    mLastFpsLogTime = now;
                }

                mListener.onSkinMaskReady(mergedMask, INPUT_SIZE, INPUT_SIZE, frameTs);
            }
        } catch (Exception e) {
            notifyError("Inference failed", e);
        }

        mProcessing.set(false);
    }

    // =================================================================
    // Pre-processing: RGBA byte[] → 256×256 RGB float32 buffer
    //     (nearest-neighbor downscale — fast, no interpolation)
    // =================================================================

    private void nearestPreprocess(byte[] rgba, int srcW, int srcH) {
        mInputBuffer.rewind();

        final float scaleX = (float) srcW / INPUT_SIZE;
        final float scaleY = (float) srcH / INPUT_SIZE;

        for (int oy = 0; oy < INPUT_SIZE; oy++) {
            int sy = (int) (oy * scaleY);
            if (sy >= srcH) sy = srcH - 1;
            final int rowBase = sy * srcW * 4;

            for (int ox = 0; ox < INPUT_SIZE; ox++) {
                int sx = (int) (ox * scaleX);
                if (sx >= srcW) sx = srcW - 1;

                final int p = rowBase + sx * 4;
                // Raw bytes for Uint8 model (0-255)
                mInputBuffer.put((byte) (rgba[p]     & 0xFF));
                mInputBuffer.put((byte) (rgba[p + 1] & 0xFF));
                mInputBuffer.put((byte) (rgba[p + 2] & 0xFF));
            }
        }
        mInputBuffer.rewind();
    }

    // =================================================================
    // Post-processing: output → skin mask byte[]
    //     The model outputs a [1, 256, 256, 1] uint8 mask directly.
    // =================================================================

    private byte[] postprocessOutput() {
        final byte[] mask = new byte[INPUT_SIZE * INPUT_SIZE];
        final byte[][][] channelData = mOutputArray[0];

        for (int y = 0; y < INPUT_SIZE; y++) {
            final int rowOffset = y * INPUT_SIZE;
            for (int x = 0; x < INPUT_SIZE; x++) {
                // Direct byte value (0 or 255)
                mask[rowOffset + x] = channelData[y][x][0];
            }
        }
        return mask;
    }

    // =================================================================
    // Shutdown
    // =================================================================

    public void close() {
//        mPendingFrame = null;
        mExecutor.shutdown();
        try {
            if (!mExecutor.awaitTermination(1, TimeUnit.SECONDS)) {
                mExecutor.shutdownNow();
            }
        } catch (InterruptedException e) {
            mExecutor.shutdownNow();
            Thread.currentThread().interrupt();
        }

        if (mInterpreter != null) {
            mInterpreter.close();
            mInterpreter = null;
        }
    }

    // =================================================================
    // Model loading
    // =================================================================

    private ByteBuffer loadModelFile(Context context) throws IOException {
        AssetManager am = context.getAssets();
        InputStream is = am.open(MODEL_ASSET);
        byte[] fileBytes = new byte[is.available()];
        int total = 0;
        while (total < fileBytes.length) {
            int read = is.read(fileBytes, total, fileBytes.length - total);
            if (read == -1) break;
            total += read;
        }
        is.close();
        ByteBuffer buffer = ByteBuffer.allocateDirect(fileBytes.length);
        buffer.put(fileBytes);
        buffer.rewind();
        return buffer;
    }

    // =================================================================
    // Diagnostics
    // =================================================================

//    public String getDiagnostics() {
//        return "Interpreter=" + (mInterpreter != null)
//                + " pending=" + (mPendingFrame != null ? 1 : 0);
//    }

    private void notifyError(String message, Throwable throwable) {
        Log.e(TAG, message, throwable);
        if (mListener != null) {
            mListener.onError(message, throwable);
        }
    }
}
