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
 * Skin segmentation using the abd-skin-segmentation U-Net model (TFLite).
 *
 * <p>Runs the U-Net model (default 128×128 input, single-channel sigmoid output)
 * using XNNPack CPU inference. Pre-processing uses nearest-neighbor downscale.
 * Post-processing: soft sigmoid threshold → morphological cleanup
 * (erosion removes noise spots, dilation fills holes).
 *
 * <p>Model: unet_skin_128x128_fp16.tflite (FP16 quantized, ~4-8 MB)
 *    Input:  [1, 128, 128, 3] float32 RGB normalized to [0, 1]
 *    Output: [1, 128, 128, 1] float32 sigmoid (skin probability per pixel)
 */
public class UNetSkinSegmenter {
    public interface Listener {
        void onSkinMaskReady(byte[] mask, int width, int height, long timestampMs);
        void onError(String message, Throwable throwable);
    }

    private static final String TAG = "UNetSkinSeg";
    private static final String MODEL_ASSET = "unet_skin_128x128.tflite";
    private static final int INPUT_SIZE = 128;
    private static final int OUTPUT_CHANNELS = 1;

    // -----------------------------------------------------------------
    // Tunable parameters
    // -----------------------------------------------------------------
    private static final float THRESHOLD = 0.3f;       // Lower → more skin recall
    private static final int ERODE_ITERATIONS = 1;      // Remove small noise spots
    private static final int DILATE_ITERATIONS = 1;     // Fill holes after erosion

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
    private float[][][][] mOutputArray;
    private byte[] mRawMask;
    private byte[] mErodedMask;
    private byte[] mDilatedMask;

    // -----------------------------------------------------------------
    // Diagnostics
    // -----------------------------------------------------------------
    private long mLastFpsLogTime = 0;
    private int mFrameCounter = 0;
    private long mLastTotalNs = 0;

    // =================================================================
    // Constructor — load model & create Interpreter
    // =================================================================

    public UNetSkinSegmenter(Context context, Listener listener) {
        mListener = listener;

        try {
            mModelBuffer = loadModelFile(context);
        } catch (IOException e) {
            notifyError("Failed to read model asset: " + MODEL_ASSET, e);
            return;
        }

        // Pre-allocate reusable buffers
        // Input: 1 × 128 × 128 × 3 × float32
        mInputBuffer = ByteBuffer.allocateDirect(INPUT_SIZE * INPUT_SIZE * 3 * 4);
        mInputBuffer.order(ByteOrder.nativeOrder());

        // Output: 1 × 128 × 128 × 1 × float32
        mOutputArray = new float[1][INPUT_SIZE][INPUT_SIZE][OUTPUT_CHANNELS];

        // Mask buffers
        mRawMask = new byte[INPUT_SIZE * INPUT_SIZE];
        mErodedMask = new byte[INPUT_SIZE * INPUT_SIZE];
        mDilatedMask = new byte[INPUT_SIZE * INPUT_SIZE];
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
                // Plan A: Try with GPU Delegate (Best for U-Net)
                try {
                    Interpreter.Options options = new Interpreter.Options();
                    options.setNumThreads(1); // GPU prefers 1 thread for the host
                    
                    org.tensorflow.lite.gpu.GpuDelegate.Options gpuOptions = 
                            new org.tensorflow.lite.gpu.GpuDelegate.Options();
                    gpuOptions.setPrecisionLossAllowed(true); // Allow FP16
                    gpuOptions.setInferencePreference(
                            org.tensorflow.lite.gpu.GpuDelegate.Options.INFERENCE_PREFERENCE_SUSTAINED_SPEED);
                    org.tensorflow.lite.gpu.GpuDelegate gpuDelegate = 
                            new org.tensorflow.lite.gpu.GpuDelegate(gpuOptions);
                    options.addDelegate(gpuDelegate);
                    
                    mInterpreter = new Interpreter(mModelBuffer, options);
                    Log.i(TAG, "Interpreter created successfully with GPU delegate on thread: " + Thread.currentThread().getName());
                } catch (Throwable t1) {
                    Log.w(TAG, "Plan A (GPU) failed, trying Plan B (NNAPI): " + t1.getMessage());
                    
                    // Plan B: Try with NNAPI
                    try {
                        Interpreter.Options options = new Interpreter.Options();
                        options.setNumThreads(4);
                        org.tensorflow.lite.nnapi.NnApiDelegate nnapiDelegate =
                                new org.tensorflow.lite.nnapi.NnApiDelegate();
                        options.addDelegate(nnapiDelegate);
                        
                        mInterpreter = new Interpreter(mModelBuffer, options);
                        Log.i(TAG, "Interpreter created successfully with NNAPI delegate on thread: " + Thread.currentThread().getName());
                    } catch (Throwable t2) {
                        Log.w(TAG, "Plan B (NNAPI) failed, falling back to CPU: " + t2.getMessage());
                        
                        // Plan C: Fallback to pure CPU (XNNPack)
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

            // 1. Pre-process: RGBA byte[] → 128×128 RGB float32 buffer
            //    Uses fast nearest-neighbor downscale — no interpolation.
            nearestPreprocess(frameData, frameW, frameH);

            // 2. Run inference
            mInterpreter.run(mInputBuffer, mOutputArray);
            long t1 = System.nanoTime();
            mLastTotalNs = t1 - t0;

            // 3. Post-process: extract soft mask (confidence [0-255])
            //    This provides much smoother edges for the beauty filter.
            byte[] mask = postprocessSoftMask();

            // 4. Callback
            if (mask != null && mListener != null) {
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

                mListener.onSkinMaskReady(mask, INPUT_SIZE, INPUT_SIZE, frameTs);
            }
        } catch (Exception e) {
            notifyError("Inference failed", e);
        }

        mProcessing.set(false);
    }

    // =================================================================
    // Pre-processing: RGBA byte[] → 128×128 RGB float32 buffer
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
                // Normalize to [0, 1]
                mInputBuffer.putFloat((rgba[p]     & 0xFF) * (1.0f / 255.0f));
                mInputBuffer.putFloat((rgba[p + 1] & 0xFF) * (1.0f / 255.0f));
                mInputBuffer.putFloat((rgba[p + 2] & 0xFF) * (1.0f / 255.0f));
            }
        }
        mInputBuffer.rewind();
    }

    // =================================================================
    // Post-processing: [1, 128, 128, 1] sigmoid → cleaned binary byte mask
    //
    // Pipeline:
    //   1. Threshold raw sigmoid at THRESHOLD → binary [0/255]
    //   2. Erosion: remove isolated skin pixels (only keep if surrounded)
    //   3. Dilation: fill small holes inside skin regions
    //
    // The result is a 128×128 byte[] where each byte is 0 or 255.
    // =================================================================

    private byte[] postprocessOutput() {
        // --- Step 1: raw threshold ---
        float[][][] channelData = mOutputArray[0];

        for (int y = 0; y < INPUT_SIZE; y++) {
            for (int x = 0; x < INPUT_SIZE; x++) {
                float value = channelData[y][x][0];
                mRawMask[y * INPUT_SIZE + x] = (value > THRESHOLD) ? (byte) 255 : 0;
            }
        }

        // --- Step 2: erosion (remove small noise) ---
        byte[] eroded = (ERODE_ITERATIONS > 0) ? morphErode(mRawMask, mErodedMask) : mRawMask;

        // --- Step 3: dilation (fill holes) ---
        byte[] cleaned = (DILATE_ITERATIONS > 0) ? morphDilate(eroded, mDilatedMask) : eroded;

        return cleaned;
    }

    /**
     * Morphological erosion: a pixel is skin (255) only if ALL 8 neighbors
     * AND itself are skin.  This removes isolated noise spots.
     */
    private byte[] morphErode(byte[] src, byte[] dst) {
        for (int y = 0; y < INPUT_SIZE; y++) {
            for (int x = 0; x < INPUT_SIZE; x++) {
                int idx = y * INPUT_SIZE + x;
                if ((src[idx] & 0xFF) == 0) { dst[idx] = 0; continue; }
                boolean allSkin = true;
                for (int dy = -1; dy <= 1 && allSkin; dy++) {
                    int ny = y + dy;
                    if (ny < 0 || ny >= INPUT_SIZE) continue;
                    for (int dx = -1; dx <= 1; dx++) {
                        int nx = x + dx;
                        if (nx < 0 || nx >= INPUT_SIZE) continue;
                        if ((src[ny * INPUT_SIZE + nx] & 0xFF) == 0) {
                            allSkin = false;
                            break;
                        }
                    }
                }
                dst[idx] = allSkin ? (byte) 255 : 0;
            }
        }
        return dst;
    }

    /**
     * Morphological dilation: a pixel is skin (255) if ANY of its 8 neighbors
     * OR itself is skin.  This fills small holes inside skin regions.
     */
    private byte[] morphDilate(byte[] src, byte[] dst) {
        for (int y = 0; y < INPUT_SIZE; y++) {
            for (int x = 0; x < INPUT_SIZE; x++) {
                int idx = y * INPUT_SIZE + x;
                if ((src[idx] & 0xFF) == 255) { dst[idx] = (byte) 255; continue; }
                boolean anySkin = false;
                for (int dy = -1; dy <= 1 && !anySkin; dy++) {
                    int ny = y + dy;
                    if (ny < 0 || ny >= INPUT_SIZE) continue;
                    for (int dx = -1; dx <= 1; dx++) {
                        int nx = x + dx;
                        if (nx < 0 || nx >= INPUT_SIZE) continue;
                        if ((src[ny * INPUT_SIZE + nx] & 0xFF) > 0) {
                            anySkin = true; break;
                        }
                    }
                }
                dst[idx] = anySkin ? (byte) 255 : 0;
            }
        }
        return dst;
    }

    // =================================================================
    // Soft mask variant (confidence-aware, for the beauty filter)
    //     Returns [0-255] confidence instead of binary threshold.
    //     The beauty filter shader can use this as a soft alpha mask.
    // =================================================================

    public byte[] postprocessSoftMask() {
        float[][][] channelData = mOutputArray[0];
        long sum = 0;

        for (int y = 0; y < INPUT_SIZE; y++) {
            for (int x = 0; x < INPUT_SIZE; x++) {
                float value = channelData[y][x][0];
                // Clamp and scale sigmoid to [0, 255]
                int val = (int) (Math.max(0.0f, Math.min(1.0f, value)) * 255.0f + 0.5f);
                if (val > 255) val = 255;
                mDilatedMask[y * INPUT_SIZE + x] = (byte) val;
                sum += val;
            }
        }
        
        // Periodic diagnostic log
        if (mFrameCounter % 30 == 0) {
            float avg = sum / (float)(INPUT_SIZE * INPUT_SIZE);
            Log.d(TAG, "postprocessSoftMask: avg_confidence=" + String.format("%.2f", avg));
        }
        
        return mDilatedMask;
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
//        return "UNetTFLite interpreter=" + (mInterpreter != null)
//                + " pending=" + (mPendingFrame != null ? 1 : 0);
//    }

    private void notifyError(String message, Throwable throwable) {
        Log.e(TAG, message, throwable);
        if (mListener != null) {
            mListener.onError(message, throwable);
        }
    }
}
