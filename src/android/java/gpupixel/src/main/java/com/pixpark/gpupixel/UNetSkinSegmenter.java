package com.pixpark.gpupixel;

import android.util.Log;

import org.tensorflow.lite.Interpreter;

import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Skin segmentation using U-Net model (TFLite).
 * 
 * <p>Optimized for mobile with:
 * - XNNPack CPU acceleration
 * - FP16 model support
 * - Pre-allocated buffers to reduce GC
 * - Latest-frame semantic processing
 */
public class UNetSkinSegmenter {
    public interface Listener {
        void onSkinMaskReady(byte[] mask, int width, int height, long timestampMs);
        void onError(String message, Throwable throwable);
    }

    private static final String TAG = "UNetSkinSeg";
    
    public static final int INPUT_SIZE = 128;
    private static final int OUTPUT_CHANNELS = 1;
    
    // Threading
    private final ExecutorService mExecutor = Executors.newSingleThreadExecutor();
    private final AtomicBoolean mProcessing = new AtomicBoolean(false);
    private final Listener mListener;
    
    // Frame buffer management
    private byte[] mFrameBuffer1;
    private byte[] mFrameBuffer2;
    private boolean mUseBuffer1 = true;
    
    // Pending frame state
    private volatile int mPendingWidth;
    private volatile int mPendingHeight;
    private volatile long mPendingTimestamp;
    private volatile boolean mHasPendingFrame = false;
    
    // TFLite
    private ByteBuffer mModelBuffer;
    private Interpreter mInterpreter;
    
    // Pre-allocated buffers
    private ByteBuffer mInputBuffer;
    private float[][][][] mOutputArray;
    private byte[] mRawMask;
    
    // FPS tracking
    private long mLastFpsLogTime = 0;
    private int mFrameCounter = 0;
    
    // ========================================================================
    // Constructor
    // ========================================================================

    public UNetSkinSegmenter(String modelPath, Listener listener) {
        mListener = listener;

        try {
            mModelBuffer = loadModelFile(modelPath);
            Log.i(TAG, "Model loaded: " + modelPath);
        } catch (IOException e) {
            notifyError("Failed to read model file: " + modelPath, e);
            return;
        }

        // Pre-allocate buffers
        mInputBuffer = ByteBuffer.allocateDirect(INPUT_SIZE * INPUT_SIZE * 3 * 4);
        mInputBuffer.order(ByteOrder.nativeOrder());
        mOutputArray = new float[1][INPUT_SIZE][INPUT_SIZE][OUTPUT_CHANNELS];
        mRawMask = new byte[INPUT_SIZE * INPUT_SIZE];
    }

    // ========================================================================
    // Public API
    // ========================================================================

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

        // Copy to back buffer
        byte[] target = mUseBuffer1 ? mFrameBuffer1 : mFrameBuffer2;
        System.arraycopy(rgbaData, 0, target, 0, size);
        
        mPendingWidth = width;
        mPendingHeight = height;
        mPendingTimestamp = timestampMs;
        mHasPendingFrame = true;

        if (mProcessing.compareAndSet(false, true)) {
            mExecutor.execute(this::consumeLatestFrame);
        }
    }

    // ========================================================================
    // Consumer loop
    // ========================================================================

    private void consumeLatestFrame() {
        if (mModelBuffer == null) {
            mProcessing.set(false);
            return;
        }

        // Initialize interpreter on background thread
        if (mInterpreter == null) {
            try {
                Interpreter.Options options = new Interpreter.Options();
                options.setUseXNNPACK(true);  // Enable XNNPack for CPU acceleration
                options.setNumThreads(4);
                mInterpreter = new Interpreter(mModelBuffer, options);
                Log.i(TAG, "Interpreter created with XNNPack");
            } catch (Throwable t) {
                notifyError("Failed to initialize interpreter", t);
                mProcessing.set(false);
                return;
            }
        }

        while (mHasPendingFrame) {
            // Swap buffers and mark as no pending
            final byte[] frameData = mUseBuffer1 ? mFrameBuffer1 : mFrameBuffer2;
            mUseBuffer1 = !mUseBuffer1;
            mHasPendingFrame = false;

            final int frameW = mPendingWidth;
            final int frameH = mPendingHeight;
            final long frameTs = mPendingTimestamp;

            try {
                long t0 = System.nanoTime();

                // 1. Pre-process: RGBA -> 128x128 RGB float32
                nearestPreprocess(frameData, frameW, frameH);

                // 2. Run inference
                long t1 = System.nanoTime();
                mInterpreter.run(mInputBuffer, mOutputArray);
                long t2 = System.nanoTime();

                // 3. Post-process
                byte[] mask = postprocessSoftMask();
                long t3 = System.nanoTime();

                // 4. Callback
                if (mask != null && mListener != null) {
                    mListener.onSkinMaskReady(mask, INPUT_SIZE, INPUT_SIZE, frameTs);
                }

                // Log FPS periodically
                mFrameCounter++;
                long now = System.nanoTime();
                if (now - mLastFpsLogTime > 3_000_000_000L) {
                    long elapsedMs = (now - mLastFpsLogTime) / 1_000_000;
                    float fps = elapsedMs > 0 ? mFrameCounter * 1000.0f / elapsedMs : 0;
                    Log.i(TAG, String.format("FPS: %.1f | pre=%dms, infer=%dms, post=%dms",
                        fps,
                        (t1 - t0) / 1_000_000,
                        (t2 - t1) / 1_000_000,
                        (t3 - t2) / 1_000_000));
                    mFrameCounter = 0;
                    mLastFpsLogTime = now;
                }

            } catch (Exception e) {
                notifyError("Inference failed", e);
            }
        }

        mProcessing.set(false);
    }

    // ========================================================================
    // Pre-processing
    // ========================================================================

    /**
     * Fast nearest-neighbor downscaling for float32 input.
     */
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
                // Normalize RGB to [0, 1]
                mInputBuffer.putFloat((rgba[p]     & 0xFF) * (1.0f / 255.0f));
                mInputBuffer.putFloat((rgba[p + 1] & 0xFF) * (1.0f / 255.0f));
                mInputBuffer.putFloat((rgba[p + 2] & 0xFF) * (1.0f / 255.0f));
            }
        }
        mInputBuffer.rewind();
    }

    // ========================================================================
    // Post-processing
    // ========================================================================

    /**
     * Post-process with soft mask output (confidence 0-255).
     */
    public byte[] postprocessSoftMask() {
        float[][][] channelData = mOutputArray[0];

        for (int y = 0; y < INPUT_SIZE; y++) {
            for (int x = 0; x < INPUT_SIZE; x++) {
                float value = channelData[y][x][0];
                // Clamp and scale sigmoid to [0, 255]
                int val = (int) (Math.max(0.0f, Math.min(1.0f, value)) * 255.0f + 0.5f);
                if (val > 255) val = 255;
                mRawMask[y * INPUT_SIZE + x] = (byte) val;
            }
        }
        return mRawMask;
    }

    // ========================================================================
    // Cleanup
    // ========================================================================

    public void close() {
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

    // ========================================================================
    // Helper: Load model file
    // ========================================================================

    private ByteBuffer loadModelFile(String modelPath) throws IOException {
        InputStream is = new FileInputStream(modelPath);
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

    private void notifyError(String message, Throwable throwable) {
        Log.e(TAG, message, throwable);
        if (mListener != null) {
            mListener.onError(message, throwable);
        }
    }
}
