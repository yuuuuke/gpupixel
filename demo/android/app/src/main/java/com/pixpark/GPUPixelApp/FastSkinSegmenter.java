package com.pixpark.GPUPixelApp;

import android.content.Context;
import android.content.res.AssetManager;
import android.util.Log;

import org.tensorflow.lite.Interpreter;

import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Ultra-lightweight face skin segmentation using Qualcomm SINet.
 *
 * <p>Pipeline:
 *   1. Face detection provides bounding box (runs in parallel, ~10ms)
 *   2. This segmenter runs SINet (415KB, binary portrait model) on the
 *      face-cropped region (~1-5ms CPU)
 *   3. The output mask is mapped back to original coordinates and combined
 *      with the face bounding box for a clean face-skin mask
 *
 * <p>Model: sinet_224x224.tflite (FP16, 415KB)
 *   Input:  [1, 224, 224, 3] float32 RGB normalized to [0, 1]
 *   Output: [1, 224, 224, 1] float32 sigmoid (foreground probability)
 *
 * <p>Total per frame: ~12-20ms (face detection 10ms + SINet 2-10ms)
 *   → fits within 30fps (33ms) budget.
 */
public class FastSkinSegmenter {
    public interface Listener {
        void onSkinMaskReady(byte[] mask, int width, int height, long timestampMs);
        void onError(String message, Throwable throwable);
    }

    private static final String TAG = "FastSkinSeg";
    private static final String MODEL_ASSET = "sinet_224x224.tflite";
    private static final int INPUT_SIZE = 224;

    // Face crop expansion factor (face bbox → SINet crop)
    private static final float FACE_EXPAND_X = 1.5f;
    private static final float FACE_EXPAND_Y = 1.5f;

    // Mask threshold for SINet output (foreground = face in crop)
    private static final float MASK_THRESHOLD = 0.5f;

    // -----------------------------------------------------------------
    // Threading: producer-consumer with latest-frame semantics
    // -----------------------------------------------------------------
    private final ExecutorService mExecutor = Executors.newSingleThreadExecutor();
    private final AtomicBoolean mProcessing = new AtomicBoolean(false);
    private final Listener mListener;

    // Pending frame data + face bbox
    private volatile byte[] mPendingFrame;
    private volatile int mPendingWidth;
    private volatile int mPendingHeight;
    private volatile long mPendingTimestamp;
    private volatile float[] mPendingFaceBbox;  // [cx, cy, w, h] normalized [0,1]

    // -----------------------------------------------------------------
    // TFLite Interpreter
    // -----------------------------------------------------------------
    private Interpreter mInterpreter;

    // -----------------------------------------------------------------
    // Pre-allocated reusable buffers
    // -----------------------------------------------------------------
    private ByteBuffer mInputBuffer;
    private float[][][][] mOutputArray;

    // Reusable crop buffer (worst case: face crop = full frame → 196×196 → 38,416 pixels)
    private byte[] mCropBuffer;
    private int mCropWidth;
    private int mCropHeight;

    // -----------------------------------------------------------------
    // Diagnostics
    // -----------------------------------------------------------------
    private long mLastFpsLogTime = 0;
    private int mFrameCounter = 0;

    // =================================================================
    // Constructor — load model & create Interpreter
    // =================================================================

    public FastSkinSegmenter(Context context, Listener listener) {
        mListener = listener;

        ByteBuffer modelBuffer;
        try {
            modelBuffer = loadModelFile(context);
        } catch (IOException e) {
            notifyError("Failed to read model asset: " + MODEL_ASSET, e);
            return;
        }

        // ---- Interpreter Initialization with Fallback ----
        try {
            // Plan A: Try NNAPI
            try {
                Interpreter.Options options = new Interpreter.Options();
                options.setNumThreads(4);
                org.tensorflow.lite.nnapi.NnApiDelegate nnapiDelegate =
                        new org.tensorflow.lite.nnapi.NnApiDelegate();
                options.addDelegate(nnapiDelegate);
                mInterpreter = new Interpreter(modelBuffer, options);
                Log.i(TAG, "Interpreter created successfully with NNAPI delegate");
            } catch (Throwable t) {
                Log.w(TAG, "NNAPI delegate failed, falling back to CPU: " + t.getMessage());
                // Plan B: Fallback to CPU
                Interpreter.Options options = new Interpreter.Options();
                options.setNumThreads(4);
                mInterpreter = new Interpreter(modelBuffer, options);
                Log.i(TAG, "Interpreter created successfully with CPU (XNNPack)");
            }
        } catch (Throwable t) {
            notifyError("Failed to create Interpreter even on CPU", t);
            return;
        }

        // Pre-allocate input buffer: 1 × 224 × 224 × 3 × float32
        mInputBuffer = ByteBuffer.allocateDirect(INPUT_SIZE * INPUT_SIZE * 3 * 4);
        mInputBuffer.order(ByteOrder.nativeOrder());

        // Pre-allocate output: [1, 224, 224, 1]
        mOutputArray = new float[1][INPUT_SIZE][INPUT_SIZE][1];

        // Pre-allocate crop buffer (224×224 RGBA worst case)
        mCropBuffer = new byte[INPUT_SIZE * INPUT_SIZE * 4];
        mCropWidth = 0;
        mCropHeight = 0;
    }

    // =================================================================
    // Public API
    // =================================================================

    public boolean isReady() {
        return mInterpreter != null;
    }

    /**
     * Submit a camera frame + face bounding box for segmentation.
     *
     * @param rgbaData   RGBA camera frame data
     * @param width      Frame width (after rotation)
     * @param height     Frame height (after rotation)
     * @param timestampMs Timestamp
     * @param faceBbox   Face bounding box [cx, cy, w, h] normalized [0,1],
     *                   or null/empty if no face detected.
     */
    public void segmentAsync(byte[] rgbaData, int width, int height,
                             long timestampMs, float[] faceBbox) {
        if (mInterpreter == null || rgbaData == null || width <= 0 || height <= 0) {
            return;
        }

        mPendingFrame = rgbaData.clone();
        mPendingWidth = width;
        mPendingHeight = height;
        mPendingTimestamp = timestampMs;
        mPendingFaceBbox = faceBbox;

        if (mProcessing.compareAndSet(false, true)) {
            mExecutor.execute(this::consumeLatestFrame);
        }
    }

    // =================================================================
    // Consumer
    // =================================================================

    private void consumeLatestFrame() {
        if (mInterpreter == null) { mProcessing.set(false); return; }
        if (mPendingFrame == null) { mProcessing.set(false); return; }

        final byte[] frameData = mPendingFrame;
        final int frameW = mPendingWidth;
        final int frameH = mPendingHeight;
        final long frameTs = mPendingTimestamp;
        final float[] bbox = mPendingFaceBbox;
        mPendingFrame = null;

        try {
            long t0 = System.nanoTime();

            // ---- Step 1: Compute face crop region ----
            int cropX = 0, cropY = 0, cropW = 0, cropH = 0;
            boolean hasFace = (bbox != null && bbox.length >= 4
                    && bbox[2] > 0.05f && bbox[3] > 0.05f);

            if (hasFace) {
                // Expand face bbox by FACE_EXPAND_X/Y
                float cx = bbox[0] * frameW;
                float cy = bbox[1] * frameH;
                float bw = bbox[2] * frameW * FACE_EXPAND_X;
                float bh = bbox[3] * frameH * FACE_EXPAND_Y;

                cropX = Math.max(0, (int) (cx - bw / 2));
                cropY = Math.max(0, (int) (cy - bh / 2));
                cropW = Math.min(frameW - cropX, (int) bw);
                cropH = Math.min(frameH - cropY, (int) bh);

                // Ensure minimum size
                if (cropW < 16 || cropH < 16) { hasFace = false; }
            }

            if (!hasFace) {
                // No face → use full frame center crop
                cropX = 0;
                cropY = 0;
                cropW = frameW;
                cropH = frameH;
            }

            // ---- Step 2: Resize crop to 224×224 nearest-neighbor ----
            mInputBuffer.rewind();
            nearestPreprocessCrop(frameData, frameW, frameH,
                    cropX, cropY, cropW, cropH);
            long t1 = System.nanoTime();

            // ---- Step 3: Run SINet inference ----
            mInterpreter.run(mInputBuffer, mOutputArray);
            long t2 = System.nanoTime();

            // ---- Step 4: Post-process mask ----
            byte[] rawMask = postprocessMask(hasFace, cropW, cropH, frameW, frameH,
                    cropX, cropY);
            long t3 = System.nanoTime();

            // ---- Step 5: Callback ----
            if (rawMask != null && mListener != null) {
                mFrameCounter++;
                long now = System.nanoTime();
                if (now - mLastFpsLogTime > 3_000_000_000L) {
                    long elapsedMs = (now - mLastFpsLogTime) / 1_000_000;
                    float fps = elapsedMs > 0 ? mFrameCounter * 1000.0f / elapsedMs : 0;
                    Log.i(TAG, String.format(
                            "FPS: %.1f | pre=%dms infer=%dms post=%dms",
                            fps,
                            (t1 - t0) / 1_000_000,
                            (t2 - t1) / 1_000_000,
                            (t3 - t2) / 1_000_000));
                    mFrameCounter = 0;
                    mLastFpsLogTime = now;
                }

                mListener.onSkinMaskReady(rawMask, frameW, frameH, frameTs);
            }
        } catch (Exception e) {
            notifyError("Inference failed", e);
        }

        // Check for more pending frames
        if (mPendingFrame != null) {
            mExecutor.execute(this::consumeLatestFrame);
        } else {
            mProcessing.set(false);
            if (mPendingFrame != null && mProcessing.compareAndSet(false, true)) {
                mExecutor.execute(this::consumeLatestFrame);
            }
        }
    }

    // =================================================================
    // Pre-processing: crop face region → 224×224 RGB float32
    // =================================================================

    private void nearestPreprocessCrop(byte[] rgba, int frameW, int frameH,
                                        int cropX, int cropY, int cropW, int cropH) {
        final float scaleX = INPUT_SIZE / (float) cropW;
        final float scaleY = INPUT_SIZE / (float) cropH;

        for (int oy = 0; oy < INPUT_SIZE; oy++) {
            int sy = cropY + (int) (oy / scaleY);
            if (sy >= frameH) sy = frameH - 1;
            if (sy < 0) sy = 0;

            final int rowBase = sy * frameW * 4;

            for (int ox = 0; ox < INPUT_SIZE; ox++) {
                int sx = cropX + (int) (ox / scaleX);
                if (sx >= frameW) sx = frameW - 1;
                if (sx < 0) sx = 0;

                final int p = rowBase + sx * 4;
                mInputBuffer.putFloat((rgba[p]     & 0xFF) * (1.0f / 255.0f));
                mInputBuffer.putFloat((rgba[p + 1] & 0xFF) * (1.0f / 255.0f));
                mInputBuffer.putFloat((rgba[p + 2] & 0xFF) * (1.0f / 255.0f));
            }
        }
        mInputBuffer.rewind();
    }

    // =================================================================
    // Post-processing: SINet mask → frame-sized byte mask
    //
    //   1. Threshold SINet output at 0.5 (binary person/background)
    //   2. Map from 224×224 crop back to frame coordinates
    //   3. If face bbox available, apply Gaussian falloff outside face
    //   4. Erode 1 iteration to clean edges
    // =================================================================

    private byte[] postprocessMask(boolean hasFace,
                                    int cropW, int cropH,
                                    int frameW, int frameH,
                                    int cropX, int cropY) {
        byte[] mask = new byte[frameW * frameH];

        float[][][] channelData = mOutputArray[0];

        // Step 1: SINet mask → 224×224 binary
        byte[] sinetMask = new byte[INPUT_SIZE * INPUT_SIZE];
        for (int y = 0; y < INPUT_SIZE; y++) {
            for (int x = 0; x < INPUT_SIZE; x++) {
                sinetMask[y * INPUT_SIZE + x] =
                        (channelData[y][x][0] > MASK_THRESHOLD) ? (byte) 255 : 0;
            }
        }

        // Step 2: Erode to clean edges
        sinetMask = erodeMask(sinetMask, INPUT_SIZE);

        // Step 3: Map from 224×224 SINet space → frame coordinates
        final float invScaleX = cropW / (float) INPUT_SIZE;
        final float invScaleY = cropH / (float) INPUT_SIZE;

        for (int sy = 0; sy < INPUT_SIZE; sy++) {
            int fy = cropY + (int) (sy * invScaleY);
            if (fy >= frameH) continue;

            for (int sx = 0; sx < INPUT_SIZE; sx++) {
                int fx = cropX + (int) (sx * invScaleX);
                if (fx >= frameW) continue;

                mask[fy * frameW + fx] = sinetMask[sy * INPUT_SIZE + sx];
            }
        }

        // Step 4: If face detected, apply smooth falloff beyond face region
        if (hasFace) {
            mask = applyFaceFalloff(mask, frameW, frameH, cropX, cropY, cropW, cropH);
        }

        return mask;
    }

    /**
     * Apply smooth Gaussian falloff outside the face crop region.
     * This prevents body parts from being included in the skin mask.
     */
    private byte[] applyFaceFalloff(byte[] mask, int frameW, int frameH,
                                     int faceX, int faceY, int faceW, int faceH) {
        byte[] result = new byte[frameW * frameH];
        float cx = faceX + faceW / 2.0f;
        float cy = faceY + faceH / 2.0f;
        float rx = faceW * 0.4f;  // Falloff radius X (half the face width)
        float ry = faceH * 0.5f;  // Falloff radius Y (half the face height)

        if (rx < 1 || ry < 1) return mask;  // Safety

        for (int y = 0; y < frameH; y++) {
            for (int x = 0; x < frameW; x++) {
                int idx = y * frameW + x;
                if ((mask[idx] & 0xFF) == 0) {
                    result[idx] = 0;
                    continue;
                }

                // Gaussian distance from face center
                float dx = (x - cx) / rx;
                float dy = (y - cy) / ry;
                float dist2 = dx * dx + dy * dy;

                if (dist2 <= 1.0f) {
                    // Inside face region → keep full value
                    result[idx] = mask[idx];
                } else {
                    // Outside → smooth falloff
                    float weight = (float) Math.exp(-(dist2 - 1.0f) * 0.5f);
                    int val = (int) ((mask[idx] & 0xFF) * Math.max(0, Math.min(1, weight)));
                    result[idx] = (byte) val;
                }
            }
        }
        return result;
    }

    /**
     * Simple 3×3 erode: a pixel stays foreground only if ALL neighbors are foreground.
     */
    private byte[] erodeMask(byte[] src, int size) {
        byte[] dst = new byte[size * size];
        for (int y = 0; y < size; y++) {
            for (int x = 0; x < size; x++) {
                int idx = y * size + x;
                if ((src[idx] & 0xFF) == 0) { dst[idx] = 0; continue; }

                boolean allFg = true;
                scan:
                for (int dy = -1; dy <= 1; dy++) {
                    int ny = y + dy;
                    if (ny < 0 || ny >= size) continue;
                    for (int dx = -1; dx <= 1; dx++) {
                        int nx = x + dx;
                        if (nx < 0 || nx >= size) continue;
                        if ((src[ny * size + nx] & 0xFF) == 0) {
                            allFg = false;
                            break scan;
                        }
                    }
                }
                dst[idx] = allFg ? (byte) 255 : 0;
            }
        }
        return dst;
    }

    // =================================================================
    // Shutdown
    // =================================================================

    public void close() {
        mPendingFrame = null;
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

    private void notifyError(String message, Throwable throwable) {
        Log.e(TAG, message, throwable);
        if (mListener != null) {
            mListener.onError(message, throwable);
        }
    }
}
