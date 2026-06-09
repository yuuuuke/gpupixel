/*
 * GPUPixel
 *
 * Created by OpenAI Codex.
 */

package com.pixpark.gpupixel;

public class GPUPixelTextureProcessor {
    private long mNativeClassID = 0;

    static {
        GPUPixelNativeLoader.ensureLoaded();
    }

    protected GPUPixelTextureProcessor() {
        mNativeClassID = nativeCreate();
    }

    public static GPUPixelTextureProcessor Create() {
        return new GPUPixelTextureProcessor();
    }

    public void SetRotation(int rotation) {
        if (mNativeClassID != 0) {
            nativeSetRotation(mNativeClassID, rotation);
        }
    }

    public void SetSmoothLevel(float level) {
        if (mNativeClassID != 0) {
            nativeSetSmoothLevel(mNativeClassID, level);
        }
    }

    public void SetWhitenLevel(float level) {
        if (mNativeClassID != 0) {
            nativeSetWhitenLevel(mNativeClassID, level);
        }
    }

    public void SetFaceSlimLevel(float level) {
        if (mNativeClassID != 0) {
            nativeSetFaceSlimLevel(mNativeClassID, level);
        }
    }

    public void SetEyeZoomLevel(float level) {
        if (mNativeClassID != 0) {
            nativeSetEyeZoomLevel(mNativeClassID, level);
        }
    }

    public void SetFaceLandmarks(float[] landmarks) {
        if (mNativeClassID != 0) {
            nativeSetFaceLandmarks(mNativeClassID, landmarks);
        }
    }

    public void ProcessTexture(int textureId, int width, int height, int textureTarget) {
        if (mNativeClassID != 0) {
            nativeProcessTexture(mNativeClassID, textureId, width, height, textureTarget);
        }
    }

    public int GetOutputTexture() {
        return mNativeClassID != 0 ? nativeGetOutputTexture(mNativeClassID) : 0;
    }

    public int GetOutputWidth() {
        return mNativeClassID != 0 ? nativeGetOutputWidth(mNativeClassID) : 0;
    }

    public int GetOutputHeight() {
        return mNativeClassID != 0 ? nativeGetOutputHeight(mNativeClassID) : 0;
    }

    public void Destroy() {
        if (mNativeClassID != 0) {
            nativeDestroy(mNativeClassID);
            mNativeClassID = 0;
        }
    }

    @Override
    protected void finalize() throws Throwable {
        try {
            Destroy();
        } finally {
            super.finalize();
        }
    }

    private static native long nativeCreate();
    private static native void nativeDestroy(long nativeObj);
    private static native void nativeSetRotation(long nativeObj, int rotation);
    private static native void nativeSetSmoothLevel(long nativeObj, float level);
    private static native void nativeSetWhitenLevel(long nativeObj, float level);
    private static native void nativeSetFaceSlimLevel(long nativeObj, float level);
    private static native void nativeSetEyeZoomLevel(long nativeObj, float level);
    private static native void nativeSetFaceLandmarks(long nativeObj, float[] landmarks);
    private static native void nativeProcessTexture(
            long nativeObj, int textureId, int width, int height, int textureTarget);
    private static native int nativeGetOutputTexture(long nativeObj);
    private static native int nativeGetOutputWidth(long nativeObj);
    private static native int nativeGetOutputHeight(long nativeObj);
}
