/*
 * GPUPixel
 *
 * Created by OpenAI Codex.
 */

package com.pixpark.gpupixel;

public class GPUPixelSourceTexture extends GPUPixelSource {
    public static final int TEXTURE_2D = 3553;
    public static final int TEXTURE_OES = 36197;

    static {
        GPUPixelNativeLoader.ensureLoaded();
    }

    protected GPUPixelSourceTexture() {}

    public static GPUPixelSourceTexture Create() {
        final GPUPixelSourceTexture source = new GPUPixelSourceTexture();
        if (source.mNativeClassID != 0) return source;

        source.mNativeClassID = nativeCreate();
        return source;
    }

    public void SetRotation(int rotation) {
        nativeSetRotation(mNativeClassID, rotation);
    }

    public void ProcessTexture(int textureId, int width, int height, int textureTarget) {
        nativeProcessTexture(mNativeClassID, textureId, width, height, textureTarget);
    }

    @Override
    public void Destroy() {
        if (mNativeClassID != 0) {
            nativeDestroy(mNativeClassID);
            mNativeClassID = 0;
        }
    }

    @Override
    protected void finalize() throws Throwable {
        try {
            if (mNativeClassID != 0) {
                nativeFinalize(mNativeClassID);
            }
        } catch (Exception e) {
            e.printStackTrace();
        } finally {
            super.finalize();
        }
    }

    private static native long nativeCreate();
    private static native void nativeDestroy(long nativeObj);
    private static native void nativeFinalize(long nativeObj);
    private static native void nativeProcessTexture(
            long nativeObj, int textureId, int width, int height, int textureTarget);
    private static native void nativeSetRotation(long nativeObj, int rotation);
}
