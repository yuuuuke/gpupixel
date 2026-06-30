package com.pixpark.gpupixel;

final class GPUPixelNativeLoader {
    private static volatile boolean loaded;

    private GPUPixelNativeLoader() {}

    static synchronized void ensureLoaded() {
        if (loaded) {
            return;
        }
        System.loadLibrary("gpupixel");
        // System.loadLibrary("mars-face-kit") removed
        loaded = true;
    }
}
