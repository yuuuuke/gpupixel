#!/usr/bin/env python3
"""Convert UNET.h5 to TFLite via SavedModel intermediate format."""
import os, sys, json
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

H5_PATH = "/tmp/UNET.h5"
SAVEDMODEL_DIR = "/tmp/unet_savedmodel"
TFLITE_PATH = "/Users/edy/proj/gpupixel/demo/android/app/src/main/assets/unet_skin_128x128_fp16.tflite"

import h5py
import numpy as np

# ----------------------------------------------------------------
# 1. Read model config and weights
# ----------------------------------------------------------------
with h5py.File(H5_PATH, 'r') as f:
    config = json.loads(f.attrs['model_config'])
    layers_config = config['config']['layers']
    weights_dict = {}
    def collect_weights(name, obj):
        if isinstance(obj, h5py.Group) and 'weight_names' in obj.attrs:
            w_names = list(obj.attrs['weight_names'])
            w_vals = []
            for wn in w_names:
                w_vals.append(obj[wn][()])
            weights_dict[name] = w_vals
    for key in f['model_weights'].keys():
        grp = f['model_weights'][key]
        if isinstance(grp, h5py.Group) and 'weight_names' in grp.attrs:
            collect_weights(key, grp)

import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Conv2D, MaxPooling2D, Conv2DTranspose, concatenate, Dropout
)

# ----------------------------------------------------------------
# 2. Reconstruct model (same architecture, no Lambda layer)
# ----------------------------------------------------------------
inputs = Input((128, 128, 3), name='input_2')

c1 = Conv2D(16, (3, 3), activation='relu', padding='same', name='conv2d_20')(inputs)
c1 = Dropout(0.1, name='dropout_10')(c1)
c1 = Conv2D(16, (3, 3), activation='relu', padding='same', name='conv2d_21')(c1)
p1 = MaxPooling2D((2, 2), name='max_pooling2d_5')(c1)

c2 = Conv2D(32, (3, 3), activation='relu', padding='same', name='conv2d_22')(p1)
c2 = Dropout(0.1, name='dropout_11')(c2)
c2 = Conv2D(32, (3, 3), activation='relu', padding='same', name='conv2d_23')(c2)
p2 = MaxPooling2D((2, 2), name='max_pooling2d_6')(c2)

c3 = Conv2D(64, (3, 3), activation='relu', padding='same', name='conv2d_24')(p2)
c3 = Dropout(0.1, name='dropout_12')(c3)
c3 = Conv2D(64, (3, 3), activation='relu', padding='same', name='conv2d_25')(c3)
p3 = MaxPooling2D((2, 2), name='max_pooling2d_7')(c3)

c4 = Conv2D(128, (3, 3), activation='relu', padding='same', name='conv2d_26')(p3)
c4 = Dropout(0.1, name='dropout_13')(c4)
c4 = Conv2D(128, (3, 3), activation='relu', padding='same', name='conv2d_27')(c4)
p4 = MaxPooling2D((2, 2), name='max_pooling2d_8')(c4)

c5 = Conv2D(256, (3, 3), activation='relu', padding='same', name='conv2d_28')(p4)
c5 = Dropout(0.1, name='dropout_14')(c5)
c5 = Conv2D(256, (3, 3), activation='relu', padding='same', name='conv2d_29')(c5)

u6 = Conv2DTranspose(128, (2, 2), strides=(2, 2), padding='same', name='conv2d_transpose_5')(c5)
u6 = concatenate([u6, c4], name='concatenate_5')
c6 = Conv2D(128, (3, 3), activation='relu', padding='same', name='conv2d_30')(u6)
c6 = Dropout(0.1, name='dropout_15')(c6)
c6 = Conv2D(128, (3, 3), activation='relu', padding='same', name='conv2d_31')(c6)

u7 = Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same', name='conv2d_transpose_6')(c6)
u7 = concatenate([u7, c3], name='concatenate_6')
c7 = Conv2D(64, (3, 3), activation='relu', padding='same', name='conv2d_32')(u7)
c7 = Dropout(0.1, name='dropout_16')(c7)
c7 = Conv2D(64, (3, 3), activation='relu', padding='same', name='conv2d_33')(c7)

u8 = Conv2DTranspose(32, (2, 2), strides=(2, 2), padding='same', name='conv2d_transpose_7')(c7)
u8 = concatenate([u8, c2], name='concatenate_7')
c8 = Conv2D(32, (3, 3), activation='relu', padding='same', name='conv2d_34')(u8)
c8 = Dropout(0.1, name='dropout_17')(c8)
c8 = Conv2D(32, (3, 3), activation='relu', padding='same', name='conv2d_35')(c8)

u9 = Conv2DTranspose(16, (2, 2), strides=(2, 2), padding='same', name='conv2d_transpose_8')(c8)
u9 = concatenate([u9, c1], name='concatenate_8')
c9 = Conv2D(16, (3, 3), activation='relu', padding='same', name='conv2d_36')(u9)
c9 = Dropout(0.1, name='dropout_18')(c9)
c9 = Conv2D(16, (3, 3), activation='relu', padding='same', name='conv2d_37')(c9)
outputs = Conv2D(1, (1, 1), activation='sigmoid', name='conv2d_38')(c9)

model = tf.keras.Model(inputs=[inputs], outputs=[outputs], name='model_2')
print(f"Reconstructed model: {len(model.layers)} layers")

# ----------------------------------------------------------------
# 3. Transfer weights
# ----------------------------------------------------------------
print("Transferring weights...")
for layer in model.layers:
    if layer.name in weights_dict:
        try:
            layer.set_weights(weights_dict[layer.name])
        except Exception as e:
            print(f"  FAIL: {layer.name}: {e}")
    elif not any(layer.name.startswith(p) for p in ['concatenate', 'input', 'dropout', 'max_pooling']):
        print(f"  MISSING: {layer.name}")

# Quick test
dummy = np.random.randn(1, 128, 128, 3).astype(np.float32)
out = model.predict(dummy, verbose=0)
print(f"Test inference: shape={out.shape}, range=[{out.min():.4f}, {out.max():.4f}]")

# ----------------------------------------------------------------
# 4. Save as SavedModel first (avoids TF bug with direct converter)
# ----------------------------------------------------------------
print(f"\nSaving to SavedModel format: {SAVEDMODEL_DIR}")
import shutil
if os.path.exists(SAVEDMODEL_DIR):
    shutil.rmtree(SAVEDMODEL_DIR)
tf.saved_model.save(model, SAVEDMODEL_DIR)

# ----------------------------------------------------------------
# 5. Convert via SavedModel
# ----------------------------------------------------------------
print("Converting to FP16 TFLite...")
converter = tf.lite.TFLiteConverter.from_saved_model(SAVEDMODEL_DIR)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.float16]

tflite_fp16_model = converter.convert()

os.makedirs(os.path.dirname(TFLITE_PATH), exist_ok=True)
with open(TFLITE_PATH, 'wb') as f:
    f.write(tflite_fp16_model)

tflite_size = len(tflite_fp16_model)
print(f"  FP16 TFLite saved: {TFLITE_PATH}")
print(f"  Size: {tflite_size:,} bytes ({tflite_size/1024/1024:.1f} MB)")

# ----------------------------------------------------------------
# 6. Verify
# ----------------------------------------------------------------
print("\nVerifying...")
interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH)
interpreter.allocate_tensors()
in_d = interpreter.get_input_details()[0]
out_d = interpreter.get_output_details()[0]
print(f"  Input:  shape={in_d['shape']} dtype={in_d['dtype']}")
print(f"  Output: shape={out_d['shape']} dtype={out_d['dtype']}")

interpreter.set_tensor(in_d['index'], dummy)
interpreter.invoke()
tflite_out = interpreter.get_tensor(out_d['index'])
print(f"  Output range: [{tflite_out.min():.4f}, {tflite_out.max():.4f}]")
print(f"  Max diff Keras vs TFLite: {np.abs(out - tflite_out).max():.6f}")
print("\n✓ Conversion successful!")
