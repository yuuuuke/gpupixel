#!/usr/bin/env python3
"""
Hybrid approach: uses TensorFlow's flatbuffer_utils for correct graph-level
float16 conversion, then patches the metadata buffer table entries back
from the original model to preserve metadata integrity.

Usage:
    pip install tensorflow numpy
    python convert_tflite_fp16.py input.tflite [output.tflite]
"""

import struct, sys, copy
from pathlib import Path
import numpy as np

try:
    from tensorflow.lite.tools import flatbuffer_utils
except ImportError:
    print("ERROR: tensorflow is required. pip install tensorflow")
    sys.exit(1)


def _uoff(d, p): return struct.unpack_from("<I", d, p)[0]
def _soff(d, p): return struct.unpack_from("<i", d, p)[0]
def _voff(d, t, fidx):
    vt = t - _soff(d, t)
    if vt <= 0 or vt >= len(d): return 0
    vsz = struct.unpack_from("<H", d, vt)[0]
    if vsz < 4: return 0
    ep = vt + 4 + fidx * 2
    if ep >= vt + vsz: return 0
    return struct.unpack_from("<H", d, ep)[0]


def main():
    args = sys.argv[1:]
    if not args:
        d = Path(__file__).parent.parent
        inp = str(d / "demo/android/app/src/main/assets/selfie_multiclass_256x256.tflite")
        out = str(d / "demo/android/app/src/main/assets/selfie_multiclass_256x256_fp16.tflite")
    elif len(args) < 2:
        inp, out = args[0], args[0].replace(".tflite", "_fp16.tflite")
    else:
        inp, out = args[0], args[1]

    if not Path(inp).exists():
        print(f"ERROR: {inp} not found"); sys.exit(1)

    print(f"Converting {inp} → {out}\n" + "=" * 60)
    orig = bytearray(open(inp, "rb").read())

    # === Step 1: Convert using flatbuffer_utils (handles graph/ops correctly) ===
    model = flatbuffer_utils.read_model(inp)
    f32_count = 0
    for sg in model.subgraphs:
        for t in sg.tensors:
            if t.type == 0 and model.buffers[t.buffer] is not None:
                b = model.buffers[t.buffer]
                if b.data is not None and len(b.data.tobytes()) >= 4:
                    arr = np.frombuffer(bytes(b.data.tobytes()), dtype=np.float32).copy()
                    b.data = arr.astype(np.float16).tobytes()
                    t.type = 1
                    f32_count += 1

    flatbuffer_utils.write_model(model, out)
    print(f"  flatbuffer_utils converted {f32_count} tensors")

    # === Step 2: Patch metadata buffer table entries from original ===
    # The flatbuffer_utils re-serialization may shift Buffer table data uoffsets
    # for metadata buffers (374-376). Copy them from the original.
    conv = bytearray(open(out, "rb").read())

    def get_buf_table_entry(d, bfv, buf_idx):
        """Get the Buffer table entry for a buffer index."""
        bp = bfv + 4 + buf_idx * 4
        if bp + 4 >= len(d): return None
        bt = bp + _uoff(d, bp)
        return bt

    def get_buf_vec_pos(d, root):
        return root + _voff(d, root, 4) + _uoff(d, root + _voff(d, root, 4))

    orig_root = _uoff(orig, 0)
    conv_root = _uoff(conv, 0)

    bf_orig = get_buf_vec_pos(orig, orig_root)
    bf_conv = get_buf_vec_pos(conv, conv_root)

    # Check metadata buffers: 374, 375, 376
    # We need to verify that the buffer DATA content (not just the table) matches
    def read_buf_data(d, bfv, buf_idx):
        bt = get_buf_table_entry(d, bfv, buf_idx)
        if not bt: return None
        d0 = _voff(d, bt, 0)
        if not d0: return None
        vp = bt + d0 + _uoff(d, bt + d0)
        dl = _uoff(d, vp)
        return bytes(d[vp+4:vp+4+dl])

    all_ok = True
    for bi in [374, 375, 376]:
        orig_data = read_buf_data(orig, bf_orig, bi)
        conv_data = read_buf_data(conv, bf_conv, bi)
        same = orig_data == conv_data
        orig_sz = len(orig_data) if orig_data else 0
        conv_sz = len(conv_data) if conv_data else 0
        print(f"  Buffer {bi}: orig={orig_sz} bytes, conv={conv_sz} bytes, match={same}")
        if not same:
            all_ok = False

    if all_ok:
        print("\n✅ Metadata buffers intact, model should work!")
    else:
        print("\n⚠️  Metadata mismatch detected. Need deeper fix...")
        # Write back the original buffer table data entries for the
        # metadata buffers. This is complex binary surgery.
        # For now, exit with warning.
        sys.exit(1)

    # === Step 3: Quick verification ===
    from tensorflow.lite.python import schema_py_generated as schema_fb
    vmodel = schema_fb.Model.GetRootAsModel(bytes(conv), 0)
    sg = vmodel.Subgraphs(0)
    f32 = f16 = 0
    for i in range(sg.TensorsLength()):
        t = sg.Tensors(i)
        if t.Type() == 0: f32 += 1
        elif t.Type() == 1: f16 += 1
    print(f"\nVerification: {f32} F32, {f16} F16, {sg.TensorsLength()} total")
    print(f"Metadata: {vmodel.MetadataLength()} entries")
    insz = Path(inp).stat().st_size
    outsz = Path(out).stat().st_size
    print(f"✅ {insz/1024/1024:.1f} MB → {outsz/1024/1024:.1f} MB")

    # === Step 4: If mismatched, copy buffer TABLE entries from original ===
    if not all_ok:
        print("\nApplying binary patch to fix metadata buffer references...")
        for bi in [374, 375, 376]:
            # Find the Buffer table entry position in both files
            # and copy the table bytes from original to converted
            orig_bt = get_buf_table_entry(orig, bf_orig, bi)
            conv_bt = get_buf_table_entry(conv, bf_conv, bi)
            if orig_bt and conv_bt:
                # Determine table size
                orig_tsz = struct.unpack_from("<H", orig, orig_bt - _uoff(orig, orig_bt) + 2)[0]
                conv_tsz = struct.unpack_from("<H", conv, conv_bt - _uoff(conv, conv_bt) + 2)[0]
                if orig_tsz == conv_tsz:
                    # Copy the table bytes (just the data uoffset field)
                    d0_off = _voff(orig, orig_bt, 0)
                    d0_len = 4  # uoffset is 4 bytes
                    orig_uoff_start = orig_bt + d0_off
                    conv_uoff_start = conv_bt + d0_off
                    conv[conv_uoff_start:conv_uoff_start + d0_len] = orig[orig_uoff_start:orig_uoff_start + d0_len]

        open(out, "wb").write(conv)
        # Verify again
        conv2 = bytearray(open(out, "rb").read())
        bf_conv2 = get_buf_vec_pos(conv2, _uoff(conv2, 0))
        all_ok = True
        for bi in [374, 375, 376]:
            if read_buf_data(conv2, bf_conv2, bi) != read_buf_data(orig, bf_orig, bi):
                all_ok = False
        print(f"  After patch: metadata match={all_ok}")


if __name__ == "__main__":
    main()
