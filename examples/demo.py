"""End-to-end demo: correctness vs PIL, then a speed comparison.

Run from the repo root after `maturin develop`:

    python examples/demo.py
"""

import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

import mini_mm

N_IMAGES = 50
SRC_SIZE = (1024, 768)
OUT_SIZE = 384


def make_test_images() -> list[Path]:
    """Deterministic synthetic photos: gradient + noise, saved as JPEG."""
    rng = np.random.default_rng(0)
    tmp = Path(tempfile.mkdtemp(prefix="mini_mm_demo_"))
    paths = []
    for i in range(N_IMAGES):
        yy, xx = np.mgrid[0:SRC_SIZE[1], 0:SRC_SIZE[0]]
        base = np.stack(
            [xx / SRC_SIZE[0], yy / SRC_SIZE[1], np.full_like(xx, 0.5)], axis=-1
        )
        noise = rng.random((*SRC_SIZE[::-1], 3)) * 0.1
        arr = ((base + noise).clip(0, 1) * 255).astype(np.uint8)
        p = tmp / f"img_{i:03d}.jpg"
        Image.fromarray(arr).save(p, quality=90)
        paths.append(p)
    return paths


def bench(processor, paths) -> float:
    t0 = time.perf_counter()
    for p in paths:
        processor(p)
    return (time.perf_counter() - t0) / len(paths) * 1000


def main():
    print(f"mini_mm HAS_RUST = {mini_mm.HAS_RUST}")
    paths = make_test_images()
    print(f"made {len(paths)} test images {SRC_SIZE} -> {OUT_SIZE}x{OUT_SIZE}\n")

    rust_proc = mini_mm.ImageProcessor(size=OUT_SIZE)
    pil_proc = mini_mm.ImageProcessor(size=OUT_SIZE, prefer_rust=False)

    # 1) Correctness: the two paths must agree closely. Resize and normalize
    #    are the sglang-mm ported kernels, bit-exact with PIL; the residual
    #    on JPEG comes from zune-jpeg vs libjpeg decode, not the pipeline.
    a = rust_proc(paths[0])
    b = pil_proc(paths[0])
    assert a.shape == b.shape == (3, OUT_SIZE, OUT_SIZE), (a.shape, b.shape)
    diff = float(np.abs(a - b).max())
    print(f"[correctness] max |rust - pil| = {diff:.4f} (threshold 0.05)")
    assert diff < 0.05, "Rust and PIL outputs diverge too much"
    print("[correctness] PASS\n")

    # 2) Speed: single image. With the row-parallel sglang resize the Rust
    #    path is competitive here; the batch below shows the larger win.
    if not rust_proc.using_rust:
        print("Rust extension missing; skipped the benchmark.")
        return
    ms_rust = bench(rust_proc, paths)
    ms_pil = bench(pil_proc, paths)
    print(f"[single-image] rust: {ms_rust:6.2f} ms/image")
    print(f"[single-image] pil : {ms_pil:6.2f} ms/image")
    if ms_rust < ms_pil:
        print(f"[single-image] speedup: {ms_pil / ms_rust:.2f}x")
    else:
        print(f"[single-image] PIL is {ms_rust / ms_pil:.2f}x faster here")

    # 3) Batch: one preprocess_batch call fans out over the rayon pool,
    #    all inside a single py.detach. Compare against the serial PIL
    #    loop (what a Python server would actually do).
    raws = [p.read_bytes() for p in paths]
    from mini_mm import _core

    t0 = time.perf_counter()
    outs = _core.preprocess_batch(
        raws, OUT_SIZE, OUT_SIZE, list(rust_proc.mean), list(rust_proc.std)
    )
    ms_batch_rust = (time.perf_counter() - t0) * 1000
    assert len(outs) == len(paths)

    t0 = time.perf_counter()
    for p in paths:
        pil_proc(p)
    ms_batch_pil = (time.perf_counter() - t0) * 1000

    print(f"\n[batch x{N_IMAGES}] rust (rayon, 1 call): {ms_batch_rust:8.1f} ms total")
    print(f"[batch x{N_IMAGES}] pil  (serial loop)  : {ms_batch_pil:8.1f} ms total")
    print(f"[batch x{N_IMAGES}] speedup: {ms_batch_pil / ms_batch_rust:.2f}x")

    # 4) Extras: content hash + data-URI fetch (the fetch layer).
    raw = paths[0].read_bytes()
    print(f"\n[fetch] content_hash = {_core.content_hash(raw)}")
    import base64

    uri = "data:image/jpeg;base64," + base64.b64encode(raw).decode()
    arr = rust_proc(uri)
    print(f"[fetch] data-URI preprocess ok, shape {arr.shape}, dtype {arr.dtype}")


if __name__ == "__main__":
    main()
