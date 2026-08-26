"""Image processor with a Rust fast path and a pure-PIL fallback.

Same structure as sglang's Inkling processor
(python/sglang/srt/multimodal/processors/inkling.py): try the Rust
extension, and on ImportError fall back to the default Python path with
a warning, never a crash.
"""

from __future__ import annotations

import io
import logging
from typing import Union

import numpy as np

logger = logging.getLogger(__name__)

# CLIP normalization constants — the de-facto default of most vision towers.
DEFAULT_MEAN = (0.48145466, 0.4578275, 0.40821073)
DEFAULT_STD = (0.26862954, 0.26130258, 0.27577711)

Source = Union[str, bytes]


class ImageProcessor:
    """Decode -> resize -> normalize a single image to a CHW float32 array.

    `source` accepts anything the Rust fetch layer understands: a local
    path, an http(s) URL, a `data:` URI, or raw encoded bytes.
    """

    def __init__(
        self,
        size: int = 384,
        mean=DEFAULT_MEAN,
        std=DEFAULT_STD,
        prefer_rust: bool = True,
    ):
        self.size = size
        self.mean = tuple(float(m) for m in mean)
        self.std = tuple(float(s) for s in std)

        from mini_mm import HAS_RUST, _core

        self._core = _core if (prefer_rust and HAS_RUST) else None
        if prefer_rust and not HAS_RUST:
            logger.warning(
                "mini_mm._core is not available; falling back to the "
                "PIL image processor (slower)."
            )

    @property
    def using_rust(self) -> bool:
        return self._core is not None

    def __call__(self, source: Source) -> np.ndarray:
        if isinstance(source, bytes):
            raw = source
        else:
            # str or os.PathLike (Path) -> canonical str for the fetch layer
            raw = None
            source = str(source)
        if self._core is not None:
            return self._rust(source, raw)
        return self._pil(source, raw)

    # ---- Rust path: one FFI call does fetch-decode-resize-normalize ----

    def _rust(self, source: str, raw: bytes | None) -> np.ndarray:
        data = raw if raw is not None else self._core.fetch_bytes(source)
        return self._core.preprocess(
            data, self.size, self.size, list(self.mean), list(self.std)
        )

    # ---- PIL fallback: identical semantics, plain Python ----

    def _pil(self, source: str, raw: bytes | None) -> np.ndarray:
        from PIL import Image

        if raw is None:
            if source.startswith(("http://", "https://", "data:")):
                raise ValueError(
                    "the PIL fallback only supports local paths and raw bytes; "
                    "build the Rust extension for URL/data-URI sources"
                )
            with open(source, "rb") as f:
                raw = f.read()

        img = Image.open(io.BytesIO(raw)).convert("RGB")
        img = img.resize((self.size, self.size), Image.LANCZOS)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        mean = np.asarray(self.mean, dtype=np.float32)
        std = np.asarray(self.std, dtype=np.float32)
        arr = (arr - mean) / std
        return np.ascontiguousarray(arr.transpose(2, 0, 1))
