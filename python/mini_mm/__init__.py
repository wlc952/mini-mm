"""mini-mm: Rust-accelerated image preprocessing, modeled on sglang-mm."""

try:
    from mini_mm import _core  # noqa: F401

    HAS_RUST = True
except ImportError:  # wheel built without the extension, or pure-Python checkout
    _core = None
    HAS_RUST = False

from mini_mm.processor import ImageProcessor

__all__ = ["ImageProcessor", "HAS_RUST", "__version__"]

__version__ = "0.1.0"
