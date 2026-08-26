//! mini-mm: minimal Rust-accelerated image preprocessing for Python,
//! modeled on sglang-mm (sglang/rust/sglang-mm).
//!
//! Same shape as the real thing:
//! - pure-Rust core (fetch / decode / resize / normalize / hash)
//! - feature-gated PyO3 bindings (`python`) releasing the GIL via py.detach
//! - maturin packages the cdylib as `mini_mm._core`, renamed from the
//!   crate's lib name exactly like sglang's setuptools-rust target rename

pub mod fetch;
pub mod image_ops;
pub mod par;
pub mod resize;

#[cfg(feature = "python")]
mod python;

#[cfg(feature = "python")]
use pyo3::prelude::*;

#[cfg(feature = "python")]
#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    python::register(m)
}
