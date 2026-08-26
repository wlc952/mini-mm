//! Core image pipeline primitives, mirroring sglang-mm's `common/mod.rs`
//! (decode) + `common/transforms.rs` (normalize). Resize lives in
//! `crate::resize` (ported verbatim from sglang-mm's `common/resize.rs`).
//!
//! Buffers are flat HWC RGB u8 unless stated otherwise. Normalization is
//! sglang-mm's `normalize_rgb_f32` (HWC f32); the CHW transpose that vision
//! encoders consume is a separate mini-mm step on top.

use image::ColorType;

/// Decode any supported format to HWC u8 RGB.
///
/// Ported from sglang-mm's `decode_rgb`, including the >8-bit rejection:
/// PIL clips deep samples to 255 where `to_rgb8` would rescale, so refusing
/// them keeps the Rust path from silently diverging from the Python (PIL) path.
pub fn decode_rgb(data: &[u8]) -> Result<(Vec<u8>, usize, usize), String> {
    let img = image::load_from_memory(data).map_err(|e| format!("image decode: {e}"))?;
    if !matches!(
        img.color(),
        ColorType::L8 | ColorType::La8 | ColorType::Rgb8 | ColorType::Rgba8
    ) {
        return Err(format!("image decode: unsupported color {:?}", img.color()));
    }
    let rgb = img.to_rgb8();
    let (w, h) = rgb.dimensions();
    Ok((rgb.into_raw(), h as usize, w as usize))
}

/// Normalize u8 HWC RGB to f32 in one pass: `(px/255 - mean) / std`, writing
/// into `out` which must be `h * w * 3` long (HWC, same layout as the input).
/// Ported verbatim from sglang-mm's `transforms::normalize_rgb_f32`.
pub fn normalize_rgb_f32(
    rgb: &[u8],
    h: usize,
    w: usize,
    mean: &[f32; 3],
    std: &[f32; 3],
    out: &mut [f32],
) {
    debug_assert_eq!(rgb.len(), h * w * 3);
    debug_assert_eq!(out.len(), h * w * 3);
    let inv255 = 1.0f32 / 255.0;
    for i in 0..h * w {
        for c in 0..3 {
            let raw = rgb[i * 3 + c] as f32 * inv255;
            out[i * 3 + c] = (raw - mean[c]) / std[c];
        }
    }
}

/// Transpose an HWC f32 buffer to CHW, the layout vision encoders consume.
/// Mini-mm convenience on top of the HWC `normalize_rgb_f32`; sglang-mm does
/// this per-model in its family processors instead.
pub fn hwc_to_chw(hwc: &[f32], h: usize, w: usize) -> Vec<f32> {
    debug_assert_eq!(hwc.len(), h * w * 3);
    let mut chw = vec![0.0f32; hwc.len()];
    for i in 0..h * w {
        for c in 0..3 {
            chw[c * h * w + i] = hwc[i * 3 + c];
        }
    }
    chw
}

/// Full pipeline: decode -> resize (sglang-mm resampler) -> normalize
/// (sglang-mm HWC) -> transpose to CHW. Returns CHW f32 `[3, h, w]`.
pub fn preprocess(
    data: &[u8],
    out_h: usize,
    out_w: usize,
    mean: &[f32; 3],
    std: &[f32; 3],
) -> Result<Vec<f32>, String> {
    let (rgb, h, w) = decode_rgb(data)?;
    let rgb = if (h, w) == (out_h, out_w) {
        rgb
    } else {
        crate::resize::resize_lanczos_rgb(&rgb, h, w, out_h, out_w)
    };
    let mut hwc = vec![0.0f32; out_h * out_w * 3];
    normalize_rgb_f32(&rgb, out_h, out_w, mean, std, &mut hwc);
    Ok(hwc_to_chw(&hwc, out_h, out_w))
}

/// Content hash for cache/dedup identity: blake3 truncated to 8 bytes.
/// Same choice as sglang-mm's content_hash_u64.
pub fn content_hash_u64(data: &[u8]) -> u64 {
    let digest = blake3::hash(data);
    u64::from_be_bytes(digest.as_bytes()[..8].try_into().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};

    fn encode(img: &image::DynamicImage, fmt: image::ImageFormat) -> Vec<u8> {
        let mut buf = std::io::Cursor::new(Vec::new());
        img.write_to(&mut buf, fmt).unwrap();
        buf.into_inner()
    }

    fn test_png(w: u32, h: u32) -> Vec<u8> {
        let img = RgbImage::from_fn(w, h, |x, y| Rgb([x as u8, y as u8, 128]));
        encode(
            &image::DynamicImage::ImageRgb8(img),
            image::ImageFormat::Png,
        )
    }

    #[test]
    fn decode_roundtrip() {
        let (rgb, h, w) = decode_rgb(&test_png(8, 6)).unwrap();
        assert_eq!((h, w), (6, 8));
        assert_eq!(rgb.len(), 6 * 8 * 3);
    }

    /// Samples deeper than 8 bits stay rejected (PIL clips; we refuse).
    /// Mirrors sglang-mm's `deep_png_rejected`.
    #[test]
    fn deep_png_rejected() {
        let img = image::DynamicImage::ImageRgb16(image::ImageBuffer::from_pixel(
            2,
            2,
            image::Rgb([65535u16, 0, 0]),
        ));
        let err = decode_rgb(&encode(&img, image::ImageFormat::Png))
            .err()
            .unwrap();
        assert!(err.contains("unsupported color"), "{err}");
    }

    #[test]
    fn resize_changes_dims() {
        let (rgb, _, _) = decode_rgb(&test_png(16, 12)).unwrap();
        let out = crate::resize::resize_lanczos_rgb(&rgb, 12, 16, 4, 6);
        assert_eq!(out.len(), 4 * 6 * 3);
    }

    #[test]
    fn normalize_hwc() {
        // Solid red pixel: R -> (1.0-0.5)/0.5 = 1.0; G,B -> -1.0. HWC layout.
        let rgb = vec![255u8, 0, 0];
        let mut out = vec![0.0f32; 3];
        normalize_rgb_f32(&rgb, 1, 1, &[0.5; 3], &[0.5; 3], &mut out);
        assert!((out[0] - 1.0).abs() < 1e-6, "R: {}", out[0]);
        assert!((out[1] + 1.0).abs() < 1e-6, "G: {}", out[1]);
        assert!((out[2] + 1.0).abs() < 1e-6, "B: {}", out[2]);
    }

    #[test]
    fn preprocess_end_to_end_chw() {
        let out = preprocess(&test_png(32, 24), 8, 8, &[0.5; 3], &[0.5; 3]).unwrap();
        assert_eq!(out.len(), 3 * 8 * 8);
    }
}
