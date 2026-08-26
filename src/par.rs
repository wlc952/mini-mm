//! Rayon pool, mirroring sglang-mm's `common/par.rs`: a crate-owned CPU
//! pool for batch preprocessing, sized to cores (capped at 8).

#[cfg(feature = "parallel")]
pub fn pool() -> &'static rayon::ThreadPool {
    use std::sync::OnceLock;
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let n = std::env::var("MINI_MM_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(|| {
                std::thread::available_parallelism().map_or(8, |c| c.get().min(8))
            });
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(|i| format!("mini-mm-{i}"))
            .build()
            .expect("failed to build rayon pool")
    })
}

/// Batch preprocess on the rayon pool (decode + resize + normalize per
/// item). Only built with the `parallel` feature, same as sglang-mm where
/// the server links the rlib without rayon and owns its own concurrency.
#[cfg(feature = "parallel")]
pub fn preprocess_batch(
    items: &[Vec<u8>],
    out_h: usize,
    out_w: usize,
    mean: &[f32; 3],
    std: &[f32; 3],
) -> Vec<Result<Vec<f32>, String>> {
    use rayon::prelude::*;
    pool().install(|| {
        items
            .par_iter()
            .map(|data| crate::image_ops::preprocess(data, out_h, out_w, mean, std))
            .collect()
    })
}

/// Apply `f(chunk_index, chunk)` over disjoint `chunk_size`-element windows
/// of `buf`. Ported from sglang-mm's `common/par.rs`: this is the primitive
/// that lets a SINGLE image's resize fan out across rows.
#[cfg(feature = "parallel")]
pub fn for_chunks_mut<T: Send>(
    buf: &mut [T],
    chunk_size: usize,
    f: impl Fn(usize, &mut [T]) + Send + Sync,
) {
    use rayon::prelude::*;
    pool().install(|| {
        buf.par_chunks_mut(chunk_size)
            .enumerate()
            .for_each(|(index, chunk)| f(index, chunk));
    });
}

#[cfg(not(feature = "parallel"))]
pub fn for_chunks_mut<T: Send>(
    buf: &mut [T],
    chunk_size: usize,
    f: impl Fn(usize, &mut [T]) + Send + Sync,
) {
    for (index, chunk) in buf.chunks_mut(chunk_size).enumerate() {
        f(index, chunk);
    }
}

/// Run `f` with the CPU pool already entered, so nested `for_chunks_mut`
/// reuse this entry instead of injecting a job per stage. Wraps the two
/// passes of a separable resize. Ported from sglang-mm.
#[cfg(feature = "parallel")]
pub fn in_pool<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    pool().install(f)
}

#[cfg(not(feature = "parallel"))]
pub fn in_pool<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    f()
}
