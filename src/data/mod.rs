//! Columnar data buffers, view-keyed caching, and level-of-detail (LOD) decimation.

/// View-keyed geometry and data caching.
pub mod cache;
/// Retained 2D row-major matrix buffers with generation tracking.
pub mod grid;
/// Level-of-detail (LOD) decimation primitives for lines, steps, OHLC bars, and scatter clouds.
pub mod lod;
/// Retained columnar `(x, y)` series buffers with generation tracking.
pub mod series;

pub use cache::{PlotCache, ViewKey};
pub use grid::GridBuffer;
pub use lod::{DIRECT_POINTS, OhlcBar, decimate_line, decimate_ohlc, decimate_scatter, decimate_step};
pub use series::SeriesBuffer;

use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);

/// Returns a process-wide unique data generation.
///
/// Every new or updated [`SeriesBuffer`] / [`GridBuffer`] takes a fresh value, so caches keyed by
/// generation can never confuse two different data sets, even when items share a name.
#[must_use]
pub fn next_generation() -> u64 {
    NEXT_GENERATION.fetch_add(1, Ordering::Relaxed)
}
