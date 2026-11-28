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
