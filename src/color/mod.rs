//! Scientific colormaps, value normalizers, categorical palettes, and [`Colorbar`] widget.

/// Companion [`Colorbar`] gradient widget.
pub mod colorbar;
/// Continuous colormaps and categorical palettes.
pub mod colormap;
/// Scalar value normalizers (`Linear`, `Log`, `SymLog`, `TwoSlope`, `Boundary`).
pub mod norm;

pub use colorbar::{Colorbar, ColorbarOrientation};
pub use colormap::{Colormap, PALETTE_MATLAB, PALETTE_TAB10};
pub use norm::ColorNorm;
