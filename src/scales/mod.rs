//! Non-linear and semantic axis scales, grid spacers, and secondary axes (`twinx` / `twiny`).

/// Bidirectional non-linear and semantic axis scales.
pub mod axis_scale;
/// Custom `egui_plot` grid spacers and tick formatters driven by [`AxisScale`].
pub mod grid_spacers;
/// Independent secondary axis mapping (`twinx` / `twiny` / `yyaxis`).
pub mod secondary_axis;

pub use axis_scale::AxisScale;
pub use grid_spacers::{axis_formatter_for_scale, grid_spacer_for_scale};
pub use secondary_axis::SecondaryAxis;
