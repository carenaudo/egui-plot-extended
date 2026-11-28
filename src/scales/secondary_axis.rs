use std::sync::Arc;

use egui_plot::{AxisHints, HPlacement, VPlacement};

use crate::data::SeriesBuffer;
use crate::scales::AxisScale;

/// Independent secondary axis (`twinx` / `twiny` / `yyaxis`) mapped affinely onto the primary bounds.
///
/// Use [`SecondaryAxis::to_primary`] or [`SecondaryAxis::map_y_series`] to project secondary-axis
/// data into primary plot space, and attach the secondary axis to [`crate::PlotExt`] to render
/// right-side (or top-side) ticks and labels in secondary data units.
#[derive(Clone, Debug)]
pub struct SecondaryAxis {
    primary_range: (f64, f64),
    secondary_range: (f64, f64),
    scale: AxisScale,
    label: Option<String>,
}

impl SecondaryAxis {
    /// Creates a secondary axis mapping `secondary_range` onto `primary_range`.
    #[must_use]
    pub const fn new(primary_range: (f64, f64), secondary_range: (f64, f64)) -> Self {
        Self {
            primary_range,
            secondary_range,
            scale: AxisScale::Linear,
            label: None,
        }
    }

    /// Sets the [`AxisScale`] used to transform and format secondary values (default `Linear`).
    #[must_use]
    pub fn scale(mut self, scale: AxisScale) -> Self {
        self.scale = scale;
        self
    }

    /// Sets an axis title label for the secondary axis.
    #[must_use]
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    /// Returns the primary `(min, max)` range in plot space.
    #[must_use]
    pub const fn primary_range(&self) -> (f64, f64) {
        self.primary_range
    }

    /// Returns the secondary `(min, max)` range in raw secondary data units.
    #[must_use]
    pub const fn secondary_range(&self) -> (f64, f64) {
        self.secondary_range
    }

    fn transformed_secondary_bounds(&self) -> Option<(f64, f64)> {
        let s0 = self.scale.forward(self.secondary_range.0)?;
        let s1 = self.scale.forward(self.secondary_range.1)?;
        if (s1 - s0).abs() <= f64::EPSILON {
            return None;
        }
        Some((s0, s1))
    }

    /// Maps a value in raw secondary data units into primary plot coordinates.
    #[must_use]
    pub fn to_primary(&self, secondary_val: f64) -> Option<f64> {
        let (p0, p1) = self.primary_range;
        let (s0, s1) = self.transformed_secondary_bounds()?;
        let sv = self.scale.forward(secondary_val)?;
        let t = (sv - s0) / (s1 - s0);
        Some(p0 + t * (p1 - p0))
    }

    /// Maps a primary plot coordinate back into raw secondary data units.
    #[must_use]
    pub fn from_primary(&self, primary_val: f64) -> f64 {
        let (p0, p1) = self.primary_range;
        if (p1 - p0).abs() <= f64::EPSILON {
            return f64::NAN;
        }
        let Some((s0, s1)) = self.transformed_secondary_bounds() else {
            return f64::NAN;
        };
        let t = (primary_val - p0) / (p1 - p0);
        self.scale.inverse(s0 + t * (s1 - s0))
    }

    /// Projects a secondary-Y series `(x, y_secondary)` into a [`SeriesBuffer`] aligned with
    /// the primary plot coordinates (invalid/out-of-domain values become `f64::NAN`).
    #[must_use]
    pub fn map_y_series(&self, x: &[f64], y_secondary: &[f64]) -> SeriesBuffer {
        let n = x.len().min(y_secondary.len());
        let mapped_y: Vec<f64> = y_secondary[..n]
            .iter()
            .map(|&v| self.to_primary(v).unwrap_or(f64::NAN))
            .collect();
        SeriesBuffer::from_arcs(Arc::from(&x[..n]), Arc::from(mapped_y))
    }

    /// Builds right-placed [`AxisHints`] for a secondary Y axis (`twinx`).
    #[must_use]
    pub fn y_axis_hints(&self) -> AxisHints<'static> {
        let sec = self.clone();
        let mut hints = AxisHints::new_y().placement(HPlacement::Right);
        if let Some(label) = &self.label {
            hints = hints.label(label.clone());
        }
        hints.formatter(move |mark, _range| {
            let sec_val = sec.from_primary(mark.value);
            if !sec_val.is_finite() {
                return String::new();
            }
            let (p0, p1) = sec.primary_range;
            let (s0, s1) = sec.transformed_secondary_bounds().unwrap_or((0.0, 1.0));
            let sec_step = mark.step_size * ((s1 - s0) / (p1 - p0)).abs();
            let sec_plot = sec.scale.forward(sec_val).unwrap_or(sec_val);
            sec.scale.format_tick(sec_plot, sec_step)
        })
    }

    /// Builds top-placed [`AxisHints`] for a secondary X axis (`twiny`).
    #[must_use]
    pub fn x_axis_hints(&self) -> AxisHints<'static> {
        let sec = self.clone();
        let mut hints = AxisHints::new_x().placement(VPlacement::Top);
        if let Some(label) = &self.label {
            hints = hints.label(label.clone());
        }
        hints.formatter(move |mark, _range| {
            let sec_val = sec.from_primary(mark.value);
            if !sec_val.is_finite() {
                return String::new();
            }
            let (p0, p1) = sec.primary_range;
            let (s0, s1) = sec.transformed_secondary_bounds().unwrap_or((0.0, 1.0));
            let sec_step = mark.step_size * ((s1 - s0) / (p1 - p0)).abs();
            let sec_plot = sec.scale.forward(sec_val).unwrap_or(sec_val);
            sec.scale.format_tick(sec_plot, sec_step)
        })
    }
}
