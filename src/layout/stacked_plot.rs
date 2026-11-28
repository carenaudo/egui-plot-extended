use std::ops::RangeInclusive;
use std::sync::Arc;

use egui::{Color32, Id, RichText, Ui};
use egui_plot::{AxisHints, HPlacement, Placement, Plot};

use crate::data::SeriesBuffer;
use crate::items::{DEFAULT_PALETTE, LineExt};
use crate::scales::{AxisScale, axis_formatter_for_scale, grid_spacer_for_scale};

/// One channel definition for [`StackedPlot`].
#[derive(Clone, Debug)]
pub struct StackedChannel {
    /// Channel legend / Y-axis label.
    pub name: String,
    /// Sample Y values for this channel.
    pub y: Arc<[f64]>,
    /// Optional per-channel X values; when `None`, shares [`StackedPlot`]'s common X slice.
    pub x: Option<Arc<[f64]>>,
    /// Explicit Y-axis label override (defaults to `name`).
    pub y_label: Option<String>,
    /// Optional stroke color (defaults to cycling the categorical palette).
    pub color: Option<Color32>,
    /// Line stroke width in UI points (default `1.5`).
    pub stroke_width: f32,
}

impl StackedChannel {
    /// Creates a [`StackedChannel`] sharing [`StackedPlot`]'s common X vector.
    #[must_use]
    pub fn new(name: impl Into<String>, y: Arc<[f64]>) -> Self {
        Self {
            name: name.into(),
            y,
            x: None,
            y_label: None,
            color: None,
            stroke_width: 1.5,
        }
    }

    /// Supplies a channel-specific X vector instead of [`StackedPlot`]'s shared X slice.
    #[must_use]
    pub fn with_x(mut self, x: Arc<[f64]>) -> Self {
        self.x = Some(x);
        self
    }

    /// Overrides the vertical Y-axis label (defaults to `name`).
    #[must_use]
    pub fn y_label(mut self, label: impl Into<String>) -> Self {
        self.y_label = Some(label.into());
        self
    }

    /// Overrides stroke color for this channel.
    #[inline]
    #[must_use]
    pub const fn color(mut self, color: Color32) -> Self {
        self.color = Some(color);
        self
    }

    /// Sets line width in UI points (default `1.5`).
    #[inline]
    #[must_use]
    pub fn stroke_width(mut self, width: f32) -> Self {
        self.stroke_width = width.max(0.5);
        self
    }
}

/// Vertically stacked synchronized multi-channel time-series plot (`MATLAB.stackedplot`).
///
/// Shares the underlying `Arc<[f64]>` X vector across channels with M4 LOD decimation, locks uniform
/// left and right Y-axis thickness across every strip for crisp inner-frame alignment, optionally
/// alternates left/right Y axes, synchronizes X axis zoom/pan and crosshair cursor, and hides
/// interior X tick labels unless requested.
pub struct StackedPlot {
    id_salt: String,
    shared_x: Arc<[f64]>,
    channels: Vec<StackedChannel>,
    alternate_y_axes: bool,
    link_crosshair: bool,
    show_all_x_ticks: bool,
    zero_gap: bool,
    y_axis_min_thickness: f32,
    x_scale: AxisScale,
    x_label: Option<String>,
    title: Option<String>,
}

impl StackedPlot {
    /// Creates a [`StackedPlot`] sharing `shared_x` across all channels.
    #[must_use]
    pub fn new(id_salt: impl Into<String>, shared_x: Arc<[f64]>) -> Self {
        Self {
            id_salt: id_salt.into(),
            shared_x,
            channels: Vec::new(),
            alternate_y_axes: true,
            link_crosshair: true,
            show_all_x_ticks: false,
            zero_gap: true,
            y_axis_min_thickness: 52.0,
            x_scale: AxisScale::Linear,
            x_label: None,
            title: None,
        }
    }

    /// Appends a simple channel sharing [`StackedPlot`]'s common X vector.
    #[must_use]
    pub fn channel(mut self, name: impl Into<String>, y: Arc<[f64]>) -> Self {
        self.channels.push(StackedChannel::new(name, y));
        self
    }

    /// Appends a configured [`StackedChannel`].
    #[must_use]
    pub fn add_channel(mut self, channel: StackedChannel) -> Self {
        self.channels.push(channel);
        self
    }

    /// Alternates left and right Y axes across stacked strips (default `true`).
    #[inline]
    #[must_use]
    pub const fn alternate_y_axes(mut self, alternate: bool) -> Self {
        self.alternate_y_axes = alternate;
        self
    }

    /// Synchronizes vertical cursor / crosshair across all channels (default `true`).
    #[inline]
    #[must_use]
    pub const fn link_crosshair(mut self, link: bool) -> Self {
        self.link_crosshair = link;
        self
    }

    /// Displays X tick values on every channel strip instead of bottom-only (default `false`).
    #[inline]
    #[must_use]
    pub const fn show_all_x_ticks(mut self, show: bool) -> Self {
        self.show_all_x_ticks = show;
        self
    }

    /// Collapses vertical spacing between stacked strips to `0.0` (default `true`).
    #[inline]
    #[must_use]
    pub const fn zero_gap(mut self, zero: bool) -> Self {
        self.zero_gap = zero;
        self
    }

    /// Sets uniform minimum Y-axis thickness on both left and right slots (default `52.0`).
    #[inline]
    #[must_use]
    pub fn y_axis_min_thickness(mut self, thickness: f32) -> Self {
        self.y_axis_min_thickness = thickness.max(16.0);
        self
    }

    /// Sets X-axis scale (e.g., [`AxisScale::DateTime`] or [`AxisScale::Log`]).
    #[must_use]
    pub fn x_scale(mut self, scale: AxisScale) -> Self {
        self.x_scale = scale;
        self
    }

    /// Sets bottom X-axis label.
    #[must_use]
    pub fn x_label(mut self, label: impl Into<String>) -> Self {
        self.x_label = Some(label.into());
        self
    }

    /// Sets figure title centered above the stack.
    #[must_use]
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Returns the number of configured channels.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.channels.len()
    }

    /// Returns `true` when zero channels have been added.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.channels.is_empty()
    }

    /// Renders all stacked channel strips inside `ui`.
    pub fn show(&self, ui: &mut Ui) {
        if self.channels.is_empty() {
            return;
        }
        let n_ch = self.channels.len();
        let link_x = Id::unique((&self.id_salt, "stacked_x"));
        let transformed_shared_x: Arc<[f64]> = if self.x_scale == AxisScale::Linear {
            Arc::clone(&self.shared_x)
        } else {
            Arc::from(
                self.shared_x
                    .iter()
                    .map(|&v| self.x_scale.forward(v).unwrap_or(f64::NAN))
                    .collect::<Vec<_>>(),
            )
        };

        ui.vertical(|ui| {
            if self.zero_gap {
                ui.spacing_mut().item_spacing.y = 0.0;
            }
            if let Some(title) = &self.title {
                ui.vertical_centered(|ui| {
                    ui.label(RichText::new(title).strong().size(15.0));
                });
                ui.add_space(4.0);
            }

            let avail_w = ui.available_width().max(180.0);
            let avail_h = ui.available_height().clamp(160.0, 960.0);
            let x_footer_reserve = if self.x_label.is_some() { 26.0 } else { 14.0 };
            let panel_h = ((avail_h - x_footer_reserve) / n_ch as f32).max(48.0);

            for (idx, ch) in self.channels.iter().enumerate() {
                let is_bottom = idx + 1 == n_ch;
                let show_x = is_bottom || self.show_all_x_ticks;
                let right_side = self.alternate_y_axes && idx % 2 == 1;
                let color = ch.color.unwrap_or(DEFAULT_PALETTE[idx % DEFAULT_PALETTE.len()]);
                let y_label = ch.y_label.as_deref().unwrap_or(&ch.name);

                let x_arc: Arc<[f64]> = match &ch.x {
                    Some(cx) if self.x_scale == AxisScale::Linear => Arc::clone(cx),
                    Some(cx) => Arc::from(
                        cx.iter()
                            .map(|&v| self.x_scale.forward(v).unwrap_or(f64::NAN))
                            .collect::<Vec<_>>(),
                    ),
                    None => Arc::clone(&transformed_shared_x),
                };
                let series = SeriesBuffer::from_arcs(x_arc, Arc::clone(&ch.y));
                let line = LineExt::new(&ch.name, series)
                    .color(color)
                    .width(ch.stroke_width)
                    .id((&self.id_salt, "ch_line", idx));

                let mut x_hint =
                    AxisHints::new_x().formatter(axis_formatter_for_scale(self.x_scale.clone()));
                if is_bottom && let Some(xl) = &self.x_label {
                    x_hint = x_hint.label(xl.clone());
                }

                // Allocate equal-thickness left & right Y slots on every channel so all inner plot X frames align pixel-for-pixel.
                let mut left_y = AxisHints::new_y()
                    .placement(Placement::from(HPlacement::Left))
                    .min_thickness(self.y_axis_min_thickness);
                let mut right_y = AxisHints::new_y()
                    .placement(Placement::from(HPlacement::Right))
                    .min_thickness(self.y_axis_min_thickness);

                let blank = |_m: egui_plot::GridMark, _r: &RangeInclusive<f64>| String::new();
                if right_side {
                    left_y = left_y.formatter(blank);
                    right_y = right_y.label(y_label.to_owned());
                } else {
                    left_y = left_y.label(y_label.to_owned());
                    if self.alternate_y_axes {
                        right_y = right_y.formatter(blank);
                    }
                }

                let mut y_axes = vec![left_y];
                if self.alternate_y_axes {
                    y_axes.push(right_y);
                }

                let mut plot = Plot::new((&self.id_salt, "stacked_ch", idx))
                    .width(avail_w)
                    .height(panel_h + if is_bottom { x_footer_reserve } else { 0.0 })
                    .show_axes([show_x, true])
                    .x_grid_spacer(grid_spacer_for_scale(self.x_scale.clone()))
                    .custom_x_axes(vec![x_hint])
                    .custom_y_axes(y_axes)
                    .link_axis(link_x, [true, false]);

                if self.link_crosshair {
                    plot = plot.link_cursor(link_x, [true, false]);
                }

                plot.show(ui, |plot_ui| {
                    plot_ui.add(line);
                });
            }
        });
    }
}
