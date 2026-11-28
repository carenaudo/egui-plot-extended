use egui::{AsIdSalt, Ui};
use egui_plot::{AxisHints, CoordinatesFormatter, Corner, Plot, PlotResponse, PlotUi};

#[cfg(feature = "colormaps")]
use crate::color::{Colorbar, ColorbarOrientation};
use crate::scales::{AxisScale, SecondaryAxis, axis_formatter_for_scale, grid_spacer_for_scale};
use crate::theme::PlotTheme;

/// Extended wrapper around [`egui_plot::Plot`] adding non-linear/semantic [`AxisScale`]s,
/// independent [`SecondaryAxis`] (`twinx` / `twiny`), docked [`Colorbar`] layout, and [`PlotTheme`] styling.
pub struct PlotExt<'a> {
    plot: Plot<'a>,
    x_scale: AxisScale,
    y_scale: AxisScale,
    x_label: Option<String>,
    y_label: Option<String>,
    secondary_x: Option<SecondaryAxis>,
    secondary_y: Option<SecondaryAxis>,
    theme: Option<PlotTheme>,
    #[cfg(feature = "colormaps")]
    colorbar: Option<(Colorbar, ColorbarOrientation)>,
}

impl<'a> PlotExt<'a> {
    /// Creates a new [`PlotExt`] wrapping [`egui_plot::Plot::new`].
    pub fn new(id_salt: impl AsIdSalt) -> Self {
        Self {
            plot: Plot::new(id_salt),
            x_scale: AxisScale::Linear,
            y_scale: AxisScale::Linear,
            x_label: None,
            y_label: None,
            secondary_x: None,
            secondary_y: None,
            theme: None,
            #[cfg(feature = "colormaps")]
            colorbar: None,
        }
    }

    /// Applies a [`PlotTheme`] to this plot scope (background, grid, spines, text, and legend).
    #[must_use]
    pub fn theme(mut self, theme: PlotTheme) -> Self {
        self.theme = Some(theme);
        self
    }

    /// Sets the X-axis [`AxisScale`].
    #[must_use]
    pub fn x_scale(mut self, scale: AxisScale) -> Self {
        self.x_scale = scale;
        self
    }

    /// Sets the Y-axis [`AxisScale`].
    #[must_use]
    pub fn y_scale(mut self, scale: AxisScale) -> Self {
        self.y_scale = scale;
        self
    }

    /// Sets the primary X-axis label.
    #[must_use]
    pub fn x_label(mut self, label: impl Into<String>) -> Self {
        self.x_label = Some(label.into());
        self
    }

    /// Sets the primary Y-axis label.
    #[must_use]
    pub fn y_label(mut self, label: impl Into<String>) -> Self {
        self.y_label = Some(label.into());
        self
    }

    /// Attaches an independent secondary top X axis (`twiny`).
    #[must_use]
    pub fn secondary_x(mut self, axis: SecondaryAxis) -> Self {
        self.secondary_x = Some(axis);
        self
    }

    /// Attaches an independent secondary right Y axis (`twinx`).
    #[must_use]
    pub fn secondary_y(mut self, axis: SecondaryAxis) -> Self {
        self.secondary_y = Some(axis);
        self
    }

    /// Docks a [`Colorbar`] beside (vertical) or below (horizontal) the plot.
    #[cfg(feature = "colormaps")]
    #[must_use]
    pub fn colorbar(mut self, colorbar: Colorbar, orientation: ColorbarOrientation) -> Self {
        self.colorbar = Some((colorbar.orientation(orientation), orientation));
        self
    }

    /// Escape hatch to configure any underlying [`egui_plot::Plot`] builder option directly.
    #[must_use]
    pub fn configure(mut self, f: impl FnOnce(Plot<'a>) -> Plot<'a>) -> Self {
        self.plot = f(self.plot);
        self
    }

    /// Displays the plot (and optional docked colorbar) in `ui`.
    pub fn show<R>(
        self,
        ui: &mut Ui,
        build_fn: impl FnOnce(&mut PlotUi<'_>) -> R,
    ) -> PlotResponse<R> {
        let mut plot = self.plot;

        let x_scale = self.x_scale;
        let y_scale = self.y_scale;
        let custom_coords = x_scale != AxisScale::Linear || y_scale != AxisScale::Linear;

        let mut x_hint = AxisHints::new_x().formatter(axis_formatter_for_scale(x_scale.clone()));
        if let Some(label) = self.x_label {
            x_hint = x_hint.label(label);
        }
        let mut x_axes = vec![x_hint];
        if let Some(sec_x) = &self.secondary_x {
            x_axes.push(sec_x.x_axis_hints());
        }

        let mut y_hint = AxisHints::new_y().formatter(axis_formatter_for_scale(y_scale.clone()));
        if let Some(label) = self.y_label {
            y_hint = y_hint.label(label);
        }
        let mut y_axes = vec![y_hint];
        if let Some(sec_y) = &self.secondary_y {
            y_axes.push(sec_y.y_axis_hints());
        }

        plot = plot
            .x_grid_spacer(grid_spacer_for_scale(x_scale.clone()))
            .y_grid_spacer(grid_spacer_for_scale(y_scale.clone()))
            .custom_x_axes(x_axes)
            .custom_y_axes(y_axes);

        if custom_coords {
            plot = plot.coordinates_formatter(
                Corner::RightBottom,
                CoordinatesFormatter::new(move |pt, _bounds| {
                    format!(
                        "x: {}\ny: {}",
                        x_scale.format_coordinate(pt.x),
                        y_scale.format_coordinate(pt.y)
                    )
                }),
            );
        }

        let show_inner = |ui: &mut Ui| -> PlotResponse<R> {
            let plot = if let Some(theme) = &self.theme {
                theme.apply_to_egui(ui);
                plot.show_grid(theme.show_grid)
            } else {
                plot
            };

            #[cfg(feature = "colormaps")]
            if let Some((colorbar, orientation)) = self.colorbar {
                return match orientation {
                    ColorbarOrientation::Vertical => {
                        let plot_w = (ui.available_width() - 96.0).max(64.0);
                        let plot_h = ui.available_height().max(64.0);
                        ui.horizontal(|ui| {
                            let resp = plot.width(plot_w).height(plot_h).show(ui, build_fn);
                            ui.add(colorbar);
                            resp
                        })
                        .inner
                    }
                    ColorbarOrientation::Horizontal => {
                        let plot_w = ui.available_width().max(64.0);
                        let plot_h = (ui.available_height() - 64.0).max(64.0);
                        ui.vertical(|ui| {
                            let resp = plot.width(plot_w).height(plot_h).show(ui, build_fn);
                            ui.add(colorbar);
                            resp
                        })
                        .inner
                    }
                };
            }

            plot.show(ui, build_fn)
        };

        if self.theme.is_some() {
            ui.scope(show_inner).inner
        } else {
            show_inner(ui)
        }
    }
}
