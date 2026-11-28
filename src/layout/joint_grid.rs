use std::collections::HashMap;
use std::ops::RangeInclusive;
use std::sync::Arc;

use egui::{Color32, Id, Rect, RichText, Sense, Ui, UiBuilder, pos2, vec2};
use egui_plot::{AxisHints, Orientation, Plot, PlotUi};

#[cfg(feature = "colormaps")]
use crate::color::Colormap;
use crate::data::SeriesBuffer;
use crate::items::{
    DEFAULT_PALETTE, HistElement, Histogram, KdePlot, PointsExt, RegPlot, RugPlot, RugSide,
};
#[cfg(feature = "colormaps")]
use crate::items::{Hexbin, Histogram2D, Kde2D};

/// Bivariate center panel representation for [`JointGrid`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum JointKind {
    /// Raw scatter points (`PointsExt`).
    #[default]
    Scatter,
    /// Regression fit + confidence band + scatter (`RegPlot`).
    Reg,
    /// 2D binned heatmap (`Histogram2D`).
    #[cfg(feature = "colormaps")]
    Hist2D,
    /// Hexagonal binned density (`Hexbin`).
    #[cfg(feature = "colormaps")]
    Hex,
    /// 2D Gaussian kernel density (`Kde2D`).
    #[cfg(feature = "colormaps")]
    Kde2D,
}

/// Marginal distribution representation for top and right panels of [`JointGrid`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum MarginalKind {
    /// Unfilled/translucent histogram bars.
    Hist,
    /// Shaded 1D kernel density curve.
    Kde,
    /// Rug ticks along the shared edge.
    Rug,
    /// Histogram bars overlaid with a smooth KDE curve (default `sns.jointplot`).
    #[default]
    HistKde,
}

#[derive(Clone)]
struct JointGroup {
    label: String,
    color: Color32,
    x: Arc<[f64]>,
    y: Arc<[f64]>,
}

/// Asymmetric 2×2 bivariate + marginal figure engine (`sns.JointGrid`, `sns.jointplot`, `MATLAB.scatterhist`).
///
/// Renders:
/// - Bottom-left **main bivariate panel**,
/// - Top **horizontal marginal panel** aligned pixel-for-pixel in X (`link_axis` + locked `y_axis_min_thickness`),
/// - Right **vertical marginal panel** rotated (`Orientation::Horizontal`) and synchronized in Y (`set_plot_bounds_y` + locked `x_axis_min_thickness`),
/// - Top-right corner legend (when `hue` is configured).
pub struct JointGrid {
    id_salt: String,
    raw_x: Arc<[f64]>,
    raw_y: Arc<[f64]>,
    hue: Vec<String>,
    groups: Vec<JointGroup>,
    kind: JointKind,
    marginal_kind: MarginalKind,
    ratio: f32,
    space: f32,
    #[cfg(feature = "colormaps")]
    colormap: Colormap,
    x_label: Option<String>,
    y_label: Option<String>,
    title: Option<String>,
    palette: Vec<Color32>,
    y_axis_min_thickness: f32,
    x_axis_min_thickness: f32,
}

impl JointGrid {
    /// Creates a [`JointGrid`] over paired `(x, y)` columns.
    #[must_use]
    pub fn new(id_salt: impl Into<String>, x: Arc<[f64]>, y: Arc<[f64]>) -> Self {
        let mut me = Self {
            id_salt: id_salt.into(),
            raw_x: x,
            raw_y: y,
            hue: Vec::new(),
            groups: Vec::new(),
            kind: JointKind::Scatter,
            marginal_kind: MarginalKind::HistKde,
            ratio: 5.0,
            space: 6.0,
            #[cfg(feature = "colormaps")]
            colormap: Colormap::Viridis,
            x_label: None,
            y_label: None,
            title: None,
            palette: DEFAULT_PALETTE.to_vec(),
            y_axis_min_thickness: 44.0,
            x_axis_min_thickness: 22.0,
        };
        me.repartition();
        me
    }

    /// Assigns categorical `hue` labels per observation to split scatter/hist/KDE/reg by group.
    #[must_use]
    pub fn hue(mut self, labels: Vec<String>) -> Self {
        self.hue = labels;
        self.repartition();
        self
    }

    /// Sets the center bivariate [`JointKind`] (default `Scatter`).
    #[inline]
    #[must_use]
    pub const fn kind(mut self, kind: JointKind) -> Self {
        self.kind = kind;
        self
    }

    /// Sets the marginal [`MarginalKind`] (default `HistKde`).
    #[inline]
    #[must_use]
    pub const fn marginal_kind(mut self, marginal: MarginalKind) -> Self {
        self.marginal_kind = marginal;
        self
    }

    /// Size ratio between the main bivariate panel and marginal strips (default `5.0`).
    #[inline]
    #[must_use]
    pub fn ratio(mut self, ratio: f32) -> Self {
        self.ratio = ratio.clamp(2.0, 12.0);
        self
    }

    /// Gap in UI points between main panel and marginal strips (default `6.0`).
    #[inline]
    #[must_use]
    pub fn space(mut self, space: f32) -> Self {
        self.space = space.max(0.0);
        self
    }

    /// Sets the [`Colormap`] used by `Hist2D`, `Hex`, and `Kde2D` modes.
    #[cfg(feature = "colormaps")]
    #[inline]
    #[must_use]
    pub const fn colormap(mut self, colormap: Colormap) -> Self {
        self.colormap = colormap;
        self
    }

    /// Sets primary X-axis label.
    #[must_use]
    pub fn x_label(mut self, label: impl Into<String>) -> Self {
        self.x_label = Some(label.into());
        self
    }

    /// Sets primary Y-axis label.
    #[must_use]
    pub fn y_label(mut self, label: impl Into<String>) -> Self {
        self.y_label = Some(label.into());
        self
    }

    /// Sets optional centered figure title.
    #[must_use]
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Overrides the categorical `hue` palette.
    #[must_use]
    pub fn palette(mut self, palette: Vec<Color32>) -> Self {
        if !palette.is_empty() {
            self.palette = palette;
            self.repartition();
        }
        self
    }

    /// Returns distinct hue group count.
    #[inline]
    #[must_use]
    pub fn group_count(&self) -> usize {
        self.groups.len()
    }

    fn repartition(&mut self) {
        let n = self.raw_x.len().min(self.raw_y.len());
        if n == 0 {
            self.groups.clear();
            return;
        }
        if self.hue.len() == n {
            let mut order: Vec<String> = Vec::new();
            let mut buckets: HashMap<String, (Vec<f64>, Vec<f64>)> = HashMap::new();
            for i in 0..n {
                let (xi, yi) = (self.raw_x[i], self.raw_y[i]);
                if !(xi.is_finite() && yi.is_finite()) {
                    continue;
                }
                let key = &self.hue[i];
                if !buckets.contains_key(key) {
                    order.push(key.clone());
                }
                let entry = buckets.entry(key.clone()).or_default();
                entry.0.push(xi);
                entry.1.push(yi);
            }
            self.groups = order
                .into_iter()
                .enumerate()
                .map(|(gi, label)| {
                    let (gx, gy) = buckets.remove(&label).unwrap_or_default();
                    JointGroup {
                        label,
                        color: self.palette[gi % self.palette.len()],
                        x: Arc::from(gx),
                        y: Arc::from(gy),
                    }
                })
                .collect();
        } else {
            let mut fx = Vec::with_capacity(n);
            let mut fy = Vec::with_capacity(n);
            for i in 0..n {
                if self.raw_x[i].is_finite() && self.raw_y[i].is_finite() {
                    fx.push(self.raw_x[i]);
                    fy.push(self.raw_y[i]);
                }
            }
            self.groups = vec![JointGroup {
                label: "data".to_owned(),
                color: self.palette[0],
                x: Arc::from(fx),
                y: Arc::from(fy),
            }];
        }
    }

    /// Displays the built-in [`JointKind`] + [`MarginalKind`] figure in `ui`.
    pub fn show(&self, ui: &mut Ui) {
        self.show_custom(
            ui,
            |plot_ui| match self.kind {
                JointKind::Scatter => {
                    for (gi, g) in self.groups.iter().enumerate() {
                        plot_ui.add(
                            PointsExt::new(&g.label, SeriesBuffer::from_arcs(Arc::clone(&g.x), Arc::clone(&g.y)))
                                .color(g.color)
                                .radius(3.2)
                                .id((&self.id_salt, "joint_pts", gi)),
                        );
                    }
                }
                JointKind::Reg => {
                    for g in &self.groups {
                        RegPlot::new(&g.label, Arc::clone(&g.x), Arc::clone(&g.y))
                            .color(g.color)
                            .add_to(plot_ui);
                    }
                }
                #[cfg(feature = "colormaps")]
                JointKind::Hist2D => {
                    Histogram2D::new(&self.id_salt, Arc::clone(&self.raw_x), Arc::clone(&self.raw_y))
                        .colormap(self.colormap)
                        .add_to(plot_ui);
                }
                #[cfg(feature = "colormaps")]
                JointKind::Hex => {
                    let hex = Hexbin::new(&self.id_salt, &self.raw_x, &self.raw_y, (28, 28))
                        .colormap(self.colormap);
                    plot_ui.add(hex);
                }
                #[cfg(feature = "colormaps")]
                JointKind::Kde2D => {
                    Kde2D::new(&self.id_salt, Arc::clone(&self.raw_x), Arc::clone(&self.raw_y))
                        .colormap(self.colormap)
                        .add_to(plot_ui);
                }
            },
            |plot_ui| self.draw_marginal(plot_ui, Orientation::Vertical),
            |plot_ui| self.draw_marginal(plot_ui, Orientation::Horizontal),
        );
    }

    /// Displays a [`JointGrid`] with caller-supplied closures for the main, top-marginal, and right-marginal panels.
    pub fn show_custom(
        &self,
        ui: &mut Ui,
        draw_main: impl FnOnce(&mut PlotUi<'_>),
        draw_top: impl FnOnce(&mut PlotUi<'_>),
        draw_right: impl FnOnce(&mut PlotUi<'_>),
    ) {
        if self.groups.is_empty() && self.raw_x.is_empty() {
            return;
        }

        let link_x = Id::unique((&self.id_salt, "joint_link_x"));
        ui.vertical(|ui| {
            if let Some(title) = &self.title {
                ui.vertical_centered(|ui| ui.heading(title));
                ui.add_space(4.0);
            }

            let avail_w = ui.available_width().max(200.0);
            let avail_h = ui.available_height().clamp(220.0, 900.0);
            let frac_main = self.ratio / (self.ratio + 1.0);
            let main_w = ((avail_w - self.space) * frac_main).max(120.0);
            let right_w = (avail_w - self.space - main_w).max(54.0);
            let main_h = ((avail_h - self.space) * frac_main).max(120.0);
            let top_h = (avail_h - self.space - main_h).max(54.0);

            let (grid_rect, _) =
                ui.allocate_exact_size(vec2(avail_w, avail_h), Sense::hover());

            let top_rect = Rect::from_min_size(grid_rect.left_top(), vec2(main_w, top_h));
            let corner_rect = Rect::from_min_size(
                pos2(top_rect.right() + self.space, grid_rect.top()),
                vec2(right_w, top_h),
            );
            let main_rect = Rect::from_min_size(
                pos2(grid_rect.left(), top_rect.bottom() + self.space),
                vec2(main_w, main_h),
            );
            let right_rect = Rect::from_min_size(
                pos2(main_rect.right() + self.space, main_rect.top()),
                vec2(right_w, main_h),
            );

            let blank_fmt = |_m: egui_plot::GridMark, _r: &RangeInclusive<f64>| String::new();

            // 1. Main bivariate panel first so its live Y bounds synchronize `right_marginal`.
            let mut main_x_hint = AxisHints::new_x().min_thickness(self.x_axis_min_thickness);
            if let Some(xl) = &self.x_label {
                main_x_hint = main_x_hint.label(xl.clone());
            }
            let mut main_y_hint = AxisHints::new_y().min_thickness(self.y_axis_min_thickness);
            if let Some(yl) = &self.y_label {
                main_y_hint = main_y_hint.label(yl.clone());
            }

            let main_resp = ui
                .scope_builder(
                    UiBuilder::new()
                        .max_rect(main_rect)
                        .id_salt((&self.id_salt, "main_scope")),
                    |ui| {
                        Plot::new((&self.id_salt, "joint_main"))
                            .width(main_rect.width())
                            .height(main_rect.height())
                            .custom_x_axes(vec![main_x_hint])
                            .custom_y_axes(vec![main_y_hint])
                            .link_axis(link_x, [true, false])
                            .link_cursor(link_x, [true, false])
                            .show(ui, draw_main)
                    },
                )
                .inner;
            let main_y_range = main_resp.transform.bounds().range_y();

            // 2. Top marginal aligned in X with `main` via `link_x` and identical left Y-axis gutter thickness.
            ui.scope_builder(
                UiBuilder::new()
                    .max_rect(top_rect)
                    .id_salt((&self.id_salt, "top_scope")),
                |ui| {
                    Plot::new((&self.id_salt, "joint_top"))
                        .width(top_rect.width())
                        .height(top_rect.height())
                        .show_axes([false, true])
                        .show_grid([true, false])
                        .custom_y_axes(vec![
                            AxisHints::new_y()
                                .min_thickness(self.y_axis_min_thickness)
                                .formatter(blank_fmt),
                        ])
                        .link_axis(link_x, [true, false])
                        .link_cursor(link_x, [true, false])
                        .show(ui, draw_top);
                },
            );

            // 3. Right marginal synchronized in Y from `main_y_range` with identical bottom X-axis gutter thickness.
            ui.scope_builder(
                UiBuilder::new()
                    .max_rect(right_rect)
                    .id_salt((&self.id_salt, "right_scope")),
                |ui| {
                    Plot::new((&self.id_salt, "joint_right"))
                        .width(right_rect.width())
                        .height(right_rect.height())
                        .show_axes([true, false])
                        .show_grid([false, true])
                        .custom_x_axes(vec![
                            AxisHints::new_x()
                                .min_thickness(self.x_axis_min_thickness)
                                .formatter(blank_fmt),
                        ])
                        .show(ui, |plot_ui| {
                            draw_right(plot_ui);
                            plot_ui.set_plot_bounds_y(main_y_range);
                        });
                },
            );

            // 4. Optional top-right corner hue legend when multi-group hue is active.
            if self.groups.len() > 1 {
                ui.scope_builder(
                    UiBuilder::new()
                        .max_rect(corner_rect)
                        .id_salt((&self.id_salt, "corner_legend")),
                    |ui| {
                        ui.vertical(|ui| {
                            for g in &self.groups {
                                ui.horizontal(|ui| {
                                    let (dot_rect, _) =
                                        ui.allocate_exact_size(vec2(10.0, 10.0), Sense::hover());
                                    ui.painter().circle_filled(dot_rect.center(), 4.0, g.color);
                                    ui.label(RichText::new(&g.label).size(11.0));
                                });
                            }
                        });
                    },
                );
            }
        });
    }

    fn draw_marginal(&self, plot_ui: &mut PlotUi<'_>, orientation: Orientation) {
        if self.groups.is_empty() {
            return;
        }
        let is_x = orientation == Orientation::Vertical;
        let rug_side = if is_x { RugSide::Bottom } else { RugSide::Left };

        match self.marginal_kind {
            MarginalKind::Hist | MarginalKind::HistKde => {
                let first = &self.groups[0];
                let vals = if is_x { &first.x } else { &first.y };
                let mut hist = Histogram::new(format!("{}_m", first.label), Arc::clone(vals))
                    .orientation(orientation)
                    .element(HistElement::Bars)
                    .norm(if matches!(self.marginal_kind, MarginalKind::HistKde) {
                        crate::stats::HistNorm::Density
                    } else {
                        crate::stats::HistNorm::Count
                    })
                    .fill_alpha(0.45);
                for g in &self.groups[1..] {
                    let gvals = if is_x { &g.x } else { &g.y };
                    hist = hist.series(format!("{}_m", g.label), Arc::clone(gvals), g.color);
                }
                hist.add_to(plot_ui);

                if matches!(self.marginal_kind, MarginalKind::HistKde) {
                    for g in &self.groups {
                        let gvals = if is_x { &g.x } else { &g.y };
                        KdePlot::new(format!("{}_kde", g.label), Arc::clone(gvals))
                            .orientation(orientation)
                            .color(g.color)
                            .fill(false)
                            .add_to(plot_ui);
                    }
                }
            }
            MarginalKind::Kde => {
                for g in &self.groups {
                    let gvals = if is_x { &g.x } else { &g.y };
                    KdePlot::new(format!("{}_kde", g.label), Arc::clone(gvals))
                        .orientation(orientation)
                        .color(g.color)
                        .fill(true)
                        .add_to(plot_ui);
                }
            }
            MarginalKind::Rug => {
                for (gi, g) in self.groups.iter().enumerate() {
                    let gvals = if is_x { &g.x } else { &g.y };
                    plot_ui.add(
                        RugPlot::new(format!("{}_rug", g.label), Arc::clone(gvals))
                            .side(rug_side)
                            .color(g.color)
                            .id((&self.id_salt, "marginal_rug", gi, is_x)),
                    );
                }
            }
        }
    }
}
