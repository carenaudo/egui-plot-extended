use core::hash::Hash;
use std::ops::RangeInclusive;
use std::sync::Arc;

use egui::{Color32, Mesh, Shape, Stroke, Ui};
use egui_plot::{
    Bar, BarChart, ItemId, Orientation, PlotBounds, PlotGeometry, PlotItem, PlotItemBase,
    PlotPoint, PlotTransform, PlotUi,
};

#[cfg(feature = "colormaps")]
use crate::color::{ColorNorm, Colorbar, Colormap};
use crate::items::DEFAULT_PALETTE as PALETTE_MATLAB;
#[cfg(feature = "colormaps")]
use crate::data::GridBuffer;
use crate::data::SeriesBuffer;
#[cfg(feature = "colormaps")]
use crate::items::{AnnotMode, HeatmapExt};
use crate::items::{AbLine, FilledAreaExt, LineExt, PointsExt, StepLine, StepWhere};
#[cfg(feature = "colormaps")]
use crate::stats::{BinStat, HistogramResult, HexbinResult, compute_hexbin, compute_hist2d, compute_kde_2d, hdr_thresholds};
use crate::stats::{
    BandwidthRule, BinRule, EcdfStat, HistNorm, KdeKernel, QqDistribution, QqLineFit,
    compute_ecdf, compute_histogram, compute_kaplan_meier, compute_kde_1d, compute_qq,
};

/// Visual representation for [`Histogram`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum HistElement {
    /// Filled rectangular bars (default).
    #[default]
    Bars,
    /// Unfilled or filled staircase outline.
    Step,
    /// Frequency polygon connecting bin centers.
    Poly,
}

/// Multi-series combination strategy for [`Histogram`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum HistMultiple {
    /// Overlaid semi-transparent layers sharing the same bin edges (default).
    #[default]
    Layer,
    /// Stacked bars/steps cumulatively.
    Stack,
    /// Side-by-side dodged bars within each bin.
    Dodge,
    /// Stacked and normalized so each bin sums to `1.0`.
    Fill,
}

#[derive(Clone)]
struct HistSeriesInput {
    name: String,
    values: Arc<[f64]>,
    weights: Option<Arc<[f64]>>,
    color: Option<Color32>,
}

/// Statistical 1D histogram (`plt.hist`, `sns.histplot`, `Makie.hist`, `geom_histogram`).
#[derive(Clone)]
pub struct Histogram {
    series: Vec<HistSeriesInput>,
    bin_rule: BinRule,
    norm: HistNorm,
    element: HistElement,
    multiple: HistMultiple,
    cumulative: bool,
    log_bins: bool,
    orientation: Orientation,
    fill_alpha: f32,
    max_bins: usize,
    prepared: Option<Arc<Vec<HistogramResult>>>,
}

impl Histogram {
    /// Creates a [`Histogram`] with one initial sample series.
    #[must_use]
    pub fn new(name: impl Into<String>, values: Arc<[f64]>) -> Self {
        Self {
            series: vec![HistSeriesInput {
                name: name.into(),
                values,
                weights: None,
                color: None,
            }],
            bin_rule: BinRule::Auto,
            norm: HistNorm::Count,
            element: HistElement::Bars,
            multiple: HistMultiple::Layer,
            cumulative: false,
            log_bins: false,
            orientation: Orientation::Vertical,
            fill_alpha: 0.65,
            max_bins: 10_000,
            prepared: None,
        }
    }

    /// Appends an additional series to compare using [`Self::multiple`] over shared bin edges.
    #[must_use]
    pub fn series(mut self, name: impl Into<String>, values: Arc<[f64]>, color: Color32) -> Self {
        self.series.push(HistSeriesInput {
            name: name.into(),
            values,
            weights: None,
            color: Some(color),
        });
        self
    }

    /// Sets sample weights for the most recently added series.
    #[must_use]
    pub fn weights(mut self, weights: Arc<[f64]>) -> Self {
        if let Some(last) = self.series.last_mut() {
            last.weights = Some(weights);
        }
        self
    }

    /// Sets the [`BinRule`] (`Auto`, `FreedmanDiaconis`, `Scott`, `Sturges`, `FixedCount`, etc.).
    #[must_use]
    pub fn bin_rule(mut self, rule: BinRule) -> Self {
        self.bin_rule = rule;
        self
    }

    /// Sets [`HistNorm`] (`Count`, `Probability`, `Density`, `Percent`).
    #[must_use]
    pub const fn norm(mut self, norm: HistNorm) -> Self {
        self.norm = norm;
        self
    }

    /// Sets [`HistElement`] (`Bars`, `Step`, `Poly`).
    #[must_use]
    pub const fn element(mut self, element: HistElement) -> Self {
        self.element = element;
        self
    }

    /// Sets [`HistMultiple`] (`Layer`, `Stack`, `Dodge`, `Fill`).
    #[must_use]
    pub const fn multiple(mut self, multiple: HistMultiple) -> Self {
        self.multiple = multiple;
        self
    }

    /// Enables cumulative histogram integration.
    #[must_use]
    pub const fn cumulative(mut self, cumulative: bool) -> Self {
        self.cumulative = cumulative;
        self
    }

    /// Enables logarithmically spaced bins for positive data.
    #[must_use]
    pub const fn log_bins(mut self, log_bins: bool) -> Self {
        self.log_bins = log_bins;
        self
    }

    /// Sets vertical or horizontal orientation.
    #[must_use]
    pub const fn orientation(mut self, orientation: Orientation) -> Self {
        self.orientation = orientation;
        self
    }

    /// Sets bar/step fill opacity.
    #[must_use]
    pub const fn fill_alpha(mut self, alpha: f32) -> Self {
        self.fill_alpha = alpha.clamp(0.0, 1.0);
        self
    }

    /// Computes the bins now and keeps them, so clones of a retained item draw without re-binning.
    #[must_use]
    pub fn prepare(mut self) -> Self {
        self.prepared = Some(Arc::new(self.compute_results()));
        self
    }

    fn compute_results(&self) -> Vec<HistogramResult> {
        if self.series.is_empty() {
            return Vec::new();
        }
        // Compute shared edges across all combined observations when multiple series exist.
        let shared_edges = if self.series.len() > 1 && !matches!(self.bin_rule, BinRule::ExplicitEdges(_)) {
            let mut combined = Vec::new();
            for s in &self.series {
                combined.extend_from_slice(&s.values);
            }
            let res = compute_histogram(
                &combined,
                None,
                &self.bin_rule,
                self.norm,
                false,
                self.log_bins,
                self.max_bins,
            );
            res.edges
        } else {
            Vec::new()
        };

        let rule = if shared_edges.len() >= 2 {
            BinRule::ExplicitEdges(shared_edges)
        } else {
            self.bin_rule.clone()
        };

        self
            .series
            .iter()
            .map(|s| {
                compute_histogram(
                    &s.values,
                    s.weights.as_deref(),
                    &rule,
                    self.norm,
                    self.cumulative,
                    self.log_bins,
                    self.max_bins,
                )
            })
            .collect()
    }

    /// Computes (unless [`Self::prepare`]d) and adds the histogram series to `plot_ui`.
    pub fn add_to(self, plot_ui: &mut PlotUi<'_>) {
        if self.series.is_empty() {
            return;
        }
        let results = match &self.prepared {
            Some(results) => Arc::clone(results),
            None => Arc::new(self.compute_results()),
        };
        let nb = results.first().map_or(0, |r| r.heights.len());
        if nb == 0 {
            return;
        }
        let edges = &results[0].edges;
        let k_series = results.len();

        let mut stack_base = vec![0.0_f64; nb];
        let bin_totals: Vec<f64> = if matches!(self.multiple, HistMultiple::Fill) {
            (0..nb)
                .map(|b| {
                    results
                        .iter()
                        .map(|r| r.heights.get(b).copied().unwrap_or(0.0).max(0.0))
                        .sum::<f64>()
                })
                .collect()
        } else {
            Vec::new()
        };

        for (si, (input, res)) in self.series.iter().zip(results.iter()).enumerate() {
            let color = input
                .color
                .unwrap_or(PALETTE_MATLAB[si % PALETTE_MATLAB.len()]);
            let fill = color.linear_multiply(self.fill_alpha);

            match self.element {
                HistElement::Bars => {
                    let mut bars = Vec::with_capacity(nb);
                    for b in 0..nb {
                        let width = edges[b + 1] - edges[b];
                        let raw_h = res.heights.get(b).copied().unwrap_or(0.0);
                        let h = match self.multiple {
                            HistMultiple::Fill => {
                                let t = bin_totals[b];
                                if t > 0.0 { raw_h.max(0.0) / t } else { 0.0 }
                            }
                            _ => raw_h,
                        };
                        let (arg, bar_w, base) = match self.multiple {
                            HistMultiple::Dodge if k_series > 1 => {
                                let sub_w = width / k_series as f64;
                                let arg = edges[b] + (si as f64 + 0.5) * sub_w;
                                (arg, sub_w * 0.92, 0.0)
                            }
                            HistMultiple::Stack | HistMultiple::Fill => {
                                let arg = 0.5 * (edges[b] + edges[b + 1]);
                                let b0 = stack_base[b];
                                stack_base[b] += h;
                                (arg, width, b0)
                            }
                            _ => (0.5 * (edges[b] + edges[b + 1]), width, 0.0),
                        };
                        let mut bar = Bar::new(arg, h)
                            .width(bar_w)
                            .base_offset(base)
                            .fill(fill)
                            .stroke(Stroke::new(1.0, color));
                        bar = match self.orientation {
                            Orientation::Vertical => bar.vertical(),
                            Orientation::Horizontal => bar.horizontal(),
                        };
                        bars.push(bar);
                    }
                    plot_ui.bar_chart(BarChart::new(&input.name, bars).color(color));
                }
                HistElement::Step => {
                    let mut ys = Vec::with_capacity(nb + 1);
                    for b in 0..nb {
                        let raw_h = res.heights.get(b).copied().unwrap_or(0.0);
                        let h = match self.multiple {
                            HistMultiple::Fill => {
                                let t = bin_totals[b];
                                if t > 0.0 { raw_h.max(0.0) / t } else { 0.0 }
                            }
                            HistMultiple::Stack => {
                                stack_base[b] += raw_h;
                                stack_base[b]
                            }
                            _ => raw_h,
                        };
                        ys.push(h);
                    }
                    ys.push(0.0);
                    let mut step_x = edges.clone();
                    let mut step_y = ys;
                    if matches!(self.orientation, Orientation::Horizontal) {
                        std::mem::swap(&mut step_x, &mut step_y);
                    }
                    plot_ui.add(
                        StepLine::new(&input.name, SeriesBuffer::from_vecs(step_x, step_y))
                            .step_where(StepWhere::Post)
                            .color(color)
                            .width(1.75)
                            .fill_to(0.0)
                            .fill_alpha(self.fill_alpha * 0.4),
                    );
                }
                HistElement::Poly => {
                    let mut cx: Vec<f64> = (0..nb).map(|b| 0.5 * (edges[b] + edges[b + 1])).collect();
                    let mut cy: Vec<f64> = res.heights.clone();
                    if matches!(self.orientation, Orientation::Horizontal) {
                        std::mem::swap(&mut cx, &mut cy);
                    }
                    plot_ui.add(LineExt::from_vecs(&input.name, cx, cy).color(color).width(1.75));
                }
            }
        }
    }
}

#[cfg(feature = "export-svg")]
impl crate::export::SvgExportable for Histogram {
    fn export_bounds(&self) -> PlotBounds {
        let bars_items = self.clone_to_export_items();
        let mut bounds = PlotBounds::NOTHING;
        for item in &bars_items {
            let b = item.export_bounds();
            if b.is_valid() {
                bounds.merge(&b);
            }
        }
        bounds
    }

    fn legend_entry(&self) -> Option<(String, Color32)> {
        self.series.first().map(|s| {
            (
                s.name.clone(),
                s.color.unwrap_or(PALETTE_MATLAB[0]),
            )
        })
    }

    fn export_svg(
        &self,
        ctx: &crate::export::SvgExportContext<'_>,
        canvas: &mut crate::export::SvgCanvas,
    ) {
        for item in self.clone_to_export_items() {
            item.export_svg(ctx, canvas);
        }
    }
}

impl Histogram {
    #[cfg(feature = "export-svg")]
    fn clone_to_export_items(&self) -> Vec<Box<dyn crate::export::SvgExportable>> {
        let mut out: Vec<Box<dyn crate::export::SvgExportable>> = Vec::new();
        if self.series.is_empty() {
            return out;
        }
        let shared_edges = if self.series.len() > 1 && !matches!(self.bin_rule, BinRule::ExplicitEdges(_)) {
            let mut combined = Vec::new();
            for s in &self.series {
                combined.extend_from_slice(&s.values);
            }
            compute_histogram(
                &combined,
                None,
                &self.bin_rule,
                self.norm,
                false,
                self.log_bins,
                self.max_bins,
            )
            .edges
        } else {
            Vec::new()
        };
        let rule = if shared_edges.len() >= 2 {
            BinRule::ExplicitEdges(shared_edges)
        } else {
            self.bin_rule.clone()
        };
        let results: Vec<_> = self
            .series
            .iter()
            .map(|s| {
                compute_histogram(
                    &s.values,
                    s.weights.as_deref(),
                    &rule,
                    self.norm,
                    self.cumulative,
                    self.log_bins,
                    self.max_bins,
                )
            })
            .collect();
        let nb = results.first().map_or(0, |r| r.heights.len());
        if nb == 0 {
            return out;
        }
        let edges = &results[0].edges;
        let k_series = results.len();
        let mut stack_base = vec![0.0_f64; nb];
        let bin_totals: Vec<f64> = if matches!(self.multiple, HistMultiple::Fill) {
            (0..nb)
                .map(|b| {
                    results
                        .iter()
                        .map(|r| r.heights.get(b).copied().unwrap_or(0.0).max(0.0))
                        .sum::<f64>()
                })
                .collect()
        } else {
            Vec::new()
        };

        for (si, (input, res)) in self.series.iter().zip(results.iter()).enumerate() {
            let color = input
                .color
                .unwrap_or(PALETTE_MATLAB[si % PALETTE_MATLAB.len()]);
            let fill = color.linear_multiply(self.fill_alpha);
            match self.element {
                HistElement::Bars => {
                    let mut bars = Vec::with_capacity(nb);
                    for b in 0..nb {
                        let width = edges[b + 1] - edges[b];
                        let raw_h = res.heights.get(b).copied().unwrap_or(0.0);
                        let h = match self.multiple {
                            HistMultiple::Fill => {
                                let t = bin_totals[b];
                                if t > 0.0 { raw_h.max(0.0) / t } else { 0.0 }
                            }
                            _ => raw_h,
                        };
                        let (arg, bar_w, base) = match self.multiple {
                            HistMultiple::Dodge if k_series > 1 => {
                                let sub_w = width / k_series as f64;
                                let arg = edges[b] + (si as f64 + 0.5) * sub_w;
                                (arg, sub_w * 0.92, 0.0)
                            }
                            HistMultiple::Stack | HistMultiple::Fill => {
                                let arg = 0.5 * (edges[b] + edges[b + 1]);
                                let b0 = stack_base[b];
                                stack_base[b] += h;
                                (arg, width, b0)
                            }
                            _ => (0.5 * (edges[b] + edges[b + 1]), width, 0.0),
                        };
                        let mut bar = Bar::new(arg, h)
                            .width(bar_w)
                            .base_offset(base)
                            .fill(fill)
                            .stroke(Stroke::new(1.0, color));
                        bar = match self.orientation {
                            Orientation::Vertical => bar.vertical(),
                            Orientation::Horizontal => bar.horizontal(),
                        };
                        bars.push(bar);
                    }
                    out.push(Box::new(BarChart::new(&input.name, bars).color(color)));
                }
                HistElement::Step => {
                    let mut ys = Vec::with_capacity(nb + 1);
                    for b in 0..nb {
                        let raw_h = res.heights.get(b).copied().unwrap_or(0.0);
                        let h = match self.multiple {
                            HistMultiple::Fill => {
                                let t = bin_totals[b];
                                if t > 0.0 { raw_h.max(0.0) / t } else { 0.0 }
                            }
                            HistMultiple::Stack => {
                                stack_base[b] += raw_h;
                                stack_base[b]
                            }
                            _ => raw_h,
                        };
                        ys.push(h);
                    }
                    ys.push(0.0);
                    let mut step_x = edges.clone();
                    let mut step_y = ys;
                    if matches!(self.orientation, Orientation::Horizontal) {
                        std::mem::swap(&mut step_x, &mut step_y);
                    }
                    out.push(Box::new(
                        StepLine::new(&input.name, SeriesBuffer::from_vecs(step_x, step_y))
                            .step_where(StepWhere::Post)
                            .color(color)
                            .width(1.75)
                            .fill_to(0.0)
                            .fill_alpha(self.fill_alpha * 0.4),
                    ));
                }
                HistElement::Poly => {
                    let mut cx: Vec<f64> = (0..nb).map(|b| 0.5 * (edges[b] + edges[b + 1])).collect();
                    let mut cy: Vec<f64> = res.heights.clone();
                    if matches!(self.orientation, Orientation::Horizontal) {
                        std::mem::swap(&mut cx, &mut cy);
                    }
                    out.push(Box::new(LineExt::from_vecs(&input.name, cx, cy).color(color).width(1.75)));
                }
            }
        }
        out
    }
}

/// 1D Kernel Density Estimate plot (`sns.kdeplot`, `Makie.density`, `geom_density`).
pub struct KdePlot {
    name: String,
    values: Arc<[f64]>,
    weights: Option<Arc<[f64]>>,
    kernel: KdeKernel,
    bw_rule: BandwidthRule,
    bw_adjust: f64,
    cut: f64,
    clip: Option<(f64, f64)>,
    cumulative: bool,
    grid_size: usize,
    fill: bool,
    fill_alpha: f32,
    color: Color32,
    width: f32,
    orientation: Orientation,
}

impl KdePlot {
    /// Creates a new [`KdePlot`] over `values`.
    #[must_use]
    pub fn new(name: impl Into<String>, values: Arc<[f64]>) -> Self {
        Self {
            name: name.into(),
            values,
            weights: None,
            kernel: KdeKernel::Gaussian,
            bw_rule: BandwidthRule::Silverman,
            bw_adjust: 1.0,
            cut: 3.0,
            clip: None,
            cumulative: false,
            grid_size: 512,
            fill: true,
            fill_alpha: 0.25,
            color: PALETTE_MATLAB[0],
            width: 1.75,
            orientation: Orientation::Vertical,
        }
    }

    /// Sets sample weights.
    #[must_use]
    pub fn weights(mut self, weights: Arc<[f64]>) -> Self {
        self.weights = Some(weights);
        self
    }

    /// Sets the [`KdeKernel`].
    #[must_use]
    pub const fn kernel(mut self, kernel: KdeKernel) -> Self {
        self.kernel = kernel;
        self
    }

    /// Sets the [`BandwidthRule`].
    #[must_use]
    pub const fn bandwidth(mut self, rule: BandwidthRule) -> Self {
        self.bw_rule = rule;
        self
    }

    /// Multiplies the selected bandwidth by `adjust` (default `1.0`).
    #[must_use]
    pub const fn bw_adjust(mut self, adjust: f64) -> Self {
        self.bw_adjust = adjust;
        self
    }

    /// Sets domain clipping bounds `(lo, hi)` with boundary reflection.
    #[must_use]
    pub const fn clip(mut self, clip: (f64, f64)) -> Self {
        self.clip = Some(clip);
        self
    }

    /// Enables cumulative density mode.
    #[must_use]
    pub const fn cumulative(mut self, cumulative: bool) -> Self {
        self.cumulative = cumulative;
        self
    }

    /// Enables or disables shaded fill under the KDE curve.
    #[must_use]
    pub const fn fill(mut self, fill: bool) -> Self {
        self.fill = fill;
        self
    }

    /// Sets fill alpha in `[0.0, 1.0]`.
    #[must_use]
    pub const fn fill_alpha(mut self, alpha: f32) -> Self {
        self.fill_alpha = alpha.clamp(0.0, 1.0);
        self
    }

    /// Sets curve color.
    #[must_use]
    pub fn color(mut self, color: impl Into<Color32>) -> Self {
        self.color = color.into();
        self
    }

    /// Sets line width.
    #[must_use]
    pub const fn width(mut self, width: f32) -> Self {
        self.width = width;
        self
    }

    /// Sets vertical or horizontal orientation.
    #[must_use]
    pub const fn orientation(mut self, orientation: Orientation) -> Self {
        self.orientation = orientation;
        self
    }

    /// Evaluates the KDE and adds it to `plot_ui`.
    pub fn add_to(self, plot_ui: &mut PlotUi<'_>) {
        let res = compute_kde_1d(
            &self.values,
            self.weights.as_deref(),
            self.kernel,
            self.bw_rule,
            self.bw_adjust,
            self.cut,
            self.clip,
            self.cumulative,
            self.grid_size,
        );
        if res.x.is_empty() {
            return;
        }
        let xs: Arc<[f64]> = Arc::from(res.x);
        let ys: Arc<[f64]> = Arc::from(res.density);
        let zeros: Arc<[f64]> = Arc::from(vec![0.0_f64; xs.len()]);

        if self.fill {
            plot_ui.add(
                FilledAreaExt::new(format!("{} (fill)", self.name), Arc::clone(&xs), zeros, Arc::clone(&ys))
                    .orientation(self.orientation)
                    .fill_color(self.color.linear_multiply(self.fill_alpha))
                    .id(("kde_fill", &self.name)),
            );
        }

        let buf = match self.orientation {
            Orientation::Vertical => SeriesBuffer::from_arcs(xs, ys),
            Orientation::Horizontal => SeriesBuffer::from_arcs(ys, xs),
        };
        plot_ui.add(
            LineExt::new(self.name.clone(), buf)
                .color(self.color)
                .width(self.width)
                .id(("kde_line", &self.name)),
        );
    }
}

/// Ridgeline / Joy plot stacking offset 1D KDE curves back-to-front (`ggridges::geom_density_ridges`).
pub struct RidgelinePlot {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    groups: Vec<(String, Vec<f64>, Vec<f64>, Color32)>,
    raw_groups: Vec<(String, Arc<[f64]>, Color32)>,
    overlap: f64,
    fill_alpha: f32,
    bw_adjust: f64,
    bounds: PlotBounds,
}

impl RidgelinePlot {
    /// Creates an empty [`RidgelinePlot`].
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            groups: Vec::new(),
            raw_groups: Vec::new(),
            overlap: 0.65,
            fill_alpha: 0.78,
            bw_adjust: 1.0,
            bounds: PlotBounds::NOTHING,
        }
    }

    /// Appends a ridge group `(label, values, color)`.
    #[must_use]
    pub fn group(mut self, label: impl Into<String>, values: Arc<[f64]>, color: Color32) -> Self {
        self.raw_groups.push((label.into(), values, color));
        self.rebuild();
        self
    }

    /// Sets vertical overlap fraction between adjacent ridges (default `0.65`).
    #[must_use]
    pub fn overlap(mut self, overlap: f64) -> Self {
        self.overlap = overlap.clamp(0.0, 0.95);
        self.rebuild();
        self
    }

    /// Sets fill opacity.
    #[must_use]
    pub const fn fill_alpha(mut self, alpha: f32) -> Self {
        self.fill_alpha = alpha.clamp(0.05, 1.0);
        self
    }

    /// Sets KDE bandwidth multiplier.
    #[must_use]
    pub fn bw_adjust(mut self, adjust: f64) -> Self {
        self.bw_adjust = adjust;
        self.rebuild();
        self
    }

    /// Sets an explicit [`ItemId`].
    #[must_use]
    pub fn id(mut self, id: impl Hash) -> Self {
        self.id = ItemId::new(id);
        self
    }

    fn rebuild(&mut self) {
        self.groups.clear();
        let mut max_d = 0.0_f64;
        let kdes: Vec<_> = self
            .raw_groups
            .iter()
            .map(|(lbl, vals, col)| {
                let r = compute_kde_1d(
                    vals,
                    None,
                    KdeKernel::Gaussian,
                    BandwidthRule::Silverman,
                    self.bw_adjust,
                    3.0,
                    None,
                    false,
                    256,
                );
                for &d in &r.density {
                    max_d = max_d.max(d);
                }
                (lbl.clone(), r, *col)
            })
            .collect();

        let step = 1.0 - self.overlap;
        let inv_peak = if max_d > 0.0 { 1.0 / max_d } else { 1.0 };
        let mut b = PlotBounds::NOTHING;

        for (idx, (lbl, r, col)) in kdes.into_iter().enumerate() {
            if r.x.is_empty() {
                continue;
            }
            let base_y = idx as f64 * step;
            let scaled_y: Vec<f64> = r.density.iter().map(|&d| base_y + d * inv_peak).collect();
            for (&xv, &yv) in r.x.iter().zip(&scaled_y) {
                b.extend_with(&PlotPoint::new(xv, base_y));
                b.extend_with(&PlotPoint::new(xv, yv));
            }
            self.groups.push((lbl, r.x, scaled_y, col));
        }
        self.bounds = b;
    }
}

impl PlotItem for RidgelinePlot {
    fn shapes(&self, _ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        let step = 1.0 - self.overlap;
        // Draw top-most ridge first so foreground ridges occlude background ridges cleanly.
        for (idx, (_lbl, xs, ys, col)) in self.groups.iter().enumerate().rev() {
            let base_y = idx as f64 * step;
            let n = xs.len();
            if n < 2 {
                continue;
            }
            let fill = col.linear_multiply(self.fill_alpha);
            let mut mesh = Mesh::default();
            mesh.reserve_vertices(n * 2);
            mesh.reserve_triangles((n - 1) * 2);
            let mut outline = Vec::with_capacity(n);

            for i in 0..n {
                let top = transform.position_from_point(&PlotPoint::new(xs[i], ys[i]));
                let bot = transform.position_from_point(&PlotPoint::new(xs[i], base_y));
                mesh.colored_vertex(top, fill);
                mesh.colored_vertex(bot, fill);
                outline.push(top);
            }
            for i in 0..(n - 1) as u32 {
                let v = i * 2;
                mesh.add_triangle(v, v + 1, v + 2);
                mesh.add_triangle(v + 1, v + 3, v + 2);
            }
            shapes.push(Shape::Mesh(Arc::new(mesh)));
            shapes.push(Shape::line(outline, Stroke::new(1.5, *col)));
        }
    }

    fn initialize(&mut self, _x_range: RangeInclusive<f64>) {}
    fn color(&self) -> Color32 {
        self.groups.first().map_or(PALETTE_MATLAB[0], |g| g.3)
    }
    fn highlight(&mut self) {
        self.highlight = true;
    }
    fn highlighted(&self) -> bool {
        self.highlight
    }
    fn id(&self) -> ItemId {
        self.id
    }
    fn allow_hover(&self) -> bool {
        false
    }
    fn geometry(&self) -> PlotGeometry<'_> {
        PlotGeometry::None
    }
    fn bounds(&self) -> PlotBounds {
        self.bounds
    }
    fn base(&self) -> &PlotItemBase {
        &self.base
    }
    fn base_mut(&mut self) -> &mut PlotItemBase {
        &mut self.base
    }
}

/// 2D rectangular histogram rendered via GPU-cached [`HeatmapExt`] (`plt.hist2d`, `MATLAB.histogram2`).
#[cfg(feature = "colormaps")]
pub struct Histogram2D {
    name: String,
    x: Arc<[f64]>,
    y: Arc<[f64]>,
    c: Option<Arc<[f64]>>,
    bins: (usize, usize),
    stat: BinStat,
    colormap: Colormap,
    norm: Option<ColorNorm>,
}

#[cfg(feature = "colormaps")]
impl Histogram2D {
    /// Creates a [`Histogram2D`] over `(x, y)` coordinates.
    #[must_use]
    pub fn new(name: impl Into<String>, x: Arc<[f64]>, y: Arc<[f64]>) -> Self {
        Self {
            name: name.into(),
            x,
            y,
            c: None,
            bins: (32, 32),
            stat: BinStat::Count,
            colormap: Colormap::Viridis,
            norm: None,
        }
    }

    /// Sets auxiliary value column `c` for `Sum` / `Mean` / `Median` bin aggregation.
    #[must_use]
    pub fn values(mut self, c: Arc<[f64]>) -> Self {
        self.c = Some(c);
        self
    }

    /// Sets bin count `(nx, ny)` (default `(32, 32)`).
    #[must_use]
    pub const fn bins(mut self, bins: (usize, usize)) -> Self {
        self.bins = bins;
        self
    }

    /// Sets bin reduction [`BinStat`].
    #[must_use]
    pub const fn stat(mut self, stat: BinStat) -> Self {
        self.stat = stat;
        self
    }

    /// Sets [`Colormap`].
    #[must_use]
    pub const fn colormap(mut self, colormap: Colormap) -> Self {
        self.colormap = colormap;
        self
    }

    /// Sets explicit [`ColorNorm`].
    #[must_use]
    pub fn norm(mut self, norm: ColorNorm) -> Self {
        self.norm = Some(norm);
        self
    }

    /// Builds the underlying [`HeatmapExt`] item.
    #[must_use]
    pub fn into_heatmap(self) -> HeatmapExt {
        let res = compute_hist2d(&self.x, &self.y, self.c.as_deref(), self.bins, self.stat);
        let grid = GridBuffer::from_vec(res.values, res.nx);
        let mut hm = HeatmapExt::new(self.name, grid)
            .colormap(self.colormap)
            .annotations(AnnotMode::Never);
        if let (Some(&x0), Some(&x1), Some(&y0), Some(&y1)) = (
            res.x_edges.first(),
            res.x_edges.last(),
            res.y_edges.first(),
            res.y_edges.last(),
        ) {
            hm = hm.extent(x0, x1, y0, y1);
        }
        if let Some(norm) = self.norm {
            hm = hm.norm(norm);
        }
        hm
    }

    /// Computes the 2D histogram and adds it to `plot_ui`.
    pub fn add_to(self, plot_ui: &mut PlotUi<'_>) {
        plot_ui.add(self.into_heatmap());
    }
}

/// Hexagonal 2D binned density plot rendered in a single batched [`Mesh`] (`plt.hexbin`, `Makie.hexbin`).
#[cfg(feature = "colormaps")]
pub struct Hexbin {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    result: HexbinResult,
    colormap: Colormap,
    norm: ColorNorm,
    edge_stroke: Option<Stroke>,
}

#[cfg(feature = "colormaps")]
impl Hexbin {
    /// Computes and creates a [`Hexbin`] plot item.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        x: &[f64],
        y: &[f64],
        grid_size: (usize, usize),
    ) -> Self {
        Self::with_options(name, x, y, None, grid_size, BinStat::Count, 1)
    }

    /// Creates a [`Hexbin`] with custom value reduction `c`, [`BinStat`], and minimum cell count.
    #[must_use]
    pub fn with_options(
        name: impl Into<String>,
        x: &[f64],
        y: &[f64],
        c: Option<&[f64]>,
        grid_size: (usize, usize),
        stat: BinStat,
        min_cnt: u32,
    ) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        let result = compute_hexbin(x, y, c, grid_size, stat, min_cnt);
        let (mut vmin, mut vmax) = (f64::INFINITY, f64::NEG_INFINITY);
        for cell in &result.cells {
            if cell.value.is_finite() {
                vmin = vmin.min(cell.value);
                vmax = vmax.max(cell.value);
            }
        }
        let norm = if vmin.is_finite() && vmax > vmin {
            ColorNorm::Linear { vmin, vmax }
        } else if vmin.is_finite() {
            ColorNorm::Linear {
                vmin: vmin - 0.5,
                vmax: vmin + 0.5,
            }
        } else {
            ColorNorm::Linear { vmin: 0.0, vmax: 1.0 }
        };
        Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            result,
            colormap: Colormap::Viridis,
            norm,
            edge_stroke: None,
        }
    }

    /// Sets [`Colormap`].
    #[must_use]
    pub const fn colormap(mut self, colormap: Colormap) -> Self {
        self.colormap = colormap;
        self
    }

    /// Sets [`ColorNorm`].
    #[must_use]
    pub fn norm(mut self, norm: ColorNorm) -> Self {
        self.norm = norm;
        self
    }

    /// Draws hexagon borders with `stroke`.
    #[must_use]
    pub fn edge_stroke(mut self, stroke: impl Into<Stroke>) -> Self {
        self.edge_stroke = Some(stroke.into());
        self
    }

    /// Sets an explicit [`ItemId`].
    #[must_use]
    pub fn id(mut self, id: impl Hash) -> Self {
        self.id = ItemId::new(id);
        self
    }

    /// Builds a matching [`Colorbar`].
    #[must_use]
    pub fn colorbar(&self) -> Colorbar {
        Colorbar::with_norm(self.colormap, self.norm.clone())
    }
}

#[cfg(feature = "colormaps")]
impl PlotItem for Hexbin {
    fn shapes(&self, ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        if self.result.cells.is_empty() {
            return;
        }
        let clip = ui.clip_rect();
        let (rx, ry) = (self.result.rx, self.result.ry);
        // Pointy-top hex offsets matching dual-lattice spacing (sx = sqrt(3)*rx, sy = 1.5*ry).
        let offsets = [
            [0.0, ry],
            [0.5 * 3_f64.sqrt() * rx, 0.5 * ry],
            [0.5 * 3_f64.sqrt() * rx, -0.5 * ry],
            [0.0, -ry],
            [-0.5 * 3_f64.sqrt() * rx, -0.5 * ry],
            [-0.5 * 3_f64.sqrt() * rx, 0.5 * ry],
        ];

        let mut mesh = Mesh::default();
        let lut = self.colormap.lut(256);

        for cell in &self.result.cells {
            let Some(t) = self.norm.normalize(cell.value) else {
                continue;
            };
            let color = lut[(t * 255.0).round() as usize];
            let center = transform.position_from_point(&PlotPoint::new(cell.cx, cell.cy));
            let mut corners = [egui::Pos2::ZERO; 6];
            let mut cell_rect = egui::Rect::NOTHING;
            for (k, &[ox, oy]) in offsets.iter().enumerate() {
                let p = transform.position_from_point(&PlotPoint::new(cell.cx + ox, cell.cy + oy));
                corners[k] = p;
                cell_rect.extend_with(p);
            }
            if !clip.intersects(cell_rect) {
                continue;
            }
            let base = mesh.vertices.len() as u32;
            mesh.colored_vertex(center, color);
            for &p in &corners {
                mesh.colored_vertex(p, color);
            }
            for k in 0..6_u32 {
                let next = if k == 5 { 1 } else { k + 2 };
                mesh.add_triangle(base, base + 1 + k, base + next);
            }
            if let Some(stroke) = self.edge_stroke {
                let mut ring = corners.to_vec();
                ring.push(corners[0]);
                shapes.push(Shape::line(ring, stroke));
            }
        }
        if !mesh.vertices.is_empty() {
            shapes.push(Shape::Mesh(Arc::new(mesh)));
        }
    }

    fn initialize(&mut self, _x_range: RangeInclusive<f64>) {}
    fn color(&self) -> Color32 {
        self.colormap.sample(0.6)
    }
    fn highlight(&mut self) {
        self.highlight = true;
    }
    fn highlighted(&self) -> bool {
        self.highlight
    }
    fn id(&self) -> ItemId {
        self.id
    }
    fn allow_hover(&self) -> bool {
        false
    }
    fn geometry(&self) -> PlotGeometry<'_> {
        PlotGeometry::None
    }
    fn bounds(&self) -> PlotBounds {
        self.result
            .bounds
            .map_or(PlotBounds::NOTHING, |[x0, x1, y0, y1]| {
                PlotBounds::from_min_max([x0, y0], [x1, y1])
            })
    }
    fn base(&self) -> &PlotItemBase {
        &self.base
    }
    fn base_mut(&mut self) -> &mut PlotItemBase {
        &mut self.base
    }
}

/// 2D Kernel Density Estimate rendered via GPU texture (`sns.kdeplot(x, y, fill=True)`).
#[cfg(feature = "colormaps")]
pub struct Kde2D {
    name: String,
    x: Arc<[f64]>,
    y: Arc<[f64]>,
    grid_size: (usize, usize),
    bw_adjust: f64,
    cut: f64,
    hdr_mass_levels: Option<Vec<f64>>,
    colormap: Colormap,
}

#[cfg(feature = "colormaps")]
impl Kde2D {
    /// Creates a [`Kde2D`] over `(x, y)`.
    #[must_use]
    pub fn new(name: impl Into<String>, x: Arc<[f64]>, y: Arc<[f64]>) -> Self {
        Self {
            name: name.into(),
            x,
            y,
            grid_size: (96, 96),
            bw_adjust: 1.0,
            cut: 2.5,
            hdr_mass_levels: None,
            colormap: Colormap::Magma,
        }
    }

    /// Sets 2D evaluation grid resolution `(nx, ny)` (default `(96, 96)`).
    #[must_use]
    pub const fn grid_size(mut self, size: (usize, usize)) -> Self {
        self.grid_size = size;
        self
    }

    /// Sets bandwidth multiplier.
    #[must_use]
    pub const fn bw_adjust(mut self, adjust: f64) -> Self {
        self.bw_adjust = adjust;
        self
    }

    /// Enables discrete HDR probability-mass bands (e.g. `[0.25, 0.5, 0.75, 0.9]`).
    #[must_use]
    pub fn hdr_levels(mut self, levels: Vec<f64>) -> Self {
        self.hdr_mass_levels = Some(levels);
        self
    }

    /// Sets [`Colormap`].
    #[must_use]
    pub const fn colormap(mut self, colormap: Colormap) -> Self {
        self.colormap = colormap;
        self
    }

    /// Evaluates the 2D KDE and adds it to `plot_ui`.
    pub fn add_to(self, plot_ui: &mut PlotUi<'_>) {
        let res = compute_kde_2d(&self.x, &self.y, self.grid_size, self.bw_adjust, self.cut);
        if res.nx == 0 || res.ny == 0 {
            return;
        }
        let max_d = res.density.iter().copied().fold(0.0_f64, f64::max);
        let norm = if let Some(levels) = &self.hdr_mass_levels {
            let mut edges = hdr_thresholds(&res.density, levels);
            if !edges.is_empty() {
                edges.push(max_d.max(edges[edges.len() - 1] + 1e-12));
                ColorNorm::Boundary { edges }
            } else {
                ColorNorm::Linear {
                    vmin: 0.0,
                    vmax: max_d.max(1e-12),
                }
            }
        } else {
            ColorNorm::Linear {
                vmin: 0.0,
                vmax: max_d.max(1e-12),
            }
        };
        let grid = GridBuffer::from_vec(res.density, res.nx);
        let mut hm = HeatmapExt::new(self.name, grid)
            .colormap(self.colormap)
            .norm(norm)
            .interpolation(egui::TextureOptions::LINEAR)
            .annotations(AnnotMode::Never);
        if let (Some(&x0), Some(&x1), Some(&y0), Some(&y1)) =
            (res.x.first(), res.x.last(), res.y.first(), res.y.last())
        {
            hm = hm.extent(x0, x1, y0, y1);
        }
        plot_ui.add(hm);
    }
}

/// Empirical Cumulative Distribution Function plot (`sns.ecdfplot`, `Makie.ecdfplot`).
pub struct EcdfPlot {
    name: String,
    values: Arc<[f64]>,
    weights: Option<Arc<[f64]>>,
    stat: EcdfStat,
    complementary: bool,
    dkw_alpha: Option<f64>,
    color: Color32,
    width: f32,
}

impl EcdfPlot {
    /// Creates an [`EcdfPlot`] from `values`.
    #[must_use]
    pub fn new(name: impl Into<String>, values: Arc<[f64]>) -> Self {
        Self {
            name: name.into(),
            values,
            weights: None,
            stat: EcdfStat::Proportion,
            complementary: false,
            dkw_alpha: None,
            color: PALETTE_MATLAB[0],
            width: 1.75,
        }
    }

    /// Sets sample weights.
    #[must_use]
    pub fn weights(mut self, weights: Arc<[f64]>) -> Self {
        self.weights = Some(weights);
        self
    }

    /// Sets [`EcdfStat`] (`Proportion`, `Percent`, `Count`).
    #[must_use]
    pub const fn stat(mut self, stat: EcdfStat) -> Self {
        self.stat = stat;
        self
    }

    /// Plots `1 - ECDF(x)` when `true`.
    #[must_use]
    pub const fn complementary(mut self, comp: bool) -> Self {
        self.complementary = comp;
        self
    }

    /// Enables simultaneous Dvoretzky-Kiefer-Wolfowitz confidence band at significance `alpha` (e.g. `0.05`).
    #[must_use]
    pub const fn dkw_alpha(mut self, alpha: f64) -> Self {
        self.dkw_alpha = Some(alpha);
        self
    }

    /// Sets curve color.
    #[must_use]
    pub fn color(mut self, color: impl Into<Color32>) -> Self {
        self.color = color.into();
        self
    }

    /// Computes the ECDF and adds it to `plot_ui`.
    pub fn add_to(self, plot_ui: &mut PlotUi<'_>) {
        let res = compute_ecdf(
            &self.values,
            self.weights.as_deref(),
            self.stat,
            self.complementary,
            self.dkw_alpha,
        );
        if res.x.is_empty() {
            return;
        }
        let xs: Arc<[f64]> = Arc::from(res.x);
        let ys: Arc<[f64]> = Arc::from(res.y);

        if let (Some(lo), Some(hi)) = (res.ci_low, res.ci_high) {
            plot_ui.add(
                FilledAreaExt::new(
                    format!("{} (DKW CI)", self.name),
                    Arc::clone(&xs),
                    Arc::from(lo),
                    Arc::from(hi),
                )
                .fill_color(self.color.linear_multiply(0.2))
                .id(("ecdf_ci", &self.name)),
            );
        }

        plot_ui.add(
            StepLine::new(self.name.clone(), SeriesBuffer::from_arcs(xs, ys))
                .step_where(StepWhere::Post)
                .color(self.color)
                .width(self.width)
                .id(("ecdf_line", &self.name)),
        );
    }
}

/// Kaplan-Meier survival curve with Greenwood CI band and censoring ticks (`survminer::ggsurvplot`).
pub struct SurvivalPlot {
    name: String,
    times: Arc<[f64]>,
    events: Arc<[bool]>,
    ci_z: f64,
    show_ci: bool,
    show_censors: bool,
    color: Color32,
}

impl SurvivalPlot {
    /// Creates a [`SurvivalPlot`] from follow-up `times` and boolean `events` (`true` = event, `false` = censored).
    #[must_use]
    pub fn new(name: impl Into<String>, times: Arc<[f64]>, events: Arc<[bool]>) -> Self {
        Self {
            name: name.into(),
            times,
            events,
            ci_z: 1.96,
            show_ci: true,
            show_censors: true,
            color: PALETTE_MATLAB[0],
        }
    }

    /// Toggles the Greenwood confidence band (default `true`).
    #[must_use]
    pub const fn show_ci(mut self, show: bool) -> Self {
        self.show_ci = show;
        self
    }

    /// Toggles censoring `+` markers (default `true`).
    #[must_use]
    pub const fn show_censors(mut self, show: bool) -> Self {
        self.show_censors = show;
        self
    }

    /// Sets survival curve color.
    #[must_use]
    pub fn color(mut self, color: impl Into<Color32>) -> Self {
        self.color = color.into();
        self
    }

    /// Computes Kaplan-Meier survival and adds step curve, CI band, and censor ticks to `plot_ui`.
    pub fn add_to(self, plot_ui: &mut PlotUi<'_>) {
        let km = compute_kaplan_meier(&self.times, &self.events, self.ci_z);
        if km.times.is_empty() {
            return;
        }
        let tx: Arc<[f64]> = Arc::from(km.times);
        let surv: Arc<[f64]> = Arc::from(km.survival);

        if self.show_ci {
            // Expand step vertices for crisp step-aligned CI band.
            let mut bx = Vec::with_capacity(tx.len() * 2);
            let mut blo = Vec::with_capacity(tx.len() * 2);
            let mut bhi = Vec::with_capacity(tx.len() * 2);
            for i in 0..tx.len() {
                if i > 0 {
                    bx.push(tx[i]);
                    blo.push(km.ci_low[i - 1]);
                    bhi.push(km.ci_high[i - 1]);
                }
                bx.push(tx[i]);
                blo.push(km.ci_low[i]);
                bhi.push(km.ci_high[i]);
            }
            plot_ui.add(
                FilledAreaExt::from_vecs(format!("{} (CI)", self.name), bx, blo, bhi)
                    .fill_color(self.color.linear_multiply(0.18))
                    .id(("km_ci", &self.name)),
            );
        }

        plot_ui.add(
            StepLine::new(self.name.clone(), SeriesBuffer::from_arcs(tx, surv))
                .step_where(StepWhere::Post)
                .color(self.color)
                .width(1.75)
                .id(("km_line", &self.name)),
        );

        if self.show_censors && !km.censored_times.is_empty() {
            plot_ui.add(
                PointsExt::from_vecs(
                    format!("{} (censored)", self.name),
                    km.censored_times,
                    km.censored_survival,
                )
                .shape(egui_plot::MarkerShape::Plus)
                .filled(false)
                .radius(4.0)
                .color(self.color)
                .id(("km_cens", &self.name)),
            );
        }
    }
}

/// Quantile-Quantile diagnostic plot (`Makie.qqplot`, `StatsPlots.qqplot`, `geom_qq`).
pub struct QqPlot {
    name: String,
    sample: Arc<[f64]>,
    dist: QqDistribution,
    line_fit: QqLineFit,
    ci_level: Option<f64>,
    color: Color32,
}

impl QqPlot {
    /// Creates a [`QqPlot`] comparing `sample` against [`QqDistribution::Normal`].
    #[must_use]
    pub fn new(name: impl Into<String>, sample: Arc<[f64]>) -> Self {
        Self {
            name: name.into(),
            sample,
            dist: QqDistribution::Normal,
            line_fit: QqLineFit::Quartile,
            ci_level: Some(0.95),
            color: PALETTE_MATLAB[0],
        }
    }

    /// Sets the target [`QqDistribution`].
    #[must_use]
    pub fn distribution(mut self, dist: QqDistribution) -> Self {
        self.dist = dist;
        self
    }

    /// Sets [`QqLineFit`] (`Quartile`, `LeastSquares`, `Identity`, `None`).
    #[must_use]
    pub const fn line_fit(mut self, fit: QqLineFit) -> Self {
        self.line_fit = fit;
        self
    }

    /// Sets pointwise confidence envelope level (`None` disables envelope).
    #[must_use]
    pub const fn ci_level(mut self, level: Option<f64>) -> Self {
        self.ci_level = level;
        self
    }

    /// Sets marker and line color.
    #[must_use]
    pub fn color(mut self, color: impl Into<Color32>) -> Self {
        self.color = color.into();
        self
    }

    /// Evaluates quantiles and adds points, reference line, and optional CI envelope to `plot_ui`.
    pub fn add_to(self, plot_ui: &mut PlotUi<'_>) {
        let res = compute_qq(&self.sample, &self.dist, self.line_fit, self.ci_level);
        if res.theoretical.is_empty() {
            return;
        }
        let tx: Arc<[f64]> = Arc::from(res.theoretical);
        let sy: Arc<[f64]> = Arc::from(res.sample);

        if let (Some(lo), Some(hi)) = (res.ci_low, res.ci_high) {
            plot_ui.add(
                FilledAreaExt::new(
                    format!("{} (CI)", self.name),
                    Arc::clone(&tx),
                    Arc::from(lo),
                    Arc::from(hi),
                )
                .fill_color(self.color.linear_multiply(0.15))
                .id(("qq_ci", &self.name)),
            );
        }
        if let Some((slope, intercept)) = res.slope_intercept {
            plot_ui.add(
                AbLine::new(format!("{} (ref)", self.name), slope, intercept)
                    .color(Color32::from_rgb(200, 70, 70))
                    .id(("qq_ref", &self.name)),
            );
        }
        plot_ui.add(
            PointsExt::new(self.name.clone(), SeriesBuffer::from_arcs(tx, sy))
                .color(self.color)
                .radius(2.8)
                .id(("qq_pts", &self.name)),
        );
    }
}
