use core::hash::Hash;
use std::f64::consts::PI;
use std::ops::RangeInclusive;
use std::sync::Arc;

use egui::{Color32, Id, Pos2, Shape, Stroke, Ui, vec2};
#[cfg(feature = "colormaps")]
use egui_plot::PlotUi;
use egui_plot::{
    ClosestElem, Cursor, ItemId, LabelFormatterFn, PlotBounds, PlotConfig, PlotGeometry,
    PlotItem, PlotItemBase, PlotTransform,
};

#[cfg(feature = "colormaps")]
use crate::color::{ColorNorm, Colorbar, Colormap};
use crate::data::SeriesBuffer;
use crate::items::{AbLine, LineExt, PointsExt};
#[cfg(feature = "colormaps")]
use crate::items::{HeatmapExt, PColorMesh};
use crate::plot_ext::PlotExt;
use crate::scales::AxisScale;
#[cfg(feature = "colormaps")]
use crate::signal::{StftConfig, StftResult, compute_stft};
use crate::signal::{BodeData, FreqUnit, compute_bode, eval_transfer_function};

/// STFT Spectrogram item wrapping [`HeatmapExt`] (linear frequency) or [`PColorMesh`] (log frequency).
#[cfg(all(feature = "signal", feature = "colormaps"))]
pub struct Spectrogram {
    name: String,
    stft: StftResult,
    log_freq: bool,
    colormap: Colormap,
    norm: Option<ColorNorm>,
}

#[cfg(all(feature = "signal", feature = "colormaps"))]
impl Spectrogram {
    /// Computes an STFT spectrogram from a 1D signal and builds a [`Spectrogram`].
    #[must_use]
    pub fn new(name: impl Into<String>, signal: &[f64], config: StftConfig) -> Self {
        Self::from_stft(name, compute_stft(signal, &config))
    }

    /// Creates a [`Spectrogram`] from a precomputed [`StftResult`].
    #[must_use]
    pub fn from_stft(name: impl Into<String>, stft: StftResult) -> Self {
        Self {
            name: name.into(),
            stft,
            log_freq: false,
            colormap: Colormap::Inferno,
            norm: None,
        }
    }

    /// Switches vertical frequency display between linear Hz and `log10(Hz)` coordinates (for use with [`PlotExt::y_scale`]).
    #[inline]
    #[must_use]
    pub const fn log_frequency(mut self, log_freq: bool) -> Self {
        self.log_freq = log_freq;
        self
    }

    /// Sets the [`Colormap`] (default `Inferno`).
    #[inline]
    #[must_use]
    pub const fn colormap(mut self, colormap: Colormap) -> Self {
        self.colormap = colormap;
        self
    }

    /// Sets an explicit [`ColorNorm`].
    #[inline]
    #[must_use]
    pub fn norm(mut self, norm: ColorNorm) -> Self {
        self.norm = Some(norm);
        self
    }

    /// Returns the underlying [`StftResult`].
    #[must_use]
    pub fn stft(&self) -> &StftResult {
        &self.stft
    }

    /// Builds a matching [`Colorbar`].
    #[must_use]
    pub fn colorbar(&self) -> Colorbar {
        let norm = self.resolved_norm();
        Colorbar::with_norm(self.colormap, norm)
    }

    fn resolved_norm(&self) -> ColorNorm {
        if let Some(norm) = &self.norm {
            return norm.clone();
        }
        match self.stft.grid.min_max() {
            Some((vmin, vmax)) if vmax > vmin => ColorNorm::Linear { vmin, vmax },
            Some((v, _)) => ColorNorm::Linear {
                vmin: v - 0.5,
                vmax: v + 0.5,
            },
            None => ColorNorm::Linear {
                vmin: -100.0,
                vmax: 0.0,
            },
        }
    }

    /// Adds the spectrogram item onto `plot_ui`.
    pub fn add_to(&self, plot_ui: &mut PlotUi<'_>) {
        if self.stft.grid.is_empty() || self.stft.times.is_empty() || self.stft.freqs.is_empty() {
            return;
        }
        let dt = if self.stft.times.len() > 1 {
            self.stft.times[1] - self.stft.times[0]
        } else {
            1.0
        };
        let t0 = self.stft.times[0] - 0.5 * dt;
        let t1 = *self.stft.times.last().unwrap() + 0.5 * dt;

        if !self.log_freq {
            let df = if self.stft.freqs.len() > 1 {
                self.stft.freqs[1] - self.stft.freqs[0]
            } else {
                1.0
            };
            let f0 = self.stft.freqs[0] - 0.5 * df;
            let f1 = *self.stft.freqs.last().unwrap() + 0.5 * df;
            let mut hm = HeatmapExt::new(&self.name, self.stft.grid.clone())
                .extent(t0, t1, f0, f1)
                .colormap(self.colormap);
            if let Some(norm) = &self.norm {
                hm = hm.norm(norm.clone());
            }
            plot_ui.add(hm);
        } else {
            // Skip 0 Hz bin so all frequency edges are strictly positive on log10(freq).
            let rows = self.stft.grid.rows();
            let cols = self.stft.grid.cols();
            if rows < 2 {
                return;
            }
            let x_edges = centers_to_edges(&self.stft.times, t0, t1);
            let pos_freqs = &self.stft.freqs[1..];
            let f_df = if pos_freqs.len() > 1 {
                pos_freqs[1] - pos_freqs[0]
            } else {
                pos_freqs[0] * 0.5
            };
            let lin_f_edges = centers_to_edges(
                pos_freqs,
                (pos_freqs[0] - 0.5 * f_df).max(pos_freqs[0] * 0.5),
                *pos_freqs.last().unwrap() + 0.5 * f_df,
            );
            let log_y_edges: Vec<f64> = lin_f_edges
                .iter()
                .map(|&f| AxisScale::log10().forward(f.max(1e-12)).unwrap_or(-12.0))
                .collect();
            let trimmed_grid =
                crate::data::GridBuffer::from_vec(self.stft.grid.values()[cols..].to_vec(), cols);
            let mut mesh = PColorMesh::rectilinear(&self.name, x_edges, log_y_edges, trimmed_grid)
                .colormap(self.colormap);
            if let Some(norm) = &self.norm {
                mesh = mesh.norm(norm.clone());
            }
            plot_ui.add(mesh);
        }
    }
}

#[cfg(all(feature = "signal", feature = "colormaps"))]
fn centers_to_edges(centers: &[f64], first_edge: f64, last_edge: f64) -> Vec<f64> {
    let mut edges = Vec::with_capacity(centers.len() + 1);
    edges.push(first_edge);
    for w in centers.windows(2) {
        edges.push(0.5 * (w[0] + w[1]));
    }
    edges.push(last_edge);
    edges
}

/// Composite linked Bode magnitude (dB) + phase (deg) widget with stability margins (`MATLAB.bode`).
pub struct BodePlot {
    id_salt: String,
    name: String,
    data: BodeData,
    freq_unit: FreqUnit,
    show_margins: bool,
    color: Color32,
    stroke_width: f32,
}

impl BodePlot {
    /// Builds a [`BodePlot`] from sampled positive frequencies and complex response values `H(jω)`.
    #[must_use]
    pub fn from_response(
        id_salt: impl Into<String>,
        freqs: &[f64],
        response: &[(f64, f64)],
    ) -> Self {
        let name = id_salt.into();
        let data = compute_bode(freqs, response, true, -120.0);
        Self {
            id_salt: name.clone(),
            name,
            data,
            freq_unit: FreqUnit::RadPerSec,
            show_margins: true,
            color: Color32::from_rgb(0, 114, 189),
            stroke_width: 2.0,
        }
    }

    /// Evaluates a rational continuous transfer function `N(s)/D(s)` over `freqs_rad`.
    #[must_use]
    pub fn from_transfer_function(
        id_salt: impl Into<String>,
        num: &[f64],
        den: &[f64],
        freqs_rad: &[f64],
    ) -> Self {
        let resp = eval_transfer_function(num, den, freqs_rad);
        Self::from_response(id_salt, freqs_rad, &resp)
    }

    /// Creates a [`BodePlot`] from precomputed [`BodeData`].
    #[must_use]
    pub fn from_data(id_salt: impl Into<String>, data: BodeData) -> Self {
        let name = id_salt.into();
        Self {
            id_salt: name.clone(),
            name,
            data,
            freq_unit: FreqUnit::RadPerSec,
            show_margins: true,
            color: Color32::from_rgb(0, 114, 189),
            stroke_width: 2.0,
        }
    }

    /// Sets displayed frequency unit label (`RadPerSec` or `Hz`).
    #[inline]
    #[must_use]
    pub const fn freq_unit(mut self, unit: FreqUnit) -> Self {
        self.freq_unit = unit;
        self
    }

    /// Shows or hides gain/phase margin markers and reference lines.
    #[inline]
    #[must_use]
    pub const fn show_margins(mut self, show: bool) -> Self {
        self.show_margins = show;
        self
    }

    /// Sets curve color.
    #[inline]
    #[must_use]
    pub const fn color(mut self, color: Color32) -> Self {
        self.color = color;
        self
    }

    /// Sets curve stroke width.
    #[inline]
    #[must_use]
    pub fn stroke_width(mut self, width: f32) -> Self {
        self.stroke_width = width.max(0.5);
        self
    }

    /// Returns computed magnitude, phase, and extracted stability margins.
    #[must_use]
    pub fn data(&self) -> &BodeData {
        &self.data
    }

    /// Displays the linked top Magnitude (dB) and bottom Phase (deg) panels in `ui`.
    pub fn show(&self, ui: &mut Ui) {
        if self.data.freqs.is_empty() {
            return;
        }
        let log_x: Vec<f64> = self
            .data
            .freqs
            .iter()
            .map(|&f| AxisScale::log10().forward(f).unwrap_or(f64::NAN))
            .collect();
        let x_buf = Arc::<[f64]>::from(log_x);
        let mag_buf = Arc::<[f64]>::from(self.data.mag_db.clone());
        let phase_buf = Arc::<[f64]>::from(self.data.phase_deg.clone());

        let mag_series = SeriesBuffer::from_arcs(Arc::clone(&x_buf), mag_buf);
        let phase_series = SeriesBuffer::from_arcs(Arc::clone(&x_buf), phase_buf);

        let link_x = Id::unique((&self.id_salt, "bode_link_x"));
        let total_h = ui.available_height().clamp(260.0, 680.0);
        let each_h = ((total_h - 12.0) * 0.5).max(110.0);
        let avail_w = ui.available_width().max(180.0);
        let x_label = match self.freq_unit {
            FreqUnit::Hz => "Frequency (Hz)",
            FreqUnit::RadPerSec => "Frequency (rad/s)",
        };

        let ref_color = Color32::from_rgba_unmultiplied(150, 150, 150, 140);
        let margin_color = Color32::from_rgb(217, 83, 25);

        ui.vertical(|ui| {
            PlotExt::new((&self.id_salt, "mag_plot"))
                .x_scale(AxisScale::log10())
                .y_label("Magnitude (dB)")
                .configure(|p| {
                    p.width(avail_w)
                        .height(each_h)
                        .link_axis(link_x, [true, false])
                        .link_cursor(link_x, [true, false])
                })
                .show(ui, |plot_ui| {
                    if self.show_margins {
                        plot_ui.add(AbLine::new("", 0.0, 0.0).color(ref_color).width(1.0));
                        if let (Some(w_gc), Some(_pm)) = (
                            self.data.margins.gain_crossover_freq,
                            self.data.margins.phase_margin_deg,
                        ) && let Some(lx) = AxisScale::log10().forward(w_gc)
                        {
                            plot_ui.add(
                                PointsExt::new(
                                    "Gain Crossover",
                                    SeriesBuffer::from_vecs(vec![lx], vec![0.0]),
                                )
                                .color(margin_color)
                                .radius(4.5),
                            );
                        }
                    }
                    plot_ui.add(
                        LineExt::new(format!("{} |H|", self.name), mag_series)
                            .color(self.color)
                            .width(self.stroke_width),
                    );
                });

            PlotExt::new((&self.id_salt, "phase_plot"))
                .x_scale(AxisScale::log10())
                .x_label(x_label)
                .y_label("Phase (deg)")
                .configure(|p| {
                    p.width(avail_w)
                        .height(each_h)
                        .link_axis(link_x, [true, false])
                        .link_cursor(link_x, [true, false])
                })
                .show(ui, |plot_ui| {
                    if self.show_margins {
                        plot_ui.add(
                            AbLine::new("", 0.0, -180.0)
                                .color(ref_color)
                                .width(1.0),
                        );
                        if let (Some(w_pc), Some(_gm)) = (
                            self.data.margins.phase_crossover_freq,
                            self.data.margins.gain_margin_db,
                        ) && let Some(lx) = AxisScale::log10().forward(w_pc)
                        {
                            plot_ui.add(
                                PointsExt::new(
                                    "Phase Crossover",
                                    SeriesBuffer::from_vecs(vec![lx], vec![-180.0]),
                                )
                                .color(margin_color)
                                .radius(4.5),
                            );
                        }
                    }
                    plot_ui.add(
                        LineExt::new(format!("{} ∠H", self.name), phase_series)
                            .color(self.color)
                            .width(self.stroke_width),
                    );
                });
        });
    }
}

/// Nyquist polar complex-plane frequency-response [`PlotItem`] (`MATLAB.nyquist`).
pub struct NyquistPlot {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    response: Arc<[(f64, f64)]>,
    show_negative_freqs: bool,
    show_unit_circle: bool,
    show_critical_point: bool,
    show_arrows: bool,
    color: Color32,
    stroke_width: f32,
    bounds: PlotBounds,
}

impl NyquistPlot {
    /// Creates a [`NyquistPlot`] from complex frequency-response samples `H(jω)`.
    #[must_use]
    pub fn new(name: impl Into<String>, response: Vec<(f64, f64)>) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        let mut min_x = -1.1_f64;
        let mut max_x = 1.1_f64;
        let mut min_y = -1.1_f64;
        let mut max_y = 1.1_f64;
        for &(re, im) in &response {
            if re.is_finite() && im.is_finite() {
                min_x = min_x.min(re);
                max_x = max_x.max(re);
                min_y = min_y.min(im).min(-im);
                max_y = max_y.max(im).max(-im);
            }
        }
        Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            response: Arc::from(response),
            show_negative_freqs: true,
            show_unit_circle: true,
            show_critical_point: true,
            show_arrows: true,
            color: Color32::from_rgb(0, 114, 189),
            stroke_width: 2.0,
            bounds: PlotBounds::from_min_max([min_x, min_y], [max_x, max_y]),
        }
    }

    /// Evaluates a rational continuous transfer function `N(s)/D(s)` over `freqs_rad` into a [`NyquistPlot`].
    #[must_use]
    pub fn from_transfer_function(
        name: impl Into<String>,
        num: &[f64],
        den: &[f64],
        freqs_rad: &[f64],
    ) -> Self {
        Self::new(name, eval_transfer_function(num, den, freqs_rad))
    }

    /// Shows or hides the symmetric conjugate negative-frequency branch.
    #[inline]
    #[must_use]
    pub const fn show_negative_freqs(mut self, show: bool) -> Self {
        self.show_negative_freqs = show;
        self
    }

    /// Shows or hides the unit circle `|H| = 1`.
    #[inline]
    #[must_use]
    pub const fn show_unit_circle(mut self, show: bool) -> Self {
        self.show_unit_circle = show;
        self
    }

    /// Shows or hides the critical `(-1, 0)` stability point marker.
    #[inline]
    #[must_use]
    pub const fn show_critical_point(mut self, show: bool) -> Self {
        self.show_critical_point = show;
        self
    }

    /// Shows or hides frequency-direction arrowheads along the contour.
    #[inline]
    #[must_use]
    pub const fn show_arrows(mut self, show: bool) -> Self {
        self.show_arrows = show;
        self
    }

    /// Sets contour stroke color.
    #[inline]
    #[must_use]
    pub const fn color(mut self, color: Color32) -> Self {
        self.color = color;
        self
    }

    /// Sets contour stroke width.
    #[inline]
    #[must_use]
    pub fn stroke_width(mut self, width: f32) -> Self {
        self.stroke_width = width.max(0.5);
        self
    }

    /// Sets an explicit [`ItemId`].
    #[inline]
    #[must_use]
    pub fn id(mut self, id: impl Hash) -> Self {
        self.id = ItemId::new(id);
        self
    }
}

impl PlotItem for NyquistPlot {
    fn shapes(&self, _ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        let w = if self.highlight {
            self.stroke_width * 1.5
        } else {
            self.stroke_width
        };

        if self.show_unit_circle {
            let n_seg = 96;
            let mut circle = Vec::with_capacity(n_seg);
            for k in 0..n_seg {
                let th = 2.0 * PI * (k as f64) / (n_seg as f64);
                circle.push(transform.position_from_point(&egui_plot::PlotPoint::new(th.cos(), th.sin())));
            }
            shapes.push(Shape::closed_line(
                circle,
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(150, 150, 150, 120)),
            ));
        }

        if self.show_critical_point {
            let crit = transform.position_from_point(&egui_plot::PlotPoint::new(-1.0, 0.0));
            let s = 5.0_f32;
            let st = Stroke::new(2.0, Color32::from_rgb(214, 39, 40));
            shapes.push(Shape::line_segment([crit - vec2(s, 0.0), crit + vec2(s, 0.0)], st));
            shapes.push(Shape::line_segment([crit - vec2(0.0, s), crit + vec2(0.0, s)], st));
        }

        let mut pos_pts = Vec::with_capacity(self.response.len());
        let mut neg_pts = Vec::with_capacity(self.response.len());
        for &(re, im) in self.response.iter() {
            if re.is_finite() && im.is_finite() {
                pos_pts.push(transform.position_from_point(&egui_plot::PlotPoint::new(re, im)));
                if self.show_negative_freqs {
                    neg_pts.push(transform.position_from_point(&egui_plot::PlotPoint::new(re, -im)));
                }
            }
        }

        if pos_pts.len() >= 2 {
            shapes.push(Shape::line(pos_pts.clone(), Stroke::new(w, self.color)));
            if self.show_arrows {
                let mut accum = 60.0_f32;
                for seg in pos_pts.windows(2) {
                    let len = seg[0].distance(seg[1]);
                    if len < 1e-3 {
                        continue;
                    }
                    accum += len;
                    if accum >= 90.0 {
                        accum = 0.0;
                        let mid = seg[0].lerp(seg[1], 0.5);
                        let dir = (seg[1] - seg[0]) / len;
                        let perp = vec2(-dir.y, dir.x);
                        shapes.push(Shape::convex_polygon(
                            vec![mid + dir * 5.0, mid - dir * 3.5 + perp * 3.5, mid - dir * 3.5 - perp * 3.5],
                            self.color,
                            Stroke::NONE,
                        ));
                    }
                }
            }
        }

        if self.show_negative_freqs && neg_pts.len() >= 2 {
            let neg_color = self.color.linear_multiply(0.55);
            for chunk in neg_pts.windows(2).step_by(2) {
                shapes.push(Shape::line_segment(
                    [chunk[0], chunk[1]],
                    Stroke::new((w * 0.85).max(1.0), neg_color),
                ));
            }
        }
    }

    fn initialize(&mut self, _x_range: RangeInclusive<f64>) {}

    fn color(&self) -> Color32 {
        self.color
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

    fn geometry(&self) -> PlotGeometry<'_> {
        PlotGeometry::None
    }

    fn bounds(&self) -> PlotBounds {
        self.bounds
    }

    fn find_closest(&self, point: Pos2, transform: &PlotTransform) -> Option<ClosestElem> {
        let mut best = None;
        let mut best_d = f32::INFINITY;
        for (i, &(re, im)) in self.response.iter().enumerate() {
            if re.is_finite() && im.is_finite() {
                let sp = transform.position_from_point(&egui_plot::PlotPoint::new(re, im));
                let d = sp.distance_sq(point);
                if d < best_d {
                    best_d = d;
                    best = Some(ClosestElem {
                        index: i,
                        dist_sq: d,
                    });
                }
            }
        }
        best
    }

    fn on_hover(
        &self,
        _plot_area_response: &egui::Response,
        _elem: ClosestElem,
        _shapes: &mut Vec<Shape>,
        _cursors: &mut Vec<Cursor>,
        _plot: &PlotConfig<'_>,
        _label_formatter: Option<&LabelFormatterFn<'_>>,
    ) {
    }

    fn base(&self) -> &PlotItemBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut PlotItemBase {
        &mut self.base
    }
}
