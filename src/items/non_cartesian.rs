use std::f64::consts::{FRAC_PI_2, TAU};

use egui::{
    Align2, Color32, CornerRadius, FontId, Mesh, Pos2, Rect, RichText, Sense, Shape, Stroke, Ui,
    pos2, vec2,
};

use crate::items::DEFAULT_PALETTE;

/// Angular unit for [`PolarPlot`] and [`polar_to_cartesian`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum ThetaUnit {
    /// Angles supplied in radians.
    #[default]
    Radians,
    /// Angles supplied in degrees.
    Degrees,
}

/// Zero-angle orientation for [`PolarPlot`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum ThetaZero {
    /// Standard mathematical $0^\circ$ pointing East (`+X`).
    #[default]
    East,
    /// Compass / radar $0^\circ$ pointing North (`+Y`).
    North,
}

/// Angular progression direction for [`PolarPlot`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum ThetaDirection {
    /// Counter-clockwise (standard math).
    #[default]
    Ccw,
    /// Clockwise (compass / radar convention).
    Cw,
}

/// Concentric grid ring geometry for [`PolarPlot`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum PolarGridShape {
    /// Smooth circular rings (`plt.polar`).
    #[default]
    Circular,
    /// Regular `N`-sided polygonal rings (classic radar / spider plot).
    Polygonal(usize),
}

/// Projects polar `(r, theta)` coordinates into unit-aspect Cartesian `[x, y]`.
#[must_use]
pub fn polar_to_cartesian(
    r: f64,
    theta: f64,
    unit: ThetaUnit,
    zero: ThetaZero,
    direction: ThetaDirection,
) -> [f64; 2] {
    let rad_raw = match unit {
        ThetaUnit::Radians => theta,
        ThetaUnit::Degrees => theta.to_radians(),
    };
    let signed = match direction {
        ThetaDirection::Ccw => rad_raw,
        ThetaDirection::Cw => -rad_raw,
    };
    let math_angle = match zero {
        ThetaZero::East => signed,
        ThetaZero::North => FRAC_PI_2 + signed,
    };
    [r * math_angle.cos(), r * math_angle.sin()]
}

/// Series variant displayed inside [`PolarPlot`].
#[derive(Clone, Debug)]
pub enum PolarSeries {
    /// Connected polar polyline or radar polygon with optional interior fill.
    Line {
        /// Legend name.
        name: String,
        /// Radial magnitudes `r`.
        r: Vec<f64>,
        /// Angles `theta` in configured [`ThetaUnit`].
        theta: Vec<f64>,
        /// Stroke color.
        color: Color32,
        /// Stroke width in UI points.
        width: f32,
        /// Connect the final vertex back to the first vertex.
        closed: bool,
        /// Optional translucent star-polygon fill opacity in `[0.0, 1.0]`.
        fill_alpha: Option<f32>,
    },
    /// Polar marker points.
    Scatter {
        /// Legend name.
        name: String,
        /// Radial magnitudes `r`.
        r: Vec<f64>,
        /// Angles `theta`.
        theta: Vec<f64>,
        /// Marker fill color.
        color: Color32,
        /// Marker radius in UI points.
        radius: f32,
    },
    /// Wind-rose / polar bar wedges (`r` radial extent centered on `theta` with angular span `widths`).
    SectorBar {
        /// Legend name.
        name: String,
        /// Radial extents `r`.
        r: Vec<f64>,
        /// Center angles `theta`.
        theta: Vec<f64>,
        /// Sector angular widths in configured [`ThetaUnit`].
        widths: Vec<f64>,
        /// Sector fill color.
        color: Color32,
    },
}

/// Interactive aspect-locked Polar plot widget (`plt.polar`, `MATLAB.polarplot`, wind-rose).
pub struct PolarPlot {
    id_salt: String,
    unit: ThetaUnit,
    zero: ThetaZero,
    direction: ThetaDirection,
    grid_shape: PolarGridShape,
    r_max: Option<f64>,
    n_rings: usize,
    n_spokes: usize,
    spoke_labels: Vec<String>,
    series: Vec<PolarSeries>,
    title: Option<String>,
}

impl PolarPlot {
    /// Creates a new [`PolarPlot`] with mathematical defaults (`Radians`, `East`, `Ccw`, `Circular`).
    #[must_use]
    pub fn new(id_salt: impl Into<String>) -> Self {
        Self {
            id_salt: id_salt.into(),
            unit: ThetaUnit::Radians,
            zero: ThetaZero::East,
            direction: ThetaDirection::Ccw,
            grid_shape: PolarGridShape::Circular,
            r_max: None,
            n_rings: 4,
            n_spokes: 8,
            spoke_labels: Vec::new(),
            series: Vec::new(),
            title: None,
        }
    }

    /// Sets angular units (`Radians` or `Degrees`).
    #[inline]
    #[must_use]
    pub const fn theta_unit(mut self, unit: ThetaUnit) -> Self {
        self.unit = unit;
        self
    }

    /// Sets zero-angle orientation (`East` or `North`).
    #[inline]
    #[must_use]
    pub const fn theta_zero(mut self, zero: ThetaZero) -> Self {
        self.zero = zero;
        self
    }

    /// Sets angular progression direction (`Ccw` or `Cw`).
    #[inline]
    #[must_use]
    pub const fn direction(mut self, dir: ThetaDirection) -> Self {
        self.direction = dir;
        self
    }

    /// Sets concentric grid geometry (`Circular` or `Polygonal(sides)`).
    #[inline]
    #[must_use]
    pub const fn grid_shape(mut self, shape: PolarGridShape) -> Self {
        self.grid_shape = shape;
        self
    }

    /// Sets an explicit outer radial bound `r_max`.
    #[inline]
    #[must_use]
    pub const fn r_max(mut self, r_max: Option<f64>) -> Self {
        self.r_max = r_max;
        self
    }

    /// Sets number of radial rings and angular spokes.
    #[inline]
    #[must_use]
    pub fn grid_counts(mut self, rings: usize, spokes: usize) -> Self {
        self.n_rings = rings.max(1);
        self.n_spokes = spokes.max(3);
        self
    }

    /// Supplies custom labels around perimeter spokes (e.g. radar dimension names).
    #[must_use]
    pub fn spoke_labels(mut self, labels: Vec<String>) -> Self {
        if !labels.is_empty() {
            self.n_spokes = labels.len();
            self.spoke_labels = labels;
        }
        self
    }

    /// Appends a [`PolarSeries`].
    #[must_use]
    pub fn add_series(mut self, series: PolarSeries) -> Self {
        self.series.push(series);
        self
    }

    /// Sets centered figure title.
    #[must_use]
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Displays the polar plot in `ui` (keeping a 1:1 data aspect ratio locked to origin).
    pub fn show(&self, ui: &mut Ui) {
        let mut r_limit = self.r_max.unwrap_or(0.0);
        if self.r_max.is_none() {
            for s in &self.series {
                let rs = match s {
                    PolarSeries::Line { r, .. }
                    | PolarSeries::Scatter { r, .. }
                    | PolarSeries::SectorBar { r, .. } => r,
                };
                for &rv in rs {
                    if rv.is_finite() {
                        r_limit = r_limit.max(rv.abs());
                    }
                }
            }
        }
        if !r_limit.is_finite() || r_limit <= 1e-12 {
            r_limit = 1.0;
        }

        ui.vertical(|ui| {
            if let Some(t) = &self.title {
                ui.vertical_centered(|ui| ui.heading(t));
            }
            let avail = ui.available_size();
            let side = avail.x.min(avail.y.clamp(160.0, 760.0)).max(140.0);
            let (rect, response) = ui.allocate_exact_size(vec2(side, side), Sense::hover());
            let painter = ui.painter_at(rect);
            let center = rect.center();
            let radius_px = (side * 0.5 - 30.0).max(24.0);
            let grid_stroke = Stroke::new(1.0, ui.visuals().widgets.noninteractive.bg_stroke.color);
            let label_col = ui.visuals().text_color();
            let font = FontId::proportional(11.0);

            let to_screen = |xy: [f64; 2]| -> Pos2 {
                pos2(
                    center.x + (xy[0] / r_limit) as f32 * radius_px,
                    center.y - (xy[1] / r_limit) as f32 * radius_px,
                )
            };

            // Draw concentric rings (circular or polygonal)
            for ri in 1..=self.n_rings {
                let frac = ri as f64 / self.n_rings as f64;
                let ring_r = r_limit * frac;
                match self.grid_shape {
                    PolarGridShape::Circular => {
                        painter.circle_stroke(center, (radius_px as f64 * frac) as f32, grid_stroke);
                    }
                    PolarGridShape::Polygonal(sides) => {
                        let ns = sides.max(3);
                        let step = match self.unit {
                            ThetaUnit::Radians => TAU / ns as f64,
                            ThetaUnit::Degrees => 360.0 / ns as f64,
                        };
                        let pts: Vec<Pos2> = (0..ns)
                            .map(|k| {
                                let xy = polar_to_cartesian(
                                    ring_r,
                                    k as f64 * step,
                                    self.unit,
                                    self.zero,
                                    self.direction,
                                );
                                to_screen(xy)
                            })
                            .collect();
                        painter.add(Shape::closed_line(pts, grid_stroke));
                    }
                }
                let r_pos = to_screen([0.0, ring_r]);
                painter.text(
                    r_pos + vec2(3.0, 0.0),
                    Align2::LEFT_CENTER,
                    format!("{ring_r:.2}"),
                    FontId::proportional(9.5),
                    label_col.linear_multiply(0.75),
                );
            }

            // Draw radial spokes and perimeter angle/dimension labels
            let spoke_step = match self.unit {
                ThetaUnit::Radians => TAU / self.n_spokes as f64,
                ThetaUnit::Degrees => 360.0 / self.n_spokes as f64,
            };
            for si in 0..self.n_spokes {
                let th = si as f64 * spoke_step;
                let outer_xy = polar_to_cartesian(r_limit, th, self.unit, self.zero, self.direction);
                let label_xy =
                    polar_to_cartesian(r_limit * 1.12, th, self.unit, self.zero, self.direction);
                painter.line_segment([center, to_screen(outer_xy)], grid_stroke);
                let text = self.spoke_labels.get(si).cloned().unwrap_or_else(|| {
                    let deg = match self.unit {
                        ThetaUnit::Radians => th.to_degrees(),
                        ThetaUnit::Degrees => th,
                    };
                    format!("{deg:.0}°")
                });
                painter.text(
                    to_screen(label_xy),
                    Align2::CENTER_CENTER,
                    text,
                    font.clone(),
                    label_col,
                );
            }

            // Draw series
            for series in &self.series {
                match series {
                    PolarSeries::Line {
                        r,
                        theta,
                        color,
                        width,
                        closed,
                        fill_alpha,
                        ..
                    } => {
                        let pts: Vec<Pos2> = r
                            .iter()
                            .zip(theta.iter())
                            .filter(|(rv, tv)| rv.is_finite() && tv.is_finite())
                            .map(|(&rv, &tv)| {
                                to_screen(polar_to_cartesian(
                                    rv,
                                    tv,
                                    self.unit,
                                    self.zero,
                                    self.direction,
                                ))
                            })
                            .collect();
                        if let Some(alpha) = fill_alpha
                            && pts.len() >= 3
                        {
                            let mut mesh = Mesh::default();
                            let fill_col = color.linear_multiply(alpha.clamp(0.0, 1.0));
                            let c_idx = mesh.vertices.len() as u32;
                            mesh.colored_vertex(center, fill_col);
                            for &p in &pts {
                                mesh.colored_vertex(p, fill_col);
                            }
                            let m = pts.len() as u32;
                            for k in 0..m {
                                let next = if k + 1 == m { 0 } else { k + 1 };
                                if *closed || k + 1 < m {
                                    mesh.add_triangle(c_idx, c_idx + 1 + k, c_idx + 1 + next);
                                }
                            }
                            painter.add(Shape::mesh(mesh));
                        }
                        if pts.len() >= 2 {
                            let st = Stroke::new(*width, *color);
                            if *closed {
                                painter.add(Shape::closed_line(pts, st));
                            } else {
                                painter.add(Shape::line(pts, st));
                            }
                        }
                    }
                    PolarSeries::Scatter {
                        r,
                        theta,
                        color,
                        radius,
                        ..
                    } => {
                        for (&rv, &tv) in r.iter().zip(theta.iter()) {
                            if rv.is_finite() && tv.is_finite() {
                                let p = to_screen(polar_to_cartesian(
                                    rv,
                                    tv,
                                    self.unit,
                                    self.zero,
                                    self.direction,
                                ));
                                painter.circle_filled(p, *radius, *color);
                            }
                        }
                    }
                    PolarSeries::SectorBar {
                        r,
                        theta,
                        widths,
                        color,
                        ..
                    } => {
                        let mut mesh = Mesh::default();
                        for i in 0..r.len().min(theta.len()).min(widths.len()) {
                            let (rv, tv, wv) = (r[i], theta[i], widths[i]);
                            if !(rv.is_finite() && tv.is_finite() && wv.is_finite() && rv > 0.0) {
                                continue;
                            }
                            let segs = 12usize;
                            let a0 = tv - 0.5 * wv;
                            let base = mesh.vertices.len() as u32;
                            mesh.colored_vertex(center, *color);
                            for k in 0..=segs {
                                let ak = a0 + (k as f64 / segs as f64) * wv;
                                let p = to_screen(polar_to_cartesian(
                                    rv,
                                    ak,
                                    self.unit,
                                    self.zero,
                                    self.direction,
                                ));
                                mesh.colored_vertex(p, *color);
                            }
                            for k in 0..(segs as u32) {
                                mesh.add_triangle(base, base + 1 + k, base + 2 + k);
                            }
                        }
                        if !mesh.vertices.is_empty() {
                            painter.add(Shape::mesh(mesh));
                        }
                    }
                }
            }

            if let Some(pointer) = response.hover_pos() {
                let dx = (pointer.x - center.x) as f64 / radius_px as f64 * r_limit;
                let dy = (center.y - pointer.y) as f64 / radius_px as f64 * r_limit;
                let r_hover = dx.hypot(dy);
                if r_hover <= r_limit * 1.05 {
                    let mut ang = dy.atan2(dx);
                    if self.zero == ThetaZero::North {
                        ang = FRAC_PI_2 - ang;
                    } else if self.direction == ThetaDirection::Cw {
                        ang = -ang;
                    }
                    let deg = ang.rem_euclid(TAU).to_degrees();
                    painter.text(
                        pos2(rect.left() + 6.0, rect.bottom() - 6.0),
                        Align2::LEFT_BOTTOM,
                        format!("r={r_hover:.2}, θ={deg:.1}°"),
                        FontId::monospace(10.5),
                        label_col,
                    );
                }
            }
            let _ = &self.id_salt;
        });
    }
}

/// Multivariate Radar / Spider plot builder wrapping [`PolarPlot`].
pub struct RadarPlot {
    id_salt: String,
    axes: Vec<String>,
    series: Vec<(String, Vec<f64>, Color32)>,
    fill_alpha: f32,
    r_max: Option<f64>,
    circular_grid: bool,
    title: Option<String>,
}

impl RadarPlot {
    /// Creates a [`RadarPlot`] over named radial `axes`.
    #[must_use]
    pub fn new(id_salt: impl Into<String>, axes: Vec<String>) -> Self {
        Self {
            id_salt: id_salt.into(),
            axes,
            series: Vec::new(),
            fill_alpha: 0.25,
            r_max: None,
            circular_grid: false,
            title: None,
        }
    }

    /// Appends one closed spider polygon profile.
    #[must_use]
    pub fn series(
        mut self,
        name: impl Into<String>,
        values: Vec<f64>,
        color: impl Into<Color32>,
    ) -> Self {
        self.series.push((name.into(), values, color.into()));
        self
    }

    /// Sets fill opacity in `[0.0, 1.0]` (default `0.25`).
    #[inline]
    #[must_use]
    pub fn fill_alpha(mut self, alpha: f32) -> Self {
        self.fill_alpha = alpha.clamp(0.0, 1.0);
        self
    }

    /// Sets outer radial maximum.
    #[inline]
    #[must_use]
    pub const fn r_max(mut self, r_max: Option<f64>) -> Self {
        self.r_max = r_max;
        self
    }

    /// Switches between polygonal spider grid (`false`, default) and smooth circular rings (`true`).
    #[inline]
    #[must_use]
    pub const fn circular_grid(mut self, circular: bool) -> Self {
        self.circular_grid = circular;
        self
    }

    /// Sets centered figure title.
    #[must_use]
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Renders the radar chart inside `ui`.
    pub fn show(&self, ui: &mut Ui) {
        if self.axes.is_empty() {
            return;
        }
        let n_axes = self.axes.len().max(3);
        let grid_shape = if self.circular_grid {
            PolarGridShape::Circular
        } else {
            PolarGridShape::Polygonal(n_axes)
        };
        let step_deg = 360.0 / n_axes as f64;
        let thetas: Vec<f64> = (0..self.axes.len()).map(|i| i as f64 * step_deg).collect();

        let mut polar = PolarPlot::new(&self.id_salt)
            .theta_unit(ThetaUnit::Degrees)
            .theta_zero(ThetaZero::North)
            .direction(ThetaDirection::Cw)
            .grid_shape(grid_shape)
            .r_max(self.r_max)
            .spoke_labels(self.axes.clone());
        if let Some(t) = &self.title {
            polar = polar.title(t.clone());
        }
        for (name, vals, col) in &self.series {
            polar = polar.add_series(PolarSeries::Line {
                name: name.clone(),
                r: vals.clone(),
                theta: thetas.clone(),
                color: *col,
                width: 2.0,
                closed: true,
                fill_alpha: Some(self.fill_alpha),
            });
        }
        polar.show(ui);
    }
}

/// Label placement mode for [`PieChart`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum PieLabelMode {
    /// Draw percentage / name centered inside each wedge.
    Inside,
    /// Draw outside labels with relaxed Y positions and leader lines (default).
    #[default]
    OutsideWithLeaders,
    /// Show labels in the legend only.
    LegendOnly,
}

/// One slice definition for [`PieChart`].
#[derive(Clone, Debug)]
pub struct PieSlice {
    /// Slice label.
    pub label: String,
    /// Non-negative slice value.
    pub value: f64,
    /// Optional color override.
    pub color: Option<Color32>,
    /// Radial explode fraction relative to outer radius (`0.0` = unexploded).
    pub explode: f32,
}

/// Annular Pie & Donut chart widget (`plt.pie`, `MATLAB.donutchart`, `Makie.pie`).
///
/// Tessellates annular wedges cleanly (`<= 2°` angular step), groups tiny wedges below
/// `min_slice_fraction` into `"Other"`, applies 1D vertical label relaxation along left/right
/// columns for leader lines, and supports $O(1)$ polar hover highlighting.
pub struct PieChart {
    id_salt: String,
    slices: Vec<PieSlice>,
    inner_radius: f32,
    start_angle_deg: f32,
    clockwise: bool,
    min_slice_fraction: f64,
    label_mode: PieLabelMode,
    palette: Vec<Color32>,
    title: Option<String>,
}

impl PieChart {
    /// Creates a [`PieChart`] from paired labels and non-negative numeric values.
    #[must_use]
    pub fn new(id_salt: impl Into<String>, labels: Vec<String>, values: Vec<f64>) -> Self {
        let slices = labels
            .into_iter()
            .zip(values)
            .map(|(label, value)| PieSlice {
                label,
                value,
                color: None,
                explode: 0.0,
            })
            .collect();
        Self::from_slices(id_salt, slices)
    }

    /// Creates a [`PieChart`] from explicit [`PieSlice`] records.
    #[must_use]
    pub fn from_slices(id_salt: impl Into<String>, slices: Vec<PieSlice>) -> Self {
        Self {
            id_salt: id_salt.into(),
            slices,
            inner_radius: 0.0,
            start_angle_deg: 90.0,
            clockwise: true,
            min_slice_fraction: 0.0,
            label_mode: PieLabelMode::OutsideWithLeaders,
            palette: DEFAULT_PALETTE.to_vec(),
            title: None,
        }
    }

    /// Sets donut hole inner radius as a fraction of outer radius in `[0.0, 0.9]` (`0.0` = full pie).
    #[inline]
    #[must_use]
    pub fn inner_radius(mut self, frac: f32) -> Self {
        self.inner_radius = frac.clamp(0.0, 0.9);
        self
    }

    /// Sets starting angle in degrees (`90.0` = 12 o'clock top).
    #[inline]
    #[must_use]
    pub const fn start_angle_deg(mut self, deg: f32) -> Self {
        self.start_angle_deg = deg;
        self
    }

    /// Sets clockwise (`true`) vs. counter-clockwise (`false`) wedge progression.
    #[inline]
    #[must_use]
    pub const fn clockwise(mut self, cw: bool) -> Self {
        self.clockwise = cw;
        self
    }

    /// Groups slices smaller than `fraction * total` into an `"Other"` slice.
    #[inline]
    #[must_use]
    pub fn min_slice_fraction(mut self, fraction: f64) -> Self {
        self.min_slice_fraction = fraction.clamp(0.0, 0.5);
        self
    }

    /// Sets slice label mode (`Inside`, `OutsideWithLeaders`, `LegendOnly`).
    #[inline]
    #[must_use]
    pub const fn label_mode(mut self, mode: PieLabelMode) -> Self {
        self.label_mode = mode;
        self
    }

    /// Overrides the categorical color palette.
    #[must_use]
    pub fn palette(mut self, palette: Vec<Color32>) -> Self {
        if !palette.is_empty() {
            self.palette = palette;
        }
        self
    }

    /// Sets centered figure title.
    #[must_use]
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Aggregates slices (grouping tiny fractions into `"Other"` when configured) and returns `(label, value, frac, color, explode)`.
    #[must_use]
    pub fn resolved_slices(&self) -> Vec<(String, f64, f64, Color32, f32)> {
        let total: f64 = self
            .slices
            .iter()
            .filter(|s| s.value.is_finite() && s.value > 0.0)
            .map(|s| s.value)
            .sum();
        if total <= 0.0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut other_val = 0.0;
        let mut color_idx = 0usize;
        for s in &self.slices {
            if !(s.value.is_finite() && s.value > 0.0) {
                continue;
            }
            let frac = s.value / total;
            if frac < self.min_slice_fraction {
                other_val += s.value;
            } else {
                let col = s.color.unwrap_or(self.palette[color_idx % self.palette.len()]);
                out.push((s.label.clone(), s.value, frac, col, s.explode));
                color_idx += 1;
            }
        }
        if other_val > 0.0 {
            out.push((
                "Other".to_owned(),
                other_val,
                other_val / total,
                Color32::GRAY,
                0.0,
            ));
        }
        out
    }

    /// Renders the pie/donut chart inside `ui`.
    pub fn show(&self, ui: &mut Ui) {
        let resolved = self.resolved_slices();
        if resolved.is_empty() {
            return;
        }

        ui.vertical(|ui| {
            if let Some(t) = &self.title {
                ui.vertical_centered(|ui| ui.heading(t));
            }
            let avail = ui.available_size();
            let w = avail.x.max(180.0);
            let h = avail.y.clamp(180.0, 600.0);
            let (rect, response) = ui.allocate_exact_size(vec2(w, h), Sense::hover());
            let painter = ui.painter_at(rect);
            let center = rect.center();
            let outer_r = (w.min(h) * 0.5 - 52.0).max(28.0);
            let inner_r = outer_r * self.inner_radius;

            let mut cur_rad = (self.start_angle_deg as f64).to_radians();
            let sign = if self.clockwise { -1.0_f64 } else { 1.0_f64 };
            let mut wedges = Vec::with_capacity(resolved.len());

            for (label, val, frac, color, explode) in &resolved {
                let span = sign * frac * TAU;
                let a0 = cur_rad;
                let a1 = cur_rad + span;
                cur_rad = a1;
                wedges.push((label.as_str(), *val, *frac, *color, *explode, a0, a1));
            }

            // O(1) hover test in polar coordinates
            let hovered_idx = response.hover_pos().and_then(|pos| {
                let dx = (pos.x - center.x) as f64;
                let dy = (center.y - pos.y) as f64;
                let r = dx.hypot(dy) as f32;
                if r < inner_r || r > outer_r * 1.15 {
                    return None;
                }
                let mut ang = dy.atan2(dx);
                let start = (self.start_angle_deg as f64).to_radians();
                let rel = if self.clockwise {
                    (start - ang).rem_euclid(TAU)
                } else {
                    (ang - start).rem_euclid(TAU)
                };
                ang = rel;
                let mut acc = 0.0;
                for (i, w) in wedges.iter().enumerate() {
                    let span = w.2 * TAU;
                    if ang >= acc && ang <= acc + span {
                        return Some(i);
                    }
                    acc += span;
                }
                None
            });

            let mut left_labels: Vec<(f32, Pos2, Color32, String)> = Vec::new();
            let mut right_labels: Vec<(f32, Pos2, Color32, String)> = Vec::new();
            let mut mesh = Mesh::default();

            for (wi, &(label, _val, frac, color, explode, a0, a1)) in wedges.iter().enumerate() {
                let mid = 0.5 * (a0 + a1);
                let is_hov = hovered_idx == Some(wi);
                let extra = if is_hov { explode + 0.06 } else { explode };
                let shift = vec2(mid.cos() as f32, -(mid.sin() as f32)) * (outer_r * extra);
                let wc = center + shift;

                let deg_span = (a1 - a0).abs().to_degrees();
                let segs = (deg_span / 2.0).ceil().clamp(2.0, 180.0) as usize;
                let col = if is_hov {
                    color.gamma_multiply(1.12)
                } else {
                    color
                };

                if inner_r <= 0.5 {
                    let c_idx = mesh.vertices.len() as u32;
                    mesh.colored_vertex(wc, col);
                    for k in 0..=segs {
                        let ak = a0 + (k as f64 / segs as f64) * (a1 - a0);
                        let p = wc + vec2(ak.cos() as f32, -(ak.sin() as f32)) * outer_r;
                        mesh.colored_vertex(p, col);
                    }
                    for k in 0..(segs as u32) {
                        mesh.add_triangle(c_idx, c_idx + 1 + k, c_idx + 2 + k);
                    }
                } else {
                    let base = mesh.vertices.len() as u32;
                    for k in 0..=segs {
                        let ak = a0 + (k as f64 / segs as f64) * (a1 - a0);
                        let dir = vec2(ak.cos() as f32, -(ak.sin() as f32));
                        mesh.colored_vertex(wc + dir * inner_r, col);
                        mesh.colored_vertex(wc + dir * outer_r, col);
                    }
                    for k in 0..(segs as u32) {
                        let i0 = base + 2 * k;
                        mesh.add_triangle(i0, i0 + 1, i0 + 3);
                        mesh.add_triangle(i0, i0 + 3, i0 + 2);
                    }
                }

                match self.label_mode {
                    PieLabelMode::Inside => {
                        let r_mid = 0.5 * (inner_r + outer_r);
                        let pos = wc + vec2(mid.cos() as f32, -(mid.sin() as f32)) * r_mid;
                        painter.text(
                            pos,
                            Align2::CENTER_CENTER,
                            format!("{:.0}%", frac * 100.0),
                            FontId::proportional(11.0),
                            Color32::WHITE,
                        );
                    }
                    PieLabelMode::OutsideWithLeaders => {
                        let anchor = wc + vec2(mid.cos() as f32, -(mid.sin() as f32)) * outer_r;
                        let target_y = anchor.y;
                        let text = format!("{label} ({:.1}%)", frac * 100.0);
                        if mid.cos() >= 0.0 {
                            right_labels.push((target_y, anchor, color, text));
                        } else {
                            left_labels.push((target_y, anchor, color, text));
                        }
                    }
                    PieLabelMode::LegendOnly => {}
                }
            }
            if !mesh.vertices.is_empty() {
                painter.add(Shape::mesh(mesh));
            }

            if matches!(self.label_mode, PieLabelMode::OutsideWithLeaders) {
                draw_relaxed_pie_labels(
                    &painter,
                    &mut right_labels,
                    center.x + outer_r + 18.0,
                    true,
                    rect.top() + 8.0,
                    rect.bottom() - 8.0,
                    ui.visuals().text_color(),
                );
                draw_relaxed_pie_labels(
                    &painter,
                    &mut left_labels,
                    center.x - outer_r - 18.0,
                    false,
                    rect.top() + 8.0,
                    rect.bottom() - 8.0,
                    ui.visuals().text_color(),
                );
            } else if matches!(self.label_mode, PieLabelMode::LegendOnly) {
                ui.horizontal_wrapped(|ui| {
                    for (label, _v, frac, color, _) in &resolved {
                        let (dr, _) = ui.allocate_exact_size(vec2(10.0, 10.0), Sense::hover());
                        ui.painter().circle_filled(dr.center(), 4.5, *color);
                        ui.label(RichText::new(format!("{label} ({:.1}%)", frac * 100.0)).size(11.0));
                    }
                });
            }
            let _ = &self.id_salt;
        });
    }
}

fn draw_relaxed_pie_labels(
    painter: &egui::Painter,
    items: &mut [(f32, Pos2, Color32, String)],
    col_x: f32,
    is_right: bool,
    y_min: f32,
    y_max: f32,
    text_color: Color32,
) {
    if items.is_empty() {
        return;
    }
    items.sort_by(|a, b| a.0.total_cmp(&b.0));
    let min_gap = 15.0_f32;
    for i in 1..items.len() {
        if items[i].0 < items[i - 1].0 + min_gap {
            items[i].0 = items[i - 1].0 + min_gap;
        }
    }
    let overflow = items.last().unwrap().0 - y_max;
    if overflow > 0.0 {
        for item in items.iter_mut() {
            item.0 = (item.0 - overflow).max(y_min);
        }
    }
    let align = if is_right {
        Align2::LEFT_CENTER
    } else {
        Align2::RIGHT_CENTER
    };
    let elbow_dx = if is_right { -6.0 } else { 6.0 };
    for (y, anchor, col, text) in items {
        let lp = pos2(col_x, *y);
        let elbow = pos2(col_x + elbow_dx, *y);
        painter.line_segment([*anchor, elbow], Stroke::new(1.0, *col));
        painter.line_segment([elbow, lp], Stroke::new(1.0, *col));
        painter.text(lp, align, text.as_str(), FontId::proportional(11.0), text_color);
    }
}

const SQRT_3_OVER_2: f64 = 0.866_025_403_784_438_6;

/// Maps 3-component compositional coordinates `(a, b, c)` into equilateral-triangle `[x, y]`.
///
/// Returns `None` if any component is non-finite, negative, or if `a + b + c <= 0`.
#[must_use]
pub fn ternary_to_cartesian(a: f64, b: f64, c: f64) -> Option<[f64; 2]> {
    if !(a.is_finite() && b.is_finite() && c.is_finite()) || a < 0.0 || b < 0.0 || c < 0.0 {
        return None;
    }
    let sum = a + b + c;
    if sum <= 1e-15 {
        return None;
    }
    let bn = b / sum;
    let cn = c / sum;
    Some([0.5 * (2.0 * bn + cn), SQRT_3_OVER_2 * cn])
}

/// Converts normalized equilateral-triangle `[x, y]` back into fractional `[a, b, c]` (`a + b + c == 1.0`).
#[must_use]
pub fn cartesian_to_ternary(x: f64, y: f64) -> [f64; 3] {
    let c = (y / SQRT_3_OVER_2).clamp(0.0, 1.0);
    let b = (x - 0.5 * c).clamp(0.0, 1.0 - c);
    let a = (1.0 - b - c).max(0.0);
    [a, b, c]
}

/// Series displayed inside [`TernaryPlot`].
#[derive(Clone, Debug)]
pub enum TernarySeries {
    /// Scatter markers in compositional space.
    Points {
        /// Series name.
        name: String,
        /// Component A values.
        a: Vec<f64>,
        /// Component B values.
        b: Vec<f64>,
        /// Component C values.
        c: Vec<f64>,
        /// Point fill color.
        color: Color32,
        /// Point radius in UI points.
        radius: f32,
    },
    /// Trajectory polyline in compositional space.
    Line {
        /// Series name.
        name: String,
        /// Component A values.
        a: Vec<f64>,
        /// Component B values.
        b: Vec<f64>,
        /// Component C values.
        c: Vec<f64>,
        /// Stroke color.
        color: Color32,
        /// Stroke width in UI points.
        width: f32,
    },
}

/// Compositional simplex / ternary triangle plot widget (`plotly.Scatterternary`, `ggtern`).
pub struct TernaryPlot {
    id_salt: String,
    labels: [String; 3],
    grid_steps: usize,
    series: Vec<TernarySeries>,
    title: Option<String>,
}

impl TernaryPlot {
    /// Creates a [`TernaryPlot`] with vertex corner labels `[A_left, B_right, C_top]`.
    #[must_use]
    pub fn new(id_salt: impl Into<String>, labels: [impl Into<String>; 3]) -> Self {
        let [la, lb, lc] = labels;
        Self {
            id_salt: id_salt.into(),
            labels: [la.into(), lb.into(), lc.into()],
            grid_steps: 5,
            series: Vec::new(),
            title: None,
        }
    }

    /// Sets number of interior triangular grid divisions per edge (default `5` = 20% steps).
    #[inline]
    #[must_use]
    pub fn grid_steps(mut self, steps: usize) -> Self {
        self.grid_steps = steps.clamp(2, 20);
        self
    }

    /// Appends a [`TernarySeries`].
    #[must_use]
    pub fn add_series(mut self, series: TernarySeries) -> Self {
        self.series.push(series);
        self
    }

    /// Sets centered figure title.
    #[must_use]
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Renders the ternary triangle diagram and hover readout in `ui`.
    pub fn show(&self, ui: &mut Ui) {
        ui.vertical(|ui| {
            if let Some(t) = &self.title {
                ui.vertical_centered(|ui| ui.heading(t));
            }
            let avail = ui.available_size();
            let side = avail.x.min(avail.y.clamp(180.0, 680.0)).max(160.0);
            let (rect, response) = ui.allocate_exact_size(vec2(side, side), Sense::hover());
            let painter = ui.painter_at(rect);

            let tri_w = (side - 64.0).max(40.0);
            let tri_h = tri_w * SQRT_3_OVER_2 as f32;
            let origin = pos2(
                rect.center().x - tri_w * 0.5,
                rect.center().y + tri_h * 0.45,
            );
            let to_screen = |xy: [f64; 2]| -> Pos2 {
                pos2(
                    origin.x + xy[0] as f32 * tri_w,
                    origin.y - xy[1] as f32 * tri_w,
                )
            };

            let v_a = to_screen([0.0, 0.0]);
            let v_b = to_screen([1.0, 0.0]);
            let v_c = to_screen([0.5, SQRT_3_OVER_2]);

            let frame_stroke = Stroke::new(1.5, ui.visuals().strong_text_color());
            let grid_stroke = Stroke::new(0.8, ui.visuals().widgets.noninteractive.bg_stroke.color);
            let text_col = ui.visuals().text_color();

            // 3 families of 60-degree interior grid lines
            for s in 1..self.grid_steps {
                let t = s as f64 / self.grid_steps as f64;
                if let (Some(p0), Some(p1)) = (
                    ternary_to_cartesian(t, 1.0 - t, 0.0),
                    ternary_to_cartesian(t, 0.0, 1.0 - t),
                ) {
                    painter.line_segment([to_screen(p0), to_screen(p1)], grid_stroke);
                }
                if let (Some(p0), Some(p1)) = (
                    ternary_to_cartesian(1.0 - t, t, 0.0),
                    ternary_to_cartesian(0.0, t, 1.0 - t),
                ) {
                    painter.line_segment([to_screen(p0), to_screen(p1)], grid_stroke);
                }
                if let (Some(p0), Some(p1)) = (
                    ternary_to_cartesian(1.0 - t, 0.0, t),
                    ternary_to_cartesian(0.0, 1.0 - t, t),
                ) {
                    painter.line_segment([to_screen(p0), to_screen(p1)], grid_stroke);
                }
            }

            painter.add(Shape::closed_line(vec![v_a, v_b, v_c], frame_stroke));
            painter.text(
                v_a + vec2(-6.0, 6.0),
                Align2::RIGHT_TOP,
                &self.labels[0],
                FontId::proportional(12.0),
                text_col,
            );
            painter.text(
                v_b + vec2(6.0, 6.0),
                Align2::LEFT_TOP,
                &self.labels[1],
                FontId::proportional(12.0),
                text_col,
            );
            painter.text(
                v_c + vec2(0.0, -8.0),
                Align2::CENTER_BOTTOM,
                &self.labels[2],
                FontId::proportional(12.0),
                text_col,
            );

            for series in &self.series {
                match series {
                    TernarySeries::Points {
                        a,
                        b,
                        c,
                        color,
                        radius,
                        ..
                    } => {
                        for i in 0..a.len().min(b.len()).min(c.len()) {
                            if let Some(xy) = ternary_to_cartesian(a[i], b[i], c[i]) {
                                painter.circle_filled(to_screen(xy), *radius, *color);
                            }
                        }
                    }
                    TernarySeries::Line {
                        a,
                        b,
                        c,
                        color,
                        width,
                        ..
                    } => {
                        let pts: Vec<Pos2> = (0..a.len().min(b.len()).min(c.len()))
                            .filter_map(|i| ternary_to_cartesian(a[i], b[i], c[i]).map(to_screen))
                            .collect();
                        if pts.len() >= 2 {
                            painter.add(Shape::line(pts, Stroke::new(*width, *color)));
                        }
                    }
                }
            }

            if let Some(pos) = response.hover_pos() {
                let x = ((pos.x - origin.x) / tri_w) as f64;
                let y = ((origin.y - pos.y) / tri_w) as f64;
                if y >= -0.02 && (-0.02..=1.02).contains(&x) {
                    let [a, b, c] = cartesian_to_ternary(x, y);
                    painter.rect_filled(
                        Rect::from_min_size(rect.left_top(), vec2(190.0, 20.0)),
                        CornerRadius::same(3),
                        ui.visuals().window_fill().linear_multiply(0.85),
                    );
                    painter.text(
                        rect.left_top() + vec2(6.0, 10.0),
                        Align2::LEFT_CENTER,
                        format!("A={:.2}  B={:.2}  C={:.2}", a, b, c),
                        FontId::monospace(10.5),
                        text_col,
                    );
                }
            }
            let _ = &self.id_salt;
        });
    }
}
