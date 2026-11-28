use core::hash::Hash;
use std::ops::RangeInclusive;
use std::sync::Arc;

use egui::{Align2, Color32, FontId, Id, Mesh, Pos2, Sense, Shape, Stroke, Ui, pos2, vec2};
use egui_plot::{
    ClosestElem, Cursor, ItemId, LabelFormatterFn, LineStyle, Plot, PlotBounds, PlotConfig,
    PlotGeometry, PlotItem, PlotItemBase, PlotPoint, PlotTransform,
};

use crate::data::{OhlcBar, decimate_ohlc};
use crate::items::DEFAULT_PALETTE;

/// Visual style for financial [`Candlestick`] series.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum CandlestickStyle {
    /// Solid bullish and bearish candle bodies with high-low wicks.
    #[default]
    Candlestick,
    /// Unfilled (stroked) bullish candles and solid bearish candles.
    HollowCandle,
    /// Traditional open-left / close-right horizontal tick bars.
    OhlcBar,
}

/// Financial candlestick and OHLC [`PlotItem`] (`plotly.Candlestick`, `mplfinance`).
///
/// Uses viewport binary search and [`decimate_ohlc`] (`open = first`, `high = max`, `low = min`,
/// `close = last`) to cap drawn candles at `<= max_visible_bars` (default `800`) regardless of
/// series size, keeping 100k+ bar series interactive at $\ge 60\text{ fps}$.
pub struct Candlestick {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    bars: Arc<[OhlcBar]>,
    display_bars: Arc<[OhlcBar]>,
    gapless: bool,
    style: CandlestickStyle,
    up_color: Color32,
    down_color: Color32,
    body_width_fraction: f64,
    max_visible_bars: usize,
    bounds: PlotBounds,
}

impl Candlestick {
    /// Builds a [`Candlestick`] item from chronological [`OhlcBar`]s.
    #[must_use]
    pub fn new(name: impl Into<String>, bars: Arc<[OhlcBar]>) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        let bounds = compute_ohlc_bounds(&bars);
        Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            display_bars: Arc::clone(&bars),
            bars,
            gapless: false,
            style: CandlestickStyle::Candlestick,
            up_color: Color32::from_rgb(38, 166, 154),
            down_color: Color32::from_rgb(239, 83, 80),
            body_width_fraction: 0.7,
            max_visible_bars: 800,
            bounds,
        }
    }

    /// Sets gapless sequential X indexing (`0, 1, ..., N - 1`), hiding non-trading sessions/weekends.
    #[must_use]
    pub fn gapless(mut self, gapless: bool) -> Self {
        if self.gapless != gapless {
            self.gapless = gapless;
            if gapless {
                let reindexed: Vec<OhlcBar> = self
                    .bars
                    .iter()
                    .enumerate()
                    .map(|(i, b)| OhlcBar {
                        x: i as f64,
                        ..*b
                    })
                    .collect();
                self.display_bars = Arc::from(reindexed);
            } else {
                self.display_bars = Arc::clone(&self.bars);
            }
            self.bounds = compute_ohlc_bounds(&self.display_bars);
        }
        self
    }

    /// Sets [`CandlestickStyle`] (`Candlestick`, `HollowCandle`, or `OhlcBar`).
    #[inline]
    #[must_use]
    pub const fn style(mut self, style: CandlestickStyle) -> Self {
        self.style = style;
        self
    }

    /// Sets bullish (`close >= open`) and bearish (`close < open`) colors.
    #[inline]
    #[must_use]
    pub const fn colors(mut self, up: Color32, down: Color32) -> Self {
        self.up_color = up;
        self.down_color = down;
        self
    }

    /// Fraction of per-bar X spacing occupied by the candle body (default `0.7`).
    #[inline]
    #[must_use]
    pub fn body_width_fraction(mut self, frac: f64) -> Self {
        self.body_width_fraction = frac.clamp(0.15, 0.95);
        self
    }

    /// Sets the maximum number of candles rendered in the visible viewport after OHLC LOD merging (default `800`).
    #[inline]
    #[must_use]
    pub fn max_visible_bars(mut self, max_bars: usize) -> Self {
        self.max_visible_bars = max_bars.clamp(64, 4_000);
        self
    }

    /// Returns the OHLC bars decimated for `[x_min, x_max]` (useful for inspecting LOD invariants).
    #[must_use]
    pub fn decimate_visible(&self, x_min: f64, x_max: f64) -> Vec<OhlcBar> {
        decimate_ohlc(&self.display_bars, x_min, x_max, self.max_visible_bars)
    }
}

impl PlotItem for Candlestick {
    fn shapes(&self, _ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        if self.display_bars.is_empty() {
            return;
        }
        let bounds = transform.bounds();
        let visible = decimate_ohlc(
            &self.display_bars,
            bounds.min()[0],
            bounds.max()[0],
            self.max_visible_bars,
        );
        if visible.is_empty() {
            return;
        }

        let bar_dx = if visible.len() >= 2 {
            ((visible.last().unwrap().x - visible[0].x).abs() / (visible.len() - 1) as f64).max(1e-9)
        } else {
            1.0
        };
        let half_w_data = 0.5 * bar_dx * self.body_width_fraction;

        let mut mesh = Mesh::default();
        let mut wick_count = 0usize;

        for bar in &visible {
            if !(bar.x.is_finite()
                && bar.open.is_finite()
                && bar.high.is_finite()
                && bar.low.is_finite()
                && bar.close.is_finite())
            {
                continue;
            }
            let bullish = bar.close >= bar.open;
            let color = if bullish { self.up_color } else { self.down_color };
            let wick_stroke = Stroke::new(if self.highlight { 1.8 } else { 1.2 }, color);

            let top_wick = transform.position_from_point(&PlotPoint::new(bar.x, bar.high));
            let bot_wick = transform.position_from_point(&PlotPoint::new(bar.x, bar.low));

            match self.style {
                CandlestickStyle::Candlestick | CandlestickStyle::HollowCandle => {
                    let y_lo = bar.open.min(bar.close);
                    let y_hi = bar.open.max(bar.close);
                    let p_body0 = transform.position_from_point(&PlotPoint::new(bar.x - half_w_data, y_hi));
                    let p_body1 = transform.position_from_point(&PlotPoint::new(bar.x + half_w_data, y_lo));
                    let min_x = p_body0.x.min(p_body1.x);
                    let max_x = p_body0.x.max(p_body1.x).max(min_x + 1.5);
                    let min_y = p_body0.y.min(p_body1.y);
                    let max_y = p_body0.y.max(p_body1.y).max(min_y + 1.5);

                    shapes.push(Shape::line_segment([top_wick, pos2(top_wick.x, min_y)], wick_stroke));
                    shapes.push(Shape::line_segment([pos2(bot_wick.x, max_y), bot_wick], wick_stroke));

                    let body_rect = egui::Rect::from_min_max(pos2(min_x, min_y), pos2(max_x, max_y));
                    if self.style == CandlestickStyle::HollowCandle && bullish {
                        shapes.push(Shape::rect_stroke(
                            body_rect,
                            0.0,
                            wick_stroke,
                            egui::StrokeKind::Inside,
                        ));
                    } else {
                        let b = mesh.vertices.len() as u32;
                        mesh.colored_vertex(body_rect.left_top(), color);
                        mesh.colored_vertex(body_rect.right_top(), color);
                        mesh.colored_vertex(body_rect.right_bottom(), color);
                        mesh.colored_vertex(body_rect.left_bottom(), color);
                        mesh.add_triangle(b, b + 1, b + 2);
                        mesh.add_triangle(b, b + 2, b + 3);
                        wick_count += 1;
                    }
                }
                CandlestickStyle::OhlcBar => {
                    shapes.push(Shape::line_segment([top_wick, bot_wick], wick_stroke));
                    let p_open = transform.position_from_point(&PlotPoint::new(bar.x - half_w_data, bar.open));
                    let p_close = transform.position_from_point(&PlotPoint::new(bar.x + half_w_data, bar.close));
                    shapes.push(Shape::line_segment([p_open, pos2(top_wick.x, p_open.y)], wick_stroke));
                    shapes.push(Shape::line_segment([pos2(top_wick.x, p_close.y), p_close], wick_stroke));
                }
            }

            if wick_count >= 12_000 {
                shapes.push(Shape::mesh(core::mem::take(&mut mesh)));
                wick_count = 0;
            }
        }
        if !mesh.vertices.is_empty() {
            shapes.push(Shape::mesh(mesh));
        }
    }

    fn initialize(&mut self, _x_range: RangeInclusive<f64>) {}

    fn color(&self) -> Color32 {
        self.up_color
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
        let v = transform.value_from_position(point);
        let idx = self
            .display_bars
            .partition_point(|b| b.x < v.x)
            .min(self.display_bars.len().saturating_sub(1));
        self.display_bars.get(idx).map(|b| {
            let sp = transform.position_from_point(&PlotPoint::new(b.x, 0.5 * (b.high + b.low)));
            ClosestElem {
                index: idx,
                dist_sq: sp.distance_sq(point),
            }
        })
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

/// Composite linked Candlestick (`75%`) + OHLC-bucketed Volume bars (`25%`) figure widget.
pub struct CandlestickVolumePlot {
    id_salt: String,
    bars: Arc<[OhlcBar]>,
    volume: Arc<[f64]>,
    gapless: bool,
    style: CandlestickStyle,
    up_color: Color32,
    down_color: Color32,
    max_visible_bars: usize,
}

impl CandlestickVolumePlot {
    /// Creates a linked OHLC + Volume chart.
    #[must_use]
    pub fn new(id_salt: impl Into<String>, bars: Arc<[OhlcBar]>, volume: Arc<[f64]>) -> Self {
        Self {
            id_salt: id_salt.into(),
            bars,
            volume,
            gapless: false,
            style: CandlestickStyle::Candlestick,
            up_color: Color32::from_rgb(38, 166, 154),
            down_color: Color32::from_rgb(239, 83, 80),
            max_visible_bars: 800,
        }
    }

    /// Toggles sequential gapless X axis.
    #[inline]
    #[must_use]
    pub const fn gapless(mut self, gapless: bool) -> Self {
        self.gapless = gapless;
        self
    }

    /// Sets [`CandlestickStyle`].
    #[inline]
    #[must_use]
    pub const fn style(mut self, style: CandlestickStyle) -> Self {
        self.style = style;
        self
    }

    /// Renders linked price candlestick and bottom volume panes in `ui`.
    pub fn show(&self, ui: &mut Ui) {
        if self.bars.is_empty() {
            return;
        }
        let link_x = Id::unique((&self.id_salt, "candle_vol_x"));
        let avail_w = ui.available_width().max(180.0);
        let avail_h = ui.available_height().clamp(220.0, 760.0);
        let price_h = (avail_h * 0.72).max(120.0);
        let vol_h = (avail_h - price_h - 6.0).max(56.0);

        let candles = Candlestick::new(&self.id_salt, Arc::clone(&self.bars))
            .gapless(self.gapless)
            .style(self.style)
            .colors(self.up_color, self.down_color)
            .max_visible_bars(self.max_visible_bars);

        let vol_item = VolumeBars {
            base: PlotItemBase::new("Volume".to_owned()),
            id: ItemId::new((&self.id_salt, "vol_bars")),
            bars: Arc::clone(&candles.display_bars),
            volume: Arc::clone(&self.volume),
            up_color: self.up_color.linear_multiply(0.7),
            down_color: self.down_color.linear_multiply(0.7),
            max_visible_bars: self.max_visible_bars,
            bounds: compute_volume_bounds(&candles.display_bars, &self.volume),
        };

        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 4.0;
            Plot::new((&self.id_salt, "price_pane"))
                .width(avail_w)
                .height(price_h)
                .show_axes([false, true])
                .link_axis(link_x, [true, false])
                .link_cursor(link_x, [true, false])
                .show(ui, |plot_ui| {
                    plot_ui.add(candles);
                });

            Plot::new((&self.id_salt, "vol_pane"))
                .width(avail_w)
                .height(vol_h)
                .link_axis(link_x, [true, false])
                .link_cursor(link_x, [true, false])
                .show(ui, |plot_ui| {
                    plot_ui.add(vol_item);
                });
        });
    }
}

struct VolumeBars {
    base: PlotItemBase,
    id: ItemId,
    bars: Arc<[OhlcBar]>,
    volume: Arc<[f64]>,
    up_color: Color32,
    down_color: Color32,
    max_visible_bars: usize,
    bounds: PlotBounds,
}

impl PlotItem for VolumeBars {
    fn shapes(&self, _ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        let n = self.bars.len().min(self.volume.len());
        if n == 0 {
            return;
        }
        let bounds = transform.bounds();
        let i0 = self.bars[..n].partition_point(|b| b.x < bounds.min()[0]).saturating_sub(1);
        let i1 = (self.bars[..n].partition_point(|b| b.x <= bounds.max()[0]) + 1).min(n);
        if i1 <= i0 {
            return;
        }
        let slice_len = i1 - i0;
        let chunk = slice_len.div_ceil(self.max_visible_bars).max(1);

        let mut agg = Vec::with_capacity(self.max_visible_bars.min(slice_len));
        for k in (i0..i1).step_by(chunk) {
            let end = (k + chunk).min(i1);
            let x = 0.5 * (self.bars[k].x + self.bars[end - 1].x);
            let bullish = self.bars[end - 1].close >= self.bars[k].open;
            let vol: f64 = self.volume[k..end].iter().filter(|v| v.is_finite()).sum();
            agg.push((x, vol.max(0.0), bullish));
        }
        let dx = if agg.len() >= 2 {
            ((agg.last().unwrap().0 - agg[0].0).abs() / (agg.len() - 1) as f64).max(1e-9)
        } else {
            1.0
        };
        let hw = 0.35 * dx;
        let mut mesh = Mesh::default();
        for (x, vol, bullish) in agg {
            let col = if bullish { self.up_color } else { self.down_color };
            let p0 = transform.position_from_point(&PlotPoint::new(x - hw, vol));
            let p1 = transform.position_from_point(&PlotPoint::new(x + hw, 0.0));
            let r = egui::Rect::from_min_max(
                pos2(p0.x.min(p1.x), p0.y.min(p1.y)),
                pos2(p0.x.max(p1.x).max(p0.x + 1.5), p0.y.max(p1.y)),
            );
            let b = mesh.vertices.len() as u32;
            mesh.colored_vertex(r.left_top(), col);
            mesh.colored_vertex(r.right_top(), col);
            mesh.colored_vertex(r.right_bottom(), col);
            mesh.colored_vertex(r.left_bottom(), col);
            mesh.add_triangle(b, b + 1, b + 2);
            mesh.add_triangle(b, b + 2, b + 3);
        }
        if !mesh.vertices.is_empty() {
            shapes.push(Shape::mesh(mesh));
        }
    }

    fn initialize(&mut self, _x_range: RangeInclusive<f64>) {}
    fn color(&self) -> Color32 {
        self.up_color
    }
    fn highlight(&mut self) {}
    fn highlighted(&self) -> bool {
        false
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
    fn base(&self) -> &PlotItemBase {
        &self.base
    }
    fn base_mut(&mut self) -> &mut PlotItemBase {
        &mut self.base
    }
}

/// Step semantics for [`WaterfallChart`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum WaterfallMeasure {
    /// Adds `value` to running total (`y_start = prev`, `y_end = prev + value`).
    #[default]
    Relative,
    /// Displays running cumulative total from baseline `0.0` (`y_start = 0.0`, `y_end = running`).
    Total,
    /// Sets bar explicitly from `0.0` to `value` and resets running total to `value`.
    Absolute,
}

/// One step definition in a [`WaterfallChart`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub struct WaterfallStep {
    /// Category label.
    pub label: String,
    /// Step delta (for `Relative`), ignored/placeholder (`Total`), or target value (`Absolute`).
    pub value: f64,
    /// Accounting measure type.
    pub measure: WaterfallMeasure,
}

/// Computed bar geometry for a [`WaterfallChart`] step.
#[derive(Clone, Debug, PartialEq)]
pub struct WaterfallBar {
    /// Category label.
    pub label: String,
    /// Zero-based category position.
    pub index: usize,
    /// Bar anchor value (`running_before` or `0.0`).
    pub y_start: f64,
    /// Bar end value (`running_after`).
    pub y_end: f64,
    /// Step measure.
    pub measure: WaterfallMeasure,
}

/// Evaluates explicit running `(y_start, y_end)` coordinates for every [`WaterfallStep`].
#[must_use]
pub fn compute_waterfall_bars(steps: &[WaterfallStep]) -> Vec<WaterfallBar> {
    let mut running = 0.0_f64;
    let mut out = Vec::with_capacity(steps.len());
    for (index, step) in steps.iter().enumerate() {
        let v = if step.value.is_finite() { step.value } else { 0.0 };
        let (y_start, y_end) = match step.measure {
            WaterfallMeasure::Relative => {
                let s = running;
                running += v;
                (s, running)
            }
            WaterfallMeasure::Total => (0.0, running),
            WaterfallMeasure::Absolute => {
                running = v;
                (0.0, running)
            }
        };
        out.push(WaterfallBar {
            label: step.label.clone(),
            index,
            y_start,
            y_end,
            measure: step.measure,
        });
    }
    out
}

/// Bridge / Waterfall chart [`PlotItem`] (`plotly.Waterfall`, `MATLAB.waterfall` bridge).
pub struct WaterfallChart {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    bars: Vec<WaterfallBar>,
    bar_width: f64,
    show_connectors: bool,
    pos_color: Color32,
    neg_color: Color32,
    total_color: Color32,
    bounds: PlotBounds,
}

impl WaterfallChart {
    /// Creates a [`WaterfallChart`] from ordered [`WaterfallStep`]s.
    #[must_use]
    pub fn new(name: impl Into<String>, steps: &[WaterfallStep]) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        let bars = compute_waterfall_bars(steps);
        let mut ymin = 0.0_f64;
        let mut ymax = 0.0_f64;
        for b in &bars {
            ymin = ymin.min(b.y_start).min(b.y_end);
            ymax = ymax.max(b.y_start).max(b.y_end);
        }
        let bounds = if bars.is_empty() {
            PlotBounds::NOTHING
        } else {
            let pad_y = (ymax - ymin).max(1.0) * 0.08;
            PlotBounds::from_min_max(
                [-0.6, ymin - pad_y],
                [bars.len() as f64 - 0.4, ymax + pad_y],
            )
        };

        Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            bars,
            bar_width: 0.65,
            show_connectors: true,
            pos_color: Color32::from_rgb(38, 166, 154),
            neg_color: Color32::from_rgb(239, 83, 80),
            total_color: DEFAULT_PALETTE[0],
            bounds,
        }
    }

    /// Returns the computed [`WaterfallBar`] geometry.
    #[must_use]
    pub fn bars(&self) -> &[WaterfallBar] {
        &self.bars
    }

    /// Toggles dashed step connectors between `bar[i].y_end` and `bar[i + 1]`.
    #[inline]
    #[must_use]
    pub const fn show_connectors(mut self, show: bool) -> Self {
        self.show_connectors = show;
        self
    }

    /// Overrides positive, negative, and total/subtotal bar colors.
    #[inline]
    #[must_use]
    pub const fn colors(mut self, positive: Color32, negative: Color32, total: Color32) -> Self {
        self.pos_color = positive;
        self.neg_color = negative;
        self.total_color = total;
        self
    }
}

impl PlotItem for WaterfallChart {
    fn shapes(&self, _ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        if self.bars.is_empty() {
            return;
        }
        let hw = 0.5 * self.bar_width;
        let conn_col = Color32::from_gray(130);
        let mut mesh = Mesh::default();

        for (i, bar) in self.bars.iter().enumerate() {
            let x = bar.index as f64;
            let p0 = transform.position_from_point(&PlotPoint::new(x - hw, bar.y_start));
            let p1 = transform.position_from_point(&PlotPoint::new(x + hw, bar.y_end));
            let rect = egui::Rect::from_two_pos(p0, p1);
            let col = match bar.measure {
                WaterfallMeasure::Total | WaterfallMeasure::Absolute => self.total_color,
                WaterfallMeasure::Relative => {
                    if bar.y_end >= bar.y_start {
                        self.pos_color
                    } else {
                        self.neg_color
                    }
                }
            };
            let b = mesh.vertices.len() as u32;
            mesh.colored_vertex(rect.left_top(), col);
            mesh.colored_vertex(rect.right_top(), col);
            mesh.colored_vertex(rect.right_bottom(), col);
            mesh.colored_vertex(rect.left_bottom(), col);
            mesh.add_triangle(b, b + 1, b + 2);
            mesh.add_triangle(b, b + 2, b + 3);

            if self.show_connectors && i + 1 < self.bars.len() {
                let next_x = self.bars[i + 1].index as f64;
                let y_conn = bar.y_end;
                let c0 = transform.position_from_point(&PlotPoint::new(x + hw, y_conn));
                let c1 = transform.position_from_point(&PlotPoint::new(next_x - hw, y_conn));
                shapes.extend(Shape::dashed_line(
                    &[c0, c1],
                    Stroke::new(1.0, conn_col),
                    4.0,
                    3.0,
                ));
            }
        }
        if !mesh.vertices.is_empty() {
            shapes.push(Shape::mesh(mesh));
        }
        let _ = LineStyle::Dashed { length: 6.0 };
    }

    fn initialize(&mut self, _x_range: RangeInclusive<f64>) {}
    fn color(&self) -> Color32 {
        self.pos_color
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
        PlotGeometry::Rects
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

/// One stage in a [`FunnelChart`].
#[derive(Clone, Debug)]
pub struct FunnelStage {
    /// Stage display name.
    pub label: String,
    /// Non-negative stage count or metric.
    pub value: f64,
    /// Optional stage color override.
    pub color: Option<Color32>,
}

/// Centered trapezoidal pipeline/conversion funnel chart widget (`plotly.Funnel`).
pub struct FunnelChart {
    id_salt: String,
    stages: Vec<FunnelStage>,
    palette: Vec<Color32>,
    gap_px: f32,
    title: Option<String>,
}

impl FunnelChart {
    /// Creates a [`FunnelChart`] from parallel stage names and descending/positive values.
    #[must_use]
    pub fn new(id_salt: impl Into<String>, labels: Vec<String>, values: Vec<f64>) -> Self {
        let stages = labels
            .into_iter()
            .zip(values)
            .map(|(label, value)| FunnelStage {
                label,
                value,
                color: None,
            })
            .collect();
        Self {
            id_salt: id_salt.into(),
            stages,
            palette: DEFAULT_PALETTE.to_vec(),
            gap_px: 4.0,
            title: None,
        }
    }

    /// Overrides the stage color palette.
    #[must_use]
    pub fn palette(mut self, palette: Vec<Color32>) -> Self {
        if !palette.is_empty() {
            self.palette = palette;
        }
        self
    }

    /// Sets vertical gap between stages in UI points (default `4.0`).
    #[inline]
    #[must_use]
    pub fn gap_px(mut self, gap: f32) -> Self {
        self.gap_px = gap.clamp(0.0, 20.0);
        self
    }

    /// Sets centered figure title.
    #[must_use]
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Renders trapezoidal stages and conversion rates inside `ui`.
    pub fn show(&self, ui: &mut Ui) {
        if self.stages.is_empty() {
            return;
        }
        let top_val = self
            .stages
            .iter()
            .map(|s| s.value.max(0.0))
            .fold(0.0_f64, f64::max)
            .max(1e-12);

        ui.vertical(|ui| {
            if let Some(t) = &self.title {
                ui.vertical_centered(|ui| ui.heading(t));
            }
            let avail_w = ui.available_width().max(220.0);
            let avail_h = ui.available_height().clamp(160.0, 560.0);
            let (rect, _) = ui.allocate_exact_size(vec2(avail_w, avail_h), Sense::hover());
            let painter = ui.painter_at(rect);

            let left_col_w = (avail_w * 0.25).clamp(72.0, 140.0);
            let chart_w = (avail_w - left_col_w - 16.0).max(80.0);
            let cx = rect.left() + left_col_w + chart_w * 0.5;
            let n = self.stages.len();
            let step_h = (rect.height() - self.gap_px * (n.saturating_sub(1) as f32)) / n as f32;
            let label_col = ui.visuals().text_color();

            let mut mesh = Mesh::default();
            for (i, st) in self.stages.iter().enumerate() {
                let v_top = st.value.max(0.0);
                let v_bot = self
                    .stages
                    .get(i + 1)
                    .map_or(v_top, |nx| nx.value.max(0.0));
                let hw_top = ((v_top / top_val) as f32 * chart_w * 0.5).max(8.0);
                let hw_bot = ((v_bot / top_val) as f32 * chart_w * 0.5).max(8.0);

                let y0 = rect.top() + i as f32 * (step_h + self.gap_px);
                let y1 = y0 + step_h;
                let col = st.color.unwrap_or(self.palette[i % self.palette.len()]);

                let b = mesh.vertices.len() as u32;
                mesh.colored_vertex(pos2(cx - hw_top, y0), col);
                mesh.colored_vertex(pos2(cx + hw_top, y0), col);
                mesh.colored_vertex(pos2(cx + hw_bot, y1), col);
                mesh.colored_vertex(pos2(cx - hw_bot, y1), col);
                mesh.add_triangle(b, b + 1, b + 2);
                mesh.add_triangle(b, b + 2, b + 3);

                painter.text(
                    pos2(rect.left() + left_col_w - 8.0, 0.5 * (y0 + y1)),
                    Align2::RIGHT_CENTER,
                    &st.label,
                    FontId::proportional(12.0),
                    label_col,
                );
                let pct = v_top / top_val * 100.0;
                painter.text(
                    pos2(cx, 0.5 * (y0 + y1)),
                    Align2::CENTER_CENTER,
                    format!("{v_top:.0} ({pct:.1}%)"),
                    FontId::proportional(11.5),
                    Color32::WHITE,
                );
            }
            if !mesh.vertices.is_empty() {
                painter.add(Shape::mesh(mesh));
            }
            let _ = &self.id_salt;
        });
    }
}

fn compute_ohlc_bounds(bars: &[OhlcBar]) -> PlotBounds {
    if bars.is_empty() {
        return PlotBounds::NOTHING;
    }
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for b in bars {
        if b.x.is_finite() {
            min_x = min_x.min(b.x);
            max_x = max_x.max(b.x);
        }
        if b.low.is_finite() {
            min_y = min_y.min(b.low);
        }
        if b.high.is_finite() {
            max_y = max_y.max(b.high);
        }
    }
    if min_x.is_finite() && min_y.is_finite() {
        let px = (max_x - min_x).max(1.0) * 0.02;
        let py = (max_y - min_y).max(1.0) * 0.04;
        PlotBounds::from_min_max([min_x - px, min_y - py], [max_x + px, max_y + py])
    } else {
        PlotBounds::NOTHING
    }
}

fn compute_volume_bounds(bars: &[OhlcBar], volume: &[f64]) -> PlotBounds {
    let n = bars.len().min(volume.len());
    if n == 0 {
        return PlotBounds::NOTHING;
    }
    let min_x = bars[0].x;
    let max_x = bars[n - 1].x;
    let max_v = volume[..n]
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(0.0_f64, f64::max)
        .max(1.0);
    PlotBounds::from_min_max([min_x, 0.0], [max_x, max_v * 1.05])
}
