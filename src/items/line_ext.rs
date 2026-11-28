use core::hash::Hash;
use std::ops::RangeInclusive;
use std::sync::{Arc, Mutex};

use egui::{Color32, Pos2, Rect, Shape, Stroke, Ui};
use egui_plot::{
    ItemId, LineStyle, PlotBounds, PlotGeometry, PlotItem, PlotItemBase, PlotPoint, PlotTransform,
};

use crate::data::{PlotCache, SeriesBuffer, ViewKey, decimate_line};

/// Default line color when none is specified (first palette cycle color).
const DEFAULT_LINE_COLOR: Color32 = Color32::from_rgb(0, 114, 189);

/// Extended line series for [`egui_plot::Plot`].
///
/// Counterpart to [`egui_plot::Line`] providing:
/// - Retained [`SeriesBuffer`] storage (`Arc<[f64]>` with generation ID, zero per-frame point copies),
/// - View-keyed M4 level-of-detail decimation (`decimate_line`) cached across idle/unchanged frames,
/// - Safe splitting across non-finite (`NaN` / `Inf`) gaps inside a single legend entry.
pub struct LineExt {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    series: SeriesBuffer,
    stroke: Stroke,
    style: LineStyle,
    decimate: bool,
    cache: Mutex<PlotCache<Arc<Vec<[f64; 2]>>>>,
}

impl Clone for LineExt {
    /// Clones share the series data; each clone starts with an empty local LOD cache.
    fn clone(&self) -> Self {
        Self {
            base: self.base.clone(),
            id: self.id,
            highlight: self.highlight,
            series: self.series.clone(),
            stroke: self.stroke,
            style: self.style,
            decimate: self.decimate,
            cache: Mutex::new(PlotCache::new()),
        }
    }
}

impl LineExt {
    /// Creates a new [`LineExt`] from a retained [`SeriesBuffer`].
    #[must_use]
    pub fn new(name: impl Into<String>, series: SeriesBuffer) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            series,
            stroke: Stroke::new(1.5, DEFAULT_LINE_COLOR),
            style: LineStyle::Solid,
            decimate: true,
            cache: Mutex::new(PlotCache::new()),
        }
    }

    /// Convenience constructor from owned `x` and `y` vectors.
    #[must_use]
    pub fn from_vecs(name: impl Into<String>, x: Vec<f64>, y: Vec<f64>) -> Self {
        Self::new(name, SeriesBuffer::from_vecs(x, y))
    }

    /// Sets the stroke width and color.
    #[inline]
    #[must_use]
    pub fn stroke(mut self, stroke: impl Into<Stroke>) -> Self {
        self.stroke = stroke.into();
        self
    }

    /// Sets the stroke width in UI points.
    #[inline]
    #[must_use]
    pub const fn width(mut self, width: f32) -> Self {
        self.stroke.width = width;
        self
    }

    /// Sets the line color.
    #[inline]
    #[must_use]
    pub fn color(mut self, color: impl Into<Color32>) -> Self {
        self.stroke.color = color.into();
        self
    }

    /// Sets the [`LineStyle`] (`Solid`, `Dashed`, `Dotted`).
    #[inline]
    #[must_use]
    pub const fn style(mut self, style: LineStyle) -> Self {
        self.style = style;
        self
    }

    /// Enables or disables automatic viewport M4 decimation (enabled by default).
    #[inline]
    #[must_use]
    pub const fn decimate(mut self, enabled: bool) -> Self {
        self.decimate = enabled;
        self
    }

    /// Highlights this item.
    #[inline]
    #[must_use]
    pub const fn highlight(mut self, highlight: bool) -> Self {
        self.highlight = highlight;
        self
    }

    /// Sets an explicit [`ItemId`] for this item within the plot.
    #[inline]
    #[must_use]
    pub fn id(mut self, id: impl Hash) -> Self {
        self.id = ItemId::new(id);
        self
    }

    /// Returns a reference to the underlying [`SeriesBuffer`].
    #[inline]
    #[must_use]
    pub const fn series(&self) -> &SeriesBuffer {
        &self.series
    }

    /// Returns `(hits, misses)` of the internal view-keyed LOD cache.
    #[must_use]
    pub fn cache_stats(&self) -> (u64, u64) {
        let guard = self.cache.lock().expect("line_ext cache lock");
        (guard.hits(), guard.misses())
    }

    fn resolved_points(&self, ui: &Ui, transform: &PlotTransform) -> Arc<Vec<[f64; 2]>> {
        #[derive(Clone)]
        struct CtxCachedLine {
            key: ViewKey,
            points: Arc<Vec<[f64; 2]>>,
        }

        let b = transform.bounds();
        let frame = *transform.frame();
        let view = [b.min()[0], b.max()[0], b.min()[1], b.max()[1]];
        let px = [
            frame.width().round().max(1.0) as u32,
            frame.height().round().max(1.0) as u32,
        ];
        let key = ViewKey::new(self.series.generation(), view, px);

        let ctx_id = egui::Id::unique(("egui_plot_ext_line", self.id.value()));
        if let Some(cached) = ui.ctx().data_mut(|d| d.get_temp::<CtxCachedLine>(ctx_id))
            && cached.key == key
        {
            return cached.points;
        }

        let mut cache = self.cache.lock().expect("line_ext cache lock");
        let pts = Arc::clone(cache.get_or_compute(key, || {
            let pts = if self.decimate {
                decimate_line(
                    self.series.x(),
                    self.series.y(),
                    self.series.is_sorted_x(),
                    view[0],
                    view[1],
                    px[0] as usize,
                )
            } else {
                self.series
                    .x()
                    .iter()
                    .copied()
                    .zip(self.series.y().iter().copied())
                    .map(|(x, y)| [x, y])
                    .collect()
            };
            Arc::new(pts)
        }));
        ui.ctx().data_mut(|d| {
            d.insert_temp(
                ctx_id,
                CtxCachedLine {
                    key,
                    points: Arc::clone(&pts),
                },
            );
        });
        pts
    }

    fn emit_run(&self, run: Vec<Pos2>, stroke: Stroke, shapes: &mut Vec<Shape>) {
        match run.len() {
            0 => {}
            1 => {
                shapes.push(Shape::circle_filled(run[0], stroke.width * 0.5, stroke.color));
            }
            2 => {
                if self.style == LineStyle::Solid {
                    shapes.push(Shape::line_segment([run[0], run[1]], stroke));
                } else {
                    self.emit_styled_run(run, stroke, shapes);
                }
            }
            _ => self.emit_styled_run(run, stroke, shapes),
        }
    }

    fn emit_styled_run(&self, run: Vec<Pos2>, stroke: Stroke, shapes: &mut Vec<Shape>) {
        match self.style {
            LineStyle::Solid => shapes.push(Shape::line(run, stroke)),
            LineStyle::Dotted { spacing } => {
                shapes.extend(Shape::dotted_line(&run, stroke.color, spacing, stroke.width));
            }
            LineStyle::Dashed { length } => {
                let golden_ratio = std::f32::consts::GOLDEN_RATIO - 1.0;
                shapes.extend(Shape::dashed_line(
                    &run,
                    stroke,
                    length,
                    length * golden_ratio,
                ));
            }
        }
    }
}

impl PlotItem for LineExt {
    fn shapes(&self, ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        if self.series.is_empty() {
            return;
        }
        let mut stroke = self.stroke;
        if self.highlighted() {
            stroke.width *= 1.5;
        }
        let clip = ui.clip_rect();
        let points = self.resolved_points(ui, transform);
        let mut run: Vec<Pos2> = Vec::new();
        let mut prev_pos: Option<Pos2> = None;

        for &[x, y] in points.iter() {
            if x.is_finite() && y.is_finite() {
                let pos = transform.position_from_point(&PlotPoint::new(x, y));
                if pos.is_finite() {
                    if let Some(prev) = prev_pos {
                        if clip.intersects(Rect::from_two_pos(prev, pos)) {
                            if run.is_empty() {
                                run.push(prev);
                            }
                            run.push(pos);
                        } else if !run.is_empty() {
                            self.emit_run(std::mem::take(&mut run), stroke, shapes);
                        }
                    }
                    prev_pos = Some(pos);
                    continue;
                }
            }
            if let Some(single) = prev_pos.take()
                && run.is_empty()
                && clip.contains(single)
            {
                run.push(single);
            }
            if !run.is_empty() {
                self.emit_run(std::mem::take(&mut run), stroke, shapes);
            }
        }
        if let Some(single) = prev_pos
            && run.is_empty()
            && clip.contains(single)
        {
            run.push(single);
        }
        if !run.is_empty() {
            self.emit_run(run, stroke, shapes);
        }
    }

    fn initialize(&mut self, _x_range: RangeInclusive<f64>) {}

    fn color(&self) -> Color32 {
        self.stroke.color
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
        self.series
            .bounds()
            .map_or(PlotBounds::NOTHING, |[xmin, xmax, ymin, ymax]| {
                PlotBounds::from_min_max([xmin, ymin], [xmax, ymax])
            })
    }

    fn base(&self) -> &PlotItemBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut PlotItemBase {
        &mut self.base
    }
}
