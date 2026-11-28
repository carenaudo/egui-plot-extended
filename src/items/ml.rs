//! Machine-learning oriented plot items and helpers.
//!
//! - [`GraphPlot`]: weighted node-link diagrams (neural-network layers, attention graphs, knowledge graphs).
//! - [`WordCloud`]: spiral-packed word clouds sized by weight.
//! - [`LabeledPoints`]: point clouds with per-point hover text (embeddings, latent spaces).
//! - [`pareto_front`], [`pca_2d`], [`cosine_similarity`]: the numeric pieces behind them.

use core::hash::Hash;
use std::ops::RangeInclusive;
use std::sync::Arc;

use egui::{Color32, FontId, Galley, Id, Mesh, Pos2, Rect, Shape, Stroke, Ui, Vec2, pos2, vec2};
use egui_plot::{ItemId, PlotBounds, PlotGeometry, PlotItem, PlotItemBase, PlotPoint, PlotTransform};

use super::hierarchical::{NetworkEdge, compute_force_layout};
#[cfg(feature = "colormaps")]
use crate::color::Colormap;

/// Edges drawn at most; larger graphs keep the strongest by `|weight|`.
pub const MAX_DRAWN_EDGES: usize = 5_000;
/// Node names are drawn when the graph has at most this many nodes.
const MAX_NODE_LABELS: usize = 120;

fn finite_bounds(points: impl Iterator<Item = [f64; 2]>) -> PlotBounds {
    let mut b = PlotBounds::NOTHING;
    for [x, y] in points {
        if x.is_finite() && y.is_finite() {
            b.extend_with(&PlotPoint::new(x, y));
        }
    }
    b
}

// ---------------------------------------------------------------------------------------------
// Graph
// ---------------------------------------------------------------------------------------------

/// A weighted node-link diagram in data coordinates.
///
/// Nodes without a finite position are placed by a force-directed layout. Edge colour encodes the
/// weight's sign (blue positive, red negative) and its width and opacity the weight's magnitude.
#[derive(Clone)]
pub struct GraphPlot {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    pos: Arc<[[f64; 2]]>,
    labels: Arc<[String]>,
    /// `(src, dst, weight)`, weakest first so strong edges are painted on top.
    edges: Arc<[(u32, u32, f32)]>,
    max_abs_weight: f32,
    signed: bool,
    node_color: Color32,
    node_radius: f32,
    bounds: PlotBounds,
}

impl GraphPlot {
    /// Builds a graph. `edges` index into the nodes; `weights` may be empty (all edges weight 1).
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        x: &[f64],
        y: &[f64],
        edges: &[[usize; 2]],
        weights: &[f64],
        labels: Vec<String>,
    ) -> Self {
        let name = name.into();
        let n = x.len().min(y.len());
        let mut kept: Vec<(u32, u32, f32)> = edges
            .iter()
            .enumerate()
            .filter(|(_, [a, b])| *a < n && *b < n)
            .map(|(i, &[a, b])| {
                let w = weights.get(i).copied().filter(|w| w.is_finite()).unwrap_or(1.0);
                (a as u32, b as u32, w as f32)
            })
            .collect();
        kept.sort_by(|a, b| a.2.abs().total_cmp(&b.2.abs()));
        if kept.len() > MAX_DRAWN_EDGES {
            kept.drain(..kept.len() - MAX_DRAWN_EDGES);
        }
        let max_abs_weight = kept.iter().map(|e| e.2.abs()).fold(0.0_f32, f32::max);
        let signed = kept.iter().any(|e| e.2 < 0.0)
            || kept.iter().any(|e| (e.2 - kept[0].2).abs() > f32::EPSILON);

        let mut pos: Vec<[f64; 2]> = (0..n).map(|i| [x[i], y[i]]).collect();
        if pos.iter().any(|p| !p[0].is_finite() || !p[1].is_finite()) {
            let net: Vec<NetworkEdge> = kept
                .iter()
                .map(|&(a, b, w)| NetworkEdge {
                    src: a as usize,
                    dst: b as usize,
                    weight: w.abs().max(0.05),
                    directed: false,
                    curvature: 0.0,
                    color: None,
                })
                .collect();
            let layout = compute_force_layout(n, &net, 120);
            for (p, l) in pos.iter_mut().zip(layout) {
                if !p[0].is_finite() || !p[1].is_finite() {
                    *p = l;
                }
            }
        }
        let bounds = finite_bounds(pos.iter().copied());
        Self {
            id: ItemId::new(&name),
            base: PlotItemBase::new(name),
            highlight: false,
            pos: Arc::from(pos),
            labels: Arc::from(labels),
            edges: Arc::from(kept),
            max_abs_weight,
            signed,
            node_color: Color32::from_rgb(0, 114, 189),
            node_radius: 4.0,
            bounds,
        }
    }

    /// Sets the node fill colour.
    #[must_use]
    pub fn node_color(mut self, color: Color32) -> Self {
        self.node_color = color;
        self
    }

    /// Sets the node radius in points.
    #[must_use]
    pub fn node_radius(mut self, radius: f32) -> Self {
        self.node_radius = radius.max(0.5);
        self
    }

    /// Sets an explicit [`ItemId`].
    #[must_use]
    pub fn id(mut self, id: impl Hash) -> Self {
        self.id = ItemId::new(id);
        self
    }

    /// Resolved node positions (after any automatic layout).
    #[must_use]
    pub fn positions(&self) -> &[[f64; 2]] {
        &self.pos
    }

    /// Number of edges drawn (after decimation).
    #[must_use]
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    fn edge_stroke(&self, w: f32) -> Stroke {
        let t = if self.max_abs_weight > 0.0 {
            (w.abs() / self.max_abs_weight).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let base = if !self.signed {
            Color32::from_gray(120)
        } else if w >= 0.0 {
            Color32::from_rgb(33, 102, 172)
        } else {
            Color32::from_rgb(178, 24, 43)
        };
        let alpha = if self.signed { 0.15 + 0.85 * t } else { 0.6 };
        Stroke::new(0.4 + 2.6 * t, base.gamma_multiply(alpha))
    }
}

impl PlotItem for GraphPlot {
    fn shapes(&self, ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        let screen: Vec<Pos2> = self
            .pos
            .iter()
            .map(|&[x, y]| transform.position_from_point(&PlotPoint::new(x, y)))
            .collect();
        for &(a, b, w) in self.edges.iter() {
            shapes.push(Shape::line_segment([screen[a as usize], screen[b as usize]], self.edge_stroke(w)));
        }
        let r = if self.highlight { self.node_radius * 1.4 } else { self.node_radius };
        let outline = Stroke::new(1.0, Color32::from_gray(40));
        for &p in &screen {
            shapes.push(Shape::circle_filled(p, r, self.node_color));
            shapes.push(Shape::circle_stroke(p, r, outline));
        }
        if screen.len() <= MAX_NODE_LABELS && !self.labels.is_empty() {
            let font = FontId::proportional(11.0);
            let color = ui.visuals().text_color();
            for (p, label) in screen.iter().zip(self.labels.iter()) {
                if label.is_empty() {
                    continue;
                }
                let galley = ui.painter().layout_no_wrap(label.clone(), font.clone(), color);
                let at = *p + vec2(-galley.size().x * 0.5, r + 2.0);
                shapes.push(Shape::galley(at, galley, color));
            }
        }
    }

    fn initialize(&mut self, _x_range: RangeInclusive<f64>) {}

    fn color(&self) -> Color32 {
        self.node_color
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

// ---------------------------------------------------------------------------------------------
// Word cloud
// ---------------------------------------------------------------------------------------------

/// One placed word of a [`WordCloud`] layout, in pixels relative to the layout area's top-left.
#[derive(Clone, Debug, PartialEq)]
pub struct WordPlacement {
    /// Index of the word in the input.
    pub index: usize,
    /// Top-left corner of the word's box.
    pub min: Pos2,
    /// Box size.
    pub size: Vec2,
    /// Font size in points.
    pub font_size: f32,
}

/// Packs words along an Archimedean spiral from the centre, largest first.
///
/// `measure(word, font_size)` returns the size of a word's box. Words that do not fit are left
/// out, so the result may be shorter than the input. The layout is deterministic.
pub fn layout_words(
    words: &[String],
    weights: &[f64],
    area: Vec2,
    max_words: usize,
    mut measure: impl FnMut(&str, f32) -> Vec2,
) -> Vec<WordPlacement> {
    let mut order: Vec<usize> = (0..words.len().min(weights.len()))
        .filter(|&i| weights[i].is_finite() && weights[i] > 0.0 && !words[i].trim().is_empty())
        .collect();
    order.sort_by(|&a, &b| weights[b].total_cmp(&weights[a]).then(a.cmp(&b)));
    order.truncate(max_words);
    let Some(&top) = order.first() else {
        return Vec::new();
    };
    let w_max = weights[top];
    let max_font = (area.y / 6.0).clamp(14.0, 96.0);
    let min_font = 9.0_f32.min(max_font);

    const CELL: f32 = 24.0;
    let cols = (area.x / CELL).ceil().max(1.0) as usize;
    let rows = (area.y / CELL).ceil().max(1.0) as usize;
    let mut grid: Vec<Vec<usize>> = vec![Vec::new(); cols * rows];
    let mut placed: Vec<WordPlacement> = Vec::with_capacity(order.len());
    let center = pos2(area.x * 0.5, area.y * 0.5);
    let aspect = (area.y / area.x.max(1.0)).clamp(0.3, 3.0);

    for &i in &order {
        let t = (weights[i] / w_max).sqrt() as f32;
        let font = min_font + (max_font - min_font) * t;
        let size = measure(&words[i], font) + vec2(4.0, 2.0);
        if size.x > area.x || size.y > area.y {
            continue;
        }
        let mut theta = 0.0_f32;
        let step_r = 2.0_f32;
        let max_r = area.length();
        while step_r * theta / std::f32::consts::TAU * 6.0 < max_r {
            let r = step_r * theta / std::f32::consts::TAU * 6.0;
            let c = center + vec2(r * theta.cos(), r * theta.sin() * aspect);
            let rect = Rect::from_center_size(c, size);
            theta += 0.35_f32.min(8.0 / (r + 1.0)).max(0.05);
            if rect.min.x < 0.0 || rect.min.y < 0.0 || rect.max.x > area.x || rect.max.y > area.y {
                continue;
            }
            let (c0, c1) = ((rect.min.x / CELL) as usize, ((rect.max.x / CELL) as usize).min(cols - 1));
            let (r0, r1) = ((rect.min.y / CELL) as usize, ((rect.max.y / CELL) as usize).min(rows - 1));
            let collides = (r0..=r1).any(|gr| {
                (c0..=c1).any(|gc| {
                    grid[gr * cols + gc].iter().any(|&k| {
                        Rect::from_min_size(placed[k].min, placed[k].size).intersects(rect)
                    })
                })
            });
            if collides {
                continue;
            }
            let k = placed.len();
            for gr in r0..=r1 {
                for gc in c0..=c1 {
                    grid[gr * cols + gc].push(k);
                }
            }
            placed.push(WordPlacement {
                index: i,
                min: rect.min,
                size,
                font_size: font,
            });
            break;
        }
    }
    placed
}

#[derive(Clone)]
struct CachedCloud {
    key: (u64, [u32; 3]),
    words: Arc<Vec<(Pos2, Arc<Galley>)>>,
}

/// A word cloud sized by weight. It fills the plot frame and ignores zoom and pan, so hosts
/// usually hide the axes and grid of a panel that shows one.
#[derive(Clone)]
pub struct WordCloud {
    base: PlotItemBase,
    id: ItemId,
    words: Arc<[String]>,
    weights: Arc<[f64]>,
    colors: Arc<[Color32]>,
    max_words: usize,
    data_key: u64,
}

impl WordCloud {
    /// Creates a word cloud. Non-positive and non-finite weights are skipped.
    #[must_use]
    pub fn new(name: impl Into<String>, words: Vec<String>, weights: Vec<f64>) -> Self {
        let name = name.into();
        let n = words.len().min(weights.len());
        let data_key = crate::data::next_generation();
        Self {
            id: ItemId::new(&name),
            base: PlotItemBase::new(name),
            words: Arc::from(words),
            weights: Arc::from(weights),
            colors: Arc::from(default_word_colors(n)),
            max_words: 200,
            data_key,
        }
    }

    /// Colours words by weight with `colormap`, avoiding its palest end.
    #[cfg(feature = "colormaps")]
    #[must_use]
    pub fn colormap(mut self, colormap: Colormap) -> Self {
        let w_max = self
            .weights
            .iter()
            .copied()
            .filter(|w| w.is_finite())
            .fold(0.0_f64, f64::max);
        let colors: Vec<Color32> = self
            .weights
            .iter()
            .map(|&w| {
                let t = if w_max > 0.0 { (w / w_max).clamp(0.0, 1.0) } else { 0.5 };
                colormap.sample(0.15 + 0.7 * (1.0 - t))
            })
            .collect();
        self.colors = Arc::from(colors);
        self
    }

    /// Keeps at most `n` of the heaviest words (default 200).
    #[must_use]
    pub fn max_words(mut self, n: usize) -> Self {
        self.max_words = n.max(1);
        self.data_key = crate::data::next_generation();
        self
    }

    /// Sets an explicit [`ItemId`].
    #[must_use]
    pub fn id(mut self, id: impl Hash) -> Self {
        self.id = ItemId::new(id);
        self
    }
}

fn default_word_colors(n: usize) -> Vec<Color32> {
    (0..n)
        .map(|i| super::DEFAULT_PALETTE[i % super::DEFAULT_PALETTE.len()])
        .collect()
}

impl PlotItem for WordCloud {
    fn shapes(&self, ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        let frame = *transform.frame();
        let ppp = ui.ctx().pixels_per_point();
        let key = (
            self.data_key,
            [frame.width().round() as u32, frame.height().round() as u32, ppp.to_bits()],
        );
        let ctx_id = Id::unique(("egui_plot_ext_wordcloud", self.id.value()));
        let cached = ui
            .ctx()
            .data_mut(|d| d.get_temp::<CachedCloud>(ctx_id))
            .filter(|c| c.key == key);
        let words = match cached {
            Some(c) => c.words,
            None => {
                let painter = ui.painter();
                let placements = layout_words(&self.words, &self.weights, frame.size(), self.max_words, |w, size| {
                    painter
                        .layout_no_wrap(w.to_owned(), FontId::proportional(size), Color32::WHITE)
                        .size()
                });
                let words: Vec<(Pos2, Arc<Galley>)> = placements
                    .iter()
                    .map(|p| {
                        let galley = painter.layout_no_wrap(
                            self.words[p.index].clone(),
                            FontId::proportional(p.font_size),
                            self.colors.get(p.index).copied().unwrap_or(Color32::GRAY),
                        );
                        (p.min.to_vec2().to_pos2() + vec2(2.0, 1.0), galley)
                    })
                    .collect();
                let words = Arc::new(words);
                ui.ctx().data_mut(|d| {
                    d.insert_temp(ctx_id, CachedCloud { key, words: Arc::clone(&words) });
                });
                words
            }
        };
        for (offset, galley) in words.iter() {
            shapes.push(Shape::galley(frame.min + offset.to_vec2(), Arc::clone(galley), Color32::GRAY));
        }
    }

    fn initialize(&mut self, _x_range: RangeInclusive<f64>) {}

    fn color(&self) -> Color32 {
        self.colors.first().copied().unwrap_or(Color32::GRAY)
    }

    fn highlight(&mut self) {}

    fn highlighted(&self) -> bool {
        false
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
        PlotBounds::from_min_max([0.0, 0.0], [1.0, 1.0])
    }

    fn base(&self) -> &PlotItemBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut PlotItemBase {
        &mut self.base
    }
}

// ---------------------------------------------------------------------------------------------
// Labelled points
// ---------------------------------------------------------------------------------------------

/// A single-colour point cloud whose points show their own text when hovered.
///
/// Small clouds (at most `label_limit` points) also print every label next to its point.
#[derive(Clone)]
pub struct LabeledPoints {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    xy: Arc<[[f64; 2]]>,
    labels: Arc<[String]>,
    color: Color32,
    radius: f32,
    label_limit: usize,
    bounds: PlotBounds,
}

impl LabeledPoints {
    /// Creates the item. `labels` may be shorter than the points (missing labels show coordinates).
    #[must_use]
    pub fn new(name: impl Into<String>, xy: Vec<[f64; 2]>, labels: Vec<String>) -> Self {
        let name = name.into();
        let bounds = finite_bounds(xy.iter().copied());
        Self {
            id: ItemId::new(&name),
            base: PlotItemBase::new(name),
            highlight: false,
            xy: Arc::from(xy),
            labels: Arc::from(labels),
            color: Color32::from_rgb(0, 114, 189),
            radius: 3.0,
            label_limit: 40,
            bounds,
        }
    }

    /// Sets the point colour.
    #[must_use]
    pub fn color(mut self, color: Color32) -> Self {
        self.color = color;
        self
    }

    /// Sets the point radius in points.
    #[must_use]
    pub fn radius(mut self, radius: f32) -> Self {
        self.radius = radius.max(0.5);
        self
    }

    /// Prints every label when the cloud has at most `n` points (default 40, `0` to never print).
    #[must_use]
    pub fn label_limit(mut self, n: usize) -> Self {
        self.label_limit = n;
        self
    }

    /// Sets an explicit [`ItemId`].
    #[must_use]
    pub fn id(mut self, id: impl Hash) -> Self {
        self.id = ItemId::new(id);
        self
    }
}

impl PlotItem for LabeledPoints {
    fn shapes(&self, ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        let frame = *transform.frame();
        let r = if self.highlight { self.radius * 1.4 } else { self.radius };
        let mut mesh = Mesh::default();
        let mut screen = Vec::with_capacity(self.xy.len());
        for &[x, y] in self.xy.iter() {
            let p = transform.position_from_point(&PlotPoint::new(x, y));
            screen.push(p);
            if !p.is_finite() || !frame.expand(r).contains(p) {
                continue;
            }
            // A diamond is 4 triangles' worth of vertices cheaper than a circle and reads the same at 3 px.
            let base = mesh.vertices.len() as u32;
            for d in [vec2(0.0, -r), vec2(r, 0.0), vec2(0.0, r), vec2(-r, 0.0)] {
                mesh.colored_vertex(p + d, self.color);
            }
            mesh.add_triangle(base, base + 1, base + 2);
            mesh.add_triangle(base, base + 2, base + 3);
        }
        shapes.push(Shape::mesh(mesh));

        let text_color = ui.visuals().text_color();
        if self.xy.len() <= self.label_limit {
            let font = FontId::proportional(11.0);
            for (p, label) in screen.iter().zip(self.labels.iter()) {
                if p.is_finite() && frame.contains(*p) && !label.is_empty() {
                    let g = ui.painter().layout_no_wrap(label.clone(), font.clone(), text_color);
                    shapes.push(Shape::galley(*p + vec2(r + 2.0, -g.size().y * 0.5), g, text_color));
                }
            }
        }

        // Hover: the nearest point within 10 px shows its text in a small tooltip.
        let Some(pointer) = ui.ctx().pointer_hover_pos().filter(|p| frame.contains(*p)) else {
            return;
        };
        let nearest = screen
            .iter()
            .enumerate()
            .filter(|(_, p)| p.is_finite())
            .map(|(i, p)| (i, p.distance_sq(pointer)))
            .min_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((i, d2)) = nearest
            && d2 <= 100.0
        {
            let p = screen[i];
            shapes.push(Shape::circle_stroke(p, r + 3.0, Stroke::new(1.5, text_color)));
            let text = self
                .labels
                .get(i)
                .filter(|l| !l.is_empty())
                .cloned()
                .unwrap_or_else(|| format!("({:.3}, {:.3})", self.xy[i][0], self.xy[i][1]));
            let name = self.name();
            let text = if name.is_empty() { text } else { format!("{text}\n{name}") };
            let g = ui.painter().layout_no_wrap(text, FontId::proportional(12.0), text_color);
            let mut rect = Rect::from_min_size(p + vec2(10.0, -10.0 - g.size().y), g.size() + vec2(8.0, 6.0));
            if rect.max.x > frame.max.x {
                rect = rect.translate(vec2(-rect.width() - 20.0, 0.0));
            }
            if rect.min.y < frame.min.y {
                rect = rect.translate(vec2(0.0, rect.height() + 20.0));
            }
            shapes.push(Shape::rect_filled(rect, 3.0, ui.visuals().extreme_bg_color));
            shapes.push(Shape::rect_stroke(
                rect,
                3.0,
                Stroke::new(1.0, self.color),
                egui::StrokeKind::Inside,
            ));
            shapes.push(Shape::galley(rect.min + vec2(4.0, 3.0), g, text_color));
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

// ---------------------------------------------------------------------------------------------
// Numeric helpers
// ---------------------------------------------------------------------------------------------

/// Indices of the non-dominated points when minimising both `x` and `y`, sorted by `x`.
#[must_use]
pub fn pareto_front(x: &[f64], y: &[f64]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..x.len().min(y.len()))
        .filter(|&i| x[i].is_finite() && y[i].is_finite())
        .collect();
    idx.sort_by(|&a, &b| x[a].total_cmp(&x[b]).then(y[a].total_cmp(&y[b])));
    let mut front = Vec::new();
    let mut best_y = f64::INFINITY;
    for i in idx {
        if y[i] < best_y {
            best_y = y[i];
            front.push(i);
        }
    }
    front
}

/// Projects the rows of a row-major `n x d` matrix onto its first two principal components.
///
/// Uses block power iteration on the centred data, so the cost is `O(n * d)` per iteration and no
/// `d x d` covariance matrix is formed. Returns the scores and each component's share of variance.
#[must_use]
pub fn pca_2d(values: &[f64], n: usize, d: usize) -> (Vec<[f64; 2]>, [f64; 2]) {
    if n == 0 || d == 0 || values.len() < n * d {
        return (Vec::new(), [0.0, 0.0]);
    }
    let mut mean = vec![0.0; d];
    for row in values.chunks_exact(d).take(n) {
        for (m, v) in mean.iter_mut().zip(row) {
            *m += if v.is_finite() { *v } else { 0.0 };
        }
    }
    for m in &mut mean {
        *m /= n as f64;
    }
    let x = |i: usize, j: usize| {
        let v = values[i * d + j];
        if v.is_finite() { v - mean[j] } else { 0.0 }
    };
    let total_var: f64 = (0..n).map(|i| (0..d).map(|j| x(i, j).powi(2)).sum::<f64>()).sum();
    if d == 1 {
        return ((0..n).map(|i| [x(i, 0), 0.0]).collect(), [1.0, 0.0]);
    }

    // Deterministic, non-degenerate start vectors.
    let mut v1: Vec<f64> = (0..d).map(|j| 1.0 + (j as f64 * 0.618).fract()).collect();
    let mut v2: Vec<f64> = (0..d).map(|j| if j % 2 == 0 { 1.0 } else { -1.0 } * (1.0 + j as f64 / d as f64)).collect();
    let normalize = |v: &mut Vec<f64>| {
        let norm = v.iter().map(|a| a * a).sum::<f64>().sqrt();
        if norm > 0.0 {
            v.iter_mut().for_each(|a| *a /= norm);
        }
    };
    let apply = |v: &[f64]| -> Vec<f64> {
        // Xᵀ (X v)
        let xv: Vec<f64> = (0..n).map(|i| (0..d).map(|j| x(i, j) * v[j]).sum()).collect();
        let mut out = vec![0.0; d];
        for (i, s) in xv.iter().enumerate() {
            for (j, o) in out.iter_mut().enumerate() {
                *o += x(i, j) * s;
            }
        }
        out
    };
    normalize(&mut v1);
    normalize(&mut v2);
    let iterations = if n * d > 1_000_000 { 25 } else { 60 };
    for _ in 0..iterations {
        v1 = apply(&v1);
        normalize(&mut v1);
        v2 = apply(&v2);
        let dot: f64 = v1.iter().zip(&v2).map(|(a, b)| a * b).sum();
        v2.iter_mut().zip(&v1).for_each(|(b, a)| *b -= dot * a);
        normalize(&mut v2);
    }
    let scores: Vec<[f64; 2]> = (0..n)
        .map(|i| {
            let (mut a, mut b) = (0.0, 0.0);
            for j in 0..d {
                let v = x(i, j);
                a += v * v1[j];
                b += v * v2[j];
            }
            [a, b]
        })
        .collect();
    let explained = if total_var > 0.0 {
        let s1: f64 = scores.iter().map(|s| s[0] * s[0]).sum();
        let s2: f64 = scores.iter().map(|s| s[1] * s[1]).sum();
        [s1 / total_var, s2 / total_var]
    } else {
        [0.0, 0.0]
    };
    (scores, explained)
}

/// Cosine similarity between every pair of rows of a row-major `n x d` matrix (`n x n`, row-major).
#[must_use]
pub fn cosine_similarity(values: &[f64], n: usize, d: usize) -> Vec<f64> {
    if values.len() < n * d {
        return Vec::new();
    }
    let rows: Vec<&[f64]> = values.chunks_exact(d.max(1)).take(n).collect();
    let norms: Vec<f64> = rows
        .iter()
        .map(|r| r.iter().filter(|v| v.is_finite()).map(|v| v * v).sum::<f64>().sqrt())
        .collect();
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in i..n {
            let dot: f64 = rows[i]
                .iter()
                .zip(rows[j])
                .filter(|(a, b)| a.is_finite() && b.is_finite())
                .map(|(a, b)| a * b)
                .sum();
            let s = if norms[i] > 0.0 && norms[j] > 0.0 { dot / (norms[i] * norms[j]) } else { 0.0 };
            out[i * n + j] = s;
            out[j * n + i] = s;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pareto_front_keeps_only_non_dominated_points() {
        let x = [1.0, 2.0, 3.0, 2.5, 4.0];
        let y = [5.0, 3.0, 1.0, 4.0, 0.5];
        assert_eq!(pareto_front(&x, &y), vec![0, 1, 2, 4]);
    }

    #[test]
    fn pca_finds_the_dominant_direction() {
        // Points along (1, 1, 0) with a little noise in z.
        let n = 200;
        let mut v = Vec::new();
        for i in 0..n {
            let t = i as f64 / n as f64 - 0.5;
            v.extend([t, t, 0.01 * ((i * 7919) % 13) as f64]);
        }
        let (scores, explained) = pca_2d(&v, n, 3);
        assert_eq!(scores.len(), n);
        assert!(explained[0] > 0.95, "{explained:?}");
        let spread = scores.iter().map(|s| s[0].abs()).fold(0.0, f64::max);
        assert!((spread - 0.5 * 2f64.sqrt()).abs() < 0.02, "{spread}");
    }

    #[test]
    fn cosine_similarity_is_symmetric_with_unit_diagonal() {
        let v = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let s = cosine_similarity(&v, 3, 2);
        assert!((s[0] - 1.0).abs() < 1e-12 && (s[4] - 1.0).abs() < 1e-12);
        assert!(s[1].abs() < 1e-12);
        assert!((s[2] - s[6]).abs() < 1e-12 && (s[2] - 0.5f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn word_layout_is_deterministic_and_never_overlaps() {
        let words: Vec<String> = (0..120).map(|i| format!("word{i}")).collect();
        let weights: Vec<f64> = (0..120).map(|i| 1.0 / (1.0 + i as f64)).collect();
        let measure = |w: &str, size: f32| vec2(w.len() as f32 * size * 0.55, size * 1.2);
        let a = layout_words(&words, &weights, vec2(800.0, 500.0), 200, measure);
        let b = layout_words(&words, &weights, vec2(800.0, 500.0), 200, measure);
        assert_eq!(a, b);
        assert!(a.len() > 60, "placed {}", a.len());
        assert_eq!(a[0].index, 0, "heaviest word is placed first");
        for (i, p) in a.iter().enumerate() {
            let r = Rect::from_min_size(p.min, p.size);
            assert!(r.min.x >= 0.0 && r.min.y >= 0.0 && r.max.x <= 800.0 && r.max.y <= 500.0);
            for q in &a[i + 1..] {
                assert!(!r.intersects(Rect::from_min_size(q.min, q.size)), "{p:?} overlaps {q:?}");
            }
        }
    }

    #[test]
    fn graphs_place_unpositioned_nodes_and_cap_edges() {
        let n = 200;
        let x = vec![f64::NAN; n];
        let edges: Vec<[usize; 2]> = (0..n).flat_map(|a| (0..n).map(move |b| [a, b])).take(20_000).collect();
        let weights: Vec<f64> = (0..edges.len()).map(|i| (i as f64).sin()).collect();
        let g = GraphPlot::new("g", &x, &x, &edges, &weights, vec![]);
        assert!(g.positions().iter().all(|p| p[0].is_finite() && p[1].is_finite()));
        assert_eq!(g.edge_count(), MAX_DRAWN_EDGES);
    }
}
