use core::fmt;
use std::collections::VecDeque;
use std::f32::consts::TAU;

use egui::{
    Align2, Color32, FontId, Id, Mesh, Pos2, Rect, Sense, Shape, Stroke, Ui, pos2, vec2,
};

#[cfg(feature = "colormaps")]
use crate::color::{ColorNorm, Colormap};
use crate::data::GridBuffer;
use crate::items::DEFAULT_PALETTE;

/// Tiling algorithm for [`Treemap`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum TreemapTiling {
    /// Squarified layout minimizing rectangle aspect ratios (Bruls et al., default).
    #[default]
    Squarified,
    /// Alternates vertical and horizontal slice strips by tree depth.
    SliceDice,
}

/// Tree node definition for [`Treemap`] and [`layout_treemap`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub struct TreemapNode {
    /// Display name.
    pub label: String,
    /// Parent node index (`None` for the root).
    pub parent: Option<usize>,
    /// Positive leaf weight (internal nodes default to sum of children if `0.0`).
    pub value: f64,
    /// Optional numeric scalar mapped through a [`Colormap`] when `colormaps` is active.
    pub color_val: Option<f64>,
}

/// Positioned rectangle produced by [`layout_treemap`].
#[derive(Clone, Debug, PartialEq)]
pub struct TreemapRect {
    /// Index of the source [`TreemapNode`].
    pub node_idx: usize,
    /// Node label.
    pub label: String,
    /// Screen-space rectangle.
    pub rect: Rect,
    /// Aggregated subtree weight.
    pub value: f64,
    /// Optional color value.
    pub color_val: Option<f64>,
    /// Tree depth relative to `root_idx`.
    pub depth: usize,
}

/// Computes hierarchical treemap rectangles starting from `root_idx` inside `bounds`.
#[must_use]
pub fn layout_treemap(
    nodes: &[TreemapNode],
    root_idx: usize,
    bounds: Rect,
    tiling: TreemapTiling,
) -> Vec<TreemapRect> {
    if root_idx >= nodes.len() || bounds.width() <= 1.0 || bounds.height() <= 1.0 {
        return Vec::new();
    }
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
    for (i, n) in nodes.iter().enumerate() {
        if let Some(p) = n.parent
            && p < nodes.len()
            && p != i
        {
            children[p].push(i);
        }
    }
    let mut totals = vec![0.0_f64; nodes.len()];
    compute_subtree_totals(root_idx, nodes, &children, &mut totals);

    let mut out = Vec::new();
    recurse_treemap(
        root_idx,
        0,
        bounds,
        nodes,
        &children,
        &totals,
        tiling,
        &mut out,
    );
    out
}

fn compute_subtree_totals(
    node: usize,
    nodes: &[TreemapNode],
    children: &[Vec<usize>],
    totals: &mut [f64],
) -> f64 {
    if children[node].is_empty() {
        totals[node] = nodes[node].value.max(0.0);
        return totals[node];
    }
    let sum: f64 = children[node]
        .iter()
        .map(|&ch| compute_subtree_totals(ch, nodes, children, totals))
        .sum();
    totals[node] = sum.max(nodes[node].value.max(0.0));
    totals[node]
}

#[allow(clippy::too_many_arguments)]
fn recurse_treemap(
    node: usize,
    depth: usize,
    rect: Rect,
    nodes: &[TreemapNode],
    children: &[Vec<usize>],
    totals: &[f64],
    tiling: TreemapTiling,
    out: &mut Vec<TreemapRect>,
) {
    let inner = rect.shrink(2.0);
    if inner.width() <= 1.0 || inner.height() <= 1.0 {
        return;
    }
    out.push(TreemapRect {
        node_idx: node,
        label: nodes[node].label.clone(),
        rect: inner,
        value: totals[node],
        color_val: nodes[node].color_val,
        depth,
    });
    let ch = &children[node];
    if ch.is_empty() {
        return;
    }

    let mut positive: Vec<usize> = ch.iter().copied().filter(|&c| totals[c] > 0.0).collect();
    if positive.is_empty() {
        return;
    }
    let header_pad = if depth == 0 { 0.0 } else { 14.0_f32.min(inner.height() * 0.25) };
    let child_bounds = Rect::from_min_max(
        pos2(inner.left(), inner.top() + header_pad),
        inner.right_bottom(),
    );
    if child_bounds.width() <= 2.0 || child_bounds.height() <= 2.0 {
        return;
    }

    match tiling {
        TreemapTiling::SliceDice => {
            let total: f64 = positive.iter().map(|&c| totals[c]).sum();
            let horizontal = depth.is_multiple_of(2);
            let mut cursor = if horizontal {
                child_bounds.left()
            } else {
                child_bounds.top()
            };
            for c in positive {
                let frac = (totals[c] / total) as f32;
                let sub = if horizontal {
                    let w = child_bounds.width() * frac;
                    let r = Rect::from_min_max(
                        pos2(cursor, child_bounds.top()),
                        pos2(cursor + w, child_bounds.bottom()),
                    );
                    cursor += w;
                    r
                } else {
                    let h = child_bounds.height() * frac;
                    let r = Rect::from_min_max(
                        pos2(child_bounds.left(), cursor),
                        pos2(child_bounds.right(), cursor + h),
                    );
                    cursor += h;
                    r
                };
                recurse_treemap(c, depth + 1, sub, nodes, children, totals, tiling, out);
            }
        }
        TreemapTiling::Squarified => {
            positive.sort_by(|&a, &b| totals[b].total_cmp(&totals[a]));
            let mut rects = vec![Rect::NOTHING; positive.len()];
            let areas: Vec<f64> = {
                let total_val: f64 = positive.iter().map(|&c| totals[c]).sum();
                let total_px = child_bounds.width() as f64 * child_bounds.height() as f64;
                positive
                    .iter()
                    .map(|&c| (totals[c] / total_val) * total_px)
                    .collect()
            };
            squarify_slice(&areas, child_bounds, &mut rects);
            for (ci, sub) in positive.into_iter().zip(rects) {
                recurse_treemap(ci, depth + 1, sub, nodes, children, totals, tiling, out);
            }
        }
    }
}

fn squarify_slice(areas: &[f64], mut rect: Rect, out_rects: &mut [Rect]) {
    let mut start = 0usize;
    while start < areas.len() {
        let short_side = (rect.width().min(rect.height()) as f64).max(1.0);
        let horizontal_row = rect.width() >= rect.height();

        let mut end = start + 1;
        let mut row_sum = areas[start];
        let mut best_worst = worst_aspect(row_sum, areas[start], areas[start], short_side);

        while end < areas.len() {
            let next_sum = row_sum + areas[end];
            let next_worst = worst_aspect(next_sum, areas[start], areas[end], short_side);
            if next_worst <= best_worst {
                row_sum = next_sum;
                best_worst = next_worst;
                end += 1;
            } else {
                break;
            }
        }

        let row_thickness = (row_sum / short_side) as f32;
        if horizontal_row {
            let strip_w = row_thickness.min(rect.width());
            let mut y = rect.top();
            for i in start..end {
                let h = if strip_w > 0.0 {
                    (areas[i] as f32 / strip_w).min(rect.bottom() - y)
                } else {
                    0.0
                };
                out_rects[i] = Rect::from_min_max(pos2(rect.left(), y), pos2(rect.left() + strip_w, y + h));
                y += h;
            }
            rect.min.x += strip_w;
        } else {
            let strip_h = row_thickness.min(rect.height());
            let mut x = rect.left();
            for i in start..end {
                let w = if strip_h > 0.0 {
                    (areas[i] as f32 / strip_h).min(rect.right() - x)
                } else {
                    0.0
                };
                out_rects[i] = Rect::from_min_max(pos2(x, rect.top()), pos2(x + w, rect.top() + strip_h));
                x += w;
            }
            rect.min.y += strip_h;
        }
        start = end;
    }
}

fn worst_aspect(sum: f64, max_a: f64, min_a: f64, side: f64) -> f64 {
    let w2 = side * side;
    let s2 = (sum * sum).max(1e-12);
    let r1 = (w2 * max_a) / s2;
    let r2 = s2 / (w2 * min_a.max(1e-12));
    r1.max(r2)
}

/// Interactive hierarchical Treemap widget (`plotly.Treemap`, `squarify`) with click-to-zoom drill-down.
pub struct Treemap {
    id_salt: String,
    nodes: Vec<TreemapNode>,
    tiling: TreemapTiling,
    click_to_zoom: bool,
    palette: Vec<Color32>,
    #[cfg(feature = "colormaps")]
    colormap: Option<Colormap>,
    #[cfg(feature = "colormaps")]
    norm: Option<ColorNorm>,
    title: Option<String>,
}

impl Treemap {
    /// Creates a [`Treemap`] from hierarchical [`TreemapNode`]s (`nodes[0]` is default root).
    #[must_use]
    pub fn new(id_salt: impl Into<String>, nodes: Vec<TreemapNode>) -> Self {
        Self {
            id_salt: id_salt.into(),
            nodes,
            tiling: TreemapTiling::Squarified,
            click_to_zoom: true,
            palette: DEFAULT_PALETTE.to_vec(),
            #[cfg(feature = "colormaps")]
            colormap: None,
            #[cfg(feature = "colormaps")]
            norm: None,
            title: None,
        }
    }

    /// Sets [`TreemapTiling`] (`Squarified` or `SliceDice`).
    #[inline]
    #[must_use]
    pub const fn tiling(mut self, tiling: TreemapTiling) -> Self {
        self.tiling = tiling;
        self
    }

    /// Enables click-to-zoom into internal/child subtrees (default `true`).
    #[inline]
    #[must_use]
    pub const fn click_to_zoom(mut self, enable: bool) -> Self {
        self.click_to_zoom = enable;
        self
    }

    /// Uses `colormap` to color tiles by `TreemapNode::color_val`.
    #[cfg(feature = "colormaps")]
    #[must_use]
    pub fn colormap(mut self, colormap: Colormap) -> Self {
        self.colormap = Some(colormap);
        self
    }

    /// Sets explicit [`ColorNorm`].
    #[cfg(feature = "colormaps")]
    #[must_use]
    pub fn norm(mut self, norm: ColorNorm) -> Self {
        self.norm = Some(norm);
        self
    }

    /// Sets centered figure title.
    #[must_use]
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Renders the treemap inside `ui`.
    pub fn show(&self, ui: &mut Ui) {
        if self.nodes.is_empty() {
            return;
        }
        let zoom_id = Id::unique((&self.id_salt, "treemap_zoom"));
        let mut root_idx = ui
            .ctx()
            .data_mut(|d| d.get_temp::<usize>(zoom_id))
            .unwrap_or(0)
            .min(self.nodes.len() - 1);

        ui.vertical(|ui| {
            if let Some(t) = &self.title {
                ui.vertical_centered(|ui| ui.heading(t));
            }
            if root_idx != 0 && self.click_to_zoom {
                ui.horizontal(|ui| {
                    if ui.button("⬆ Root").clicked() {
                        root_idx = 0;
                    }
                    ui.label(format!("Subtree: {}", self.nodes[root_idx].label));
                });
            }

            let avail_w = ui.available_width().max(180.0);
            let avail_h = ui.available_height().clamp(160.0, 560.0);
            let (rect, response) = ui.allocate_exact_size(vec2(avail_w, avail_h), Sense::click());
            let tiles = layout_treemap(&self.nodes, root_idx, rect, self.tiling);

            if self.click_to_zoom && response.clicked()
                && let Some(pos) = response.interact_pointer_pos()
                && let Some(hit) = tiles.iter().rev().find(|t| t.rect.contains(pos))
                && hit.node_idx != root_idx
            {
                root_idx = hit.node_idx;
            }
            ui.ctx().data_mut(|d| d.insert_temp(zoom_id, root_idx));

            #[cfg(feature = "colormaps")]
            let resolved_norm = if let Some(n) = &self.norm {
                Some(n.clone())
            } else {
                let mut lo = f64::INFINITY;
                let mut hi = f64::NEG_INFINITY;
                for n in &self.nodes {
                    if let Some(v) = n.color_val
                        && v.is_finite()
                    {
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                }
                lo.is_finite().then_some(if hi > lo {
                    ColorNorm::Linear { vmin: lo, vmax: hi }
                } else {
                    ColorNorm::Linear {
                        vmin: lo - 0.5,
                        vmax: lo + 0.5,
                    }
                })
            };

            let painter = ui.painter_at(rect);
            let mut mesh = Mesh::default();
            let mut label_draws = Vec::new();
            let bg = ui.visuals().panel_fill;

            for t in &tiles {
                if t.depth == 0 {
                    continue;
                }
                #[cfg(feature = "colormaps")]
                let fill = if let (Some(cmap), Some(norm), Some(cv)) =
                    (self.colormap, &resolved_norm, t.color_val)
                    && let Some(u) = norm.normalize(cv)
                {
                    cmap.sample(u)
                } else {
                    self.palette[t.node_idx % self.palette.len()]
                        .linear_multiply(1.0 - 0.1 * (t.depth.min(3) as f32))
                };
                #[cfg(not(feature = "colormaps"))]
                let fill = self.palette[t.node_idx % self.palette.len()]
                    .linear_multiply(1.0 - 0.1 * (t.depth.min(3) as f32));

                let b = mesh.vertices.len() as u32;
                mesh.colored_vertex(t.rect.left_top(), fill);
                mesh.colored_vertex(t.rect.right_top(), fill);
                mesh.colored_vertex(t.rect.right_bottom(), fill);
                mesh.colored_vertex(t.rect.left_bottom(), fill);
                mesh.add_triangle(b, b + 1, b + 2);
                mesh.add_triangle(b, b + 2, b + 3);
                painter.rect_stroke(
                    t.rect,
                    0.0,
                    Stroke::new(1.0, bg),
                    egui::StrokeKind::Inside,
                );

                if t.rect.width() >= 38.0 && t.rect.height() >= 18.0 {
                    label_draws.push((t.rect, t.label.clone()));
                }
            }
            if !mesh.vertices.is_empty() {
                painter.add(Shape::mesh(mesh));
            }
            for (tr, text) in label_draws {
                painter.text(
                    tr.left_top() + vec2(4.0, 3.0),
                    Align2::LEFT_TOP,
                    text,
                    FontId::proportional(11.0),
                    Color32::WHITE,
                );
            }
        });
    }
}

/// Stacked proportional Marimekko / Mosaic contingency chart (`ggmosaic`).
pub struct MosaicPlot {
    id_salt: String,
    row_labels: Vec<String>,
    col_labels: Vec<String>,
    grid: GridBuffer,
    palette: Vec<Color32>,
    gap_px: f32,
    title: Option<String>,
}

impl MosaicPlot {
    /// Creates a [`MosaicPlot`] from `row_labels × col_labels` non-negative counts.
    #[must_use]
    pub fn new(
        id_salt: impl Into<String>,
        row_labels: Vec<String>,
        col_labels: Vec<String>,
        grid: GridBuffer,
    ) -> Self {
        Self {
            id_salt: id_salt.into(),
            row_labels,
            col_labels,
            grid,
            palette: DEFAULT_PALETTE.to_vec(),
            gap_px: 3.0,
            title: None,
        }
    }

    /// Sets centered figure title.
    #[must_use]
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Renders stacked variable-width contingency rectangles inside `ui`.
    pub fn show(&self, ui: &mut Ui) {
        let rows = self.grid.rows();
        let cols = self.grid.cols();
        if rows == 0 || cols == 0 {
            return;
        }
        let col_sums: Vec<f64> = (0..cols)
            .map(|c| {
                (0..rows)
                    .map(|r| self.grid.get(r, c).unwrap_or(0.0).max(0.0))
                    .sum::<f64>()
            })
            .collect();
        let grand: f64 = col_sums.iter().sum::<f64>();
        if grand <= 0.0 {
            return;
        }

        ui.vertical(|ui| {
            if let Some(t) = &self.title {
                ui.vertical_centered(|ui| ui.heading(t));
            }
            let avail_w = ui.available_width().max(200.0);
            let avail_h = ui.available_height().clamp(160.0, 520.0);
            let (rect, response) = ui.allocate_exact_size(vec2(avail_w, avail_h), Sense::hover());
            let inner = rect.shrink2(vec2(16.0, 22.0));
            let painter = ui.painter_at(rect);
            let net_w = (inner.width() - self.gap_px * (cols.saturating_sub(1) as f32)).max(20.0);
            let text_col = ui.visuals().text_color();

            let mut mesh = Mesh::default();
            let mut cur_x = inner.left();
            let mut hover_tip: Option<(Pos2, String)> = None;

            for (c, &c_sum) in col_sums.iter().enumerate().take(cols) {
                let col_w = net_w * (c_sum / grand) as f32;
                let col_name = self.col_labels.get(c).cloned().unwrap_or_else(|| format!("C{c}"));
                painter.text(
                    pos2(cur_x + col_w * 0.5, inner.bottom() + 4.0),
                    Align2::CENTER_TOP,
                    &col_name,
                    FontId::proportional(11.0),
                    text_col,
                );

                if c_sum > 0.0 && col_w > 1.0 {
                    let net_h =
                        (inner.height() - self.gap_px * (rows.saturating_sub(1) as f32)).max(16.0);
                    let mut cur_y = inner.top();
                    for r in 0..rows {
                        let v = self.grid.get(r, c).unwrap_or(0.0).max(0.0);
                        let h = net_h * (v / c_sum) as f32;
                        let tile = Rect::from_min_max(pos2(cur_x, cur_y), pos2(cur_x + col_w, cur_y + h));
                        let col = self.palette[r % self.palette.len()];
                        let b = mesh.vertices.len() as u32;
                        mesh.colored_vertex(tile.left_top(), col);
                        mesh.colored_vertex(tile.right_top(), col);
                        mesh.colored_vertex(tile.right_bottom(), col);
                        mesh.colored_vertex(tile.left_bottom(), col);
                        mesh.add_triangle(b, b + 1, b + 2);
                        mesh.add_triangle(b, b + 2, b + 3);

                        if tile.width() >= 34.0 && tile.height() >= 16.0 {
                            let r_name = self.row_labels.get(r).cloned().unwrap_or_else(|| format!("R{r}"));
                            painter.text(
                                tile.center(),
                                Align2::CENTER_CENTER,
                                format!("{r_name}: {v:.0}"),
                                FontId::proportional(10.5),
                                Color32::WHITE,
                            );
                        }
                        if let Some(pos) = response.hover_pos()
                            && tile.contains(pos)
                        {
                            let r_name = self.row_labels.get(r).cloned().unwrap_or_else(|| format!("R{r}"));
                            hover_tip = Some((
                                pos,
                                format!("{col_name} / {r_name}: {v:.1} ({:.1}%)", v / c_sum * 100.0),
                            ));
                        }
                        cur_y += h + self.gap_px;
                    }
                }
                cur_x += col_w + self.gap_px;
            }
            if !mesh.vertices.is_empty() {
                painter.add(Shape::mesh(mesh));
            }
            if let Some((pos, tip)) = hover_tip {
                painter.text(
                    pos + vec2(8.0, -8.0),
                    Align2::LEFT_BOTTOM,
                    tip,
                    FontId::proportional(11.0),
                    text_col,
                );
            }
            let _ = &self.id_salt;
        });
    }
}

/// Directed flow link for [`SankeyPlot`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub struct SankeyLink {
    /// Source node index.
    pub source: usize,
    /// Target node index.
    pub target: usize,
    /// Non-negative flow weight.
    pub value: f64,
    /// Optional explicit ribbon color.
    pub color: Option<Color32>,
}

/// Validation / cycle-detection error returned by [`compute_sankey_layout`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SankeyError {
    /// No nodes supplied.
    EmptyGraph,
    /// Cycle detected when `break_cycles == false`.
    CycleDetected,
    /// Link referenced an out-of-bounds node or self-loop with non-positive value.
    InvalidLink {
        /// Index of the offending link.
        index: usize,
    },
}

impl fmt::Display for SankeyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyGraph => write!(f, "sankey graph has zero nodes"),
            Self::CycleDetected => {
                write!(f, "cycle detected in sankey graph; enable .break_cycles(true) or supply a DAG")
            }
            Self::InvalidLink { index } => write!(f, "invalid sankey link at index {index}"),
        }
    }
}

impl std::error::Error for SankeyError {}

/// Resolved oriented Sankey ribbon `(src_y0, src_y1, dst_y0, dst_y1, src_idx, dst_idx, value, color)`.
pub type SankeyRibbon = (f64, f64, f64, f64, usize, usize, f64, Option<Color32>);

/// Computed Sugiyama layer & vertical position layout for a [`SankeyPlot`].
#[derive(Clone, Debug, PartialEq)]
pub struct SankeyLayout {
    /// Total topological layer count.
    pub n_layers: usize,
    /// Topological layer assigned to each node.
    pub node_layer: Vec<usize>,
    /// Normalized vertical `[y0, y1]` span (`0.0..=1.0`) for each node.
    pub node_y: Vec<[f64; 2]>,
    /// Resolved oriented ribbon intervals `(src_y0, src_y1, dst_y0, dst_y1, src_idx, dst_idx, value, color)`.
    pub ribbons: Vec<SankeyRibbon>,
}

/// Computes DAG topological layering and barycenter node ordering for a Sankey / alluvial diagram.
pub fn compute_sankey_layout(
    n_nodes: usize,
    links: &[SankeyLink],
    break_cycles: bool,
    iterations: usize,
) -> Result<SankeyLayout, SankeyError> {
    if n_nodes == 0 {
        return Err(SankeyError::EmptyGraph);
    }

    let mut clean_links = Vec::with_capacity(links.len());
    for (i, l) in links.iter().enumerate() {
        if l.source >= n_nodes || l.target >= n_nodes || !l.value.is_finite() || l.value <= 0.0 {
            return Err(SankeyError::InvalidLink { index: i });
        }
        if l.source == l.target {
            if break_cycles {
                continue;
            }
            return Err(SankeyError::CycleDetected);
        }
        clean_links.push(l.clone());
    }

    // Kahn's topological sort; optionally orient back-edges forward if cycles exist.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    let mut indeg = vec![0usize; n_nodes];
    for (li, l) in clean_links.iter().enumerate() {
        adj[l.source].push(li);
        indeg[l.target] += 1;
    }

    let mut q: VecDeque<usize> = (0..n_nodes).filter(|&u| indeg[u] == 0).collect();
    let mut topo = Vec::with_capacity(n_nodes);
    while let Some(u) = q.pop_front() {
        topo.push(u);
        for &li in &adj[u] {
            let v = clean_links[li].target;
            indeg[v] = indeg[v].saturating_sub(1);
            if indeg[v] == 0 {
                q.push_back(v);
            }
        }
    }

    if topo.len() < n_nodes {
        if !break_cycles {
            return Err(SankeyError::CycleDetected);
        }
        // Fallback deterministic order breaking backward edges
        for u in 0..n_nodes {
            if !topo.contains(&u) {
                topo.push(u);
            }
        }
        for l in &mut clean_links {
            let ps = topo.iter().position(|&x| x == l.source).unwrap();
            let pt = topo.iter().position(|&x| x == l.target).unwrap();
            if ps > pt {
                core::mem::swap(&mut l.source, &mut l.target);
            }
        }
    }

    let mut node_layer = vec![0usize; n_nodes];
    for &u in &topo {
        for l in &clean_links {
            if l.source == u && node_layer[l.target] <= node_layer[u] {
                node_layer[l.target] = node_layer[u] + 1;
            }
        }
    }
    let n_layers = node_layer.iter().copied().max().unwrap_or(0) + 1;

    // Node flow weight = max(inflow, outflow)
    let mut inflow = vec![0.0_f64; n_nodes];
    let mut outflow = vec![0.0_f64; n_nodes];
    for l in &clean_links {
        outflow[l.source] += l.value;
        inflow[l.target] += l.value;
    }
    let node_val: Vec<f64> = (0..n_nodes)
        .map(|i| inflow[i].max(outflow[i]).max(1e-9))
        .collect();

    let mut layers: Vec<Vec<usize>> = vec![Vec::new(); n_layers];
    for (u, &ly) in node_layer.iter().enumerate() {
        layers[ly].push(u);
    }

    // Iterative barycenter crossing reduction
    let mut node_y = vec![[0.0, 0.0]; n_nodes];
    let place_layers = |layers: &[Vec<usize>], ny: &mut [[f64; 2]]| {
        for col in layers {
            let sum: f64 = col.iter().map(|&u| node_val[u]).sum::<f64>().max(1e-9);
            let gap = 0.04;
            let net = (1.0 - gap * (col.len().saturating_sub(1) as f64)).max(0.25);
            let mut y = 0.0;
            for &u in col {
                let h = (node_val[u] / sum) * net;
                ny[u] = [y, y + h];
                y += h + gap;
            }
        }
    };
    place_layers(&layers, &mut node_y);

    for _ in 0..iterations.max(1) {
        for layer in layers.iter_mut().take(n_layers).skip(1) {
            layer.sort_by(|&a, &b| {
                let ba = barycenter_in(a, &clean_links, &node_y);
                let bb = barycenter_in(b, &clean_links, &node_y);
                ba.total_cmp(&bb)
            });
        }
        place_layers(&layers, &mut node_y);
        for ly in (0..(n_layers - 1)).rev() {
            layers[ly].sort_by(|&a, &b| {
                let ba = barycenter_out(a, &clean_links, &node_y);
                let bb = barycenter_out(b, &clean_links, &node_y);
                ba.total_cmp(&bb)
            });
        }
        place_layers(&layers, &mut node_y);
    }

    // Allocate ribbon slots cleanly along source right edge & target left edge
    let mut src_cursor: Vec<f64> = node_y.iter().map(|y| y[0]).collect();
    let mut dst_cursor: Vec<f64> = node_y.iter().map(|y| y[0]).collect();

    let mut ordered_indices: Vec<usize> = (0..clean_links.len()).collect();
    ordered_indices.sort_by(|&ia, &ib| {
        let la = &clean_links[ia];
        let lb = &clean_links[ib];
        node_y[la.source][0]
            .total_cmp(&node_y[lb.source][0])
            .then_with(|| node_y[la.target][0].total_cmp(&node_y[lb.target][0]))
    });

    let mut ribbons = Vec::with_capacity(clean_links.len());
    for li in ordered_indices {
        let l = &clean_links[li];
        let src_span = node_y[l.source][1] - node_y[l.source][0];
        let dst_span = node_y[l.target][1] - node_y[l.target][0];
        let sy_h = src_span * (l.value / node_val[l.source]);
        let dy_h = dst_span * (l.value / node_val[l.target]);
        let sy0 = src_cursor[l.source];
        let sy1 = sy0 + sy_h;
        src_cursor[l.source] = sy1;

        let dy0 = dst_cursor[l.target];
        let dy1 = dy0 + dy_h;
        dst_cursor[l.target] = dy1;

        ribbons.push((sy0, sy1, dy0, dy1, l.source, l.target, l.value, l.color));
    }

    Ok(SankeyLayout {
        n_layers,
        node_layer,
        node_y,
        ribbons,
    })
}

fn barycenter_in(node: usize, links: &[SankeyLink], node_y: &[[f64; 2]]) -> f64 {
    let mut ws = 0.0;
    let mut wy = 0.0;
    for l in links {
        if l.target == node {
            let cy = 0.5 * (node_y[l.source][0] + node_y[l.source][1]);
            ws += l.value;
            wy += l.value * cy;
        }
    }
    if ws > 0.0 {
        wy / ws
    } else {
        0.5 * (node_y[node][0] + node_y[node][1])
    }
}

fn barycenter_out(node: usize, links: &[SankeyLink], node_y: &[[f64; 2]]) -> f64 {
    let mut ws = 0.0;
    let mut wy = 0.0;
    for l in links {
        if l.source == node {
            let cy = 0.5 * (node_y[l.target][0] + node_y[l.target][1]);
            ws += l.value;
            wy += l.value * cy;
        }
    }
    if ws > 0.0 {
        wy / ws
    } else {
        0.5 * (node_y[node][0] + node_y[node][1])
    }
}

/// Interactive Sankey / Alluvial flow diagram (`plotly.Sankey`, `ggalluvial`).
pub struct SankeyPlot {
    id_salt: String,
    nodes: Vec<String>,
    links: Vec<SankeyLink>,
    break_cycles: bool,
    iterations: usize,
    node_width: f32,
    ribbon_alpha: f32,
    palette: Vec<Color32>,
    layout: Result<SankeyLayout, SankeyError>,
    title: Option<String>,
}

impl SankeyPlot {
    /// Creates a [`SankeyPlot`], validating DAG structure (errors on cycles unless `break_cycles(true)`).
    #[must_use]
    pub fn new(id_salt: impl Into<String>, nodes: Vec<String>, links: Vec<SankeyLink>) -> Self {
        let layout = compute_sankey_layout(nodes.len(), &links, false, 8);
        Self {
            id_salt: id_salt.into(),
            nodes,
            links,
            break_cycles: false,
            iterations: 8,
            node_width: 18.0,
            ribbon_alpha: 0.45,
            palette: DEFAULT_PALETTE.to_vec(),
            layout,
            title: None,
        }
    }

    /// Allows back-edge breaking instead of returning [`SankeyError::CycleDetected`].
    #[must_use]
    pub fn break_cycles(mut self, allow: bool) -> Self {
        self.break_cycles = allow;
        self.layout = compute_sankey_layout(self.nodes.len(), &self.links, allow, self.iterations);
        self
    }

    /// Sets node rectangle width in UI points (default `18.0`).
    #[inline]
    #[must_use]
    pub fn node_width(mut self, width: f32) -> Self {
        self.node_width = width.clamp(6.0, 48.0);
        self
    }

    /// Sets ribbon opacity in `[0.1, 1.0]`.
    #[inline]
    #[must_use]
    pub fn ribbon_alpha(mut self, alpha: f32) -> Self {
        self.ribbon_alpha = alpha.clamp(0.1, 1.0);
        self
    }

    /// Sets centered figure title.
    #[must_use]
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Returns computed [`SankeyLayout`] or [`SankeyError`].
    pub fn layout(&self) -> Result<&SankeyLayout, &SankeyError> {
        self.layout.as_ref()
    }

    /// Renders nodes, cubic Bézier flow ribbons, labels, and path hover highlighting in `ui`.
    pub fn show(&self, ui: &mut Ui) {
        let Ok(layout) = &self.layout else {
            if let Err(err) = &self.layout {
                ui.label(format!("Sankey unavailable: {err}"));
            }
            return;
        };
        ui.vertical(|ui| {
            if let Some(t) = &self.title {
                ui.vertical_centered(|ui| ui.heading(t));
            }
            let avail_w = ui.available_width().max(220.0);
            let avail_h = ui.available_height().clamp(180.0, 560.0);
            let (rect, response) = ui.allocate_exact_size(vec2(avail_w, avail_h), Sense::hover());
            let inner = rect.shrink2(vec2(16.0, 16.0));
            let painter = ui.painter_at(rect);

            let cols = layout.n_layers.max(2);
            let x_step = (inner.width() - self.node_width) / (cols - 1) as f32;
            let node_rects: Vec<Rect> = (0..self.nodes.len())
                .map(|i| {
                    let x0 = inner.left() + layout.node_layer[i] as f32 * x_step;
                    let y0 = inner.top() + layout.node_y[i][0] as f32 * inner.height();
                    let y1 = inner.top() + layout.node_y[i][1] as f32 * inner.height();
                    Rect::from_min_max(pos2(x0, y0), pos2(x0 + self.node_width, y1.max(y0 + 3.0)))
                })
                .collect();

            let hovered_node = response
                .hover_pos()
                .and_then(|pos| node_rects.iter().position(|r| r.contains(pos)));

            let mut ribbon_mesh = Mesh::default();
            let segs = 20usize;
            for &(sy0, sy1, dy0, dy1, src, dst, _val, explicit_col) in &layout.ribbons {
                let x0 = node_rects[src].right();
                let x1 = node_rects[dst].left();
                let cx = 0.5 * (x0 + x1);

                let y0a = inner.top() + sy0 as f32 * inner.height();
                let y0b = inner.top() + sy1 as f32 * inner.height();
                let y1a = inner.top() + dy0 as f32 * inner.height();
                let y1b = inner.top() + dy1 as f32 * inner.height();

                let highlighted = hovered_node.is_some_and(|hn| hn == src || hn == dst);
                let alpha = if hovered_node.is_some() {
                    if highlighted {
                        (self.ribbon_alpha + 0.3).min(0.88)
                    } else {
                        0.10
                    }
                } else {
                    self.ribbon_alpha
                };
                let base_col = explicit_col.unwrap_or(self.palette[src % self.palette.len()]);
                let col = base_col.linear_multiply(alpha);

                let base = ribbon_mesh.vertices.len() as u32;
                for k in 0..=segs {
                    let t = k as f32 / segs as f32;
                    let xt = cubic_bezier_1d(x0, cx, cx, x1, t);
                    let ya = cubic_bezier_1d(y0a, y0a, y1a, y1a, t);
                    let yb = cubic_bezier_1d(y0b, y0b, y1b, y1b, t);
                    ribbon_mesh.colored_vertex(pos2(xt, ya), col);
                    ribbon_mesh.colored_vertex(pos2(xt, yb), col);
                }
                for k in 0..(segs as u32) {
                    let i0 = base + 2 * k;
                    ribbon_mesh.add_triangle(i0, i0 + 1, i0 + 3);
                    ribbon_mesh.add_triangle(i0, i0 + 3, i0 + 2);
                }
            }
            if !ribbon_mesh.vertices.is_empty() {
                painter.add(Shape::mesh(ribbon_mesh));
            }

            let text_col = ui.visuals().text_color();
            for (i, nr) in node_rects.iter().enumerate() {
                let col = self.palette[i % self.palette.len()];
                painter.rect_filled(*nr, 2.0, col);
                let on_right = layout.node_layer[i] + 1 < layout.n_layers;
                let (pos, align) = if on_right {
                    (pos2(nr.right() + 4.0, nr.center().y), Align2::LEFT_CENTER)
                } else {
                    (pos2(nr.left() - 4.0, nr.center().y), Align2::RIGHT_CENTER)
                };
                painter.text(pos, align, &self.nodes[i], FontId::proportional(11.0), text_col);
            }
            let _ = &self.id_salt;
        });
    }
}

/// Circular Chord flow diagram (`circlize`).
pub struct ChordPlot {
    id_salt: String,
    labels: Vec<String>,
    matrix: GridBuffer,
    palette: Vec<Color32>,
    gap_deg: f32,
    ribbon_alpha: f32,
    title: Option<String>,
}

impl ChordPlot {
    /// Creates a [`ChordPlot`] from an `N × N` flow matrix and `N` sector labels.
    #[must_use]
    pub fn new(id_salt: impl Into<String>, labels: Vec<String>, matrix: GridBuffer) -> Self {
        Self {
            id_salt: id_salt.into(),
            labels,
            matrix,
            palette: DEFAULT_PALETTE.to_vec(),
            gap_deg: 3.0,
            ribbon_alpha: 0.42,
            title: None,
        }
    }

    /// Sets ribbon opacity in `[0.1, 1.0]`.
    #[inline]
    #[must_use]
    pub fn ribbon_alpha(mut self, alpha: f32) -> Self {
        self.ribbon_alpha = alpha.clamp(0.1, 1.0);
        self
    }

    /// Sets centered figure title.
    #[must_use]
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Renders circular arc sectors and quadratic Bézier chord ribbons inside `ui`.
    pub fn show(&self, ui: &mut Ui) {
        let n = self.matrix.rows().min(self.matrix.cols());
        if n == 0 {
            return;
        }
        let totals: Vec<f64> = (0..n)
            .map(|i| {
                let row_s: f64 = (0..n)
                    .map(|j| self.matrix.get(i, j).unwrap_or(0.0).max(0.0))
                    .sum();
                let col_s: f64 = (0..n)
                    .map(|j| self.matrix.get(j, i).unwrap_or(0.0).max(0.0))
                    .sum();
                (row_s + col_s).max(0.0)
            })
            .collect();
        let grand: f64 = totals.iter().sum::<f64>();
        if grand <= 0.0 {
            return;
        }

        ui.vertical(|ui| {
            if let Some(t) = &self.title {
                ui.vertical_centered(|ui| ui.heading(t));
            }
            let avail = ui.available_size();
            let side = avail.x.min(avail.y.clamp(180.0, 620.0)).max(160.0);
            let (rect, _) = ui.allocate_exact_size(vec2(side, side), Sense::hover());
            let painter = ui.painter_at(rect);
            let center = rect.center();
            let outer_r = (side * 0.5 - 38.0).max(28.0);
            let inner_r = outer_r * 0.88;

            let gap_rad = self.gap_deg.to_radians();
            let net_rad = (TAU - gap_rad * n as f32).max(0.2);

            let mut sectors = Vec::with_capacity(n);
            let mut cur_a = 0.0_f32;
            for &total in totals.iter().take(n) {
                let span = net_rad * (total / grand) as f32;
                sectors.push((cur_a, cur_a + span));
                cur_a += span + gap_rad;
            }

            let mut mesh = Mesh::default();
            let text_col = ui.visuals().text_color();

            // Draw perimeter sectors
            for (i, &(a0, a1)) in sectors.iter().enumerate() {
                let col = self.palette[i % self.palette.len()];
                let segs = ((a1 - a0).to_degrees() / 2.5).ceil().clamp(2.0, 72.0) as usize;
                let b = mesh.vertices.len() as u32;
                for k in 0..=segs {
                    let a = a0 + (k as f32 / segs as f32) * (a1 - a0);
                    let dir = vec2(a.cos(), -a.sin());
                    mesh.colored_vertex(center + dir * inner_r, col);
                    mesh.colored_vertex(center + dir * outer_r, col);
                }
                for k in 0..(segs as u32) {
                    let i0 = b + 2 * k;
                    mesh.add_triangle(i0, i0 + 1, i0 + 3);
                    mesh.add_triangle(i0, i0 + 3, i0 + 2);
                }
                let mid = 0.5 * (a0 + a1);
                let lpos = center + vec2(mid.cos(), -mid.sin()) * (outer_r + 12.0);
                let label = self.labels.get(i).cloned().unwrap_or_else(|| format!("N{i}"));
                painter.text(lpos, Align2::CENTER_CENTER, label, FontId::proportional(11.0), text_col);
            }

            // Draw quadratic Bezier chords toward origin
            let mut cursors: Vec<f32> = sectors.iter().map(|s| s.0).collect();
            for i in 0..n {
                for j in i..n {
                    let v_ij = self.matrix.get(i, j).unwrap_or(0.0).max(0.0);
                    let v_ji = if i == j {
                        0.0
                    } else {
                        self.matrix.get(j, i).unwrap_or(0.0).max(0.0)
                    };
                    if v_ij + v_ji <= 0.0 {
                        continue;
                    }
                    let flow = v_ij + v_ji;
                    let span_i = (sectors[i].1 - sectors[i].0) * (flow / totals[i].max(1e-9)) as f32;
                    let ia0 = cursors[i];
                    let ia1 = ia0 + span_i;
                    cursors[i] = ia1;

                    let (ja0, ja1) = if i == j {
                        (ia0, ia1)
                    } else {
                        let span_j = (sectors[j].1 - sectors[j].0) * (flow / totals[j].max(1e-9)) as f32;
                        let a0 = cursors[j];
                        let a1 = a0 + span_j;
                        cursors[j] = a1;
                        (a0, a1)
                    };

                    let col = self.palette[i % self.palette.len()].linear_multiply(self.ribbon_alpha);
                    let p_ia0 = center + vec2(ia0.cos(), -ia0.sin()) * inner_r;
                    let p_ia1 = center + vec2(ia1.cos(), -ia1.sin()) * inner_r;
                    let p_ja0 = center + vec2(ja0.cos(), -ja0.sin()) * inner_r;
                    let p_ja1 = center + vec2(ja1.cos(), -ja1.sin()) * inner_r;

                    let c_segs = 16usize;
                    let b = mesh.vertices.len() as u32;
                    for k in 0..=c_segs {
                        let t = k as f32 / c_segs as f32;
                        let q1 = quad_bezier_pos(p_ia0, center, p_ja1, t);
                        let q2 = quad_bezier_pos(p_ia1, center, p_ja0, t);
                        mesh.colored_vertex(q1, col);
                        mesh.colored_vertex(q2, col);
                    }
                    for k in 0..(c_segs as u32) {
                        let i0 = b + 2 * k;
                        mesh.add_triangle(i0, i0 + 1, i0 + 3);
                        mesh.add_triangle(i0, i0 + 3, i0 + 2);
                    }
                }
            }

            if !mesh.vertices.is_empty() {
                painter.add(Shape::mesh(mesh));
            }
            let _ = &self.id_salt;
        });
    }
}

/// Node specification for [`NetworkPlot`].
#[derive(Clone, Debug)]
pub struct NetworkNode {
    /// Node text label.
    pub label: String,
    /// Optional explicit `[x, y]` position in normalized `[0.0, 1.0]` coordinates.
    pub pos: Option<[f64; 2]>,
    /// Visual radius in UI points.
    pub size: f32,
    /// Optional fill color.
    pub color: Option<Color32>,
}

/// Edge specification for [`NetworkPlot`].
#[derive(Clone, Debug)]
pub struct NetworkEdge {
    /// Source node index.
    pub src: usize,
    /// Destination node index.
    pub dst: usize,
    /// Relative stroke weight.
    pub weight: f32,
    /// Draw directional arrowhead pointing to `dst`.
    pub directed: bool,
    /// Quadratic midpoint normal curvature offset (`0.0` = straight segment).
    pub curvature: f32,
    /// Optional stroke color override.
    pub color: Option<Color32>,
}

/// Layout algorithm for [`NetworkPlot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum NetworkLayout {
    /// Use node coordinates supplied via [`NetworkNode::pos`].
    Preset,
    /// Arrange nodes evenly around a circle.
    Circular,
    /// Fruchterman-Reingold force-directed layout (`iterations` relaxation steps).
    ForceDirected {
        /// Number of relaxation iterations.
        iterations: usize,
    },
}

impl Default for NetworkLayout {
    fn default() -> Self {
        Self::ForceDirected { iterations: 80 }
    }
}

/// Computes normalized `[0.08..0.92]^2` node positions via capped Fruchterman-Reingold force relaxation.
#[must_use]
pub fn compute_force_layout(
    n_nodes: usize,
    edges: &[NetworkEdge],
    iterations: usize,
) -> Vec<[f64; 2]> {
    if n_nodes == 0 {
        return Vec::new();
    }
    let mut pos: Vec<[f64; 2]> = (0..n_nodes)
        .map(|i| {
            let a = std::f64::consts::TAU * (i as f64 / n_nodes as f64);
            [0.5 + 0.35 * a.cos(), 0.5 + 0.35 * a.sin()]
        })
        .collect();
    if n_nodes < 2 || iterations == 0 {
        return pos;
    }

    let k = (1.0 / n_nodes as f64).sqrt();
    let k2 = k * k;
    let iters = iterations.min(200);
    let mut disp = vec![[0.0_f64; 2]; n_nodes];

    for it in 0..iters {
        disp.fill([0.0, 0.0]);
        // Repulsion (grid-truncated window stride for > 500 nodes to keep O(N))
        let stride = if n_nodes > 500 { (n_nodes / 250).max(1) } else { 1 };
        for i in 0..n_nodes {
            for j in ((i + 1)..n_nodes).step_by(stride) {
                let dx = pos[i][0] - pos[j][0];
                let dy = pos[i][1] - pos[j][1];
                let d2 = (dx * dx + dy * dy).max(1e-8);
                let dist = d2.sqrt();
                let force = (k2 / dist) * (stride as f64);
                let fx = (dx / dist) * force;
                let fy = (dy / dist) * force;
                disp[i][0] += fx;
                disp[i][1] += fy;
                disp[j][0] -= fx;
                disp[j][1] -= fy;
            }
        }
        // Attraction along edges
        for e in edges {
            if e.src < n_nodes && e.dst < n_nodes && e.src != e.dst {
                let dx = pos[e.src][0] - pos[e.dst][0];
                let dy = pos[e.src][1] - pos[e.dst][1];
                let dist = dx.hypot(dy).max(1e-6);
                let force = (dist * dist) / k;
                let fx = (dx / dist) * force;
                let fy = (dy / dist) * force;
                disp[e.src][0] -= fx;
                disp[e.src][1] -= fy;
                disp[e.dst][0] += fx;
                disp[e.dst][1] += fy;
            }
        }
        let temp = 0.1 * (1.0 - (it as f64 / iters as f64));
        for i in 0..n_nodes {
            let len = disp[i][0].hypot(disp[i][1]).max(1e-9);
            let step = len.min(temp);
            pos[i][0] = (pos[i][0] + disp[i][0] / len * step).clamp(0.08, 0.92);
            pos[i][1] = (pos[i][1] + disp[i][1] / len * step).clamp(0.08, 0.92);
        }
    }
    pos
}

/// Interactive node-link graph / network diagram widget (`GraphRecipes.jl`, `NetworkX`).
pub struct NetworkPlot {
    id_salt: String,
    nodes: Vec<NetworkNode>,
    edges: Vec<NetworkEdge>,
    computed_positions: Vec<[f64; 2]>,
    draggable_nodes: bool,
    palette: Vec<Color32>,
    title: Option<String>,
}

impl NetworkPlot {
    /// Creates a [`NetworkPlot`] and computes node layout once per construction.
    #[must_use]
    pub fn new(
        id_salt: impl Into<String>,
        nodes: Vec<NetworkNode>,
        edges: Vec<NetworkEdge>,
        layout: NetworkLayout,
    ) -> Self {
        let n = nodes.len();
        let computed_positions = match layout {
            NetworkLayout::Preset => nodes
                .iter()
                .enumerate()
                .map(|(i, nd)| {
                    nd.pos.unwrap_or_else(|| {
                        let a = std::f64::consts::TAU * (i as f64 / n.max(1) as f64);
                        [0.5 + 0.35 * a.cos(), 0.5 + 0.35 * a.sin()]
                    })
                })
                .collect(),
            NetworkLayout::Circular => (0..n)
                .map(|i| {
                    let a = std::f64::consts::TAU * (i as f64 / n.max(1) as f64);
                    [0.5 + 0.38 * a.cos(), 0.5 + 0.38 * a.sin()]
                })
                .collect(),
            NetworkLayout::ForceDirected { iterations } => compute_force_layout(n, &edges, iterations),
        };
        Self {
            id_salt: id_salt.into(),
            nodes,
            edges,
            computed_positions,
            draggable_nodes: true,
            palette: DEFAULT_PALETTE.to_vec(),
            title: None,
        }
    }

    /// Enables interactive dragging of individual graph nodes (default `true`).
    #[inline]
    #[must_use]
    pub const fn draggable_nodes(mut self, draggable: bool) -> Self {
        self.draggable_nodes = draggable;
        self
    }

    /// Sets centered figure title.
    #[must_use]
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Returns resolved `[x, y]` positions (`[0..1]`).
    #[must_use]
    pub fn positions(&self) -> &[[f64; 2]] {
        &self.computed_positions
    }

    /// Renders edges, arrowheads, interactive draggable nodes, and node labels inside `ui`.
    pub fn show(&self, ui: &mut Ui) {
        if self.nodes.is_empty() {
            return;
        }
        let pos_id = Id::unique((&self.id_salt, "net_positions"));
        let drag_id = Id::unique((&self.id_salt, "net_drag_idx"));

        let mut norm_pos = ui
            .ctx()
            .data_mut(|d| d.get_temp::<Vec<[f64; 2]>>(pos_id))
            .filter(|v| v.len() == self.nodes.len())
            .unwrap_or_else(|| self.computed_positions.clone());

        ui.vertical(|ui| {
            if let Some(t) = &self.title {
                ui.vertical_centered(|ui| ui.heading(t));
            }
            let avail_w = ui.available_width().max(200.0);
            let avail_h = ui.available_height().clamp(180.0, 560.0);
            let (rect, response) =
                ui.allocate_exact_size(vec2(avail_w, avail_h), Sense::click_and_drag());
            let inner = rect.shrink(22.0);

            if self.draggable_nodes {
                if response.drag_started()
                    && let Some(ptr) = response.interact_pointer_pos()
                {
                    let hit = norm_pos.iter().enumerate().position(|(i, p)| {
                        let sp = pos2(
                            inner.left() + p[0] as f32 * inner.width(),
                            inner.top() + p[1] as f32 * inner.height(),
                        );
                        sp.distance(ptr) <= self.nodes[i].size.max(8.0) + 4.0
                    });
                    ui.ctx().data_mut(|d| d.insert_temp(drag_id, hit));
                }
                if response.dragged()
                    && let Some(ptr) = response.interact_pointer_pos()
                    && let Some(idx) = ui.ctx().data_mut(|d| d.get_temp::<Option<usize>>(drag_id).flatten())
                {
                    norm_pos[idx] = [
                        ((ptr.x - inner.left()) / inner.width()).clamp(0.02, 0.98) as f64,
                        ((ptr.y - inner.top()) / inner.height()).clamp(0.02, 0.98) as f64,
                    ];
                }
                if response.drag_stopped() {
                    ui.ctx().data_mut(|d| d.insert_temp(drag_id, Option::<usize>::None));
                }
            }
            ui.ctx().data_mut(|d| d.insert_temp(pos_id, norm_pos.clone()));

            let painter = ui.painter_at(rect);
            let screen_pos: Vec<Pos2> = norm_pos
                .iter()
                .map(|p| {
                    pos2(
                        inner.left() + p[0] as f32 * inner.width(),
                        inner.top() + p[1] as f32 * inner.height(),
                    )
                })
                .collect();

            let default_edge_col = ui.visuals().weak_text_color().linear_multiply(0.75);
            for e in &self.edges {
                if e.src >= screen_pos.len() || e.dst >= screen_pos.len() || e.src == e.dst {
                    continue;
                }
                let p0 = screen_pos[e.src];
                let p1 = screen_pos[e.dst];
                let col = e.color.unwrap_or(default_edge_col);
                let stroke = Stroke::new(e.weight.clamp(0.5, 6.0), col);

                let (last_tangent_start, tip_pt) = if e.curvature.abs() <= 1e-3 {
                    painter.line_segment([p0, p1], stroke);
                    (p0, p1)
                } else {
                    let delta = p1 - p0;
                    let len = delta.length().max(1.0);
                    let perp = vec2(-delta.y / len, delta.x / len);
                    let ctrl = p0.lerp(p1, 0.5) + perp * (e.curvature * len * 0.4);
                    let pts: Vec<Pos2> = (0..=16)
                        .map(|k| quad_bezier_pos(p0, ctrl, p1, k as f32 / 16.0))
                        .collect();
                    let pre = pts[pts.len() - 2];
                    painter.add(Shape::line(pts, stroke));
                    (pre, p1)
                };

                if e.directed {
                    let dir = (tip_pt - last_tangent_start).normalized();
                    let dst_r = self.nodes[e.dst].size.max(4.0);
                    let tip = tip_pt - dir * dst_r;
                    let perp = vec2(-dir.y, dir.x);
                    painter.add(Shape::convex_polygon(
                        vec![tip, tip - dir * 8.0 + perp * 4.0, tip - dir * 8.0 - perp * 4.0],
                        col,
                        Stroke::NONE,
                    ));
                }
            }

            let text_col = ui.visuals().text_color();
            for (i, nd) in self.nodes.iter().enumerate() {
                let p = screen_pos[i];
                let col = nd.color.unwrap_or(self.palette[i % self.palette.len()]);
                let r = nd.size.clamp(4.0, 28.0);
                painter.circle_filled(p, r, col);
                painter.circle_stroke(p, r, Stroke::new(1.2, ui.visuals().strong_text_color()));
                if !nd.label.is_empty() {
                    painter.text(
                        pos2(p.x, p.y + r + 3.0),
                        Align2::CENTER_TOP,
                        &nd.label,
                        FontId::proportional(11.0),
                        text_col,
                    );
                }
            }
        });
    }
}

fn cubic_bezier_1d(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
    let u = 1.0 - t;
    u * u * u * p0 + 3.0 * u * u * t * p1 + 3.0 * u * t * t * p2 + t * t * t * p3
}

fn quad_bezier_pos(p0: Pos2, p1: Pos2, p2: Pos2, t: f32) -> Pos2 {
    let u = 1.0 - t;
    pos2(
        u * u * p0.x + 2.0 * u * t * p1.x + t * t * p2.x,
        u * u * p0.y + 2.0 * u * t * p1.y + t * t * p2.y,
    )
}
