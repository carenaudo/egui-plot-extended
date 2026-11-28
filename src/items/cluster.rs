use core::hash::Hash;
use std::ops::RangeInclusive;
use std::sync::Arc;

#[cfg(feature = "colormaps")]
use egui::{Id, Ui};
use egui::{Color32, Pos2, Shape, Stroke, Ui as EguiUi};
#[cfg(feature = "colormaps")]
use egui_plot::{AxisHints, Plot};
use egui_plot::{
    ClosestElem, Cursor, ItemId, LabelFormatterFn, PlotBounds, PlotConfig, PlotGeometry, PlotItem,
    PlotItemBase, PlotPoint, PlotTransform,
};

#[cfg(feature = "colormaps")]
use crate::color::{ColorNorm, ColorbarOrientation, Colormap};
#[cfg(feature = "colormaps")]
use crate::data::GridBuffer;
use crate::items::DEFAULT_PALETTE;
#[cfg(feature = "colormaps")]
use crate::items::{AnnotMode, HeatmapExt};
#[cfg(feature = "colormaps")]
use crate::stats::cluster::ClusterScale;
use crate::stats::cluster::{
    ClusterError, ClusterTree, DEFAULT_CLUSTER_LIMIT, DistanceMetric, LinkageMethod,
    agglomerative_cluster_with_limit,
};

/// Which side of the plot a [`Dendrogram`] faces.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum DendrogramSide {
    /// Leaves along the bottom (`y = 0`), root at the top (`y = max_distance`).
    #[default]
    Top,
    /// Leaves along the top (`y = 0`), root extending downward (`y = -max_distance`).
    Bottom,
    /// Leaves along the right (`x = 0`), root extending leftward (`x = -max_distance`).
    Left,
    /// Leaves along the left (`x = 0`), root extending rightward (`x = +max_distance`).
    Right,
}

#[derive(Clone, Copy, Debug)]
struct LinkSegment {
    p0: [f64; 2],
    p1: [f64; 2],
    p2: [f64; 2],
    p3: [f64; 2],
    color: Color32,
}

/// Hierarchical clustering dendrogram [`PlotItem`].
///
/// Leaves occupy coordinates `0.5, 1.5, ..., n - 0.5` along the leaf axis so a `Top` or `Left`
/// dendrogram aligns 1-to-1 with [`HeatmapExt`] tiles of unit size `(1.0, 1.0)` at `origin = (0, 0)`.
pub struct Dendrogram {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    tree: Arc<ClusterTree>,
    side: DendrogramSide,
    color_threshold: f64,
    above_threshold_color: Color32,
    stroke_width: f32,
    segments: Arc<Vec<LinkSegment>>,
    bounds: PlotBounds,
}

impl Dendrogram {
    /// Builds a [`Dendrogram`] from an existing [`ClusterTree`].
    #[must_use]
    pub fn new(name: impl Into<String>, tree: Arc<ClusterTree>) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        let default_threshold = if tree.max_distance > 0.0 {
            0.7 * tree.max_distance
        } else {
            0.0
        };
        let mut me = Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            tree,
            side: DendrogramSide::Top,
            color_threshold: default_threshold,
            above_threshold_color: Color32::from_rgb(70, 70, 70),
            stroke_width: 1.5,
            segments: Arc::new(Vec::new()),
            bounds: PlotBounds::NOTHING,
        };
        me.rebuild_geometry();
        me
    }

    /// Clusters `rows` and builds a [`Dendrogram`] directly.
    pub fn from_rows(
        name: impl Into<String>,
        rows: &[&[f64]],
        metric: DistanceMetric,
        linkage: LinkageMethod,
    ) -> Result<Self, ClusterError> {
        let tree = agglomerative_cluster_with_limit(rows, metric, linkage, DEFAULT_CLUSTER_LIMIT)?;
        Ok(Self::new(name, Arc::new(tree)))
    }

    /// Sets which orientation the dendrogram grows toward.
    #[must_use]
    pub fn side(mut self, side: DendrogramSide) -> Self {
        if self.side != side {
            self.side = side;
            self.rebuild_geometry();
        }
        self
    }

    /// Sets the distance threshold below which distinct subtrees receive categorical palette colors.
    #[must_use]
    pub fn color_threshold(mut self, threshold: f64) -> Self {
        self.color_threshold = threshold.max(0.0);
        self.rebuild_geometry();
        self
    }

    /// Sets the stroke color for merges above `color_threshold`.
    #[must_use]
    pub fn above_threshold_color(mut self, color: Color32) -> Self {
        self.above_threshold_color = color;
        self.rebuild_geometry();
        self
    }

    /// Sets dendrogram branch stroke width in UI points.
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

    /// Returns the underlying [`ClusterTree`].
    #[must_use]
    pub fn tree(&self) -> &ClusterTree {
        &self.tree
    }

    fn rebuild_geometry(&mut self) {
        let n = self.tree.n_leaves;
        if n == 0 {
            self.segments = Arc::new(Vec::new());
            self.bounds = PlotBounds::NOTHING;
            return;
        }
        let max_h = self.tree.max_distance.max(1e-6);
        let nf = n as f64;
        self.bounds = match self.side {
            DendrogramSide::Top => PlotBounds::from_min_max([0.0, 0.0], [nf, max_h * 1.05]),
            DendrogramSide::Bottom => PlotBounds::from_min_max([0.0, -max_h * 1.05], [nf, 0.0]),
            DendrogramSide::Left => PlotBounds::from_min_max([-max_h * 1.05, 0.0], [0.0, nf]),
            DendrogramSide::Right => PlotBounds::from_min_max([0.0, 0.0], [max_h * 1.05, nf]),
        };

        if self.tree.steps.is_empty() {
            self.segments = Arc::new(Vec::new());
            return;
        }

        let mut inv_pos = vec![0usize; n];
        for (ordered_idx, &orig_leaf) in self.tree.leaf_order.iter().enumerate() {
            if orig_leaf < n {
                inv_pos[orig_leaf] = ordered_idx;
            }
        }

        let total = n + self.tree.steps.len();
        let mut center = vec![0.0_f64; total];
        let mut height = vec![0.0_f64; total];
        for i in 0..n {
            center[i] = inv_pos[i] as f64 + 0.5;
            height[i] = 0.0;
        }
        for (si, step) in self.tree.steps.iter().enumerate() {
            let cid = n + si;
            center[cid] = 0.5 * (center[step.left] + center[step.right]);
            height[cid] = step.distance;
        }

        // Propagate subtree colors top-down: any node with height <= threshold whose parent > threshold starts a color group.
        let mut step_color = vec![self.above_threshold_color; self.tree.steps.len()];
        let mut next_palette = 0usize;
        let root_id = total - 1;
        assign_subtree_colors(
            root_id,
            n,
            &self.tree.steps,
            self.color_threshold,
            None,
            &mut next_palette,
            self.above_threshold_color,
            &mut step_color,
        );

        let mut segs = Vec::with_capacity(self.tree.steps.len());
        for (si, step) in self.tree.steps.iter().enumerate() {
            let lx = center[step.left];
            let ly = height[step.left];
            let rx = center[step.right];
            let ry = height[step.right];
            let mh = step.distance;
            let color = step_color[si];

            let map = |leaf_c: f64, h: f64| -> [f64; 2] {
                match self.side {
                    DendrogramSide::Top => [leaf_c, h],
                    DendrogramSide::Bottom => [leaf_c, -h],
                    DendrogramSide::Left => [-h, leaf_c],
                    DendrogramSide::Right => [h, leaf_c],
                }
            };
            segs.push(LinkSegment {
                p0: map(lx, ly),
                p1: map(lx, mh),
                p2: map(rx, mh),
                p3: map(rx, ry),
                color,
            });
        }
        self.segments = Arc::new(segs);
    }
}

#[allow(clippy::too_many_arguments)]
fn assign_subtree_colors(
    node: usize,
    n_leaves: usize,
    steps: &[crate::stats::cluster::LinkageStep],
    threshold: f64,
    inherited: Option<Color32>,
    next_palette: &mut usize,
    above_color: Color32,
    out: &mut [Color32],
) {
    if node < n_leaves {
        return;
    }
    let si = node - n_leaves;
    let step = steps[si];
    let assigned = if let Some(col) = inherited {
        Some(col)
    } else if step.distance <= threshold {
        let col = DEFAULT_PALETTE[*next_palette % DEFAULT_PALETTE.len()];
        *next_palette += 1;
        Some(col)
    } else {
        None
    };
    out[si] = assigned.unwrap_or(above_color);
    assign_subtree_colors(
        step.left,
        n_leaves,
        steps,
        threshold,
        assigned,
        next_palette,
        above_color,
        out,
    );
    assign_subtree_colors(
        step.right,
        n_leaves,
        steps,
        threshold,
        assigned,
        next_palette,
        above_color,
        out,
    );
}

impl PlotItem for Dendrogram {
    fn shapes(&self, ui: &EguiUi, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        let clip = ui.clip_rect();
        let w = if self.highlight {
            self.stroke_width * 1.6
        } else {
            self.stroke_width
        };
        for seg in self.segments.iter() {
            let s0 = transform.position_from_point(&PlotPoint::new(seg.p0[0], seg.p0[1]));
            let s1 = transform.position_from_point(&PlotPoint::new(seg.p1[0], seg.p1[1]));
            let s2 = transform.position_from_point(&PlotPoint::new(seg.p2[0], seg.p2[1]));
            let s3 = transform.position_from_point(&PlotPoint::new(seg.p3[0], seg.p3[1]));
            let bb = egui::Rect::from_two_pos(s0.min(s1).min(s2).min(s3), s0.max(s1).max(s2).max(s3))
                .expand(w + 2.0);
            if !clip.intersects(bb) {
                continue;
            }
            shapes.push(Shape::line(vec![s0, s1, s2, s3], Stroke::new(w, seg.color)));
        }
    }

    fn initialize(&mut self, _x_range: RangeInclusive<f64>) {}

    fn color(&self) -> Color32 {
        DEFAULT_PALETTE[0]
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

    fn find_closest(&self, _point: Pos2, _transform: &PlotTransform) -> Option<ClosestElem> {
        None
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

/// Hierarchically clustered heatmap with synchronized top/left [`Dendrogram`] panels (`sns.clustermap`).
#[cfg(feature = "colormaps")]
pub struct Clustermap {
    id_salt: String,
    raw_grid: GridBuffer,
    metric: DistanceMetric,
    linkage: LinkageMethod,
    cluster_rows: bool,
    cluster_cols: bool,
    standard_scale: ClusterScale,
    z_score: ClusterScale,
    colormap: Colormap,
    norm: Option<ColorNorm>,
    color_threshold: Option<f64>,
    dendrogram_ratio: f32,
    show_colorbar: bool,
    row_labels: Vec<String>,
    col_labels: Vec<String>,
    row_colors: Vec<Color32>,
    col_colors: Vec<Color32>,
    max_items: usize,
    // Computed state:
    row_tree: Option<Arc<ClusterTree>>,
    col_tree: Option<Arc<ClusterTree>>,
    reordered_grid: GridBuffer,
    reordered_row_labels: Vec<String>,
    reordered_col_labels: Vec<String>,
    reordered_row_colors: Vec<Color32>,
    reordered_col_colors: Vec<Color32>,
    cluster_error: Option<ClusterError>,
}

#[cfg(feature = "colormaps")]
impl Clustermap {
    /// Creates a [`Clustermap`] from a row-major [`GridBuffer`], clustering both rows and columns by default.
    #[must_use]
    pub fn new(id_salt: impl Into<String>, grid: GridBuffer) -> Self {
        let mut me = Self {
            id_salt: id_salt.into(),
            raw_grid: grid,
            metric: DistanceMetric::Euclidean,
            linkage: LinkageMethod::Ward,
            cluster_rows: true,
            cluster_cols: true,
            standard_scale: ClusterScale::None,
            z_score: ClusterScale::None,
            colormap: Colormap::Viridis,
            norm: None,
            color_threshold: None,
            dendrogram_ratio: 0.18,
            show_colorbar: true,
            row_labels: Vec::new(),
            col_labels: Vec::new(),
            row_colors: Vec::new(),
            col_colors: Vec::new(),
            max_items: DEFAULT_CLUSTER_LIMIT,
            row_tree: None,
            col_tree: None,
            reordered_grid: GridBuffer::from_vec(Vec::new(), 0),
            reordered_row_labels: Vec::new(),
            reordered_col_labels: Vec::new(),
            reordered_row_colors: Vec::new(),
            reordered_col_colors: Vec::new(),
            cluster_error: None,
        };
        me.recompute();
        me
    }

    /// Sets the [`DistanceMetric`] (default `Euclidean`).
    #[must_use]
    pub fn metric(mut self, metric: DistanceMetric) -> Self {
        self.metric = metric;
        self.recompute();
        self
    }

    /// Sets the [`LinkageMethod`] (default `Ward`).
    #[must_use]
    pub fn linkage(mut self, linkage: LinkageMethod) -> Self {
        self.linkage = linkage;
        self.recompute();
        self
    }

    /// Enables or disables clustering along rows and columns independently.
    #[must_use]
    pub fn cluster_axes(mut self, cluster_rows: bool, cluster_cols: bool) -> Self {
        self.cluster_rows = cluster_rows;
        self.cluster_cols = cluster_cols;
        self.recompute();
        self
    }

    /// Applies `[0, 1]` min-max scaling along rows or columns before clustering/display.
    #[must_use]
    pub fn standard_scale(mut self, axis: ClusterScale) -> Self {
        self.standard_scale = axis;
        self.recompute();
        self
    }

    /// Applies z-score standardization along rows or columns before clustering/display.
    #[must_use]
    pub fn z_score(mut self, axis: ClusterScale) -> Self {
        self.z_score = axis;
        self.recompute();
        self
    }

    /// Sets the heatmap [`Colormap`].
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

    /// Sets an explicit tree coloring threshold passed to both dendrograms.
    #[inline]
    #[must_use]
    pub const fn color_threshold(mut self, threshold: f64) -> Self {
        self.color_threshold = Some(threshold);
        self
    }

    /// Attaches categorical row labels matching `grid.rows()`.
    #[must_use]
    pub fn row_labels(mut self, labels: Vec<String>) -> Self {
        self.row_labels = labels;
        self.recompute();
        self
    }

    /// Attaches categorical column labels matching `grid.cols()`.
    #[must_use]
    pub fn col_labels(mut self, labels: Vec<String>) -> Self {
        self.col_labels = labels;
        self.recompute();
        self
    }

    /// Attaches categorical annotation colors for rows.
    #[must_use]
    pub fn row_colors(mut self, colors: Vec<Color32>) -> Self {
        self.row_colors = colors;
        self.recompute();
        self
    }

    /// Attaches categorical annotation colors for columns.
    #[must_use]
    pub fn col_colors(mut self, colors: Vec<Color32>) -> Self {
        self.col_colors = colors;
        self.recompute();
        self
    }

    /// Overrides the clustering item limit (default `2_500`).
    #[must_use]
    pub fn max_items(mut self, limit: usize) -> Self {
        self.max_items = limit.max(2);
        self.recompute();
        self
    }

    /// Fraction of panel width/height devoted to dendrogram panels (default `0.18`).
    #[inline]
    #[must_use]
    pub fn dendrogram_ratio(mut self, ratio: f32) -> Self {
        self.dendrogram_ratio = ratio.clamp(0.08, 0.45);
        self
    }

    /// Toggles the companion colorbar beside the clustermap.
    #[inline]
    #[must_use]
    pub const fn show_colorbar(mut self, show: bool) -> Self {
        self.show_colorbar = show;
        self
    }

    /// Returns the computed row cluster tree, if `cluster_rows` succeeded.
    #[must_use]
    pub fn row_tree(&self) -> Option<&ClusterTree> {
        self.row_tree.as_deref()
    }

    /// Returns the computed column cluster tree, if `cluster_cols` succeeded.
    #[must_use]
    pub fn col_tree(&self) -> Option<&ClusterTree> {
        self.col_tree.as_deref()
    }

    /// Returns the hierarchically reordered [`GridBuffer`].
    #[must_use]
    pub fn reordered_grid(&self) -> &GridBuffer {
        &self.reordered_grid
    }

    /// Returns reordered row labels.
    #[must_use]
    pub fn reordered_row_labels(&self) -> &[String] {
        &self.reordered_row_labels
    }

    /// Returns reordered column labels.
    #[must_use]
    pub fn reordered_col_labels(&self) -> &[String] {
        &self.reordered_col_labels
    }

    /// Returns reordered categorical row annotation colors.
    #[must_use]
    pub fn reordered_row_colors(&self) -> &[Color32] {
        &self.reordered_row_colors
    }

    /// Returns reordered categorical column annotation colors.
    #[must_use]
    pub fn reordered_col_colors(&self) -> &[Color32] {
        &self.reordered_col_colors
    }

    /// Returns any [`ClusterError`] encountered (e.g., `TooManyItems`).
    #[must_use]
    pub fn error(&self) -> Option<&ClusterError> {
        self.cluster_error.as_ref()
    }

    fn recompute(&mut self) {
        self.row_tree = None;
        self.col_tree = None;
        self.cluster_error = None;
        let rows = self.raw_grid.rows();
        let cols = self.raw_grid.cols();
        if rows == 0 || cols == 0 {
            self.reordered_grid = GridBuffer::from_vec(Vec::new(), 0);
            self.reordered_row_labels.clear();
            self.reordered_col_labels.clear();
            self.reordered_row_colors.clear();
            self.reordered_col_colors.clear();
            return;
        }

        let mut scaled = self.raw_grid.values().to_vec();
        if self.standard_scale != ClusterScale::None {
            apply_standard_scale(&mut scaled, rows, cols, self.standard_scale);
        }
        if self.z_score != ClusterScale::None {
            apply_z_score(&mut scaled, rows, cols, self.z_score);
        }

        let row_order: Vec<usize> = if self.cluster_rows {
            let row_vecs: Vec<Vec<f64>> = (0..rows)
                .map(|r| scaled[r * cols..(r + 1) * cols].to_vec())
                .collect();
            let row_slices: Vec<&[f64]> = row_vecs.iter().map(Vec::as_slice).collect();
            match agglomerative_cluster_with_limit(
                &row_slices,
                self.metric,
                self.linkage,
                self.max_items,
            ) {
                Ok(tree) => {
                    let order = tree.leaf_order.clone();
                    self.row_tree = Some(Arc::new(tree));
                    order
                }
                Err(err) => {
                    self.cluster_error = Some(err);
                    (0..rows).collect()
                }
            }
        } else {
            (0..rows).collect()
        };

        let col_order: Vec<usize> = if self.cluster_cols {
            let col_vecs: Vec<Vec<f64>> = (0..cols)
                .map(|c| (0..rows).map(|r| scaled[r * cols + c]).collect())
                .collect();
            let col_slices: Vec<&[f64]> = col_vecs.iter().map(Vec::as_slice).collect();
            match agglomerative_cluster_with_limit(
                &col_slices,
                self.metric,
                self.linkage,
                self.max_items,
            ) {
                Ok(tree) => {
                    let order = tree.leaf_order.clone();
                    self.col_tree = Some(Arc::new(tree));
                    order
                }
                Err(err) => {
                    if self.cluster_error.is_none() {
                        self.cluster_error = Some(err);
                    }
                    (0..cols).collect()
                }
            }
        } else {
            (0..cols).collect()
        };

        let mut reordered = Vec::with_capacity(rows * cols);
        for &r in &row_order {
            for &c in &col_order {
                reordered.push(scaled[r * cols + c]);
            }
        }
        self.reordered_grid = GridBuffer::from_vec(reordered, cols);

        self.reordered_row_labels = if self.row_labels.len() == rows {
            row_order.iter().map(|&r| self.row_labels[r].clone()).collect()
        } else {
            Vec::new()
        };
        self.reordered_col_labels = if self.col_labels.len() == cols {
            col_order.iter().map(|&c| self.col_labels[c].clone()).collect()
        } else {
            Vec::new()
        };
        self.reordered_row_colors = if self.row_colors.len() == rows {
            row_order.iter().map(|&r| self.row_colors[r]).collect()
        } else {
            Vec::new()
        };
        self.reordered_col_colors = if self.col_colors.len() == cols {
            col_order.iter().map(|&c| self.col_colors[c]).collect()
        } else {
            Vec::new()
        };
    }

    /// Displays the synchronized clustermap layout inside `ui`.
    pub fn show(&self, ui: &mut Ui) {
        if self.reordered_grid.is_empty() {
            if let Some(err) = &self.cluster_error {
                ui.label(format!("Clustermap unavailable: {err}"));
            }
            return;
        }

        let total_w = ui.available_width().max(220.0);
        let total_h = ui.available_height().clamp(220.0, 700.0);
        let colorbar_w = if self.show_colorbar { 72.0 } else { 0.0 };
        let body_w = (total_w - colorbar_w).max(160.0);
        let left_w = if self.row_tree.is_some() {
            body_w * self.dendrogram_ratio
        } else {
            0.0
        };
        let top_h = if self.col_tree.is_some() {
            total_h * self.dendrogram_ratio
        } else {
            0.0
        };
        let heat_w = (body_w - left_w).max(96.0);
        let heat_h = (total_h - top_h).max(96.0);

        let link_x = Id::unique((&self.id_salt, "clustermap_x"));
        let link_y = Id::unique((&self.id_salt, "clustermap_y"));
        let cols_f = self.reordered_grid.cols() as f64;
        let rows_f = self.reordered_grid.rows() as f64;

        let mut heatmap = HeatmapExt::new("", self.reordered_grid.clone())
            .id((&self.id_salt, "clustermap_heat"))
            .colormap(self.colormap)
            .annotations(AnnotMode::Never);
        if let Some(norm) = &self.norm {
            heatmap = heatmap.norm(norm.clone());
        }
        let colorbar = heatmap.colorbar();

        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                if let Some(col_tree) = &self.col_tree {
                    ui.horizontal(|ui| {
                        if left_w > 0.0 {
                            ui.add_space(left_w);
                        }
                        let mut dendro = Dendrogram::new("", Arc::clone(col_tree))
                            .id((&self.id_salt, "top_dendro"))
                            .side(DendrogramSide::Top);
                        if let Some(th) = self.color_threshold {
                            dendro = dendro.color_threshold(th);
                        }
                        let top_max = col_tree.max_distance.max(1e-6) * 1.05;
                        Plot::new((&self.id_salt, "top_dendro_plot"))
                            .width(heat_w)
                            .height(top_h)
                            .show_axes([false, false])
                            .show_grid([false, false])
                            .default_x_bounds(0.0, cols_f)
                            .default_y_bounds(0.0, top_max)
                            .link_axis(link_x, [true, false])
                            .link_cursor(link_x, [true, false])
                            .show(ui, |plot_ui| {
                                plot_ui.add(dendro);
                            });
                    });
                }

                ui.horizontal(|ui| {
                    if let Some(row_tree) = &self.row_tree {
                        let mut dendro = Dendrogram::new("", Arc::clone(row_tree))
                            .id((&self.id_salt, "left_dendro"))
                            .side(DendrogramSide::Left);
                        if let Some(th) = self.color_threshold {
                            dendro = dendro.color_threshold(th);
                        }
                        let left_max = row_tree.max_distance.max(1e-6) * 1.05;
                        Plot::new((&self.id_salt, "left_dendro_plot"))
                            .width(left_w)
                            .height(heat_h)
                            .show_axes([false, false])
                            .show_grid([false, false])
                            .default_x_bounds(-left_max, 0.0)
                            .default_y_bounds(0.0, rows_f)
                            .link_axis(link_y, [false, true])
                            .link_cursor(link_y, [false, true])
                            .show(ui, |plot_ui| {
                                plot_ui.add(dendro);
                            });
                    }

                    let col_labels = self.reordered_col_labels.clone();
                    let row_labels = self.reordered_row_labels.clone();
                    let mut heat_plot = Plot::new((&self.id_salt, "heat_plot"))
                        .width(heat_w)
                        .height(heat_h)
                        .show_grid([false, false])
                        .default_x_bounds(0.0, cols_f)
                        .default_y_bounds(0.0, rows_f)
                        .link_axis(link_x, [true, false])
                        .link_axis(link_y, [false, true])
                        .link_cursor(link_x, [true, false])
                        .link_cursor(link_y, [false, true]);

                    if !col_labels.is_empty() {
                        heat_plot = heat_plot.custom_x_axes(vec![AxisHints::new_x().formatter(
                            move |mark, _range| {
                                let idx = mark.value.floor() as isize;
                                if idx >= 0 && (idx as usize) < col_labels.len() {
                                    col_labels[idx as usize].clone()
                                } else {
                                    String::new()
                                }
                            },
                        )]);
                    }
                    if !row_labels.is_empty() {
                        heat_plot = heat_plot.custom_y_axes(vec![AxisHints::new_y().formatter(
                            move |mark, _range| {
                                let idx = mark.value.floor() as isize;
                                if idx >= 0 && (idx as usize) < row_labels.len() {
                                    row_labels[idx as usize].clone()
                                } else {
                                    String::new()
                                }
                            },
                        )]);
                    }

                    heat_plot.show(ui, |plot_ui| {
                        plot_ui.add(heatmap);
                    });
                });
            });

            if self.show_colorbar {
                ui.add(colorbar.orientation(ColorbarOrientation::Vertical));
            }
        });
    }
}

#[cfg(feature = "colormaps")]
fn apply_standard_scale(data: &mut [f64], rows: usize, cols: usize, axis: ClusterScale) {
    match axis {
        ClusterScale::None => {}
        ClusterScale::Rows => {
            for r in 0..rows {
                let slice = &mut data[r * cols..(r + 1) * cols];
                let mut lo = f64::INFINITY;
                let mut hi = f64::NEG_INFINITY;
                for &v in slice.iter() {
                    if v.is_finite() {
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                }
                let span = hi - lo;
                if lo.is_finite() && span > 1e-15 {
                    for v in slice.iter_mut() {
                        if v.is_finite() {
                            *v = (*v - lo) / span;
                        }
                    }
                }
            }
        }
        ClusterScale::Cols => {
            for c in 0..cols {
                let mut lo = f64::INFINITY;
                let mut hi = f64::NEG_INFINITY;
                for r in 0..rows {
                    let v = data[r * cols + c];
                    if v.is_finite() {
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                }
                let span = hi - lo;
                if lo.is_finite() && span > 1e-15 {
                    for r in 0..rows {
                        let v = &mut data[r * cols + c];
                        if v.is_finite() {
                            *v = (*v - lo) / span;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(feature = "colormaps")]
fn apply_z_score(data: &mut [f64], rows: usize, cols: usize, axis: ClusterScale) {
    match axis {
        ClusterScale::None => {}
        ClusterScale::Rows => {
            for r in 0..rows {
                let slice = &mut data[r * cols..(r + 1) * cols];
                let mut sum = 0.0;
                let mut count = 0usize;
                for &v in slice.iter() {
                    if v.is_finite() {
                        sum += v;
                        count += 1;
                    }
                }
                if count < 2 {
                    continue;
                }
                let mean = sum / count as f64;
                let var = slice
                    .iter()
                    .filter(|v| v.is_finite())
                    .map(|&v| (v - mean) * (v - mean))
                    .sum::<f64>()
                    / count as f64;
                let sd = var.sqrt();
                if sd > 1e-15 {
                    for v in slice.iter_mut() {
                        if v.is_finite() {
                            *v = (*v - mean) / sd;
                        }
                    }
                }
            }
        }
        ClusterScale::Cols => {
            for c in 0..cols {
                let mut sum = 0.0;
                let mut count = 0usize;
                for r in 0..rows {
                    let v = data[r * cols + c];
                    if v.is_finite() {
                        sum += v;
                        count += 1;
                    }
                }
                if count < 2 {
                    continue;
                }
                let mean = sum / count as f64;
                let mut var_sum = 0.0;
                for r in 0..rows {
                    let v = data[r * cols + c];
                    if v.is_finite() {
                        var_sum += (v - mean) * (v - mean);
                    }
                }
                let sd = (var_sum / count as f64).sqrt();
                if sd > 1e-15 {
                    for r in 0..rows {
                        let v = &mut data[r * cols + c];
                        if v.is_finite() {
                            *v = (*v - mean) / sd;
                        }
                    }
                }
            }
        }
    }
}
