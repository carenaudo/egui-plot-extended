use core::fmt;
use std::collections::HashMap;

use egui::{Color32, CornerRadius, FontId, Rect, RichText, Sense, Ui, UiBuilder, Vec2, pos2, vec2};
use egui_plot::PlotUi;

use crate::items::DEFAULT_PALETTE;
use crate::layout::subplots::{GridCell, ShareAxis, Subplots};

/// Default upper limit on facets before [`FacetError::TooManyFacets`] is returned (`64`).
pub const DEFAULT_MAX_FACETS: usize = 64;

/// Validation error returned by [`FacetGrid::build`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FacetError {
    /// Partitioning `(row, col)` produced more than `max_facets` panels.
    TooManyFacets {
        /// Number of panels implied by distinct `row` / `col` categories.
        count: usize,
        /// Configured cap (`DEFAULT_MAX_FACETS` by default).
        limit: usize,
    },
    /// A faceting variable length did not match `n_rows`.
    MismatchedLength {
        /// Variable role (`"row"`, `"col"`, or `"hue"`).
        variable: String,
        /// Expected row count.
        expected: usize,
        /// Actual slice length provided.
        actual: usize,
    },
}

impl fmt::Display for FacetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooManyFacets { count, limit } => {
                write!(
                    f,
                    "facet grid produces {count} panels, exceeding cap {limit}; call .max_facets() to override"
                )
            }
            Self::MismatchedLength {
                variable,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "facet variable '{variable}' has length {actual}, expected {expected}"
                )
            }
        }
    }
}

impl std::error::Error for FacetError {}

/// Zero-copy row indices for one `hue` level inside a [`FacetBucket`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FacetHueGroup {
    /// Hue category name.
    pub hue_key: String,
    /// Assigned palette color for this hue level.
    pub color: Color32,
    /// Observation row indices belonging to this `(facet, hue)` subset.
    pub indices: Vec<usize>,
}

/// Partitioned index bucket for a single facet cell in [`PreparedFacetGrid`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FacetBucket {
    /// Row category key (if `row_var` is set).
    pub row_key: Option<String>,
    /// Column category key (if `col_var` is set).
    pub col_key: Option<String>,
    /// Zero-based visual grid row index.
    pub row_idx: usize,
    /// Zero-based visual grid column index.
    pub col_idx: usize,
    /// All observation row indices assigned to this facet panel.
    pub indices: Vec<usize>,
    /// Sub-partitioned index groups by `hue_var` (or one default group when `hue_var` is unset).
    pub hue_groups: Vec<FacetHueGroup>,
}

/// Read-only view passed to [`PreparedFacetGrid::show`] per panel with zero-copy slice gather helpers.
#[derive(Clone, Copy, Debug)]
pub struct FacetSlice<'a> {
    bucket: &'a FacetBucket,
}

impl<'a> FacetSlice<'a> {
    /// Row category key, if partitioned by a row variable.
    #[inline]
    #[must_use]
    pub fn row_key(&self) -> Option<&'a str> {
        self.bucket.row_key.as_deref()
    }

    /// Column category key, if partitioned by a column variable.
    #[inline]
    #[must_use]
    pub fn col_key(&self) -> Option<&'a str> {
        self.bucket.col_key.as_deref()
    }

    /// Grid row index of this facet panel.
    #[inline]
    #[must_use]
    pub const fn row_idx(&self) -> usize {
        self.bucket.row_idx
    }

    /// Grid column index of this facet panel.
    #[inline]
    #[must_use]
    pub const fn col_idx(&self) -> usize {
        self.bucket.col_idx
    }

    /// Observation indices belonging to this panel.
    #[inline]
    #[must_use]
    pub fn indices(&self) -> &'a [usize] {
        &self.bucket.indices
    }

    /// Per-hue index sub-groups inside this panel.
    #[inline]
    #[must_use]
    pub fn hue_groups(&self) -> &'a [FacetHueGroup] {
        &self.bucket.hue_groups
    }

    /// Gathers values for all observations in this facet panel from `column`.
    #[must_use]
    pub fn gather(&self, column: &[f64]) -> Vec<f64> {
        self.bucket
            .indices
            .iter()
            .filter_map(|&idx| column.get(idx).copied())
            .collect()
    }

    /// Gathers values for `group_idx` (inside [`Self::hue_groups`]) from `column`.
    #[must_use]
    pub fn gather_hue(&self, column: &[f64], group_idx: usize) -> Vec<f64> {
        self.bucket
            .hue_groups
            .get(group_idx)
            .map(|g| {
                g.indices
                    .iter()
                    .filter_map(|&idx| column.get(idx).copied())
                    .collect()
            })
            .unwrap_or_default()
    }
}

/// Data-driven multi-panel grid (`sns.FacetGrid`, `ggplot2::facet_grid` / `facet_wrap`).
///
/// Partitions observation indices `0..n_rows` once into zero-copy [`FacetBucket`] slices on [`Self::build`],
/// enforces a safe maximum facet count (`DEFAULT_MAX_FACETS = 64`), and renders shared axes,
/// global hue legend, and facet strip headers via [`PreparedFacetGrid::show`].
pub struct FacetGrid {
    id_salt: String,
    n_rows: usize,
    row_name: Option<String>,
    row_vals: Vec<String>,
    col_name: Option<String>,
    col_vals: Vec<String>,
    hue_name: Option<String>,
    hue_vals: Vec<String>,
    col_wrap: Option<usize>,
    share_x: bool,
    share_y: bool,
    margin_titles: bool,
    max_facets: usize,
    palette: Vec<Color32>,
    spacing: Vec2,
    title: Option<String>,
    x_label: Option<String>,
    y_label: Option<String>,
    show_legend: bool,
}

impl FacetGrid {
    /// Creates a [`FacetGrid`] over `n_rows` tabular observations.
    #[must_use]
    pub fn new(id_salt: impl Into<String>, n_rows: usize) -> Self {
        Self {
            id_salt: id_salt.into(),
            n_rows,
            row_name: None,
            row_vals: Vec::new(),
            col_name: None,
            col_vals: Vec::new(),
            hue_name: None,
            hue_vals: Vec::new(),
            col_wrap: None,
            share_x: true,
            share_y: true,
            margin_titles: false,
            max_facets: DEFAULT_MAX_FACETS,
            palette: DEFAULT_PALETTE.to_vec(),
            spacing: vec2(8.0, 10.0),
            title: None,
            x_label: None,
            y_label: None,
            show_legend: true,
        }
    }

    /// Assigns the row faceting categorical variable.
    #[must_use]
    pub fn row_var(mut self, name: impl Into<String>, values: &[impl AsRef<str>]) -> Self {
        self.row_name = Some(name.into());
        self.row_vals = values.iter().map(|s| s.as_ref().to_owned()).collect();
        self
    }

    /// Assigns the column faceting categorical variable.
    #[must_use]
    pub fn col_var(mut self, name: impl Into<String>, values: &[impl AsRef<str>]) -> Self {
        self.col_name = Some(name.into());
        self.col_vals = values.iter().map(|s| s.as_ref().to_owned()).collect();
        self
    }

    /// Assigns the shared categorical color variable (`hue`).
    #[must_use]
    pub fn hue_var(mut self, name: impl Into<String>, values: &[impl AsRef<str>]) -> Self {
        self.hue_name = Some(name.into());
        self.hue_vals = values.iter().map(|s| s.as_ref().to_owned()).collect();
        self
    }

    /// Wraps 1D `col_var` facets across rows after `wrap` columns (`facet_wrap`).
    #[inline]
    #[must_use]
    pub fn col_wrap(mut self, wrap: Option<usize>) -> Self {
        self.col_wrap = wrap.map(|w| w.max(1));
        self
    }

    /// Toggles shared X bounds across panels (default `true`).
    #[inline]
    #[must_use]
    pub const fn share_x(mut self, share: bool) -> Self {
        self.share_x = share;
        self
    }

    /// Toggles shared Y bounds across panels (default `true`).
    #[inline]
    #[must_use]
    pub const fn share_y(mut self, share: bool) -> Self {
        self.share_y = share;
        self
    }

    /// Displays row facet titles on the right margin of the rightmost column instead of repeating per panel.
    #[inline]
    #[must_use]
    pub const fn margin_titles(mut self, enable: bool) -> Self {
        self.margin_titles = enable;
        self
    }

    /// Overrides the maximum allowed facet count (`DEFAULT_MAX_FACETS = 64`).
    #[inline]
    #[must_use]
    pub fn max_facets(mut self, limit: usize) -> Self {
        self.max_facets = limit.max(1);
        self
    }

    /// Overrides the palette used for `hue_var` levels.
    #[must_use]
    pub fn palette(mut self, palette: Vec<Color32>) -> Self {
        if !palette.is_empty() {
            self.palette = palette;
        }
        self
    }

    /// Sets panel spacing `[dx, dy]` in UI points.
    #[inline]
    #[must_use]
    pub fn spacing(mut self, spacing: Vec2) -> Self {
        self.spacing = vec2(spacing.x.max(0.0), spacing.y.max(0.0));
        self
    }

    /// Sets outer figure title.
    #[must_use]
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Sets shared outer X-axis label.
    #[must_use]
    pub fn x_label(mut self, label: impl Into<String>) -> Self {
        self.x_label = Some(label.into());
        self
    }

    /// Sets shared outer Y-axis label.
    #[must_use]
    pub fn y_label(mut self, label: impl Into<String>) -> Self {
        self.y_label = Some(label.into());
        self
    }

    /// Shows or hides the global top hue legend bar (default `true`).
    #[inline]
    #[must_use]
    pub const fn show_legend(mut self, show: bool) -> Self {
        self.show_legend = show;
        self
    }

    /// Partitions indices into cached facet buckets and validates the facet limit.
    pub fn build(&self) -> Result<PreparedFacetGrid, FacetError> {
        if self.row_name.is_some() && self.row_vals.len() != self.n_rows {
            return Err(FacetError::MismatchedLength {
                variable: "row".to_owned(),
                expected: self.n_rows,
                actual: self.row_vals.len(),
            });
        }
        if self.col_name.is_some() && self.col_vals.len() != self.n_rows {
            return Err(FacetError::MismatchedLength {
                variable: "col".to_owned(),
                expected: self.n_rows,
                actual: self.col_vals.len(),
            });
        }
        if self.hue_name.is_some() && self.hue_vals.len() != self.n_rows {
            return Err(FacetError::MismatchedLength {
                variable: "hue".to_owned(),
                expected: self.n_rows,
                actual: self.hue_vals.len(),
            });
        }

        let row_keys = if self.row_name.is_some() {
            unique_in_order(&self.row_vals)
        } else {
            Vec::new()
        };
        let col_keys = if self.col_name.is_some() {
            unique_in_order(&self.col_vals)
        } else {
            Vec::new()
        };
        let hue_keys = if self.hue_name.is_some() {
            unique_in_order(&self.hue_vals)
        } else {
            Vec::new()
        };

        let hue_levels: Vec<(String, Color32)> = hue_keys
            .iter()
            .enumerate()
            .map(|(i, k)| (k.clone(), self.palette[i % self.palette.len()]))
            .collect();
        let hue_map: HashMap<&str, usize> = hue_keys
            .iter()
            .enumerate()
            .map(|(i, k)| (k.as_str(), i))
            .collect();

        let (rows, cols, n_facets, wrap_mode) = if let Some(wrap) = self.col_wrap
            && self.row_name.is_none()
            && !col_keys.is_empty()
        {
            let total = col_keys.len();
            let c = total.min(wrap);
            let r = total.div_ceil(c);
            (r, c, total, true)
        } else {
            let r = row_keys.len().max(1);
            let c = col_keys.len().max(1);
            (r, c, r * c, false)
        };

        if n_facets > self.max_facets {
            return Err(FacetError::TooManyFacets {
                count: n_facets,
                limit: self.max_facets,
            });
        }

        let mut buckets: Vec<FacetBucket> = Vec::with_capacity(n_facets);
        if wrap_mode {
            for (fi, ck) in col_keys.iter().enumerate() {
                let mut hgroups: Vec<FacetHueGroup> = if hue_levels.is_empty() {
                    vec![FacetHueGroup {
                        hue_key: String::new(),
                        color: self.palette[0],
                        indices: Vec::new(),
                    }]
                } else {
                    hue_levels
                        .iter()
                        .map(|(hk, col)| FacetHueGroup {
                            hue_key: hk.clone(),
                            color: *col,
                            indices: Vec::new(),
                        })
                        .collect()
                };
                let _ = &mut hgroups;
                buckets.push(FacetBucket {
                    row_key: None,
                    col_key: Some(ck.clone()),
                    row_idx: fi / cols,
                    col_idx: fi % cols,
                    indices: Vec::new(),
                    hue_groups: hgroups,
                });
            }
            let col_map: HashMap<&str, usize> = col_keys
                .iter()
                .enumerate()
                .map(|(i, k)| (k.as_str(), i))
                .collect();
            for obs in 0..self.n_rows {
                if let Some(&fi) = col_map.get(self.col_vals[obs].as_str()) {
                    let b = &mut buckets[fi];
                    b.indices.push(obs);
                    let hi = if self.hue_name.is_some() {
                        hue_map[self.hue_vals[obs].as_str()]
                    } else {
                        0
                    };
                    b.hue_groups[hi].indices.push(obs);
                }
            }
        } else {
            let r_count = row_keys.len().max(1);
            let c_count = col_keys.len().max(1);
            for r in 0..r_count {
                for c in 0..c_count {
                    let rk = (!row_keys.is_empty()).then(|| row_keys[r].clone());
                    let ck = (!col_keys.is_empty()).then(|| col_keys[c].clone());
                    let hgroups: Vec<FacetHueGroup> = if hue_levels.is_empty() {
                        vec![FacetHueGroup {
                            hue_key: String::new(),
                            color: self.palette[0],
                            indices: Vec::new(),
                        }]
                    } else {
                        hue_levels
                            .iter()
                            .map(|(hk, col)| FacetHueGroup {
                                hue_key: hk.clone(),
                                color: *col,
                                indices: Vec::new(),
                            })
                            .collect()
                    };
                    buckets.push(FacetBucket {
                        row_key: rk,
                        col_key: ck,
                        row_idx: r,
                        col_idx: c,
                        indices: Vec::new(),
                        hue_groups: hgroups,
                    });
                }
            }

            let row_map: HashMap<&str, usize> = row_keys
                .iter()
                .enumerate()
                .map(|(i, k)| (k.as_str(), i))
                .collect();
            let col_map: HashMap<&str, usize> = col_keys
                .iter()
                .enumerate()
                .map(|(i, k)| (k.as_str(), i))
                .collect();

            for obs in 0..self.n_rows {
                let r = if self.row_name.is_some() {
                    row_map[self.row_vals[obs].as_str()]
                } else {
                    0
                };
                let c = if self.col_name.is_some() {
                    col_map[self.col_vals[obs].as_str()]
                } else {
                    0
                };
                let b = &mut buckets[r * c_count + c];
                b.indices.push(obs);
                let hi = if self.hue_name.is_some() {
                    hue_map[self.hue_vals[obs].as_str()]
                } else {
                    0
                };
                b.hue_groups[hi].indices.push(obs);
            }
        }

        Ok(PreparedFacetGrid {
            id_salt: self.id_salt.clone(),
            rows,
            cols,
            row_name: self.row_name.clone(),
            col_name: self.col_name.clone(),
            hue_name: self.hue_name.clone(),
            hue_levels,
            buckets,
            share_x: self.share_x,
            share_y: self.share_y,
            margin_titles: self.margin_titles,
            spacing: self.spacing,
            title: self.title.clone(),
            x_label: self.x_label.clone(),
            y_label: self.y_label.clone(),
            show_legend: self.show_legend,
        })
    }
}

/// Prepared, cached [`FacetGrid`] ready to render in 0 allocations per frame for bucket lookups.
#[derive(Clone, Debug)]
pub struct PreparedFacetGrid {
    id_salt: String,
    rows: usize,
    cols: usize,
    row_name: Option<String>,
    col_name: Option<String>,
    hue_name: Option<String>,
    hue_levels: Vec<(String, Color32)>,
    buckets: Vec<FacetBucket>,
    share_x: bool,
    share_y: bool,
    margin_titles: bool,
    spacing: Vec2,
    title: Option<String>,
    x_label: Option<String>,
    y_label: Option<String>,
    show_legend: bool,
}

impl PreparedFacetGrid {
    /// Grid row count.
    #[inline]
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Grid column count.
    #[inline]
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Distinct hue levels and their assigned colors.
    #[must_use]
    pub fn hue_levels(&self) -> &[(String, Color32)] {
        &self.hue_levels
    }

    /// Partitioned facet index buckets.
    #[must_use]
    pub fn buckets(&self) -> &[FacetBucket] {
        &self.buckets
    }

    /// Renders all facet panels inside `ui`, invoking `draw_panel` on each active panel's [`PlotUi`].
    pub fn show(
        &self,
        ui: &mut Ui,
        mut draw_panel: impl FnMut(&mut PlotUi<'_>, &FacetSlice<'_>),
    ) {
        if self.buckets.is_empty() {
            return;
        }

        ui.vertical(|ui| {
            if self.show_legend && !self.hue_levels.is_empty() {
                ui.horizontal_wrapped(|ui| {
                    if let Some(hname) = &self.hue_name {
                        ui.label(RichText::new(format!("{hname}:")).strong());
                    }
                    for (label, color) in &self.hue_levels {
                        let (dot_rect, _) = ui.allocate_exact_size(vec2(10.0, 10.0), Sense::hover());
                        ui.painter()
                            .circle_filled(dot_rect.center(), 4.5, *color);
                        ui.label(label);
                        ui.add_space(6.0);
                    }
                });
            }

            let mut layout =
                Subplots::new(format!("{}_subplots", self.id_salt), self.rows, self.cols)
                .spacing(self.spacing)
                .share_x(if self.share_x {
                    ShareAxis::All
                } else {
                    ShareAxis::None
                })
                .share_y(if self.share_y {
                    ShareAxis::All
                } else {
                    ShareAxis::None
                });
            if let Some(t) = &self.title {
                layout = layout.title(t.clone());
            }
            if let Some(xl) = &self.x_label {
                layout = layout.x_label(xl.clone());
            }
            if let Some(yl) = &self.y_label {
                layout = layout.y_label(yl.clone());
            }

            let cells: Vec<GridCell> = self
                .buckets
                .iter()
                .map(|b| GridCell::new(b.row_idx, b.col_idx))
                .collect();

            layout.show_cells(ui, &cells, |ui, idx, slot, plot| {
                let bucket = &self.buckets[idx];
                let header = format_facet_header(
                    self.row_name.as_deref(),
                    bucket.row_key.as_deref(),
                    self.col_name.as_deref(),
                    bucket.col_key.as_deref(),
                    bucket.row_idx == 0,
                    self.margin_titles,
                );
                let header_h = if header.is_some() { 18.0 } else { 0.0 };
                let strip_col = ui.visuals().faint_bg_color;
                let text_col = ui.visuals().strong_text_color();

                if let Some(title) = header {
                    let strip_rect = Rect::from_min_size(
                        slot.rect.left_top(),
                        vec2(slot.rect.width(), header_h - 2.0),
                    );
                    ui.painter()
                        .rect_filled(strip_rect, CornerRadius::same(2), strip_col);
                    let galley = ui.painter().layout_no_wrap(
                        title,
                        FontId::proportional(11.5),
                        text_col,
                    );
                    let pos = pos2(
                        strip_rect.center().x - galley.size().x * 0.5,
                        strip_rect.center().y - galley.size().y * 0.5,
                    );
                    ui.painter().galley(pos, galley, text_col);
                }

                let plot_rect = Rect::from_min_max(
                    pos2(slot.rect.left(), slot.rect.top() + header_h),
                    slot.rect.right_bottom(),
                );
                if plot_rect.height() > 12.0 {
                    let resized_plot = plot.height(plot_rect.height());
                    ui.scope_builder(UiBuilder::new().max_rect(plot_rect), |ui| {
                        resized_plot.show(ui, |plot_ui| {
                            draw_panel(plot_ui, &FacetSlice { bucket });
                        });
                    });
                }
            });
        });
    }
}

fn format_facet_header(
    row_name: Option<&str>,
    row_key: Option<&str>,
    col_name: Option<&str>,
    col_key: Option<&str>,
    is_top_row: bool,
    margin_titles: bool,
) -> Option<String> {
    let mut parts = Vec::new();
    if let Some(ck) = col_key
        && (!margin_titles || is_top_row)
    {
        if let Some(cn) = col_name {
            parts.push(format!("{cn} = {ck}"));
        } else {
            parts.push(ck.to_owned());
        }
    }
    if let Some(rk) = row_key {
        if let Some(rn) = row_name {
            parts.push(format!("{rn} = {rk}"));
        } else {
            parts.push(rk.to_owned());
        }
    }
    (!parts.is_empty()).then(|| parts.join(" | "))
}

fn unique_in_order(values: &[String]) -> Vec<String> {
    let mut seen = HashMap::new();
    let mut out = Vec::new();
    for v in values {
        if !seen.contains_key(v.as_str()) {
            seen.insert(v.as_str(), out.len());
            out.push(v.clone());
        }
    }
    out
}
