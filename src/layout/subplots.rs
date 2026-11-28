use std::f32::consts::FRAC_PI_2;

use egui::{Align2, FontId, Id, Pos2, Rect, Sense, Ui, UiBuilder, Vec2, epaint::TextShape, pos2, vec2};
use egui_plot::{AxisHints, Plot};

/// Grid cell placement inside [`Subplots`], supporting arbitrary `rowspan` and `colspan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub struct GridCell {
    /// Zero-based top row index.
    pub row: usize,
    /// Zero-based left column index.
    pub col: usize,
    /// Number of vertical grid rows spanned (`>= 1`).
    pub rowspan: usize,
    /// Number of horizontal grid columns spanned (`>= 1`).
    pub colspan: usize,
}

impl GridCell {
    /// Creates a `1 × 1` cell at `(row, col)`.
    #[inline]
    #[must_use]
    pub const fn new(row: usize, col: usize) -> Self {
        Self {
            row,
            col,
            rowspan: 1,
            colspan: 1,
        }
    }

    /// Creates a spanning cell starting at `(row, col)` covering `(rowspan, colspan)` grid tracks.
    #[inline]
    #[must_use]
    pub fn span(row: usize, col: usize, rowspan: usize, colspan: usize) -> Self {
        Self {
            row,
            col,
            rowspan: rowspan.max(1),
            colspan: colspan.max(1),
        }
    }
}

/// Axis-sharing policy across panels in [`Subplots`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum ShareAxis {
    /// Each subplot keeps independent axis bounds.
    None,
    /// Every subplot shares the same axis bounds and cursor link.
    All,
    /// Subplots in the same grid row share axis bounds and cursor link.
    Rows,
    /// Subplots in the same grid column share axis bounds and cursor link (default for X or paired grids).
    #[default]
    Cols,
}

/// Computed geometry and axis-sharing state for one [`GridCell`] in [`Subplots`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubplotSlot {
    /// Exact screen-space rectangle allocated to this subplot.
    pub rect: Rect,
    /// Clamped grid cell specification.
    pub cell: GridCell,
    /// Whether bottom X tick labels should be shown on this slot.
    pub show_x_ticks: bool,
    /// Whether left Y tick labels should be shown on this slot.
    pub show_y_ticks: bool,
    /// X-axis/cursor link group `Id`, if shared.
    pub x_link: Option<Id>,
    /// Y-axis/cursor link group `Id`, if shared.
    pub y_link: Option<Id>,
    /// Synchronized Y-axis minimum thickness for crisp vertical column alignment.
    pub y_axis_thickness: f32,
}

/// Flexible `GridSpec`-style multi-subplot layout manager (`plt.subplots`, `MATLAB.tiledlayout`).
///
/// Supports arbitrary cell spans (`rowspan`/`colspan`), relative `width_ratios` and `height_ratios`,
/// synchronized axis/cursor linking (`ShareAxis`), automatic interior tick suppression, uniform Y-axis
/// frame alignment across rows, and outer figure title / X / Y labels.
pub struct Subplots {
    id_salt: String,
    rows: usize,
    cols: usize,
    width_ratios: Vec<f32>,
    height_ratios: Vec<f32>,
    spacing: Vec2,
    share_x: ShareAxis,
    share_y: ShareAxis,
    hide_interior_ticks: bool,
    y_axis_min_thickness: f32,
    x_axis_min_thickness: f32,
    title: Option<String>,
    x_label: Option<String>,
    y_label: Option<String>,
}

impl Subplots {
    /// Creates a new `rows × cols` subplot layout builder.
    #[must_use]
    pub fn new(id_salt: impl Into<String>, rows: usize, cols: usize) -> Self {
        Self {
            id_salt: id_salt.into(),
            rows: rows.max(1),
            cols: cols.max(1),
            width_ratios: Vec::new(),
            height_ratios: Vec::new(),
            spacing: vec2(8.0, 8.0),
            share_x: ShareAxis::None,
            share_y: ShareAxis::None,
            hide_interior_ticks: true,
            y_axis_min_thickness: 44.0,
            x_axis_min_thickness: 20.0,
            title: None,
            x_label: None,
            y_label: None,
        }
    }

    /// Sets relative column width weights (normalized automatically).
    #[must_use]
    pub fn width_ratios(mut self, ratios: Vec<f32>) -> Self {
        self.width_ratios = ratios;
        self
    }

    /// Sets relative row height weights (normalized automatically).
    #[must_use]
    pub fn height_ratios(mut self, ratios: Vec<f32>) -> Self {
        self.height_ratios = ratios;
        self
    }

    /// Sets horizontal and vertical gaps in UI points between cells (default `[8, 8]`).
    #[inline]
    #[must_use]
    pub fn spacing(mut self, spacing: Vec2) -> Self {
        self.spacing = vec2(spacing.x.max(0.0), spacing.y.max(0.0));
        self
    }

    /// Sets X-axis sharing policy (`None`, `All`, `Rows`, `Cols`).
    #[inline]
    #[must_use]
    pub const fn share_x(mut self, share: ShareAxis) -> Self {
        self.share_x = share;
        self
    }

    /// Sets Y-axis sharing policy (`None`, `All`, `Rows`, `Cols`).
    #[inline]
    #[must_use]
    pub const fn share_y(mut self, share: ShareAxis) -> Self {
        self.share_y = share;
        self
    }

    /// Suppresses tick labels on interior shared edges so panels stay clean (default `true`).
    #[inline]
    #[must_use]
    pub const fn hide_interior_ticks(mut self, hide: bool) -> Self {
        self.hide_interior_ticks = hide;
        self
    }

    /// Sets shared minimum thickness of visible Y axes for inner frame alignment (default `44.0`).
    #[inline]
    #[must_use]
    pub fn y_axis_min_thickness(mut self, thickness: f32) -> Self {
        self.y_axis_min_thickness = thickness.max(12.0);
        self
    }

    /// Sets shared minimum thickness of visible X axes (default `20.0`).
    #[inline]
    #[must_use]
    pub fn x_axis_min_thickness(mut self, thickness: f32) -> Self {
        self.x_axis_min_thickness = thickness.max(12.0);
        self
    }

    /// Sets an optional centered figure title above all subplots.
    #[must_use]
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Sets a shared outer X-axis label centered below all subplots.
    #[must_use]
    pub fn x_label(mut self, label: impl Into<String>) -> Self {
        self.x_label = Some(label.into());
        self
    }

    /// Sets a rotated outer Y-axis label centered to the left of all subplots.
    #[must_use]
    pub fn y_label(mut self, label: impl Into<String>) -> Self {
        self.y_label = Some(label.into());
        self
    }

    /// Computes exact screen rectangles, link IDs, and edge tick visibility for `cells` inside `content_rect`.
    #[must_use]
    pub fn compute_layout(&self, content_rect: Rect, cells: &[GridCell]) -> Vec<SubplotSlot> {
        let col_weights = normalize_weights(self.cols, &self.width_ratios);
        let row_weights = normalize_weights(self.rows, &self.height_ratios);

        let total_gx = self.spacing.x * (self.cols.saturating_sub(1) as f32);
        let total_gy = self.spacing.y * (self.rows.saturating_sub(1) as f32);
        let net_w = (content_rect.width() - total_gx).max(self.cols as f32 * 24.0);
        let net_h = (content_rect.height() - total_gy).max(self.rows as f32 * 24.0);

        let mut col_starts = Vec::with_capacity(self.cols);
        let mut col_ends = Vec::with_capacity(self.cols);
        let mut cur_x = content_rect.left();
        for (c, &w) in col_weights.iter().enumerate() {
            let cw = net_w * w;
            col_starts.push(cur_x);
            col_ends.push(cur_x + cw);
            cur_x += cw + if c + 1 < self.cols { self.spacing.x } else { 0.0 };
        }

        let mut row_starts = Vec::with_capacity(self.rows);
        let mut row_ends = Vec::with_capacity(self.rows);
        let mut cur_y = content_rect.top();
        for (r, &h) in row_weights.iter().enumerate() {
            let rh = net_h * h;
            row_starts.push(cur_y);
            row_ends.push(cur_y + rh);
            cur_y += rh + if r + 1 < self.rows { self.spacing.y } else { 0.0 };
        }

        let mut slots = Vec::with_capacity(cells.len());
        for &raw in cells {
            let r0 = raw.row.min(self.rows - 1);
            let c0 = raw.col.min(self.cols - 1);
            let r1 = (r0 + raw.rowspan.max(1) - 1).min(self.rows - 1);
            let c1 = (c0 + raw.colspan.max(1) - 1).min(self.cols - 1);
            let clamped = GridCell::span(r0, c0, r1 - r0 + 1, c1 - c0 + 1);

            let rect = Rect::from_min_max(
                pos2(col_starts[c0], row_starts[r0]),
                pos2(col_ends[c1], row_ends[r1]),
            );

            let x_link = match self.share_x {
                ShareAxis::None => None,
                ShareAxis::All => Some(Id::unique((&self.id_salt, "share_x_all"))),
                ShareAxis::Rows => Some(Id::unique((&self.id_salt, "share_x_row", r0))),
                ShareAxis::Cols => Some(Id::unique((&self.id_salt, "share_x_col", c0))),
            };
            let y_link = match self.share_y {
                ShareAxis::None => None,
                ShareAxis::All => Some(Id::unique((&self.id_salt, "share_y_all"))),
                ShareAxis::Rows => Some(Id::unique((&self.id_salt, "share_y_row", r0))),
                ShareAxis::Cols => Some(Id::unique((&self.id_salt, "share_y_col", c0))),
            };

            let show_x_ticks = if !self.hide_interior_ticks {
                true
            } else {
                match self.share_x {
                    ShareAxis::None | ShareAxis::Rows => true,
                    ShareAxis::All | ShareAxis::Cols => r1 == self.rows - 1,
                }
            };
            let show_y_ticks = if !self.hide_interior_ticks {
                true
            } else {
                match self.share_y {
                    ShareAxis::None | ShareAxis::Cols => true,
                    ShareAxis::All | ShareAxis::Rows => c0 == 0,
                }
            };

            slots.push(SubplotSlot {
                rect,
                cell: clamped,
                show_x_ticks,
                show_y_ticks,
                x_link,
                y_link,
                y_axis_thickness: self.y_axis_min_thickness,
            });
        }
        slots
    }

    /// Creates a pre-configured [`egui_plot::Plot`] matching `slot`'s dimensions, link groups,
    /// edge tick visibility, and uniform axis thickness.
    #[must_use]
    pub fn configure_plot<'a>(&self, slot: &SubplotSlot, idx: usize) -> Plot<'a> {
        let mut plot = Plot::new((&self.id_salt, "panel", idx, slot.cell.row, slot.cell.col))
            .width(slot.rect.width().max(24.0))
            .height(slot.rect.height().max(24.0))
            .show_axes([slot.show_x_ticks, slot.show_y_ticks]);

        if slot.show_x_ticks {
            plot = plot.custom_x_axes(vec![
                AxisHints::new_x().min_thickness(self.x_axis_min_thickness),
            ]);
        }
        if slot.show_y_ticks {
            plot = plot.custom_y_axes(vec![
                AxisHints::new_y().min_thickness(slot.y_axis_thickness),
            ]);
        }

        if let Some(x_id) = slot.x_link
            && self.share_y != ShareAxis::None
            && slot.y_link == Some(x_id)
        {
            plot = plot.link_axis(x_id, [true, true]).link_cursor(x_id, [true, true]);
        } else {
            // NOTE: `Plot::link_axis` replaces any previous axis group, so when both X and Y are shared
            // on independent grids use `ShareAxis::All` if single group or combine them only when matching.
            // Prioritize distinct group ids without clobbering: combine `(true, true)` when both X and Y
            // share `All`, otherwise use `link_axis` for the configured axis!
            match (slot.x_link, slot.y_link) {
                (Some(gx), Some(gy)) if self.share_x == ShareAxis::All && self.share_y == ShareAxis::All => {
                    plot = plot.link_axis(gx, [true, true]).link_cursor(gx, [true, true]);
                    let _ = gy;
                }
                (Some(gx), _) => {
                    plot = plot.link_axis(gx, [true, false]).link_cursor(gx, [true, false]);
                }
                (None, Some(gy)) => {
                    plot = plot.link_axis(gy, [false, true]).link_cursor(gy, [false, true]);
                }
                (None, None) => {}
            }
        }

        plot
    }

    /// Renders a custom slice of [`GridCell`]s inside `ui`, skipping cells completely outside `ui.clip_rect()`.
    pub fn show_cells(
        &self,
        ui: &mut Ui,
        cells: &[GridCell],
        mut build_cell: impl FnMut(&mut Ui, usize, &SubplotSlot, Plot<'_>),
    ) -> Vec<SubplotSlot> {
        let mut slots_out = Vec::new();
        let clip = ui.clip_rect();

        ui.vertical(|ui| {
            if let Some(title) = &self.title {
                ui.vertical_centered(|ui| {
                    ui.heading(title);
                });
                ui.add_space(4.0);
            }

            let left_margin = if self.y_label.is_some() { 22.0 } else { 0.0 };
            let bottom_margin = if self.x_label.is_some() { 20.0 } else { 0.0 };
            let avail_w = (ui.available_width() - left_margin).max(120.0);
            let avail_h = (ui.available_height() - bottom_margin).clamp(140.0, 960.0);
            let total_size = vec2(left_margin + avail_w, avail_h + bottom_margin);
            let (outer_rect, _) = ui.allocate_exact_size(total_size, Sense::hover());

            let content_rect = Rect::from_min_max(
                pos2(outer_rect.left() + left_margin, outer_rect.top()),
                pos2(outer_rect.right(), outer_rect.bottom() - bottom_margin),
            );

            if let Some(ylabel) = &self.y_label {
                let font = FontId::proportional(13.0);
                let col = ui.visuals().strong_text_color();
                let galley = ui.painter().layout_no_wrap(ylabel.clone(), font, col);
                let center = pos2(outer_rect.left() + left_margin * 0.5, content_rect.center().y);
                let top_left = center - galley.size() * 0.5;
                let rotated = TextShape::new(top_left, galley, col)
                    .with_angle_and_anchor(-FRAC_PI_2, Align2::CENTER_CENTER);
                ui.painter().add(rotated);
            }

            if let Some(xlabel) = &self.x_label {
                let font = FontId::proportional(13.0);
                let col = ui.visuals().strong_text_color();
                let galley = ui.painter().layout_no_wrap(xlabel.clone(), font, col);
                let pos: Pos2 = pos2(
                    content_rect.center().x - galley.size().x * 0.5,
                    outer_rect.bottom() - bottom_margin + 2.0,
                );
                ui.painter().galley(pos, galley, col);
            }

            let slots = self.compute_layout(content_rect, cells);
            for (idx, slot) in slots.iter().enumerate() {
                if !slot.rect.intersects(clip) {
                    continue;
                }
                let plot = self.configure_plot(slot, idx);
                ui.scope_builder(
                    UiBuilder::new()
                        .max_rect(slot.rect)
                        .id_salt((&self.id_salt, "cell", idx, slot.cell.row, slot.cell.col)),
                    |ui| {
                        build_cell(ui, idx, slot, plot);
                    },
                );
            }
            slots_out = slots;
        });

        slots_out
    }

    /// Convenience wrapper rendering a uniform `rows × cols` grid in row-major order.
    pub fn show_grid(
        &self,
        ui: &mut Ui,
        mut build_cell: impl FnMut(&mut Ui, usize, usize, Plot<'_>),
    ) -> Vec<SubplotSlot> {
        let mut cells = Vec::with_capacity(self.rows * self.cols);
        for r in 0..self.rows {
            for c in 0..self.cols {
                cells.push(GridCell::new(r, c));
            }
        }
        self.show_cells(ui, &cells, |ui, _idx, slot, plot| {
            build_cell(ui, slot.cell.row, slot.cell.col, plot);
        })
    }
}

fn normalize_weights(count: usize, provided: &[f32]) -> Vec<f32> {
    let mut raw: Vec<f32> = (0..count)
        .map(|i| {
            provided
                .get(i)
                .copied()
                .filter(|w| w.is_finite() && *w > 0.0)
                .unwrap_or(1.0)
        })
        .collect();
    let sum: f32 = raw.iter().sum::<f32>().max(1e-6);
    for w in &mut raw {
        *w /= sum;
    }
    raw
}
