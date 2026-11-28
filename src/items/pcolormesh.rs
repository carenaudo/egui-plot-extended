use core::hash::Hash;
use std::ops::RangeInclusive;
use std::sync::Arc;

use egui::{
    Color32, ColorImage, Id, Mesh, Pos2, Rect, Shape, Stroke, TextureHandle, TextureOptions, Ui,
    pos2,
};
use egui_plot::{
    ClosestElem, Cursor, ItemId, LabelFormatterFn, PlotBounds, PlotConfig, PlotGeometry, PlotItem,
    PlotItemBase, PlotPoint, PlotTransform,
};

use crate::color::{ColorNorm, Colorbar, Colormap};
use crate::data::GridBuffer;

/// Shading mode for [`PColorMesh`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum PColorShading {
    /// Constant cell color across each quadrilateral (`rows x cols` cells).
    #[default]
    Flat,
    /// Corner-averaged vertex colors linearly interpolated across each quad.
    Gouraud,
}

#[derive(Clone)]
enum MeshGridGeometry {
    Rectilinear {
        x_edges: Arc<[f64]>,
        y_edges: Arc<[f64]>,
        x_ascending: bool,
        y_ascending: bool,
        bounds: PlotBounds,
    },
    Curvilinear {
        x_corners: GridBuffer,
        y_corners: GridBuffer,
        bounds: PlotBounds,
    },
}

#[derive(Clone, PartialEq)]
struct PColorTexKey {
    generation: u64,
    rows: usize,
    cols: usize,
    colormap: Colormap,
    norm: ColorNorm,
    nan_color: Color32,
    shading: PColorShading,
    vis_bounds_q: [i64; 4],
    out_w: usize,
    out_h: usize,
}

#[derive(Clone)]
struct CachedPColorTex {
    key: PColorTexKey,
    texture: TextureHandle,
}

/// Non-uniform rectilinear or curvilinear quadrilateral scalar mesh (`plt.pcolormesh` / `MATLAB.pcolor`).
///
/// Supports both:
/// - **Rectilinear non-uniform grids** (`x_edges` of length `cols + 1`, `y_edges` of length `rows + 1`)
///   with $O(\log R + \log C)$ viewport culling, chunked `Mesh` quads, and automatic viewport rasterization
///   above `raster_threshold` visible cells so `500×500+` grids pan at 60 fps.
/// - **Curvilinear grids** (`(rows + 1, cols + 1)` 2D corner coordinate matrices) with viewport culling and
///   adaptive stride decimation.
pub struct PColorMesh {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    geometry: MeshGridGeometry,
    grid: GridBuffer,
    corner_values: Option<Arc<[f64]>>,
    colormap: Colormap,
    norm: Option<ColorNorm>,
    nan_color: Color32,
    shading: PColorShading,
    edge_stroke: Option<Stroke>,
    raster_threshold: usize,
    max_raster_side: usize,
}

struct RectilinearGridRef<'a> {
    x_edges: &'a [f64],
    y_edges: &'a [f64],
    x_asc: bool,
    y_asc: bool,
}

impl PColorMesh {
    /// Creates a non-uniform rectilinear [`PColorMesh`].
    ///
    /// Expects `x_edges.len() == grid.cols() + 1` (monotonic) and `y_edges.len() == grid.rows() + 1`
    /// (monotonic). Mismatched or non-monotonic inputs yield an empty mesh.
    #[must_use]
    pub fn rectilinear(
        name: impl Into<String>,
        x_edges: Vec<f64>,
        y_edges: Vec<f64>,
        grid: GridBuffer,
    ) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        let x_ok = x_edges.len() == grid.cols() + 1 && is_strictly_monotonic(&x_edges);
        let y_ok = y_edges.len() == grid.rows() + 1 && is_strictly_monotonic(&y_edges);
        let (x_edges, y_edges, grid) = if x_ok && y_ok && !grid.is_empty() {
            (x_edges, y_edges, grid)
        } else {
            (Vec::new(), Vec::new(), GridBuffer::from_vec(Vec::new(), 0))
        };

        let x_ascending = x_edges.first().zip(x_edges.last()).is_some_and(|(a, b)| b > a);
        let y_ascending = y_edges.first().zip(y_edges.last()).is_some_and(|(a, b)| b > a);
        let bounds = if x_edges.is_empty() || y_edges.is_empty() {
            PlotBounds::NOTHING
        } else {
            let x0 = x_edges[0].min(*x_edges.last().unwrap());
            let x1 = x_edges[0].max(*x_edges.last().unwrap());
            let y0 = y_edges[0].min(*y_edges.last().unwrap());
            let y1 = y_edges[0].max(*y_edges.last().unwrap());
            PlotBounds::from_min_max([x0, y0], [x1, y1])
        };

        Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            geometry: MeshGridGeometry::Rectilinear {
                x_edges: Arc::from(x_edges),
                y_edges: Arc::from(y_edges),
                x_ascending,
                y_ascending,
                bounds,
            },
            grid,
            corner_values: None,
            colormap: Colormap::Viridis,
            norm: None,
            nan_color: Color32::TRANSPARENT,
            shading: PColorShading::Flat,
            edge_stroke: None,
            raster_threshold: 32_768,
            max_raster_side: 768,
        }
    }

    /// Creates a curvilinear [`PColorMesh`] from `(rows + 1) x (cols + 1)` corner coordinate grids.
    #[must_use]
    pub fn curvilinear(
        name: impl Into<String>,
        x_corners: GridBuffer,
        y_corners: GridBuffer,
        grid: GridBuffer,
    ) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        let valid = !grid.is_empty()
            && x_corners.rows() == grid.rows() + 1
            && x_corners.cols() == grid.cols() + 1
            && y_corners.rows() == grid.rows() + 1
            && y_corners.cols() == grid.cols() + 1;

        let (x_corners, y_corners, grid, bounds) = if valid {
            let (Some((xmin, xmax)), Some((ymin, ymax))) =
                (x_corners.min_max(), y_corners.min_max())
            else {
                return Self::rectilinear(name, Vec::new(), Vec::new(), GridBuffer::from_vec(Vec::new(), 0));
            };
            (
                x_corners,
                y_corners,
                grid,
                PlotBounds::from_min_max([xmin, ymin], [xmax, ymax]),
            )
        } else {
            return Self::rectilinear(name, Vec::new(), Vec::new(), GridBuffer::from_vec(Vec::new(), 0));
        };

        Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            geometry: MeshGridGeometry::Curvilinear {
                x_corners,
                y_corners,
                bounds,
            },
            grid,
            corner_values: None,
            colormap: Colormap::Viridis,
            norm: None,
            nan_color: Color32::TRANSPARENT,
            shading: PColorShading::Flat,
            edge_stroke: None,
            raster_threshold: 32_768,
            max_raster_side: 768,
        }
    }

    /// Sets the [`Colormap`].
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

    /// Sets the replacement color for `NaN`/non-finite cells (default transparent).
    #[inline]
    #[must_use]
    pub const fn nan_color(mut self, color: Color32) -> Self {
        self.nan_color = color;
        self
    }

    /// Configures flat vs. Gouraud corner-interpolated shading.
    #[must_use]
    pub fn shading(mut self, shading: PColorShading) -> Self {
        self.shading = shading;
        if shading == PColorShading::Gouraud && self.corner_values.is_none() && !self.grid.is_empty()
        {
            self.corner_values = Some(Arc::from(compute_corner_values(&self.grid)));
        }
        self
    }

    /// Draws optional cell wireframe borders.
    #[inline]
    #[must_use]
    pub const fn edge_stroke(mut self, stroke: Option<Stroke>) -> Self {
        self.edge_stroke = stroke;
        self
    }

    /// Visible-cell count threshold above which rectilinear grids rasterize into a cached viewport texture (default `32_768`).
    #[inline]
    #[must_use]
    pub fn raster_threshold(mut self, cells: usize) -> Self {
        self.raster_threshold = cells.max(256);
        self
    }

    /// Sets an explicit [`ItemId`] for persistent GPU texture caching.
    #[inline]
    #[must_use]
    pub fn id(mut self, id: impl Hash) -> Self {
        self.id = ItemId::new(id);
        self
    }

    /// Builds a matching [`Colorbar`] for this mesh.
    #[must_use]
    pub fn colorbar(&self) -> Colorbar {
        Colorbar::with_norm(self.colormap, self.resolved_norm())
    }

    fn resolved_norm(&self) -> ColorNorm {
        if let Some(norm) = &self.norm {
            return norm.clone();
        }
        match self.grid.min_max() {
            Some((vmin, vmax)) if vmax > vmin => ColorNorm::Linear { vmin, vmax },
            Some((v, _)) => ColorNorm::Linear {
                vmin: v - 0.5,
                vmax: v + 0.5,
            },
            None => ColorNorm::Linear {
                vmin: 0.0,
                vmax: 1.0,
            },
        }
    }

    fn cell_color(&self, val: f64, norm: &ColorNorm, lut: &[Color32]) -> Color32 {
        match norm.normalize(val) {
            Some(t) => lut[(t * 255.0).round() as usize],
            None => self.nan_color,
        }
    }

    fn render_rectilinear_raster(
        &self,
        ui: &Ui,
        transform: &PlotTransform,
        rect_grid: RectilinearGridRef<'_>,
        norm: &ColorNorm,
        shapes: &mut Vec<Shape>,
    ) {
        let RectilinearGridRef {
            x_edges,
            y_edges,
            x_asc,
            y_asc,
        } = rect_grid;
        let gbounds = *transform.bounds();
        let vis_rect = transform
            .rect_from_values(
                &PlotPoint::new(self.bounds().min()[0], self.bounds().min()[1]),
                &PlotPoint::new(self.bounds().max()[0], self.bounds().max()[1]),
            )
            .intersect(ui.clip_rect());

        if vis_rect.width() < 2.0 || vis_rect.height() < 2.0 {
            return;
        }

        let vp0 = transform.value_from_position(vis_rect.left_bottom());
        let vp1 = transform.value_from_position(vis_rect.right_top());
        let vx0 = vp0.x.min(vp1.x);
        let vx1 = vp0.x.max(vp1.x);
        let vy0 = vp0.y.min(vp1.y);
        let vy1 = vp0.y.max(vp1.y);
        if !(vx1 > vx0 && vy1 > vy0) {
            return;
        }

        let ppp = ui.ctx().pixels_per_point().max(1.0);
        let out_w = ((vis_rect.width() * ppp).round() as usize).clamp(16, self.max_raster_side);
        let out_h = ((vis_rect.height() * ppp).round() as usize).clamp(16, self.max_raster_side);

        let scale_q = 1e6_f64 / (gbounds.width().abs().max(1e-12) + gbounds.height().abs().max(1e-12));
        let vis_bounds_q = [
            (vx0 * scale_q).round() as i64,
            (vx1 * scale_q).round() as i64,
            (vy0 * scale_q).round() as i64,
            (vy1 * scale_q).round() as i64,
        ];

        let ctx_id = Id::unique(("egui_plot_ext_pcolormesh", self.id.value()));
        let key = PColorTexKey {
            generation: self.grid.generation(),
            rows: self.grid.rows(),
            cols: self.grid.cols(),
            colormap: self.colormap,
            norm: norm.clone(),
            nan_color: self.nan_color,
            shading: self.shading,
            vis_bounds_q,
            out_w,
            out_h,
        };

        let texture = if let Some(cached) = ui.ctx().data_mut(|d| d.get_temp::<CachedPColorTex>(ctx_id))
            && cached.key == key
        {
            cached.texture
        } else {
            let cols = self.grid.cols();
            let lut = self.colormap.lut(256);

            let mut col_map = Vec::with_capacity(out_w);
            for ix in 0..out_w {
                let t = (ix as f64 + 0.5) / (out_w as f64);
                let x = vx0 + t * (vx1 - vx0);
                col_map.push(locate_edge_bin(x_edges, x_asc, x));
            }

            let mut row_map = Vec::with_capacity(out_h);
            for iy in 0..out_h {
                // `iy == 0` is top of `vis_rect`.
                let screen_y = vis_rect.top() + ((iy as f64 + 0.5) / (out_h as f64)) as f32 * vis_rect.height();
                let y = transform.value_from_position(pos2(vis_rect.center().x, screen_y)).y;
                row_map.push(locate_edge_bin(y_edges, y_asc, y));
            }

            let mut rgba = vec![0u8; out_w * out_h * 4];
            let values = self.grid.values();
            for (iy, maybe_r) in row_map.iter().enumerate() {
                let Some(r) = *maybe_r else {
                    continue;
                };
                let row_slice = &values[r * cols..(r + 1) * cols];
                for (ix, maybe_c) in col_map.iter().enumerate() {
                    let color = match *maybe_c {
                        Some(c) => self.cell_color(row_slice[c], norm, &lut),
                        None => Color32::TRANSPARENT,
                    };
                    let dst = (iy * out_w + ix) * 4;
                    rgba[dst..dst + 4].copy_from_slice(&color.to_array());
                }
            }

            let image = ColorImage::from_rgba_unmultiplied([out_w, out_h], &rgba);
            let prev = ui.ctx().data_mut(|d| d.get_temp::<CachedPColorTex>(ctx_id));
            let tex = if let Some(mut old) = prev {
                old.texture.set(image, TextureOptions::NEAREST);
                old.texture
            } else {
                ui.ctx().load_texture(
                    format!("pcolormesh-{}", self.id.value()),
                    image,
                    TextureOptions::NEAREST,
                )
            };
            ui.ctx().data_mut(|d| {
                d.insert_temp(
                    ctx_id,
                    CachedPColorTex {
                        key,
                        texture: tex.clone(),
                    },
                );
            });
            tex
        };

        let mut mesh = Mesh::with_texture(texture.id());
        mesh.add_rect_with_uv(
            vis_rect,
            Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
            Color32::WHITE,
        );
        shapes.push(Shape::mesh(mesh));
    }
}

impl PlotItem for PColorMesh {
    fn shapes(&self, ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        if self.grid.is_empty() {
            return;
        }
        let norm = self.resolved_norm();
        let lut = self.colormap.lut(256);
        let bounds = self.bounds();
        let full_screen = transform.rect_from_values(
            &PlotPoint::new(bounds.min()[0], bounds.min()[1]),
            &PlotPoint::new(bounds.max()[0], bounds.max()[1]),
        );
        if !ui.clip_rect().intersects(full_screen) {
            return;
        }

        let vis = full_screen.intersect(ui.clip_rect());
        let vp0 = transform.value_from_position(vis.left_bottom());
        let vp1 = transform.value_from_position(vis.right_top());
        let vx0 = vp0.x.min(vp1.x);
        let vx1 = vp0.x.max(vp1.x);
        let vy0 = vp0.y.min(vp1.y);
        let vy1 = vp0.y.max(vp1.y);

        match &self.geometry {
            MeshGridGeometry::Rectilinear {
                x_edges,
                y_edges,
                x_ascending,
                y_ascending,
                ..
            } => {
                let (c0, c1) = visible_edge_range(x_edges, *x_ascending, vx0, vx1);
                let (r0, r1) = visible_edge_range(y_edges, *y_ascending, vy0, vy1);
                if c0 >= c1 || r0 >= r1 {
                    return;
                }
                let vis_cells = (r1 - r0) * (c1 - c0);
                if vis_cells > self.raster_threshold && self.edge_stroke.is_none() {
                    self.render_rectilinear_raster(
                        ui,
                        transform,
                        RectilinearGridRef {
                            x_edges,
                            y_edges,
                            x_asc: *x_ascending,
                            y_asc: *y_ascending,
                        },
                        &norm,
                        shapes,
                    );
                    return;
                }

                let cols = self.grid.cols();
                let values = self.grid.values();
                let c_stride = ((c1 - c0).max(1) / 512).max(1);
                let r_stride = ((r1 - r0).max(1) / 512).max(1);

                let mut mesh = Mesh::default();
                let mut quad_count = 0usize;

                let mut r = r0;
                while r < r1 {
                    let r_next = (r + r_stride).min(r1);
                    let y_a = y_edges[r];
                    let y_b = y_edges[r_next];
                    let mut c = c0;
                    while c < c1 {
                        let c_next = (c + c_stride).min(c1);
                        let x_a = x_edges[c];
                        let x_b = x_edges[c_next];
                        let p00 = transform.position_from_point(&PlotPoint::new(x_a, y_a));
                        let p10 = transform.position_from_point(&PlotPoint::new(x_b, y_a));
                        let p11 = transform.position_from_point(&PlotPoint::new(x_b, y_b));
                        let p01 = transform.position_from_point(&PlotPoint::new(x_a, y_b));

                        match (self.shading, &self.corner_values) {
                            (PColorShading::Gouraud, Some(corners)) if r_stride == 1 && c_stride == 1 => {
                                let cell_val = values[r * cols + c];
                                if !cell_val.is_finite() && self.nan_color == Color32::TRANSPARENT {
                                    c = c_next;
                                    continue;
                                }
                                let cc = cols + 1;
                                let col00 = self.cell_color(corners[r * cc + c], &norm, &lut);
                                let col10 = self.cell_color(corners[r * cc + c + 1], &norm, &lut);
                                let col11 = self.cell_color(corners[(r + 1) * cc + c + 1], &norm, &lut);
                                let col01 = self.cell_color(corners[(r + 1) * cc + c], &norm, &lut);
                                push_gouraud_quad(&mut mesh, p00, p10, p11, p01, col00, col10, col11, col01);
                                quad_count += 1;
                            }
                            _ => {
                                let col = self.cell_color(values[r * cols + c], &norm, &lut);
                                if col != Color32::TRANSPARENT {
                                    push_flat_quad(&mut mesh, p00, p10, p11, p01, col);
                                    quad_count += 1;
                                }
                            }
                        }

                        if quad_count >= 16_000 {
                            shapes.push(Shape::mesh(core::mem::take(&mut mesh)));
                            quad_count = 0;
                        }
                        c = c_next;
                    }
                    r = r_next;
                }
                if !mesh.vertices.is_empty() {
                    shapes.push(Shape::mesh(mesh));
                }

                if let Some(stroke) = self.edge_stroke {
                    for c in c0..=c1 {
                        let p0 = transform.position_from_point(&PlotPoint::new(x_edges[c], y_edges[r0]));
                        let p1 = transform.position_from_point(&PlotPoint::new(x_edges[c], y_edges[r1]));
                        shapes.push(Shape::line_segment([p0, p1], stroke));
                    }
                    for r in r0..=r1 {
                        let p0 = transform.position_from_point(&PlotPoint::new(x_edges[c0], y_edges[r]));
                        let p1 = transform.position_from_point(&PlotPoint::new(x_edges[c1], y_edges[r]));
                        shapes.push(Shape::line_segment([p0, p1], stroke));
                    }
                }
            }
            MeshGridGeometry::Curvilinear {
                x_corners,
                y_corners,
                ..
            } => {
                let rows = self.grid.rows();
                let cols = self.grid.cols();
                let total = rows * cols;
                let stride = if total > self.raster_threshold {
                    ((total as f64 / self.raster_threshold as f64).sqrt().ceil() as usize).max(1)
                } else {
                    1
                };
                let xc = x_corners.values();
                let yc = y_corners.values();
                let cc = cols + 1;
                let values = self.grid.values();

                let mut mesh = Mesh::default();
                let mut quad_count = 0usize;
                let mut r = 0usize;
                while r < rows {
                    let r_next = (r + stride).min(rows);
                    let mut c = 0usize;
                    while c < cols {
                        let c_next = (c + stride).min(cols);
                        let i00 = r * cc + c;
                        let i10 = r * cc + c_next;
                        let i11 = r_next * cc + c_next;
                        let i01 = r_next * cc + c;
                        let cell_min_x = xc[i00].min(xc[i10]).min(xc[i11]).min(xc[i01]);
                        let cell_max_x = xc[i00].max(xc[i10]).max(xc[i11]).max(xc[i01]);
                        let cell_min_y = yc[i00].min(yc[i10]).min(yc[i11]).min(yc[i01]);
                        let cell_max_y = yc[i00].max(yc[i10]).max(yc[i11]).max(yc[i01]);
                        if cell_max_x < vx0 || cell_min_x > vx1 || cell_max_y < vy0 || cell_min_y > vy1 {
                            c = c_next;
                            continue;
                        }

                        let p00 = transform.position_from_point(&PlotPoint::new(xc[i00], yc[i00]));
                        let p10 = transform.position_from_point(&PlotPoint::new(xc[i10], yc[i10]));
                        let p11 = transform.position_from_point(&PlotPoint::new(xc[i11], yc[i11]));
                        let p01 = transform.position_from_point(&PlotPoint::new(xc[i01], yc[i01]));

                        match (self.shading, &self.corner_values) {
                            (PColorShading::Gouraud, Some(corners)) if stride == 1 => {
                                let col00 = self.cell_color(corners[i00], &norm, &lut);
                                let col10 = self.cell_color(corners[i10], &norm, &lut);
                                let col11 = self.cell_color(corners[i11], &norm, &lut);
                                let col01 = self.cell_color(corners[i01], &norm, &lut);
                                push_gouraud_quad(&mut mesh, p00, p10, p11, p01, col00, col10, col11, col01);
                                quad_count += 1;
                            }
                            _ => {
                                let col = self.cell_color(values[r * cols + c], &norm, &lut);
                                if col != Color32::TRANSPARENT {
                                    push_flat_quad(&mut mesh, p00, p10, p11, p01, col);
                                    quad_count += 1;
                                }
                            }
                        }

                        if let Some(stroke) = self.edge_stroke {
                            shapes.push(Shape::closed_line(vec![p00, p10, p11, p01], stroke));
                        }
                        if quad_count >= 16_000 {
                            shapes.push(Shape::mesh(core::mem::take(&mut mesh)));
                            quad_count = 0;
                        }
                        c = c_next;
                    }
                    r = r_next;
                }
                if !mesh.vertices.is_empty() {
                    shapes.push(Shape::mesh(mesh));
                }
            }
        }
    }

    fn initialize(&mut self, _x_range: RangeInclusive<f64>) {}

    fn color(&self) -> Color32 {
        self.colormap.sample(0.5)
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
        match &self.geometry {
            MeshGridGeometry::Rectilinear { bounds, .. }
            | MeshGridGeometry::Curvilinear { bounds, .. } => *bounds,
        }
    }

    fn find_closest(&self, point: Pos2, transform: &PlotTransform) -> Option<ClosestElem> {
        if self.grid.is_empty() {
            return None;
        }
        let val = transform.value_from_position(point);
        match &self.geometry {
            MeshGridGeometry::Rectilinear {
                x_edges,
                y_edges,
                x_ascending,
                y_ascending,
                ..
            } => {
                let c = locate_edge_bin(x_edges, *x_ascending, val.x)?;
                let r = locate_edge_bin(y_edges, *y_ascending, val.y)?;
                Some(ClosestElem {
                    index: r * self.grid.cols() + c,
                    dist_sq: 0.0,
                })
            }
            MeshGridGeometry::Curvilinear {
                x_corners,
                y_corners,
                ..
            } => {
                let rows = self.grid.rows();
                let cols = self.grid.cols();
                let xc = x_corners.values();
                let yc = y_corners.values();
                let cc = cols + 1;
                let mut best: Option<ClosestElem> = None;
                let mut best_d = f64::INFINITY;
                for r in 0..rows {
                    for c in 0..cols {
                        let cx = 0.25 * (xc[r * cc + c] + xc[r * cc + c + 1] + xc[(r + 1) * cc + c + 1] + xc[(r + 1) * cc + c]);
                        let cy = 0.25 * (yc[r * cc + c] + yc[r * cc + c + 1] + yc[(r + 1) * cc + c + 1] + yc[(r + 1) * cc + c]);
                        let dx = cx - val.x;
                        let dy = cy - val.y;
                        let d = dx * dx + dy * dy;
                        if d < best_d {
                            best_d = d;
                            best = Some(ClosestElem {
                                index: r * cols + c,
                                dist_sq: d as f32,
                            });
                        }
                    }
                }
                best
            }
        }
    }

    fn on_hover(
        &self,
        _plot_area_response: &egui::Response,
        elem: ClosestElem,
        _shapes: &mut Vec<Shape>,
        _cursors: &mut Vec<Cursor>,
        _plot: &PlotConfig<'_>,
        _label_formatter: Option<&LabelFormatterFn<'_>>,
    ) {
        let _ = elem;
    }

    fn base(&self) -> &PlotItemBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut PlotItemBase {
        &mut self.base
    }
}

fn is_strictly_monotonic(edges: &[f64]) -> bool {
    if edges.len() < 2 || edges.iter().any(|v| !v.is_finite()) {
        return false;
    }
    edges.windows(2).all(|w| w[1] > w[0]) || edges.windows(2).all(|w| w[1] < w[0])
}

fn locate_edge_bin(edges: &[f64], ascending: bool, x: f64) -> Option<usize> {
    if edges.len() < 2 || !x.is_finite() {
        return None;
    }
    let last = edges.len() - 1;
    if ascending {
        if x < edges[0] || x > edges[last] {
            return None;
        }
        let idx = edges.partition_point(|&e| e <= x).saturating_sub(1);
        Some(idx.min(last - 1))
    } else {
        if x > edges[0] || x < edges[last] {
            return None;
        }
        let idx = edges.partition_point(|&e| e >= x).saturating_sub(1);
        Some(idx.min(last - 1))
    }
}

fn visible_edge_range(edges: &[f64], ascending: bool, lo: f64, hi: f64) -> (usize, usize) {
    let n_cells = edges.len().saturating_sub(1);
    if n_cells == 0 {
        return (0, 0);
    }
    if ascending {
        let i0 = edges.partition_point(|&e| e <= lo).saturating_sub(1).min(n_cells);
        let i1 = edges.partition_point(|&e| e < hi).clamp(i0, n_cells);
        (i0, i1)
    } else {
        let i0 = edges.partition_point(|&e| e >= hi).saturating_sub(1).min(n_cells);
        let i1 = edges.partition_point(|&e| e > lo).clamp(i0, n_cells);
        (i0, i1)
    }
}

fn compute_corner_values(grid: &GridBuffer) -> Vec<f64> {
    let rows = grid.rows();
    let cols = grid.cols();
    let values = grid.values();
    let mut out = vec![f64::NAN; (rows + 1) * (cols + 1)];
    for cr in 0..=rows {
        for cc in 0..=cols {
            let mut sum = 0.0;
            let mut count = 0usize;
            for r in [cr.checked_sub(1), (cr < rows).then_some(cr)]
                .into_iter()
                .flatten()
            {
                for c in [cc.checked_sub(1), (cc < cols).then_some(cc)]
                    .into_iter()
                    .flatten()
                {
                    let v = values[r * cols + c];
                    if v.is_finite() {
                        sum += v;
                        count += 1;
                    }
                }
            }
            if count > 0 {
                out[cr * (cols + 1) + cc] = sum / count as f64;
            }
        }
    }
    out
}

fn push_flat_quad(mesh: &mut Mesh, p00: Pos2, p10: Pos2, p11: Pos2, p01: Pos2, color: Color32) {
    let base = mesh.vertices.len() as u32;
    mesh.colored_vertex(p00, color);
    mesh.colored_vertex(p10, color);
    mesh.colored_vertex(p11, color);
    mesh.colored_vertex(p01, color);
    mesh.add_triangle(base, base + 1, base + 2);
    mesh.add_triangle(base, base + 2, base + 3);
}

#[allow(clippy::too_many_arguments)]
fn push_gouraud_quad(
    mesh: &mut Mesh,
    p00: Pos2,
    p10: Pos2,
    p11: Pos2,
    p01: Pos2,
    c00: Color32,
    c10: Color32,
    c11: Color32,
    c01: Color32,
) {
    let base = mesh.vertices.len() as u32;
    mesh.colored_vertex(p00, c00);
    mesh.colored_vertex(p10, c10);
    mesh.colored_vertex(p11, c11);
    mesh.colored_vertex(p01, c01);
    mesh.add_triangle(base, base + 1, base + 2);
    mesh.add_triangle(base, base + 2, base + 3);
}
