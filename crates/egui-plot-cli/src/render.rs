//! Conversion from [`FigureSpec`] to interactive `egui` widgets and headless SVG/PNG files.

use std::fs;
use std::path::Path;
use std::sync::Arc;

use egui::Color32;
use egui_plot_ext::egui_plot::{Bar, BarChart, Legend, Plot, PlotBounds, PlotUi};
use egui_plot_ext::plot3d::Camera3D;
use egui_plot_ext::prelude::*;

use crate::spec::{
    FigureSpec, LayoutSpec, PanelSpec, Plot2dSpec, Plot3dSpec, SeriesSpec,
};

/// Resolves a CLI theme name or alias to a [`PlotTheme`].
pub fn parse_theme(name: &str) -> Result<PlotTheme, String> {
    PlotThemePreset::from_name(name)
        .map(PlotTheme::from_preset)
        .ok_or_else(|| {
            format!(
                "unknown theme {name:?} (expected publication-light, classic-matlab, seaborn-darkgrid, seaborn-whitegrid, or dark-ide)"
            )
        })
}

/// Resolves a CLI colormap name to a [`Colormap`].
pub fn parse_colormap(name: &str) -> Result<Colormap, String> {
    match name.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "viridis" => Ok(Colormap::Viridis),
        "plasma" => Ok(Colormap::Plasma),
        "inferno" => Ok(Colormap::Inferno),
        "magma" => Ok(Colormap::Magma),
        "cividis" => Ok(Colormap::Cividis),
        "turbo" => Ok(Colormap::Turbo),
        "coolwarm" => Ok(Colormap::Coolwarm),
        "rdbu" | "red_blue" => Ok(Colormap::RdBu),
        "grayscale" | "gray" | "grey" => Ok(Colormap::Grayscale),
        other => Err(format!(
            "unknown colormap {other:?} (expected viridis, plasma, inferno, magma, cividis, turbo, coolwarm, rdbu, or grayscale)"
        )),
    }
}

/// Resolves a CLI 3D shading mode name.
pub fn parse_shading(name: &str) -> Result<ShadingMode, String> {
    match name.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "lit" => Ok(ShadingMode::Lit),
        "flat" => Ok(ShadingMode::Flat),
        "wireframe" => Ok(ShadingMode::Wireframe),
        "surfc" | "surface_with_contours" => Ok(ShadingMode::SurfaceWithContours),
        other => Err(format!(
            "unknown shading mode {other:?} (expected lit, flat, wireframe, or surfc)"
        )),
    }
}

/// Renders an entire [`FigureSpec`] (single panel or subplot grid) into `ui`.
pub fn render_figure_ui(
    ui: &mut egui::Ui,
    spec: &FigureSpec,
    camera_3d: Option<&mut Camera3D>,
) {
    let theme = parse_theme(&spec.theme).unwrap_or_else(|_| PlotTheme::publication_light());
    if spec.panels.is_empty() {
        ui.centered_and_justified(|ui| {
            ui.label("Empty figure specification (no panels configured).");
        });
        return;
    }

    if spec.panels.len() == 1 && spec.layout.is_none() {
        if let Some(title) = &spec.title {
            centered_title_strip(ui, title, theme.title_font_size, theme.text_color);
        }
        match &spec.panels[0] {
            PanelSpec::Panel2D(p2) => {
                render_2d_panel(ui, "eplot_panel_0", p2, &theme, None);
            }
            PanelSpec::Panel3D(p3) => {
                render_3d_panel(ui, "eplot_panel3d_0", p3, &theme, camera_3d);
            }
        }
        return;
    }

    let layout = spec.layout.clone().unwrap_or_else(|| LayoutSpec {
        rows: spec.panels.len().div_ceil(2).max(1),
        cols: if spec.panels.len() == 1 { 1 } else { 2 },
    });

    let mut subs = Subplots::new("eplot_subplots", layout.rows, layout.cols);
    if let Some(title) = &spec.title {
        subs = subs.title(title.clone());
    }
    subs.show_grid(ui, |ui, r, c, cell_plot| {
        let idx = r * layout.cols + c;
        let Some(panel) = spec.panels.get(idx) else {
            return;
        };
        match panel {
            PanelSpec::Panel2D(p2) => {
                render_2d_panel(
                    ui,
                    format!("eplot_sub_{idx}"),
                    p2,
                    &theme,
                    Some(cell_plot),
                );
            }
            PanelSpec::Panel3D(p3) => {
                render_3d_panel(ui, format!("eplot_sub3d_{idx}"), p3, &theme, None);
            }
        }
    });
}

fn centered_title_strip(ui: &mut egui::Ui, text: &str, size: f32, color: Color32) {
    let w = ui.available_width().max(60.0);
    let h = (size + 8.0).max(20.0);
    ui.allocate_ui_with_layout(
        egui::vec2(w, h),
        egui::Layout::centered_and_justified(egui::Direction::LeftToRight),
        |ui| {
            ui.label(egui::RichText::new(text).strong().size(size).color(color));
        },
    );
}

fn render_2d_panel(
    ui: &mut egui::Ui,
    id: impl Into<String>,
    panel: &Plot2dSpec,
    theme: &PlotTheme,
    base_plot: Option<Plot<'_>>,
) {
    let id_str = id.into();
    let colorbar = infer_colorbar(panel);
    let has_colorbar = colorbar.is_some();
    let has_title = panel.title.is_some();
    if let Some(title) = &panel.title {
        centered_title_strip(ui, title, theme.title_font_size, theme.text_color);
    }
    let rem = ui.available_size();

    let mut plot_ext = PlotExt::new(id_str).theme(theme.clone());
    if let Some(xl) = &panel.xlabel {
        plot_ext = plot_ext.x_label(xl.clone());
    }
    if let Some(yl) = &panel.ylabel {
        plot_ext = plot_ext.y_label(yl.clone());
    }
    if panel.log_x {
        plot_ext = plot_ext.x_scale(AxisScale::Log { base: 10.0 });
    }
    if panel.log_y {
        plot_ext = plot_ext.y_scale(AxisScale::Log { base: 10.0 });
    }
    if let Some(mut cb) = colorbar {
        if let Some(title) = &panel.colorbar_title {
            cb = cb.title(title.clone());
        }
        plot_ext = plot_ext.colorbar(cb, ColorbarOrientation::Vertical);
    }

    let has_labels = panel.series.iter().any(|s| match s {
        SeriesSpec::Line { label, .. }
        | SeriesSpec::Scatter { label, .. }
        | SeriesSpec::Histogram { label, .. }
        | SeriesSpec::BoxPlot { label, .. }
        | SeriesSpec::Violin { label, .. }
        | SeriesSpec::Raincloud { label, .. } => !label.is_empty(),
        SeriesSpec::Bar { series, .. } => series.iter().any(|b| !b.name.is_empty()),
        SeriesSpec::Heatmap { .. } | SeriesSpec::Contour { .. } => false,
    });
    let show_legend = panel.legend && has_labels;
    let show_grid = panel.grid;
    let xlim = panel.xlim;
    let ylim = panel.ylim;
    let custom_x_ticks = infer_x_ticks(panel);

    let mut plot_ext = plot_ext.configure(|mut p| {
        if let Some(base) = base_plot {
            p = base;
            if has_title {
                let cb_w = if has_colorbar { 80.0 } else { 0.0 };
                p = p
                    .width((rem.x - cb_w).max(40.0))
                    .height(rem.y.max(40.0));
            }
        }
        if show_legend {
            p = p.legend(Legend::default());
        }
        p = p.show_grid(show_grid);
        if let Some([x0, x1]) = xlim {
            p = p.default_x_bounds(x0, x1);
        }
        if let Some([y0, y1]) = ylim {
            p = p.default_y_bounds(y0, y1);
        }
        if !custom_x_ticks.is_empty() {
            let ticks = custom_x_ticks.clone();
            p = p.x_axis_formatter(move |mark, _range| {
                let idx = mark.value.round();
                if (mark.value - idx).abs() < 1e-4 && idx >= 0.0 && (idx as usize) < ticks.len() {
                    ticks[idx as usize].clone()
                } else {
                    String::new()
                }
            });
        }
        p
    });

    // Apply PlotExt wrapper only when configure doesn't overwrite custom scales inside PlotExt::show.
    let _ = &mut plot_ext;
    plot_ext.show(ui, |plot_ui| {
        if !custom_x_ticks.is_empty() && xlim.is_none() {
            let n = custom_x_ticks.len() as f64;
            let bounds = PlotBounds::from_min_max([-0.7, 0.0], [n - 0.3, 1.0]);
            let cur = plot_ui.plot_bounds();
            if cur.is_valid() {
                plot_ui.set_plot_bounds(PlotBounds::from_min_max(
                    [bounds.min()[0], cur.min()[1]],
                    [bounds.max()[0], cur.max()[1]],
                ));
            }
        }
        for (idx, series) in panel.series.iter().enumerate() {
            add_series_to_plot(plot_ui, series, theme, idx);
        }
    });
}

fn add_series_to_plot(
    plot_ui: &mut PlotUi<'_>,
    series: &SeriesSpec,
    theme: &PlotTheme,
    idx: usize,
) {
    let base_col = theme.color(idx);
    match series {
        SeriesSpec::Line {
            label,
            x,
            y,
            width,
            step,
            fill_to_zero,
            markers,
            ..
        } => {
            if x.is_empty() || y.is_empty() {
                return;
            }
            if *fill_to_zero {
                let zeros = vec![0.0; x.len().min(y.len())];
                let [r, g, b, _] = base_col.to_srgba_unmultiplied();
                let area = FilledAreaExt::from_vecs(
                    format!("{label}_fill"),
                    x.clone(),
                    zeros,
                    y.clone(),
                )
                .fill_color(Color32::from_rgba_unmultiplied(r, g, b, 58));
                plot_ui.filled_area_ext(area);
            }
            if *step {
                let st = StepLine::new(
                    label.clone(),
                    SeriesBuffer::from_vecs(x.clone(), y.clone()),
                )
                .color(base_col);
                plot_ui.step_line(st);
            } else {
                let line = LineExt::from_vecs(label.clone(), x.clone(), y.clone())
                    .color(base_col)
                    .width(*width);
                plot_ui.line_ext(line);
            }
            if *markers && x.len() <= 2_500 {
                let pts = PointsExt::from_vecs(format!("{label}_pts"), x.clone(), y.clone())
                    .color(base_col)
                    .radius(width.max(2.5));
                plot_ui.points_ext(pts);
            }
        }
        SeriesSpec::Scatter {
            label,
            x,
            y,
            radius,
            color_values,
            sizes,
            colormap,
            density,
            reg_degree,
            ..
        } => {
            if x.is_empty() || y.is_empty() {
                return;
            }
            let cmap = parse_colormap(colormap).unwrap_or(Colormap::Viridis);
            if *density {
                let ds =
                    DensityScatter::new(label.clone(), SeriesBuffer::from_vecs(x.clone(), y.clone()));
                plot_ui.density_scatter(ds);
            } else {
                let mut pts = PointsExt::from_vecs(label.clone(), x.clone(), y.clone())
                    .radius(*radius);
                if let Some(cv) = color_values {
                    if let Some((vmin, vmax)) = finite_min_max(cv) {
                        let norm = ColorNorm::Linear {
                            vmin,
                            vmax: if (vmax - vmin).abs() <= 1e-12 {
                                vmin + 1.0
                            } else {
                                vmax
                            },
                        };
                        pts = pts.color_values(cv, cmap, &norm);
                    }
                } else {
                    let [r, g, b, _] = base_col.to_srgba_unmultiplied();
                    pts = pts.color(Color32::from_rgba_unmultiplied(r, g, b, 200));
                }
                if let Some(sz) = sizes {
                    pts = pts.size_values(sz, 2.0, 9.0);
                }
                plot_ui.points_ext(pts);
            }
            if let Some(deg) = *reg_degree {
                let method = if deg <= 1 {
                    RegMethod::Ols
                } else {
                    RegMethod::Polynomial(deg.min(8))
                };
                let reg_col = theme.color(idx + 1);
                let reg = RegPlot::new(
                    format!("{label} fit"),
                    Arc::from(x.clone()),
                    Arc::from(y.clone()),
                )
                .method(method)
                .show_scatter(false)
                .color(reg_col);
                plot_ui.reg_plot(reg);
            }
        }
        SeriesSpec::Histogram {
            label,
            values,
            bins,
            norm,
            kde,
            rug,
            ..
        } => {
            if values.is_empty() {
                return;
            }
            let vals: Arc<[f64]> = Arc::from(values.clone());
            let mut hnorm = match norm.trim().to_ascii_lowercase().as_str() {
                "density" => HistNorm::Density,
                "probability" | "prob" => HistNorm::Probability,
                "percent" => HistNorm::Percent,
                _ => HistNorm::Count,
            };
            if *kde {
                hnorm = HistNorm::Density;
            }
            let rule = bins
                .filter(|&b| b >= 1)
                .map_or(BinRule::Auto, BinRule::FixedCount);
            let hist = Histogram::new(label.clone(), Arc::clone(&vals))
                .bin_rule(rule)
                .norm(hnorm);
            plot_ui.histogram(hist);
            if *kde {
                let k = KdePlot::new(format!("{label} KDE"), Arc::clone(&vals))
                    .color(theme.color(idx + 1));
                plot_ui.kde_plot(k);
            }
            if *rug {
                let r = RugPlot::new(format!("{label} rug"), vals).color(base_col);
                plot_ui.rug_plot(r);
            }
        }
        SeriesSpec::BoxPlot { label, groups } => {
            let mut bp = BoxPlotExt::new(label.clone());
            for (gi, g) in groups.iter().enumerate() {
                bp = bp.group_colored(gi as f64, Arc::from(g.values.clone()), theme.color(gi));
            }
            plot_ui.box_plot_ext(bp);
        }
        SeriesSpec::Violin { label, groups } => {
            let mut vp = ViolinPlot::new(label.clone());
            for (gi, g) in groups.iter().enumerate() {
                vp = vp.group(gi as f64, Arc::from(g.values.clone()), theme.color(gi));
            }
            plot_ui.violin_plot(vp);
        }
        SeriesSpec::Raincloud { label, groups } => {
            let mut rc = RaincloudPlot::new(label.clone());
            for (gi, g) in groups.iter().enumerate() {
                rc = rc.group(gi as f64, Arc::from(g.values.clone()), theme.color(gi));
            }
            plot_ui.raincloud_plot(rc);
        }
        SeriesSpec::Bar {
            series: bar_series,
            stacked,
            ..
        } => {
            if *stacked {
                let n_cats = bar_series.iter().map(|s| s.values.len()).max().unwrap_or(0);
                let mut bottoms = vec![0.0_f64; n_cats];
                for (si, s) in bar_series.iter().enumerate() {
                    let bars: Vec<Bar> = s
                        .values
                        .iter()
                        .enumerate()
                        .map(|(ci, &v)| {
                            let b = Bar::new(ci as f64, v).base_offset(bottoms[ci]).width(0.68);
                            if v.is_finite() {
                                bottoms[ci] += v;
                            }
                            b
                        })
                        .collect();
                    plot_ui.bar_chart(BarChart::new(s.name.clone(), bars).color(theme.color(si)));
                }
            } else {
                let mut chart = BarChartExt::new().error(BarError::None);
                for (si, s) in bar_series.iter().enumerate() {
                    let groups = s
                        .values
                        .iter()
                        .enumerate()
                        .map(|(ci, &v)| (ci as f64, Arc::from(vec![v])))
                        .collect();
                    chart = chart.series(s.name.clone(), theme.color(si), groups);
                }
                plot_ui.bar_chart_ext(chart);
            }
        }
        SeriesSpec::Heatmap {
            label,
            x,
            y,
            z,
            cols,
            colormap,
            annot,
            ..
        } => {
            let cols = (*cols).max(1);
            let rows = z.len() / cols;
            if rows == 0 || cols == 0 {
                return;
            }
            let x0 = x.first().copied().unwrap_or(0.0);
            let x1 = x.last().copied().unwrap_or(cols as f64);
            let y0 = y.first().copied().unwrap_or(0.0);
            let y1 = y.last().copied().unwrap_or(rows as f64);
            let mut hm = HeatmapExt::new(label.clone(), GridBuffer::from_vec(z.clone(), cols))
                .extent(x0, x1, y0, y1)
                .colormap(parse_colormap(colormap).unwrap_or(Colormap::Viridis));
            if *annot && rows * cols <= 100 {
                hm = hm.annotations(AnnotMode::Auto {
                    min_tile_px: egui::vec2(18.0, 18.0),
                });
            }
            plot_ui.heatmap_ext(hm);
        }
        SeriesSpec::Contour {
            label,
            x,
            y,
            z,
            cols,
            levels,
            filled,
            clabel,
            colormap,
            ..
        } => {
            let cols = (*cols).max(1);
            let rows = z.len() / cols;
            if rows < 2 || cols < 2 {
                return;
            }
            let xs = if x.len() == cols {
                x.clone()
            } else {
                (0..cols).map(|i| i as f64).collect()
            };
            let ys = if y.len() == rows {
                y.clone()
            } else {
                (0..rows).map(|i| i as f64).collect()
            };
            let grid = GridBuffer::from_vec(z.clone(), cols);
            let cmap = parse_colormap(colormap).unwrap_or(Colormap::Viridis);
            if *filled {
                let mut cf = ContourF::new(
                    label.clone(),
                    xs,
                    ys,
                    grid,
                    ContourLevels::Count((*levels).max(2)),
                )
                .extend(ContourExtend::Both)
                .colormap(cmap);
                if *clabel {
                    cf = cf.line_overlay(true, Some(ClabelConfig::default()));
                }
                plot_ui.contourf(cf);
            } else {
                let mut c = Contour::new(
                    label.clone(),
                    &xs,
                    &ys,
                    &grid,
                    ContourLevels::Count((*levels).max(2)),
                )
                .colormap(cmap);
                if *clabel {
                    c = c.clabels(ClabelConfig::default());
                }
                plot_ui.contour(c);
            }
        }
    }
}

fn build_plot3d(id: &str, panel: &Plot3dSpec, theme: &PlotTheme) -> Plot3D {
    let cmap = parse_colormap(&panel.colormap).unwrap_or(Colormap::Plasma);
    let shading = parse_shading(&panel.shading).unwrap_or(ShadingMode::Lit);
    let cam = Camera3D::default()
        .yaw(panel.yaw)
        .pitch(panel.pitch)
        .zoom(panel.zoom)
        .projection(if panel.perspective {
            Projection3D::Perspective { fov_y_deg: 42.0 }
        } else {
            Projection3D::Orthographic
        });

    let mut plot = Plot3D::new(id)
        .theme(theme.clone())
        .camera(cam)
        .xlabel(panel.xlabel.clone())
        .ylabel(panel.ylabel.clone())
        .zlabel(panel.zlabel.clone());
    if let Some(t) = &panel.title {
        plot = plot.title(t.clone());
    }
    #[cfg(feature = "wgpu")]
    if panel.use_wgpu {
        plot = plot.backend(RenderBackend3D::WgpuAuto);
    }

    if let Some(surf) = &panel.surface
        && surf.cols >= 2
        && surf.z.len() >= surf.cols * 2
    {
        let grid = GridBuffer::from_vec(surf.z.clone(), surf.cols);
        let xs = if surf.x.len() == grid.cols() {
            surf.x.clone()
        } else {
            (0..grid.cols()).map(|i| i as f64).collect()
        };
        let ys = if surf.y.len() == grid.rows() {
            surf.y.clone()
        } else {
            (0..grid.rows()).map(|i| i as f64).collect()
        };
        plot = plot.surface(
            SurfaceExt::new(xs, ys, grid)
                .colormap(cmap)
                .shading(shading)
                .wireframe_overlay(panel.wireframe_overlay),
        );
    }

    if let Some(sc) = &panel.scatter
        && !sc.x.is_empty()
    {
        let mut s = Scatter3D::from_vecs("scatter3d", sc.x.clone(), sc.y.clone(), sc.z.clone())
            .colormap(cmap)
            .radius(sc.radius);
        if let Some(cv) = &sc.color_values {
            s = s.values(cv.clone());
        }
        plot = plot.scatter(s);
    }

    if let Some(ln) = &panel.line
        && !ln.x.is_empty()
    {
        let l = Line3D::from_vecs(ln.label.clone(), ln.x.clone(), ln.y.clone(), ln.z.clone())
            .width(ln.width)
            .color(theme.color(0));
        plot = plot.line(l);
    }

    plot
}

fn render_3d_panel(
    ui: &mut egui::Ui,
    id: impl Into<String>,
    panel: &Plot3dSpec,
    theme: &PlotTheme,
    camera_override: Option<&mut Camera3D>,
) {
    let id_s = id.into();
    let plot = build_plot3d(&id_s, panel, theme);
    if let Some(cam) = camera_override {
        plot.show_with_camera(ui, cam);
    } else {
        plot.show(ui);
    }
}

fn infer_colorbar(panel: &Plot2dSpec) -> Option<Colorbar> {
    for s in &panel.series {
        match s {
            SeriesSpec::Heatmap { z, colormap, .. } => {
                if let Some((vmin, vmax)) = finite_min_max(z) {
                    let cmap = parse_colormap(colormap).unwrap_or(Colormap::Viridis);
                    return Some(Colorbar::new(cmap, vmin, vmax));
                }
            }
            SeriesSpec::Contour { z, colormap, .. } => {
                if let Some((vmin, vmax)) = finite_min_max(z) {
                    let cmap = parse_colormap(colormap).unwrap_or(Colormap::Viridis);
                    return Some(Colorbar::new(cmap, vmin, vmax));
                }
            }
            SeriesSpec::Scatter {
                color_values: Some(cv),
                colormap,
                ..
            } => {
                if let Some((vmin, vmax)) = finite_min_max(cv) {
                    let cmap = parse_colormap(colormap).unwrap_or(Colormap::Viridis);
                    return Some(Colorbar::new(cmap, vmin, vmax));
                }
            }
            _ => {}
        }
    }
    None
}

fn infer_x_ticks(panel: &Plot2dSpec) -> Vec<String> {
    for s in &panel.series {
        match s {
            SeriesSpec::BoxPlot { groups, .. }
            | SeriesSpec::Violin { groups, .. }
            | SeriesSpec::Raincloud { groups, .. } => {
                return groups.iter().map(|g| g.name.clone()).collect();
            }
            SeriesSpec::Bar { categories, .. } => {
                return categories.clone();
            }
            _ => {}
        }
    }
    Vec::new()
}

fn finite_min_max(vals: &[f64]) -> Option<(f64, f64)> {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in vals {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    lo.is_finite().then(|| {
        (
            lo,
            if (hi - lo).abs() <= 1e-12 {
                lo + 1.0
            } else {
                hi
            },
        )
    })
}

/// Renders `spec` headlessly to an SVG 1.1 document string.
pub fn render_figure_to_svg(spec: &FigureSpec) -> Result<String, String> {
    let theme = parse_theme(&spec.theme)?;
    if spec.panels.len() == 1
        && spec.layout.is_none()
        && let PanelSpec::Panel3D(p3) = &spec.panels[0]
    {
        let mut p3_copy = (**p3).clone();
        if p3_copy.title.is_none() {
            p3_copy.title = spec.title.clone();
        }
        let cam = Camera3D::default()
            .yaw(p3_copy.yaw)
            .pitch(p3_copy.pitch)
            .zoom(p3_copy.zoom)
            .projection(if p3_copy.perspective {
                Projection3D::Perspective { fov_y_deg: 42.0 }
            } else {
                Projection3D::Orthographic
            });
        return Ok(build_plot3d("eplot_svg_3d", &p3_copy, &theme).to_svg(
            spec.width,
            spec.height,
            cam,
        ));
    }

    Ok(export_ui_to_svg(spec.width, spec.height, &theme, |ui| {
        render_figure_ui(ui, spec, None);
    }))
}

/// Renders `spec` headlessly to PNG bytes at `spec.dpi` scale.
pub fn render_figure_to_png(spec: &FigureSpec) -> Result<Vec<u8>, String> {
    let theme = parse_theme(&spec.theme)?;
    if spec.panels.len() == 1
        && spec.layout.is_none()
        && let PanelSpec::Panel3D(p3) = &spec.panels[0]
    {
        let mut p3_copy = (**p3).clone();
        if p3_copy.title.is_none() {
            p3_copy.title = spec.title.clone();
        }
        let cam = Camera3D::default()
            .yaw(p3_copy.yaw)
            .pitch(p3_copy.pitch)
            .zoom(p3_copy.zoom)
            .projection(if p3_copy.perspective {
                Projection3D::Perspective { fov_y_deg: 42.0 }
            } else {
                Projection3D::Orthographic
            });
        return build_plot3d("eplot_png_3d", &p3_copy, &theme)
            .to_png(spec.width, spec.height, spec.dpi, cam)
            .map_err(|e| format!("3D PNG export error: {e}"));
    }

    export_ui_to_png(spec.width, spec.height, spec.dpi, &theme, |ui| {
        render_figure_ui(ui, spec, None);
    })
    .map_err(|e| format!("PNG export error: {e}"))
}

/// Exports `spec` to `.svg` or `.png` depending on `path`'s extension (creating parent directories if needed).
pub fn save_figure(spec: &FigureSpec, path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed creating directory {}: {e}", parent.display()))?;
    }
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "svg" => {
            let svg = render_figure_to_svg(spec)?;
            fs::write(path, svg)
                .map_err(|e| format!("failed writing {}: {e}", path.display()))?;
        }
        "png" | "" => {
            let png = render_figure_to_png(spec)?;
            fs::write(path, png)
                .map_err(|e| format!("failed writing {}: {e}", path.display()))?;
        }
        other => {
            return Err(format!(
                "unsupported output format .{other} (expected .png or .svg)"
            ));
        }
    }
    Ok(())
}
