//! Headless generator for `docs/assets/` gallery PNGs and animated showcase GIFs.
//!
//! Run with: `cargo run --release --offline --example render_showcase --features export-png`

use std::fs::{self, File};
use std::io::BufWriter;
use std::path::Path;
use std::sync::Arc;

use egui::{Color32, Pos2, Rect, Stroke, vec2};
use egui_plot::{MarkerShape, Orientation, PlotBounds};
use egui_plot_ext::export::{SvgCanvas, TextAnchor, encode_canvas_png, export_ui_to_canvas, rasterize_canvas};
use egui_plot_ext::prelude::*;
use image::codecs::gif::{GifEncoder, Repeat};
use image::{Delay, Frame, Rgba, RgbaImage, imageops};

fn synthetic_normal(n: usize, seed: u64, shift: f64, scale: f64) -> Vec<f64> {
    let mut s = seed;
    let mut next_u = || {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 + 0.5) / ((1_u64 << 53) as f64)
    };
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let u1 = next_u().max(1e-12);
        let u2 = next_u();
        out.push(shift + scale * (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos());
    }
    out
}

fn save_png(dir: &Path, name: &str, img: &RgbaImage) {
    let path = dir.join(name);
    img.save(&path).expect("save png");
    println!("PNG  {:<36} {}x{}", name, img.width(), img.height());
}

fn composite_2x2(dir: &Path, name: &str, tiles: [RgbaImage; 4]) {
    let tw = tiles[0].width();
    let th = tiles[0].height();
    let pad = 10u32;
    let mut out = RgbaImage::from_pixel(
        tw * 2 + pad * 3,
        th * 2 + pad * 3,
        Rgba([238, 241, 245, 255]),
    );
    for (i, tile) in tiles.into_iter().enumerate() {
        let r = (i / 2) as u32;
        let c = (i % 2) as u32;
        let x = pad + c * (tw + pad);
        let y = pad + r * (th + pad);
        imageops::replace(&mut out, &tile, i64::from(x), i64::from(y));
    }
    save_png(dir, name, &out);
}

fn ui_tile(w: f32, h: f32, title: &str, theme: &PlotTheme, mut build: impl FnMut(&mut egui::Ui)) -> RgbaImage {
    let mut canvas = SvgCanvas::new(w, h);
    canvas.rect(
        Rect::from_min_size(Pos2::ZERO, vec2(w, h)),
        Some(theme.background),
        Some((theme.grid_color, 1.0)),
        0.0,
    );
    canvas.text(
        egui::pos2(w * 0.5, 22.0),
        title.to_owned(),
        14.0,
        theme.text_color,
        TextAnchor::Middle,
        0.0,
        false,
    );
    let inner = export_ui_to_canvas(w - 16.0, h - 38.0, theme, |ui| {
        build(ui);
    });
    canvas.append_offset(&inner, 8.0, 30.0);
    rasterize_canvas(&canvas, 1.0).expect("rasterize tile")
}

fn png_bytes_to_rgba(bytes: &[u8]) -> RgbaImage {
    image::load_from_memory(bytes).expect("decode png").to_rgba8()
}

fn save_gif(dir: &Path, name: &str, frames: Vec<RgbaImage>, delay_ms: u32) {
    let path = dir.join(name);
    let file = File::create(&path).expect("create gif");
    let writer = BufWriter::new(file);
    let mut encoder = GifEncoder::new_with_speed(writer, 10);
    encoder.set_repeat(Repeat::Infinite).expect("repeat");
    let delay = Delay::from_numer_denom_ms(delay_ms, 1);
    let count = frames.len();
    for img in frames {
        encoder
            .encode_frame(Frame::from_parts(img, 0, 0, delay))
            .expect("encode gif frame");
    }
    drop(encoder);
    let kb = fs::metadata(&path).map_or(0, |m| m.len() / 1024);
    println!("GIF  {:<36} {} frames ({} KB)", name, count, kb);
}

fn main() {
    let dir_buf = Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/assets");
    let dir = dir_buf.as_path();
    fs::create_dir_all(dir).expect("create docs/assets");

    let light = PlotTheme::publication_light();
    let matlab = PlotTheme::classic_matlab();
    let seaborn = PlotTheme::seaborn_whitegrid();
    let dark = PlotTheme::dark_ide();

    let (w, h) = (520.0_f32, 340.0_f32);

    // -------------------------------------------------------------------------
    // Shared datasets
    // -------------------------------------------------------------------------
    let samp_a: Arc<[f64]> = Arc::from(synthetic_normal(600, 0x1234_5678, 0.0, 1.0));
    let samp_b: Arc<[f64]> = Arc::from(synthetic_normal(600, 0x9ABC_DEF0, 1.6, 0.8));
    let x2: Arc<[f64]> = Arc::from(synthetic_normal(1_800, 0x55AA_55AA, 0.0, 1.0));
    let n2 = synthetic_normal(1_800, 0xAA55_AA55, 0.0, 0.65);
    let y2: Arc<[f64]> = Arc::from(
        x2.iter()
            .zip(&n2)
            .map(|(&x, &e)| 0.65 * x + e)
            .collect::<Vec<_>>(),
    );

    // -------------------------------------------------------------------------
    // 1. hero_overview.png
    // -------------------------------------------------------------------------
    let hero_1 = {
        let xs: Vec<f64> = (0..120).map(|i| i as f64 * 0.08).collect();
        let ys: Vec<f64> = xs.iter().map(|&x| (x * 1.4).sin() * (-0.12 * x).exp()).collect();
        let ex: Vec<f64> = (0..8).map(|i| i as f64 * 1.2 + 0.5).collect();
        let ey: Vec<f64> = ex.iter().map(|&x| (x * 1.4).sin() * (-0.12 * x).exp()).collect();
        FigureExporter::new()
            .size(w, h)
            .theme(seaborn.clone())
            .title("M4 LineExt + Confidence Band & ErrorBars")
            .xlabel("Time (s)")
            .ylabel("Response")
            .item(
                FilledAreaExt::new(
                    "95% CI",
                    Arc::from(xs.clone()),
                    Arc::from(ys.iter().map(|v| v - 0.16).collect::<Vec<_>>()),
                    Arc::from(ys.iter().map(|v| v + 0.16).collect::<Vec<_>>()),
                )
                .fill_color(Color32::from_rgba_unmultiplied(0, 114, 189, 55)),
            )
            .item(
                LineExt::from_vecs("Measured", xs, ys)
                    .color(seaborn.color(0))
                    .width(2.0),
            )
            .item(
                ErrorBars::new("Samples", SeriesBuffer::from_vecs(ex, ey))
                    .y_err(Arc::from(vec![0.12; 8]))
                    .color(seaborn.color(1)),
            )
            .to_rgba(1.0)
            .unwrap()
    };

    let hero_2 = ui_tile(w, h, "Split Violin, BoxPlotExt, Raincloud & Swarm", &light, |ui| {
        PlotExt::new("hero2_cat")
            .theme(light.clone())
            .x_scale(AxisScale::categorical(["Box", "Violin", "Raincloud", "Swarm"]))
            .y_label("Value")
            .show(ui, |plot_ui| {
                plot_ui.box_plot_ext(BoxPlotExt::new("Box").group(0.0, Arc::clone(&samp_a)).notch(true));
                plot_ui.violin_plot(
                    ViolinPlot::new("Split Violin")
                        .split_group(1.0, Arc::clone(&samp_a), light.color(0), Arc::clone(&samp_b), light.color(1))
                        .inner(ViolinInner::Quartiles),
                );
                plot_ui.raincloud_plot(
                    RaincloudPlot::new("Raincloud")
                        .orientation(Orientation::Vertical)
                        .group(2.0, Arc::clone(&samp_a), light.color(2)),
                );
                plot_ui.swarm_plot(
                    SwarmPlot::new("Swarm").group(3.0, Arc::from(&samp_b[..36]), light.color(3)),
                );
            });
    });

    let hero_3 = {
        let gx: Vec<f64> = (-12..=12).map(|i| i as f64 * 0.25).collect();
        let mut zv = Vec::new();
        let (mut qx, mut qy, mut qu, mut qv) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for &y in &gx {
            for &x in &gx {
                zv.push((x * 1.1).sin() * (y * 1.1).cos());
                if ((x * 4.0).round() as i32) % 3 == 0 && ((y * 4.0).round() as i32) % 3 == 0 {
                    qx.push(x);
                    qy.push(y);
                    qu.push(-y * 0.35);
                    qv.push(x * 0.35);
                }
            }
        }
        let cf = ContourF::new("Field", gx.clone(), gx, GridBuffer::from_vec(zv, 25), ContourLevels::Count(10))
            .extend(ContourExtend::Both)
            .colormap(Colormap::RdBu)
            .line_overlay(true, Some(ClabelConfig::default()));
        let cb = cf.colorbar();
        FigureExporter::new()
            .size(w, h)
            .theme(light.clone())
            .title("Filled Contours + Rotated Clabels + Quiver")
            .xlabel("X")
            .ylabel("Y")
            .colorbar(cb)
            .item(cf)
            .item(ArrowsExt::new("Flow", qx, qy, qu, qv).pivot(ArrowPivot::Mid))
            .to_rgba(1.0)
            .unwrap()
    };

    let hero_4 = {
        let gx: Vec<f64> = (-14..=14).map(|i| i as f64 * 0.22).collect();
        let mut zv = Vec::with_capacity(gx.len() * gx.len());
        for &y in &gx {
            for &x in &gx {
                let r = (x * x + y * y).sqrt();
                zv.push((r * 2.0).cos() * (-0.2 * r).exp());
            }
        }
        let p3d = Plot3D::new("hero3d")
            .theme(light.clone())
            .title("Plot3D Surface + Floor Contours (surfc)")
            .surface(
                SurfaceExt::new(gx.clone(), gx, GridBuffer::from_vec(zv, 29))
                    .colormap(Colormap::Plasma)
                    .shading(ShadingMode::SurfaceWithContours)
                    .wireframe_overlay(true),
            );
        png_bytes_to_rgba(&p3d.to_png(w, h, 1.0, Camera3D::default()).unwrap())
    };
    composite_2x2(dir, "hero_overview.png", [hero_1, hero_2, hero_3, hero_4.clone()]);

    // -------------------------------------------------------------------------
    // 2. gallery_core_2d.png
    // -------------------------------------------------------------------------
    let c1 = {
        let x: Arc<[f64]> = Arc::from([0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        let lo: Arc<[f64]> = Arc::from([0.2, 0.7, 1.2, 0.6, 0.4, 0.9]);
        let hi: Arc<[f64]> = Arc::from([0.9, 0.4, 1.8, 1.5, 1.1, 1.6]);
        let step_y: Arc<[f64]> = Arc::from([2.0, 2.5, 2.2, 2.8, 2.4, 2.9]);
        FigureExporter::new()
            .size(w, h)
            .theme(seaborn.clone())
            .title("FilledAreaExt, StepLine & AbLine")
            .xlabel("X")
            .ylabel("Y")
            .item(
                FilledAreaExt::new("Crossing", Arc::clone(&x), lo, hi)
                    .fill_color(Color32::from_rgba_unmultiplied(40, 170, 110, 95))
                    .fill_below_color(Color32::from_rgba_unmultiplied(215, 70, 70, 95)),
            )
            .item(
                StepLine::new("StepLine", SeriesBuffer::from_arcs(Arc::clone(&x), step_y))
                    .step_where(StepWhere::Mid)
                    .color(seaborn.color(0))
                    .fill_to(1.8),
            )
            .item(AbLine::new("y = 0.25x + 0.5", 0.25, 0.5).color(seaborn.color(1)))
            .to_rgba(1.0)
            .unwrap()
    };

    let c2 = {
        let bx = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let by = vec![0.4, 1.2, 0.8, 1.7, 1.1, 1.9];
        FigureExporter::new()
            .size(w, h)
            .theme(light.clone())
            .title("PointsExt Bubbles, PolygonExt (Holed) & RugPlot")
            .xlabel("X")
            .ylabel("Y")
            .item(
                PolygonExt::with_holes(
                    "Annular Poly",
                    vec![[0.6, 0.2], [5.8, 0.2], [5.8, 2.2], [0.6, 2.2]],
                    vec![vec![[2.2, 0.7], [4.2, 0.7], [4.2, 1.7], [2.2, 1.7]]],
                )
                .fill_color(Color32::from_rgba_unmultiplied(50, 140, 220, 90)),
            )
            .item(
                PointsExt::from_vecs("Bubbles", bx.clone(), by)
                    .size_values(&[10.0, 40.0, 70.0, 30.0, 85.0, 55.0], 4.0, 11.0)
                    .color_values(
                        &[0.1, 0.3, 0.5, 0.7, 0.85, 1.0],
                        Colormap::Viridis,
                        &ColorNorm::Linear { vmin: 0.0, vmax: 1.0 },
                    )
                    .shape(MarkerShape::Diamond),
            )
            .item(RugPlot::new("Rug", Arc::from(bx)).side(RugSide::Bottom))
            .to_rgba(1.0)
            .unwrap()
    };

    let c3 = {
        let rows = 14usize;
        let cols = 18usize;
        let mut vals = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                let fx = (c as f64 - 8.5) * 0.28;
                let fy = (r as f64 - 6.5) * 0.28;
                vals.push((-0.18 * (fx * fx + fy * fy)).exp() * (fx.cos() + fy.sin()));
            }
        }
        let hm = HeatmapExt::new("Matrix", GridBuffer::from_vec(vals, cols))
            .colormap(Colormap::Plasma)
            .annotations(AnnotMode::Auto {
                min_tile_px: vec2(26.0, 18.0),
            });
        FigureExporter::new()
            .size(w, h)
            .theme(light.clone())
            .title("HeatmapExt with Auto LOD Labels & Colorbar")
            .xlabel("Col")
            .ylabel("Row")
            .colorbar(hm.colorbar())
            .item(hm)
            .to_rgba(1.0)
            .unwrap()
    };

    let c4 = {
        let raw_x = [1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0];
        let x_log = AxisScale::log10().transform_slice(&raw_x);
        let gain = [0.0, -0.4, -2.5, -9.0, -20.0, -31.0, -42.0, -54.0];
        FigureExporter::new()
            .size(w, h)
            .theme(matlab.clone())
            .x_scale(AxisScale::log10())
            .title("Log10 AxisScale & Classic MATLAB Theme")
            .xlabel("Frequency (Hz)")
            .ylabel("Gain (dB)")
            .item(
                LineExt::from_vecs("Lowpass H(jw)", x_log, gain.to_vec())
                    .color(matlab.color(0))
                    .width(2.0),
            )
            .to_rgba(1.0)
            .unwrap()
    };
    composite_2x2(dir, "gallery_core_2d.png", [c1, c2, c3, c4]);

    // -------------------------------------------------------------------------
    // 3. gallery_statistical.png
    // -------------------------------------------------------------------------
    let s1 = ui_tile(w, h, "Histogram + FFT-KDE Density", &seaborn, |ui| {
        PlotExt::new("shot_hist_kde")
            .theme(seaborn.clone())
            .x_label("Value")
            .y_label("Density")
            .show(ui, |plot_ui| {
                plot_ui.histogram(
                    Histogram::new("Group A", Arc::clone(&samp_a))
                        .series("Group B", Arc::clone(&samp_b), seaborn.color(1))
                        .norm(HistNorm::Density),
                );
                plot_ui.kde_plot(KdePlot::new("KDE A", Arc::clone(&samp_a)).color(seaborn.color(0)));
                plot_ui.kde_plot(
                    KdePlot::new("KDE B", Arc::clone(&samp_b)).color(Color32::from_rgb(170, 40, 10)),
                );
            });
    });

    let s2 = FigureExporter::new()
        .size(w, h)
        .theme(light.clone())
        .title("Ridgeline Distributions")
        .xlabel("Value")
        .ylabel("Group Density")
        .item(
            RidgelinePlot::new("Ridgeline")
                .group("Control", Arc::clone(&samp_a), light.color(0))
                .group("Treatment", Arc::clone(&samp_b), light.color(1)),
        )
        .to_rgba(1.0)
        .unwrap();

    let s3 = ui_tile(w, h, "Hexbin 2D Density", &dark, |ui| {
        PlotExt::new("shot_hex_kde2")
            .theme(dark.clone())
            .x_label("X")
            .y_label("Y")
            .colorbar(Colorbar::new(Colormap::Plasma, 0.0, 28.0), ColorbarOrientation::Vertical)
            .show(ui, |plot_ui| {
                plot_ui.hexbin(
                    Hexbin::new("Hexbin", &x2, &y2, (16, 16))
                        .colormap(Colormap::Plasma)
                        .edge_stroke((0.8, Color32::from_rgba_unmultiplied(15, 23, 42, 160))),
                );
            });
    });

    let s4 = ui_tile(w, h, "Polynomial RegPlot + ResidualPlot", &seaborn, |ui| {
        let rx: Arc<[f64]> = Arc::from((0..50).map(|i| i as f64 * 0.1).collect::<Vec<_>>());
        let ry: Arc<[f64]> = Arc::from(
            rx.iter()
                .enumerate()
                .map(|(i, &x)| 0.45 * x * x - 1.1 * x + 0.8 + samp_a[i] * 0.4)
                .collect::<Vec<_>>(),
        );
        PlotExt::new("shot_reg")
            .theme(seaborn.clone())
            .x_label("x")
            .y_label("y")
            .show(ui, |plot_ui| {
                plot_ui.reg_plot(
                    RegPlot::new("Poly Fit", Arc::clone(&rx), Arc::clone(&ry))
                        .method(RegMethod::Polynomial(2)),
                );
                plot_ui.residual_plot(ResidualPlot::new("Residuals", rx, ry).lowess(true));
            });
    });
    composite_2x2(dir, "gallery_statistical.png", [s1, s2, s3, s4]);

    // -------------------------------------------------------------------------
    // 4. gallery_grids_signal.png
    // -------------------------------------------------------------------------
    let g1 = {
        let coords: Vec<f64> = (-5..=5).map(|i| i as f64).collect();
        let (mut ug, mut vg) = (Vec::new(), Vec::new());
        for &y in &coords {
            for &x in &coords {
                ug.push(-y);
                vg.push(x);
            }
        }
        let sp = StreamPlot::new(
            "Vortex Streamlines",
            &coords,
            &coords,
            &GridBuffer::from_vec(ug, 11),
            &GridBuffer::from_vec(vg, 11),
            StreamPlotConfig::default(),
        )
        .color_by_speed(Colormap::Plasma)
        .linewidth_by_speed(true);
        FigureExporter::new()
            .size(w, h)
            .theme(dark.clone())
            .title("StreamPlot (RK4) + Barbs")
            .xlabel("x")
            .ylabel("y")
            .colorbar(sp.colorbar().unwrap())
            .item(sp)
            .item(Barbs::new(
                "Wind",
                vec![-4.0, 0.0, 4.0],
                vec![-4.0, -4.0, -4.0],
                vec![10.0, 25.0, 50.0],
                vec![5.0, 10.0, -15.0],
            ))
            .to_rgba(1.0)
            .unwrap()
    };

    let g2 = {
        let x_edges = vec![0.2, 0.5, 1.2, 2.5, 5.0, 9.0];
        let y_edges = vec![0.0, 1.0, 2.5, 4.5, 8.0];
        let pv = GridBuffer::from_vec((0..20).map(|k| (k as f64 * 0.4).sin()).collect(), 5);
        FigureExporter::new()
            .size(w, h)
            .theme(light.clone())
            .title("PColorMesh (Non-Uniform Rectilinear)")
            .xlabel("X Edges")
            .ylabel("Y Edges")
            .colorbar(Colorbar::new(Colormap::Viridis, -1.0, 1.0))
            .item(
                PColorMesh::rectilinear("Mesh", x_edges, y_edges, pv)
                    .colormap(Colormap::Viridis)
                    .edge_stroke(Some(Stroke::new(0.8, Color32::BLACK))),
            )
            .to_rgba(1.0)
            .unwrap()
    };

    let g3 = ui_tile(w, h, "STFT Spectrogram (Chirp + Tone)", &dark, |ui| {
        let fs = 1000.0;
        let sig: Vec<f64> = (0..1536)
            .map(|i| {
                let t = i as f64 / fs;
                (2.0 * std::f64::consts::PI * (40.0 + 220.0 * t) * t).sin()
                    + 0.4 * (2.0 * std::f64::consts::PI * 330.0 * t).sin()
            })
            .collect();
        let spec = Spectrogram::new(
            "Chirp",
            &sig,
            StftConfig {
                sample_rate: fs,
                nfft: 256,
                hop: 48,
                window: WindowFunction::Hann,
                scale: StftScale::Db,
                db_floor: -80.0,
                max_time_bins: 256,
            },
        );
        PlotExt::new("shot_spec")
            .theme(dark.clone())
            .x_label("Time (s)")
            .y_label("Frequency (Hz)")
            .colorbar(spec.colorbar(), ColorbarOrientation::Vertical)
            .show(ui, |plot_ui| {
                plot_ui.spectrogram(&spec);
            });
    });

    let g4 = {
        let freqs: Vec<f64> = (0..160)
            .map(|i| 10.0_f64.powf(-1.5 + 3.0 * (i as f64 / 159.0)))
            .collect();
        let nyq = NyquistPlot::from_transfer_function("Plant", &[1.0], &[1.0, 3.0, 2.0, 0.0], &freqs[15..]);
        FigureExporter::new()
            .size(w, h)
            .theme(matlab.clone())
            .title("Nyquist Stability Contour")
            .xlabel("Re(H)")
            .ylabel("Im(H)")
            .item(nyq)
            .to_rgba(1.0)
            .unwrap()
    };
    composite_2x2(dir, "gallery_grids_signal.png", [g1, g2, g3, g4]);

    // -------------------------------------------------------------------------
    // 5. gallery_layouts.png
    // -------------------------------------------------------------------------
    let l1 = ui_tile(w, h, "JointGrid (Marginals + Regression)", &light, |ui| {
        let n = 100usize;
        let x: Arc<[f64]> = Arc::from((0..n).map(|i| i as f64 * 0.05).collect::<Vec<_>>());
        let y: Arc<[f64]> = Arc::from(
            x.iter()
                .enumerate()
                .map(|(i, &v)| 0.8 * v + ((i % 6) as f64 - 2.5) * 0.25)
                .collect::<Vec<_>>(),
        );
        JointGrid::new("shot_jg", x, y)
            .kind(JointKind::Reg)
            .marginal_kind(MarginalKind::HistKde)
            .show(ui);
    });
    let l2 = ui_tile(w, h, "PairGrid / CornerPlot", &light, |ui| {
        PairGrid::new(
            "shot_pg",
            vec![
                ("A", Arc::from(&x2[..120])),
                ("B", Arc::from(&y2[..120])),
                ("C", Arc::from(&samp_a[..120])),
            ],
        )
        .corner(true)
        .build()
        .unwrap()
        .show(ui);
    });
    let l3 = ui_tile(w, h, "Clustermap (Ward Linkage)", &light, |ui| {
        let grid = GridBuffer::from_vec(
            vec![
                0.1, 0.2, 8.2, 8.5,
                0.0, 0.3, 8.1, 8.4,
                5.0, 5.1, 1.1, 0.9,
                4.9, 4.8, 1.0, 1.2,
            ],
            4,
        );
        Clustermap::new("shot_cmap", grid)
            .row_labels(["R0", "R1", "R2", "R3"].into_iter().map(str::to_owned).collect())
            .col_labels(["C0", "C1", "C2", "C3"].into_iter().map(str::to_owned).collect())
            .show(ui);
    });
    let l4 = ui_tile(w, h, "StackedPlot (Shared-X Telemetry)", &light, |ui| {
        let x: Arc<[f64]> = Arc::from((0..150).map(|i| i as f64 * 0.05).collect::<Vec<_>>());
        let c1: Arc<[f64]> = Arc::from(x.iter().map(|&t| (t * 1.4).sin()).collect::<Vec<_>>());
        let c2: Arc<[f64]> = Arc::from(x.iter().map(|&t| (t * 2.8).cos() * 50.0).collect::<Vec<_>>());
        StackedPlot::new("shot_stack", x)
            .channel("Volts (V)", c1)
            .channel("RPM", c2)
            .show(ui);
    });
    composite_2x2(dir, "gallery_layouts.png", [l1, l2, l3, l4]);

    // -------------------------------------------------------------------------
    // 6. gallery_non_cartesian_financial.png
    // -------------------------------------------------------------------------
    let n1 = ui_tile(w, h, "PolarPlot (Spiral + Sector Bars)", &light, |ui| {
        let th: Vec<f64> = (0..=180).map(|i| i as f64 * 2.0).collect();
        let rr: Vec<f64> = th.iter().map(|d| 1.2 + 0.5 * (d.to_radians() * 3.0).cos()).collect();
        PolarPlot::new("shot_polar")
            .theta_unit(ThetaUnit::Degrees)
            .add_series(PolarSeries::Line {
                name: "Rose".into(),
                r: rr,
                theta: th,
                color: light.color(0),
                width: 2.0,
                closed: true,
                fill_alpha: Some(0.18),
            })
            .show(ui);
    });
    let n2 = ui_tile(w, h, "Donut PieChart", &light, |ui| {
        PieChart::new(
            "shot_pie",
            ["Compute", "Cache", "Render", "Export"]
                .into_iter()
                .map(str::to_owned)
                .collect(),
            vec![44.0, 26.0, 19.0, 11.0],
        )
        .inner_radius(0.45)
        .show(ui);
    });
    let n3 = ui_tile(w, h, "Candlestick + Volume", &light, |ui| {
        let mut bars = Vec::with_capacity(80);
        let mut vol = Vec::with_capacity(80);
        let mut pr = 100.0;
        for i in 0..80 {
            let d = ((i as f64 * 0.3).sin() + ((i % 5) as f64 - 2.0) * 0.25) * 0.7;
            let o = pr;
            let c = o + d;
            bars.push(OhlcBar { x: i as f64, open: o, high: o.max(c) + 0.5, low: o.min(c) - 0.5, close: c });
            vol.push(1000.0 + ((i * 23) % 700) as f64);
            pr = c;
        }
        CandlestickVolumePlot::new("shot_ohlc", Arc::from(bars), Arc::from(vol))
            .gapless(true)
            .show(ui);
    });
    let n4 = ui_tile(w, h, "WaterfallChart & TernaryPlot", &light, |ui| {
        ui.columns(2, |cols| {
            let steps = vec![
                WaterfallStep { label: "Start".into(), value: 100.0, measure: WaterfallMeasure::Absolute },
                WaterfallStep { label: "+Rev".into(), value: 45.0, measure: WaterfallMeasure::Relative },
                WaterfallStep { label: "-Cost".into(), value: -35.0, measure: WaterfallMeasure::Relative },
                WaterfallStep { label: "Net".into(), value: 0.0, measure: WaterfallMeasure::Total },
            ];
            PlotExt::new("shot_wf").show(&mut cols[0], |plot_ui| {
                plot_ui.waterfall(WaterfallChart::new("wf", &steps));
            });
            TernaryPlot::new("shot_tern", ["A", "B", "C"])
                .add_series(TernarySeries::Points {
                    name: "Mix".into(),
                    a: vec![0.6, 0.2, 0.35],
                    b: vec![0.2, 0.5, 0.4],
                    c: vec![0.2, 0.3, 0.25],
                    color: Color32::RED,
                    radius: 5.0,
                })
                .show(&mut cols[1]);
        });
    });
    composite_2x2(dir, "gallery_non_cartesian_financial.png", [n1, n2, n3, n4]);

    // -------------------------------------------------------------------------
    // 7. gallery_multivariate_structural.png
    // -------------------------------------------------------------------------
    let m1 = ui_tile(w, h, "ParallelCoordinates", &light, |ui| {
        ParallelCoordinates::new(
            "shot_pc",
            vec![
                ("Len", Arc::from(vec![1.0, 2.0, 3.0, 6.0, 7.0])),
                ("Mass", Arc::from(vec![2.0, 3.9, 6.1, 11.9, 14.2])),
                ("Drag", Arc::from(vec![5.0, 4.2, 3.4, 2.0, 1.2])),
            ],
        )
        .hue(vec!["A", "A", "A", "B", "B"].into_iter().map(str::to_owned).collect())
        .show(ui);
    });
    let m2 = {
        let pts = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.45, 0.55], [0.7, 0.3]];
        let z = vec![0.0, 1.0, 2.0, 1.0, 1.7, 1.3];
        FigureExporter::new()
            .size(w, h)
            .theme(light.clone())
            .title("TriContourF, Delaunay TriPlot & Voronoi")
            .xlabel("X")
            .ylabel("Y")
            .item(
                TriContourF::from_points("TriCF", &pts, &z, ContourLevels::Count(6), ContourExtend::Both)
                    .colormap(Colormap::Viridis),
            )
            .item(TriPlot::from_points("Tri", &pts).show_vertices(true))
            .item(VoronoiPlot::new("Voronoi", &pts, Some(PlotBounds::from_min_max([-0.2, -0.2], [1.2, 1.2]))))
            .to_rgba(1.0)
            .unwrap()
    };
    let m3 = ui_tile(w, h, "Squarified Treemap & Sankey", &light, |ui| {
        ui.columns(2, |cols| {
            let nodes = vec![
                TreemapNode { label: "Root".into(), parent: None, value: 0.0, color_val: Some(0.5) },
                TreemapNode { label: "2D".into(), parent: Some(0), value: 45.0, color_val: Some(0.2) },
                TreemapNode { label: "Stats".into(), parent: Some(0), value: 30.0, color_val: Some(0.55) },
                TreemapNode { label: "3D".into(), parent: Some(0), value: 25.0, color_val: Some(0.85) },
            ];
            Treemap::new("shot_tm", nodes).show(&mut cols[0]);
            SankeyPlot::new(
                "shot_sk",
                ["Data", "LOD", "2D", "3D"].into_iter().map(str::to_owned).collect(),
                vec![
                    SankeyLink { source: 0, target: 1, value: 80.0, color: None },
                    SankeyLink { source: 1, target: 2, value: 50.0, color: None },
                    SankeyLink { source: 1, target: 3, value: 30.0, color: None },
                ],
            )
            .show(&mut cols[1]);
        });
    });
    let m4 = ui_tile(w, h, "ChordPlot & Force-Directed NetworkPlot", &light, |ui| {
        ui.columns(2, |cols| {
            ChordPlot::new(
                "shot_ch",
                ["N", "E", "S", "W"].into_iter().map(str::to_owned).collect(),
                GridBuffer::from_vec(
                    vec![0.0, 12.0, 8.0, 5.0, 12.0, 0.0, 14.0, 6.0, 8.0, 14.0, 0.0, 9.0, 5.0, 6.0, 9.0, 0.0],
                    4,
                ),
            )
            .show(&mut cols[0]);
            NetworkPlot::new(
                "shot_net",
                ["Core", "Cache", "Stats", "3D"]
                    .into_iter()
                    .map(|l| NetworkNode { label: l.into(), pos: None, size: 11.0, color: None })
                    .collect(),
                vec![
                    NetworkEdge { src: 0, dst: 1, weight: 2.0, directed: true, curvature: 0.15, color: None },
                    NetworkEdge { src: 0, dst: 2, weight: 1.5, directed: true, curvature: -0.15, color: None },
                    NetworkEdge { src: 1, dst: 3, weight: 1.5, directed: true, curvature: 0.1, color: None },
                ],
                NetworkLayout::ForceDirected { iterations: 50 },
            )
            .show(&mut cols[1]);
        });
    });
    composite_2x2(dir, "gallery_multivariate_structural.png", [m1, m2, m3, m4]);

    // -------------------------------------------------------------------------
    // 8. gallery_3d.png
    // -------------------------------------------------------------------------
    let p3d_1 = hero_4;
    let p3d_2 = {
        let m = 18usize;
        let ax: Vec<f64> = (0..m).map(|i| -1.0 + 2.0 * (i as f64 / (m - 1) as f64)).collect();
        let mut vol = Vec::with_capacity(m * m * m);
        for &z in &ax {
            for &y in &ax {
                for &x in &ax {
                    vol.push((x * x + y * y + z * z).sqrt());
                }
            }
        }
        let iso = Isosurface::new(&ax, &ax, &ax, &vol, 0.58).color(Color32::from_rgb(70, 165, 235));
        let slice = VolumeSlice::new(ax.clone(), ax.clone(), ax, vol)
            .z_slice(-0.55)
            .colormap(Colormap::Inferno);
        let p = Plot3D::new("g3d_iso")
            .theme(light.clone())
            .title("Marching Tetrahedra Isosurface + VolumeSlice")
            .isosurface(iso)
            .volume_slice(slice);
        png_bytes_to_rgba(&p.to_png(w, h, 1.0, Camera3D::default()).unwrap())
    };
    let p3d_3 = {
        let bcoord: Vec<f64> = (0..6).map(|i| i as f64).collect();
        let mut bvals = Vec::with_capacity(36);
        for r in 0..6 {
            for c in 0..6 {
                bvals.push(((r as f64 * 0.6).sin() + (c as f64 * 0.6).cos() + 2.0) * 0.5);
            }
        }
        let p = Plot3D::new("g3d_bar")
            .theme(light.clone())
            .title("Lit Solid Bar3D Matrix")
            .bar3(Bar3D::from_grid(&bcoord, &bcoord, &GridBuffer::from_vec(bvals, 6)).colormap(Colormap::Viridis));
        png_bytes_to_rgba(&p.to_png(w, h, 1.0, Camera3D::default()).unwrap())
    };
    let p3d_4 = {
        let coords = [-1.4, -0.5, 0.5, 1.4];
        let (mut qx, mut qy, mut qz, mut qu, mut qv, mut qw) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for &z in &coords[..3] {
            for &y in &coords {
                for &x in &coords {
                    qx.push(x);
                    qy.push(y);
                    qz.push(z);
                    qu.push(-y * 0.28);
                    qv.push(x * 0.28);
                    qw.push(0.2);
                }
            }
        }
        let gx: Vec<f64> = (-6..=6).map(|i| i as f64 * 0.25).collect();
        let mut cz = Vec::new();
        for &y in &gx {
            for &x in &gx {
                cz.push(1.2 * (-0.3 * (x * x + y * y)).exp());
            }
        }
        let p = Plot3D::new("g3d_q")
            .theme(dark.clone())
            .title("Quiver3D + Wireframe3D + Contour3D")
            .wireframe(Wireframe3D::new(gx.clone(), gx.clone(), GridBuffer::from_vec(cz.clone(), 13)).colormap(Colormap::Coolwarm))
            .contour3(Contour3D::new(gx.clone(), gx, GridBuffer::from_vec(cz, 13)).colormap(Colormap::Coolwarm))
            .quiver(Quiver3D::new(qx, qy, qz, qu, qv, qw).colormap(Colormap::Turbo));
        png_bytes_to_rgba(&p.to_png(w, h, 1.0, Camera3D::default()).unwrap())
    };
    composite_2x2(dir, "gallery_3d.png", [p3d_1, p3d_2, p3d_3, p3d_4]);

    render_extra_galleries(
        dir, w, h, &light, &matlab, &seaborn, &dark, &samp_a, &samp_b, &x2, &y2,
    );

    // -------------------------------------------------------------------------
    // 9. Animated GIFs
    // -------------------------------------------------------------------------
    // A. anim_3d_orbit.gif (36 frames @ 70 ms)
    {
        let gx: Vec<f64> = (-12..=12).map(|i| i as f64 * 0.25).collect();
        let mut zv = Vec::with_capacity(gx.len() * gx.len());
        for &y in &gx {
            for &x in &gx {
                let r = (x * x + y * y).sqrt();
                zv.push((r * 2.0).cos() * (-0.2 * r).exp());
            }
        }
        let plot3d = Plot3D::new("gif_orbit")
            .theme(light.clone())
            .title("Plot3D Orbit + Surfc")
            .surface(
                SurfaceExt::new(gx.clone(), gx, GridBuffer::from_vec(zv, 25))
                    .colormap(Colormap::Plasma)
                    .shading(ShadingMode::SurfaceWithContours)
                    .wireframe_overlay(true),
            );
        let frames: Vec<RgbaImage> = (0..36)
            .map(|i| {
                let yaw = -0.67 + std::f64::consts::TAU * (i as f64 / 36.0);
                let pitch = 0.45 + 0.16 * (std::f64::consts::TAU * (i as f64 / 36.0)).sin();
                png_bytes_to_rgba(&plot3d.to_png(560.0, 380.0, 1.0, Camera3D::default().yaw(yaw).pitch(pitch)).unwrap())
            })
            .collect();
        save_gif(dir, "anim_3d_orbit.gif", frames, 70);
    }

    // B. anim_live_streaming.gif (30 frames @ 75 ms)
    {
        let frames: Vec<RgbaImage> = (0..30)
            .map(|k| {
                let phase = std::f64::consts::TAU * (k as f64 / 30.0);
                let xs: Vec<f64> = (0..220).map(|i| i as f64 * 0.045).collect();
                let ys: Vec<f64> = xs
                    .iter()
                    .map(|&x| (x * 2.2 - phase).sin() * (-0.07 * x).exp() + 0.28 * (x * 4.5 + phase).cos())
                    .collect();
                let lo: Vec<f64> = ys.iter().map(|v| v - 0.22).collect();
                let hi: Vec<f64> = ys.iter().map(|v| v + 0.22).collect();
                let sx: Vec<f64> = xs.iter().step_by(12).copied().collect();
                let sy: Vec<f64> = ys.iter().step_by(12).copied().collect();
                FigureExporter::new()
                    .size(600.0, 340.0)
                    .theme(dark.clone())
                    .bounds(PlotBounds::from_min_max([0.0, -1.6], [10.0, 1.6]))
                    .title("Real-Time Streaming Signal + Band & Step")
                    .xlabel("Time (s)")
                    .ylabel("Amplitude")
                    .item(
                        FilledAreaExt::new("95% CI", Arc::from(xs.clone()), Arc::from(lo), Arc::from(hi))
                            .fill_color(Color32::from_rgba_unmultiplied(77, 190, 238, 50)),
                    )
                    .item(
                        LineExt::from_vecs("LineExt (M4)", xs, ys)
                            .color(dark.color(0))
                            .width(2.0),
                    )
                    .item(
                        StepLine::new("Sampled Hold", SeriesBuffer::from_vecs(sx, sy))
                            .color(dark.color(1))
                            .width(1.2),
                    )
                    .to_rgba(1.0)
                    .unwrap()
            })
            .collect();
        save_gif(dir, "anim_live_streaming.gif", frames, 75);
    }

    // C. anim_wave_field.gif (24 frames @ 85 ms)
    {
        let coords: Vec<f64> = (-9..=9).map(|i| i as f64 * 0.35).collect();
        let frames: Vec<RgbaImage> = (0..24)
            .map(|k| {
                let ph = std::f64::consts::TAU * (k as f64 / 24.0);
                let mut zv = Vec::with_capacity(coords.len() * coords.len());
                let (mut qx, mut qy, mut qu, mut qv) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                for (ri, &y) in coords.iter().enumerate() {
                    for (ci, &x) in coords.iter().enumerate() {
                        let f = (x * 1.1 - ph).sin() * (y * 1.1).cos() + 0.5 * (x + y - ph).cos();
                        zv.push(f);
                        if ri % 3 == 0 && ci % 3 == 0 {
                            qx.push(x);
                            qy.push(y);
                            qu.push(-y * 0.25 + 0.2 * ph.cos());
                            qv.push(x * 0.25 + 0.2 * ph.sin());
                        }
                    }
                }
                let cf = ContourF::new(
                    "Wave",
                    coords.clone(),
                    coords.clone(),
                    GridBuffer::from_vec(zv, coords.len()),
                    ContourLevels::Explicit(vec![-1.2, -0.8, -0.4, 0.0, 0.4, 0.8, 1.2]),
                )
                .extend(ContourExtend::Both)
                .colormap(Colormap::Plasma);
                FigureExporter::new()
                    .size(560.0, 360.0)
                    .theme(light.clone())
                    .title("Evolving Interference Field + Quiver")
                    .xlabel("X")
                    .ylabel("Y")
                    .colorbar(Colorbar::new(Colormap::Plasma, -1.5, 1.5))
                    .item(cf)
                    .item(ArrowsExt::new("Flow", qx, qy, qu, qv).pivot(ArrowPivot::Mid))
                    .to_rgba(1.0)
                    .unwrap()
            })
            .collect();
        save_gif(dir, "anim_wave_field.gif", frames, 85);
    }

    // D. anim_themes.gif (5 frames @ 1100 ms)
    {
        let xs: Vec<f64> = (0..120).map(|i| i as f64 * 0.08).collect();
        let y1: Vec<f64> = xs.iter().map(|&x| (x * 1.2).sin()).collect();
        let y2: Vec<f64> = xs.iter().map(|&x| 0.7 * (x * 1.2).cos()).collect();
        let frames: Vec<RgbaImage> = [
            PlotThemePreset::PublicationLight,
            PlotThemePreset::ClassicMatlab,
            PlotThemePreset::SeabornDarkgrid,
            PlotThemePreset::SeabornWhitegrid,
            PlotThemePreset::DarkIde,
        ]
        .into_iter()
        .map(|preset| {
            let t = PlotTheme::from_preset(preset);
            let _ = encode_canvas_png;
            FigureExporter::new()
                .size(640.0, 360.0)
                .theme(t.clone())
                .title(format!("Built-In Theme: {}", preset.as_str()))
                .xlabel("Time (s)")
                .ylabel("Amplitude")
                .item(LineExt::from_vecs("sin", xs.clone(), y1.clone()).color(t.color(0)).width(2.0))
                .item(LineExt::from_vecs("cos", xs.clone(), y2.clone()).color(t.color(1)).width(2.0))
                .to_rgba(1.0)
                .unwrap()
        })
        .collect();
        save_gif(dir, "anim_themes.gif", frames, 1100);
    }
}

#[allow(clippy::too_many_arguments)]
fn render_extra_galleries(
    dir: &Path,
    w: f32,
    h: f32,
    light: &PlotTheme,
    matlab: &PlotTheme,
    seaborn: &PlotTheme,
    dark: &PlotTheme,
    samp_a: &Arc<[f64]>,
    samp_b: &Arc<[f64]>,
    x2: &Arc<[f64]>,
    y2: &Arc<[f64]>,
) {
    // A. gallery_core_2d_extra.png
    let ce1 = ui_tile(w, h, "StackedArea Composition", seaborn, |ui| {
        let x: Arc<[f64]> = Arc::from((0..60).map(|i| i as f64 * 0.1).collect::<Vec<_>>());
        let a: Arc<[f64]> = Arc::from(x.iter().map(|&v| 0.6 + 0.3 * v.sin().abs()).collect::<Vec<_>>());
        let b: Arc<[f64]> = Arc::from(x.iter().map(|&v| 0.5 + 0.25 * v.cos().abs()).collect::<Vec<_>>());
        let c: Arc<[f64]> = Arc::from(x.iter().map(|&v| 0.35 + 0.15 * (v * 1.4).sin().abs()).collect::<Vec<_>>());
        PlotExt::new("ex_stacked_area").theme(seaborn.clone()).show(ui, |plot_ui| {
            plot_ui.stacked_area(
                StackedArea::new(x)
                    .baseline(StackBaseline::Zero)
                    .layer("Compute", a, seaborn.color(0))
                    .layer("I/O", b, seaborn.color(1))
                    .layer("Layout", c, seaborn.color(2)),
            );
        });
    });
    let ce2 = ui_tile(w, h, "ConfidenceLine + RugPlot + AbLine", light, |ui| {
        let x: Arc<[f64]> = Arc::from((0..80).map(|i| i as f64 * 0.1).collect::<Vec<_>>());
        let center: Arc<[f64]> = Arc::from(x.iter().map(|&v| (v * 0.8).sin() + 0.12 * v).collect::<Vec<_>>());
        let lo: Arc<[f64]> = Arc::from(center.iter().map(|&v| v - 0.32).collect::<Vec<_>>());
        let hi: Arc<[f64]> = Arc::from(center.iter().map(|&v| v + 0.32).collect::<Vec<_>>());
        let rug: Arc<[f64]> = Arc::from((0..24).map(|i| i as f64 * 0.33).collect::<Vec<_>>());
        PlotExt::new("ex_conf_rug").theme(light.clone()).show(ui, |plot_ui| {
            plot_ui.confidence_line(ConfidenceLine::from_precomputed("Mean ± CI", x, center, lo, hi).color(light.color(0)));
            plot_ui.ab_line(AbLine::new("Trend", 0.12, 0.0).color(light.color(1)));
            plot_ui.rug_plot(RugPlot::new("Samples", rug).side(RugSide::Bottom));
        });
    });
    let ce3 = ui_tile(w, h, "PolygonExt (Concave + Interior Hole)", matlab, |ui| {
        let outer = vec![[0.0, 0.0], [6.0, 0.0], [6.0, 5.0], [3.0, 3.2], [0.0, 5.0]];
        let hole = vec![[1.6, 1.0], [3.2, 1.0], [3.2, 2.4], [1.6, 2.4]];
        PlotExt::new("ex_poly_hole").theme(matlab.clone()).show(ui, |plot_ui| {
            plot_ui.polygon_ext(
                PolygonExt::with_holes("Region", outer, vec![hole])
                    .fill_color(Color32::from_rgba_unmultiplied(0, 114, 189, 110))
                    .stroke((2.0, matlab.color(0))),
            );
        });
    });
    let ce4 = ui_tile(w, h, "AxisScale::Log + SymLog + SecondaryAxis", light, |ui| {
        let xs: Vec<f64> = (1..=80).map(|i| 10.0_f64.powf(-1.0 + 3.0 * (i as f64 / 80.0))).collect();
        let ys: Vec<f64> = xs.iter().map(|&v| (v * 0.4).powf(1.2)).collect();
        let ys2: Vec<f64> = xs.iter().map(|&v| 18.0 - 0.08 * v).collect();
        PlotExt::new("ex_log_sec")
            .theme(light.clone())
            .x_scale(AxisScale::log10())
            .y_scale(AxisScale::SymLog { linthresh: 1.0, base: 10.0 })
            .x_label("Log10 X")
            .y_label("SymLog Y")
            .secondary_y(SecondaryAxis::new((0.0, 20.0), (0.0, 25.0)).label("Aux Y"))
            .show(ui, |plot_ui| {
                plot_ui.line_ext(LineExt::from_vecs("Primary", xs.clone(), ys).color(light.color(0)));
                plot_ui.line_ext(LineExt::from_vecs("Aux", xs, ys2).color(light.color(1)));
            });
    });
    composite_2x2(dir, "gallery_core_2d_extra.png", [ce1, ce2, ce3, ce4]);

    // B. gallery_statistical_cat.png
    let sc1 = ui_tile(w, h, "BoxPlotExt (Notched) + Split ViolinPlot", light, |ui| {
        PlotExt::new("ex_box_violin")
            .theme(light.clone())
            .x_scale(AxisScale::categorical(["Box", "Violin"]))
            .show(ui, |plot_ui| {
                plot_ui.box_plot_ext(
                    BoxPlotExt::new("Box")
                        .group(0.0, Arc::clone(samp_a))
                        .notch(true)
                        .show_mean(true),
                );
                plot_ui.violin_plot(
                    ViolinPlot::new("Violin")
                        .split_group(1.0, Arc::clone(samp_a), light.color(0), Arc::clone(samp_b), light.color(1))
                        .inner(ViolinInner::Quartiles),
                );
            });
    });
    let sc2 = ui_tile(w, h, "RaincloudPlot + BoxenPlot", seaborn, |ui| {
        PlotExt::new("ex_rain_boxen")
            .theme(seaborn.clone())
            .x_scale(AxisScale::categorical(["Raincloud", "Boxen"]))
            .show(ui, |plot_ui| {
                plot_ui.raincloud_plot(
                    RaincloudPlot::new("Raincloud")
                        .orientation(Orientation::Vertical)
                        .group(0.0, Arc::clone(samp_a), seaborn.color(0)),
                );
                plot_ui.boxen_plot(
                    BoxenPlot::new("Boxen").group(1.0, Arc::clone(samp_b), seaborn.color(2)),
                );
            });
    });
    let sc3 = ui_tile(w, h, "SwarmPlot + PointPlot (Mean +- SE)", light, |ui| {
        let s0: Arc<[f64]> = Arc::from(&samp_a[..70]);
        let s1: Arc<[f64]> = Arc::from(&samp_b[..70]);
        PlotExt::new("ex_swarm_pt")
            .theme(light.clone())
            .x_scale(AxisScale::categorical(["Control", "Treatment"]))
            .show(ui, |plot_ui| {
                plot_ui.swarm_plot(
                    SwarmPlot::new("Swarm")
                        .group(0.0, Arc::clone(&s0), light.color(0))
                        .group(1.0, Arc::clone(&s1), light.color(1)),
                );
                plot_ui.point_plot(
                    PointPlot::new().series("Mean", Color32::BLACK, vec![(0.0, s0), (1.0, s1)]),
                );
            });
    });
    let sc4 = ui_tile(w, h, "BarChartExt (Grouped + Error Bars)", light, |ui| {
        PlotExt::new("ex_bar_ext")
            .theme(light.clone())
            .x_scale(AxisScale::categorical(["Cohort A", "Cohort B"]))
            .show(ui, |plot_ui| {
                plot_ui.bar_chart_ext(
                    BarChartExt::new()
                        .series("Arm 1", light.color(0), vec![(0.0, Arc::clone(samp_a)), (1.0, Arc::clone(samp_b))])
                        .series("Arm 2", light.color(1), vec![(0.0, Arc::clone(samp_b)), (1.0, Arc::clone(samp_a))]),
                );
            });
    });
    composite_2x2(dir, "gallery_statistical_cat.png", [sc1, sc2, sc3, sc4]);

    // C. gallery_statistical_diag.png
    let sd1 = ui_tile(w, h, "Histogram2D Binned Matrix", light, |ui| {
        PlotExt::new("ex_hist2d")
            .theme(light.clone())
            .x_label("X")
            .y_label("Y")
            .show(ui, |plot_ui| {
                plot_ui.histogram_2d(
                    Histogram2D::new("Hist2D", Arc::clone(x2), Arc::clone(y2))
                        .bins((24, 24))
                        .colormap(Colormap::Viridis),
                );
            });
    });
    let sd2 = ui_tile(w, h, "Kde2D Highest-Density Contours", dark, |ui| {
        PlotExt::new("ex_kde2d")
            .theme(dark.clone())
            .x_label("X")
            .y_label("Y")
            .show(ui, |plot_ui| {
                plot_ui.kde_2d(
                    Kde2D::new("Kde2D", Arc::clone(x2), Arc::clone(y2))
                        .grid_size((44, 44))
                        .hdr_levels(vec![0.25, 0.5, 0.8]),
                );
            });
    });
    let sd3 = ui_tile(w, h, "EcdfPlot + Kaplan-Meier SurvivalPlot", light, |ui| {
        let times: Arc<[f64]> = Arc::from((1..=80).map(|i| i as f64 * 0.35).collect::<Vec<_>>());
        let events: Arc<[bool]> = Arc::from((1..=80).map(|i| i % 4 != 0).collect::<Vec<_>>());
        PlotExt::new("ex_ecdf_surv")
            .theme(light.clone())
            .show(ui, |plot_ui| {
                plot_ui.ecdf_plot(EcdfPlot::new("ECDF", Arc::clone(samp_a)));
                plot_ui.survival_plot(SurvivalPlot::new("Survival", times, events));
            });
    });
    let sd4 = ui_tile(w, h, "QqPlot (Normal Reference + Band)", seaborn, |ui| {
        PlotExt::new("ex_qq")
            .theme(seaborn.clone())
            .x_label("Theoretical Quantiles")
            .y_label("Sample Quantiles")
            .show(ui, |plot_ui| {
                plot_ui.qq_plot(QqPlot::new("QQ", Arc::clone(samp_a)));
            });
    });
    composite_2x2(dir, "gallery_statistical_diag.png", [sd1, sd2, sd3, sd4]);

    // D. gallery_grids_cluster.png
    let gc1 = ui_tile(w, h, "Contour (Line Isolines) + PColorMesh", light, |ui| {
        let xe = vec![0.0, 0.6, 1.4, 2.5, 4.0, 6.0];
        let ye = vec![0.0, 0.8, 1.9, 3.3, 5.0];
        let pvals = GridBuffer::from_vec((0..20).map(|k| (k as f64 * 0.4).sin()).collect(), 5);
        let xs: Vec<f64> = (0..=20).map(|i| i as f64 * 0.3).collect();
        let ys: Vec<f64> = (0..=20).map(|i| i as f64 * 0.25).collect();
        let mut z = Vec::with_capacity(xs.len() * ys.len());
        for &yv in &ys {
            for &xv in &xs {
                z.push((xv * 0.9).sin() * (yv * 0.9).cos());
            }
        }
        let grid = GridBuffer::from_vec(z, xs.len());
        PlotExt::new("ex_pcolor_contour").theme(light.clone()).show(ui, |plot_ui| {
            plot_ui.pcolormesh(PColorMesh::rectilinear("Mesh", xe, ye, pvals).colormap(Colormap::Viridis));
            plot_ui.contour(Contour::new("Isolines", &xs, &ys, &grid, ContourLevels::Count(7)).colormap(Colormap::Coolwarm));
        });
    });
    let gc2 = ui_tile(w, h, "Wind Barbs + Vortex StreamPlot", dark, |ui| {
        let coords: Vec<f64> = (-5..=5).map(|i| i as f64).collect();
        let (mut u, mut v) = (Vec::new(), Vec::new());
        for &yv in &coords {
            for &xv in &coords {
                u.push(-yv);
                v.push(xv);
            }
        }
        let ug = GridBuffer::from_vec(u, coords.len());
        let vg = GridBuffer::from_vec(v, coords.len());
        PlotExt::new("ex_barbs_stream").theme(dark.clone()).show(ui, |plot_ui| {
            plot_ui.stream_plot(
                StreamPlot::new("Stream", &coords, &coords, &ug, &vg, StreamPlotConfig::default())
                    .color_by_speed(Colormap::Plasma)
                    .linewidth_by_speed(true),
            );
            plot_ui.barbs(Barbs::new(
                "Barbs",
                vec![-3.5, 0.0, 3.5],
                vec![-3.5, -3.5, -3.5],
                vec![15.0, 25.0, 45.0],
                vec![5.0, 10.0, -10.0],
            ));
        });
    });
    let gc3 = ui_tile(w, h, "Standalone Dendrogram (Ward Linkage)", light, |ui| {
        let rows_data = [
            [1.0, 1.2, 0.1, 0.2],
            [1.1, 1.0, 0.2, 0.1],
            [0.2, 0.1, 1.1, 1.3],
            [0.1, 0.3, 1.0, 1.2],
            [0.6, 0.5, 0.6, 0.5],
        ];
        let row_refs: Vec<&[f64]> = rows_data.iter().map(|r| r.as_slice()).collect();
        let tree = Arc::new(agglomerative_cluster(&row_refs, DistanceMetric::Euclidean, LinkageMethod::Ward).unwrap());
        PlotExt::new("ex_dendrogram").theme(light.clone()).show(ui, |plot_ui| {
            plot_ui.dendrogram(Dendrogram::new("Dendrogram", tree));
        });
    });
    let gc4 = ui_tile(w, h, "BodePlot + NyquistPlot", light, |ui| {
        let freqs: Vec<f64> = (0..120).map(|i| 10.0_f64.powf(-1.2 + 2.6 * (i as f64 / 119.0))).collect();
        ui.columns(2, |cols| {
            BodePlot::from_transfer_function("Bode", &[1.0], &[1.0, 3.0, 2.0, 0.0], &freqs).show(&mut cols[0]);
            PlotExt::new("ex_nyq").theme(light.clone()).configure(|p| p.data_aspect(1.0)).show(&mut cols[1], |plot_ui| {
                plot_ui.nyquist_plot(NyquistPlot::from_transfer_function("Nyquist", &[1.0], &[1.0, 3.0, 2.0, 0.0], &freqs[10..]));
            });
        });
    });
    composite_2x2(dir, "gallery_grids_cluster.png", [gc1, gc2, gc3, gc4]);

    // E. gallery_layouts_extra.png
    let lx: Arc<[f64]> = Arc::from((0..90).map(|i| i as f64 * 0.06).collect::<Vec<_>>());
    let ly: Arc<[f64]> = Arc::from(lx.iter().map(|&v| v * 0.7 + (v * 2.0).sin() * 0.3).collect::<Vec<_>>());
    let lz: Arc<[f64]> = Arc::from(lx.iter().map(|&v| (v * 1.5).cos() + 0.2 * v).collect::<Vec<_>>());
    let le1 = ui_tile(w, h, "Subplots (GridSpec Spanning Cells)", light, |ui| {
        let cells = [GridCell::span(0, 0, 1, 2), GridCell::new(0, 2), GridCell::new(1, 0), GridCell::span(1, 1, 1, 2)];
        Subplots::new("ex_sub", 2, 3)
            .width_ratios(vec![1.4, 1.0, 1.0])
            .share_x(ShareAxis::Cols)
            .show_cells(ui, &cells, |ui, idx, _slot, plot| {
                let buf = SeriesBuffer::from_arcs(Arc::clone(&lx), Arc::clone(&lz));
                plot.show(ui, |plot_ui| {
                    plot_ui.line_ext(LineExt::new(format!("Ch {idx}"), buf).color(light.color(idx)));
                });
            });
    });
    let le2 = ui_tile(w, h, "FacetGrid (2x2 Conditioning)", light, |ui| {
        let row_v: Vec<&str> = (0..90).map(|i| if i < 45 { "R1" } else { "R2" }).collect();
        let col_v: Vec<&str> = (0..90).map(|i| if i % 2 == 0 { "C1" } else { "C2" }).collect();
        let hue_v: Vec<&str> = (0..90).map(|i| if i % 3 == 0 { "H1" } else { "H2" }).collect();
        let prep = FacetGrid::new("ex_facet", 90)
            .row_var("Row", &row_v)
            .col_var("Col", &col_v)
            .hue_var("Hue", &hue_v)
            .build()
            .unwrap();
        prep.show(ui, |plot_ui, slice| {
            for (gi, hg) in slice.hue_groups().iter().enumerate() {
                plot_ui.points_ext(
                    PointsExt::new(&hg.hue_key, SeriesBuffer::from_vecs(slice.gather_hue(&lx, gi), slice.gather_hue(&ly, gi)))
                        .color(hg.color)
                        .radius(3.0)
                        .id(("ex_f", slice.row_idx(), slice.col_idx(), gi)),
                );
            }
        });
    });
    let le3 = ui_tile(w, h, "PairGrid (KDE + Scatter + Reg)", light, |ui| {
        let hue: Vec<String> = (0..90).map(|i| if i % 2 == 0 { "A" } else { "B" }.to_owned()).collect();
        PairGrid::new("ex_pair", vec![("X", Arc::clone(&lx)), ("Y", Arc::clone(&ly)), ("Z", Arc::clone(&lz))])
            .hue(hue)
            .diag_kind(PairDiagKind::Kde)
            .lower_kind(PairOffDiagKind::Scatter)
            .upper_kind(PairOffDiagKind::Reg)
            .build()
            .unwrap()
            .show(ui);
    });
    let le4 = ui_tile(w, h, "CornerPlot (Lower-Triangle Matrix)", light, |ui| {
        let hue: Vec<String> = (0..90).map(|i| if i % 2 == 0 { "A" } else { "B" }.to_owned()).collect();
        CornerPlot::new(
            "ex_corner",
            vec![
                ("X", Arc::clone(&lx)),
                ("Y", Arc::clone(&ly)),
                ("Z", Arc::clone(&lz)),
            ],
        )
            .hue(hue)
            .corner(true)
            .diag_kind(PairDiagKind::Hist)
            .build()
            .unwrap()
            .show(ui);
    });
    composite_2x2(dir, "gallery_layouts_extra.png", [le1, le2, le3, le4]);

    // F. gallery_non_cartesian_extra.png
    let nce1 = ui_tile(w, h, "RadarPlot Multi-Series", light, |ui| {
        RadarPlot::new(
            "ex_radar",
            ["Speed", "Accuracy", "Memory", "Safety", "Clarity"].into_iter().map(str::to_owned).collect(),
        )
        .series("v1", vec![7.0, 8.5, 8.0, 9.5, 7.5], light.color(0))
        .series("v2", vec![9.5, 9.2, 9.0, 9.8, 9.0], light.color(1))
        .show(ui);
    });
    let nce2 = ui_tile(w, h, "TernaryPlot Phase Simplex", light, |ui| {
        TernaryPlot::new("ex_ternary", ["SiO2", "Al2O3", "CaO"])
            .add_series(TernarySeries::Points {
                name: "Samples".into(),
                a: vec![0.6, 0.25, 0.15, 0.45, 0.3],
                b: vec![0.2, 0.55, 0.30, 0.35, 0.4],
                c: vec![0.2, 0.20, 0.55, 0.20, 0.3],
                color: light.color(0),
                radius: 5.5,
            })
            .show(ui);
    });
    let nce3 = ui_tile(w, h, "Candlestick (OhlcBar Style)", light, |ui| {
        let mut bars = Vec::with_capacity(60);
        let mut p = 100.0;
        for i in 0..60 {
            let d = ((i as f64 * 0.3).sin() + ((i % 5) as f64 - 2.0) * 0.2) * 0.7;
            let o = p;
            let c = o + d;
            bars.push(OhlcBar { x: i as f64, open: o, high: o.max(c) + 0.5, low: o.min(c) - 0.45, close: c });
            p = c;
        }
        PlotExt::new("ex_ohlc").theme(light.clone()).show(ui, |plot_ui| {
            plot_ui.candlestick(Candlestick::new("OHLC", Arc::from(bars)).style(CandlestickStyle::OhlcBar));
        });
    });
    let nce4 = ui_tile(w, h, "FunnelChart Conversion Stages", light, |ui| {
        FunnelChart::new(
            "ex_funnel",
            ["Visited", "Evaluated", "Integrated", "Deployed"].into_iter().map(str::to_owned).collect(),
            vec![1000.0, 640.0, 320.0, 180.0],
        )
        .show(ui);
    });
    composite_2x2(dir, "gallery_non_cartesian_extra.png", [nce1, nce2, nce3, nce4]);

    // G. gallery_triangulation_graphs.png
    let pts: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5], [0.25, 0.72], [0.75, 0.28]];
    let tz: Vec<f64> = pts.iter().map(|&[x, y]| ((x - 0.5) * 4.0).cos() * ((y - 0.5) * 4.0).cos()).collect();
    let dmesh = delaunay_triangulate(&pts);
    let tg1 = ui_tile(w, h, "TriPlot + TriContour Isolines", light, |ui| {
        PlotExt::new("ex_tri_iso").theme(light.clone()).show(ui, |plot_ui| {
            plot_ui.tri_plot(TriPlot::new("Mesh", dmesh.points.clone(), dmesh.triangles.clone()));
            plot_ui.tri_contour(TriContour::from_points("Isolines", &pts, &tz, ContourLevels::Count(6)));
        });
    });
    let tg2 = ui_tile(w, h, "TriPColor + VoronoiPlot", light, |ui| {
        let clip = PlotBounds::from_min_max([-0.2, -0.2], [1.2, 1.2]);
        PlotExt::new("ex_tripcolor_vor").theme(light.clone()).show(ui, |plot_ui| {
            plot_ui.tri_pcolor(TriPColor::from_points("TriPColor", &pts, &tz).colormap(Colormap::Plasma));
            plot_ui.voronoi_plot(VoronoiPlot::new("Voronoi", &pts, Some(clip)));
        });
    });
    let tg3 = ui_tile(w, h, "MosaicPlot (Proportional Contingency)", light, |ui| {
        MosaicPlot::new(
            "ex_mosaic",
            vec!["Group A".into(), "Group B".into()],
            vec!["Pass".into(), "Warn".into(), "Fail".into()],
            GridBuffer::from_vec(vec![48.0, 14.0, 6.0, 24.0, 18.0, 12.0], 3),
        )
        .show(ui);
    });
    let tg4 = ui_tile(w, h, "NetworkPlot (Force-Directed Graph)", light, |ui| {
        NetworkPlot::new(
            "ex_network",
            (0..6).map(|i| NetworkNode { label: format!("N{i}"), pos: None, size: 8.0, color: None }).collect(),
            vec![
                NetworkEdge { src: 0, dst: 1, weight: 1.5, directed: true, curvature: 0.1, color: None },
                NetworkEdge { src: 1, dst: 2, weight: 1.2, directed: true, curvature: 0.1, color: None },
                NetworkEdge { src: 2, dst: 3, weight: 1.0, directed: true, curvature: 0.1, color: None },
                NetworkEdge { src: 3, dst: 4, weight: 1.2, directed: true, curvature: 0.1, color: None },
                NetworkEdge { src: 4, dst: 5, weight: 1.0, directed: true, curvature: 0.1, color: None },
                NetworkEdge { src: 5, dst: 0, weight: 1.3, directed: true, curvature: 0.1, color: None },
                NetworkEdge { src: 0, dst: 3, weight: 2.0, directed: true, curvature: 0.2, color: None },
            ],
            NetworkLayout::ForceDirected { iterations: 60 },
        )
        .show(ui);
    });
    composite_2x2(dir, "gallery_triangulation_graphs.png", [tg1, tg2, tg3, tg4]);

    // H. gallery_3d_extra.png
    let g3x: Vec<f64> = (-10..=10).map(|i| i as f64 * 0.3).collect();
    let mut g3z = Vec::with_capacity(g3x.len() * g3x.len());
    for &yv in &g3x {
        for &xv in &g3x {
            let r = (xv * xv + yv * yv).sqrt();
            g3z.push((r * 1.8).cos() * (-0.2 * r).exp());
        }
    }
    let g3grid = GridBuffer::from_vec(g3z, g3x.len());
    let d3_1 = {
        let p = Plot3D::new("ex_wf3d")
            .theme(light.clone())
            .title("Wireframe3D (Turbo)")
            .wireframe(Wireframe3D::new(g3x.clone(), g3x.clone(), g3grid.clone()).colormap(Colormap::Turbo));
        png_bytes_to_rgba(&p.to_png(w, h, 1.0, Camera3D::default()).unwrap())
    };
    let d3_2 = {
        let p = Plot3D::new("ex_c3d")
            .theme(light.clone())
            .title("Contour3D Isoline Stack")
            .contour3(Contour3D::new(g3x.clone(), g3x, g3grid).colormap(Colormap::Plasma));
        png_bytes_to_rgba(&p.to_png(w, h, 1.0, Camera3D::default()).unwrap())
    };
    let d3_3 = {
        let verts = vec![
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.2],
            [0.0, 0.0, -1.2],
        ];
        let tris = vec![
            [0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
            [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5],
        ];
        let p = Plot3D::new("ex_mesh3d")
            .theme(light.clone())
            .title("Mesh3D (Lit Indexed Polyhedron)")
            .mesh(Mesh3D::new(verts, tris).color(light.color(0)).wireframe_overlay(true));
        png_bytes_to_rgba(&p.to_png(w, h, 1.0, Camera3D::default()).unwrap())
    };
    let d3_4 = {
        let t: Vec<f64> = (0..180).map(|i| i as f64 * 0.08).collect();
        let hx: Vec<f64> = t.iter().map(|&v| v.cos() * 1.3).collect();
        let hy: Vec<f64> = t.iter().map(|&v| v.sin() * 1.3).collect();
        let hz: Vec<f64> = t.iter().map(|&v| -0.8 + v * 0.12).collect();
        let p = Plot3D::new("ex_ls3d")
            .theme(dark.clone())
            .title("Line3D + Scatter3D Trajectory")
            .line(Line3D::from_vecs("Helix", hx.clone(), hy.clone(), hz.clone()).color(dark.color(0)).width(2.0))
            .scatter(
                Scatter3D::from_vecs(
                    "Samples",
                    hx.into_iter().step_by(8).collect(),
                    hy.into_iter().step_by(8).collect(),
                    hz.into_iter().step_by(8).collect(),
                )
                .color(dark.color(1))
                .radius(4.0),
            );
        png_bytes_to_rgba(&p.to_png(w, h, 1.0, Camera3D::default()).unwrap())
    };
    composite_2x2(dir, "gallery_3d_extra.png", [d3_1, d3_2, d3_3, d3_4]);
}
