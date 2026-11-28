//! Integration tests for `egui_plot_ext` Phase 3 grids, contours, clustering, flow, and signal/control plots.

#[cfg(feature = "colormaps")]
use std::time::Instant;

#[cfg(feature = "colormaps")]
use egui::{Color32, Stroke};
use egui::{Pos2, RawInput, Rect, vec2};
use egui_plot::{Corner, Plot};
use egui_plot_ext::prelude::*;

fn run_headless(build: impl FnOnce(&mut egui::Ui)) -> egui::FullOutput {
    let ctx = egui::Context::default();
    let input = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900.0, 600.0))),
        ..Default::default()
    };
    let mut build = Some(build);
    let mut out = ctx.run_ui(input, |ui| {
        if let Some(f) = build.take() {
            f(ui);
        }
    });
    out.textures_delta.clear();
    out
}

#[cfg(feature = "colormaps")]
#[test]
fn pcolormesh_rectilinear_curvilinear_and_500x500_render() {
    let x_edges = vec![0.1, 0.3, 1.0, 3.0, 10.0];
    let y_edges = vec![0.0, 1.0, 3.0, 6.0];
    let grid = GridBuffer::from_vec(vec![1.0, 2.0, 4.0, 8.0, 2.0, 5.0, 9.0, 3.0, 0.5, 3.5, 7.0, 10.0], 4);

    let mesh_flat = PColorMesh::rectilinear("rect_flat", x_edges.clone(), y_edges.clone(), grid.clone())
        .colormap(Colormap::Viridis)
        .edge_stroke(Some(Stroke::new(0.8, Color32::BLACK)));
    let mesh_gouraud = PColorMesh::rectilinear("rect_gouraud", x_edges, y_edges, grid)
        .colormap(Colormap::Plasma)
        .shading(PColorShading::Gouraud);

    // Polar curvilinear annulus 5x4 corners -> 4x3 cells
    let mut xc = Vec::new();
    let mut yc = Vec::new();
    let mut zv = Vec::new();
    for r_i in 0..=4 {
        let rad = 1.0 + 0.5 * r_i as f64;
        for c_i in 0..=3 {
            let th = (c_i as f64 / 3.0) * std::f64::consts::FRAC_PI_2;
            xc.push(rad * th.cos());
            yc.push(rad * th.sin());
        }
    }
    for r in 0..4 {
        for c in 0..3 {
            zv.push((r * 3 + c) as f64);
        }
    }
    let curv = PColorMesh::curvilinear(
        "curv",
        GridBuffer::from_vec(xc, 4),
        GridBuffer::from_vec(yc, 4),
        GridBuffer::from_vec(zv, 3),
    )
    .colormap(Colormap::Inferno);

    run_headless(|ui| {
        Plot::new("pcolor_small").show(ui, |plot_ui| {
            plot_ui.pcolormesh(mesh_flat);
            plot_ui.pcolormesh(mesh_gouraud);
            plot_ui.pcolormesh(curv);
        });
    });

    // 500x500 rectilinear viewport raster path
    let n = 500usize;
    let xs: Vec<f64> = (0..=n).map(|i| (i as f64 / n as f64).powf(1.3) * 100.0).collect();
    let ys: Vec<f64> = (0..=n).map(|i| i as f64 * 0.2).collect();
    let vals: Vec<f64> = (0..(n * n))
        .map(|k| ((k / n) as f64 * 0.04).sin() * ((k % n) as f64 * 0.05).cos())
        .collect();
    let big = PColorMesh::rectilinear("big_500", xs, ys, GridBuffer::from_vec(vals, n))
        .colormap(Colormap::Coolwarm);
    let _cb = big.colorbar();

    let t0 = Instant::now();
    run_headless(|ui| {
        Plot::new("pcolor_big").show(ui, |plot_ui| {
            plot_ui.pcolormesh(big);
        });
    });
    assert!(t0.elapsed().as_secs_f64() < 1.0);
}

#[test]
fn contour_and_contourf_saddle_consistency_clabels_and_512x512_perf() {
    let xs: Vec<f64> = (0..=20).map(|i| -2.0 + 0.2 * i as f64).collect();
    let ys: Vec<f64> = (0..=20).map(|i| -2.0 + 0.2 * i as f64).collect();
    let mut z = Vec::with_capacity(xs.len() * ys.len());
    for &y in &ys {
        for &x in &xs {
            z.push(x * x - y * y);
        }
    }
    let grid = GridBuffer::from_vec(z, xs.len());
    let levels = vec![-2.0, -1.0, 0.0, 1.0, 2.0];

    let polylines = extract_contours(&xs, &ys, &grid, &levels);
    assert!(!polylines.is_empty());

    let bands = extract_contour_bands(&xs, &ys, &grid, &levels, ContourExtend::Both);
    assert_eq!(bands.len(), levels.len() + 1);
    assert!(bands.iter().all(|b| !b.triangles.is_empty()));

    let contour = Contour::new(
        "saddle_lines",
        &xs,
        &ys,
        &grid,
        ContourLevels::Explicit(levels.clone()),
    )
    .clabels(ClabelConfig::default());

    let out = run_headless(|ui| {
        Plot::new("contour_plot").show(ui, |plot_ui| {
            plot_ui.contour(contour);
        });
    });
    // Ensure rendering produced shapes without panic
    assert!(!out.shapes.is_empty());

    #[cfg(feature = "colormaps")]
    {
        let cf_small = ContourF::new(
            "saddle_fill",
            xs,
            ys,
            grid,
            ContourLevels::Explicit(levels),
        )
        .extend(ContourExtend::Both)
        .colormap(Colormap::RdBu)
        .line_overlay(true, Some(ClabelConfig::default()));
        assert_eq!(cf_small.band_count(), 6);

        run_headless(|ui| {
            Plot::new("contourf_small").show(ui, |plot_ui| {
                plot_ui.contourf(cf_small);
            });
        });

        let n = 512usize;
        let bxs: Vec<f64> = (0..n).map(|i| i as f64 / n as f64 * 6.0).collect();
        let bys: Vec<f64> = (0..n).map(|i| i as f64 / n as f64 * 6.0).collect();
        let mut bvals = Vec::with_capacity(n * n);
        for &y in &bys {
            for &x in &bxs {
                bvals.push((x * 1.5).sin() + (y * 1.2).cos());
            }
        }
        let bgrid = GridBuffer::from_vec(bvals, n);

        let t0 = Instant::now();
        let cf_big = ContourF::new("big_512", bxs, bys, bgrid, ContourLevels::Count(10))
            .colormap(Colormap::Viridis);
        let _cb = cf_big.colorbar();
        run_headless(|ui| {
            Plot::new("contourf_big").show(ui, |plot_ui| {
                plot_ui.contourf(cf_big);
            });
        });
        assert!(t0.elapsed().as_secs_f64() < 1.0);
    }
}

#[cfg(feature = "stats")]
#[test]
fn hierarchical_clustering_dendrogram_and_clustermap_render() {
    use std::sync::Arc;

    // 6 observations forming two well-separated blocks: {0, 2, 4} around 0.0 and {1, 3, 5} around 10.0
    let data = [
        [0.0_f64, 0.1, -0.1],
        [10.0, 10.2, 9.9],
        [0.2, -0.1, 0.0],
        [9.8, 10.0, 10.1],
        [-0.1, 0.2, 0.1],
        [10.1, 9.9, 10.2],
    ];
    let slices: Vec<&[f64]> = data.iter().map(|r| r.as_slice()).collect();

    for metric in [
        DistanceMetric::Euclidean,
        DistanceMetric::Manhattan,
        DistanceMetric::Cosine,
        DistanceMetric::Correlation,
    ] {
        for linkage in [
            LinkageMethod::Single,
            LinkageMethod::Complete,
            LinkageMethod::Average,
            LinkageMethod::Ward,
        ] {
            let tree = agglomerative_cluster(&slices, metric, linkage).unwrap();
            assert_eq!(tree.n_leaves, 6);
            assert_eq!(tree.steps.len(), 5);
            let mut sorted = tree.leaf_order.clone();
            sorted.sort();
            assert_eq!(sorted, vec![0, 1, 2, 3, 4, 5]);
        }
    }

    let ward_tree = Arc::new(
        agglomerative_cluster(&slices, DistanceMetric::Euclidean, LinkageMethod::Ward).unwrap(),
    );
    // First 3 leaves in order must share parity (one cluster block)
    let first_parity = ward_tree.leaf_order[0] % 2;
    assert!(ward_tree.leaf_order[..3].iter().all(|&i| i % 2 == first_parity));

    // Verify safety limit error
    let err = agglomerative_cluster_with_limit(
        &slices,
        DistanceMetric::Euclidean,
        LinkageMethod::Ward,
        3,
    )
    .unwrap_err();
    assert_eq!(err, ClusterError::TooManyItems { count: 6, limit: 3 });

    for side in [
        DendrogramSide::Top,
        DendrogramSide::Bottom,
        DendrogramSide::Left,
        DendrogramSide::Right,
    ] {
        let d = Dendrogram::new("tree", Arc::clone(&ward_tree)).side(side);
        run_headless(|ui| {
            Plot::new("dendro_plot").show(ui, |plot_ui| {
                plot_ui.dendrogram(d);
            });
        });
    }

    #[cfg(feature = "colormaps")]
    {
        let flat: Vec<f64> = data.iter().flat_map(|r| r.iter().copied()).collect();
        let grid = GridBuffer::from_vec(flat, 3);
        let cmap = Clustermap::new("cmap_test", grid)
            .row_labels((0..6).map(|i| format!("r{i}")).collect())
            .col_labels((0..3).map(|i| format!("c{i}")).collect())
            .row_colors(vec![
                Color32::RED,
                Color32::BLUE,
                Color32::RED,
                Color32::BLUE,
                Color32::RED,
                Color32::BLUE,
            ])
            .z_score(ClusterScale::Cols);
        assert!(cmap.row_tree().is_some());
        assert!(cmap.col_tree().is_some());
        assert_eq!(cmap.reordered_grid().rows(), 6);
        assert_eq!(cmap.reordered_row_colors().len(), 6);

        run_headless(|ui| {
            cmap.show(ui);
        });
    }
}

#[test]
fn arrows_ext_barbs_and_streamplot_render() {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut us = Vec::new();
    let mut vs = Vec::new();
    for iy in 0..10 {
        for ix in 0..10 {
            let x = ix as f64 - 4.5;
            let y = iy as f64 - 4.5;
            xs.push(x);
            ys.push(y);
            us.push(-y);
            vs.push(x);
        }
    }

    #[cfg_attr(not(feature = "colormaps"), allow(unused_mut))]
    let mut arrows = ArrowsExt::new("quiver", xs.clone(), ys.clone(), us.clone(), vs.clone())
        .pivot(ArrowPivot::Mid)
        .angles(ArrowAngles::Uv)
        .quiver_key(QuiverKey {
            length: 5.0,
            label: "5 m/s".to_owned(),
            corner: Corner::RightTop,
        });
    #[cfg(feature = "colormaps")]
    {
        arrows = arrows.color_by_magnitude(Colormap::Viridis);
        assert!(arrows.colorbar().is_some());
    }

    let barbs = Barbs::new(
        "wind",
        vec![-3.0, -1.0, 1.0, 3.0, 0.0],
        vec![0.0, 0.0, 0.0, 0.0, 2.0],
        vec![0.5, 5.0, 15.0, 55.0, 65.0],
        vec![0.0, 0.0, 5.0, 10.0, -15.0],
    )
    .flip_barb(true);

    // Vortex grid for streamplot
    let gx: Vec<f64> = (-5..=5).map(|i| i as f64).collect();
    let gy: Vec<f64> = (-5..=5).map(|i| i as f64).collect();
    let mut ug = Vec::with_capacity(gx.len() * gy.len());
    let mut vg = Vec::with_capacity(gx.len() * gy.len());
    for &y in &gy {
        for &x in &gx {
            ug.push(-y);
            vg.push(x);
        }
    }
    let u_buf = GridBuffer::from_vec(ug, gx.len());
    let v_buf = GridBuffer::from_vec(vg, gx.len());
    #[cfg_attr(not(feature = "colormaps"), allow(unused_mut))]
    let mut stream = StreamPlot::new("vortex", &gx, &gy, &u_buf, &v_buf, StreamPlotConfig::default())
        .linewidth_by_speed(true);
    assert!(!stream.streamlines().is_empty());
    #[cfg(feature = "colormaps")]
    {
        stream = stream.color_by_speed(Colormap::Plasma);
        assert!(stream.colorbar().is_some());
    }

    run_headless(|ui| {
        Plot::new("flow_plot").data_aspect(1.0).show(ui, |plot_ui| {
            plot_ui.arrows_ext(arrows);
            plot_ui.barbs(barbs);
            plot_ui.stream_plot(stream);
        });
    });
}

#[cfg(feature = "signal")]
#[test]
fn spectrogram_bode_and_nyquist_signal_accuracy_and_render() {
    // 1. STFT peak detection on 125 Hz unit-amplitude sine at fs = 1000 Hz
    let fs = 1000.0_f64;
    let signal: Vec<f64> = (0..2048)
        .map(|n| (2.0 * std::f64::consts::PI * 125.0 * (n as f64) / fs).sin())
        .collect();
    let cfg = StftConfig {
        sample_rate: fs,
        nfft: 256,
        hop: 64,
        window: WindowFunction::Hann,
        scale: StftScale::Db,
        db_floor: -100.0,
        max_time_bins: 512,
    };
    let stft = compute_stft(&signal, &cfg);
    assert_eq!(stft.freqs.len(), 129);
    // Find row with highest max value in first interior frame
    let cols = stft.grid.cols();
    let mut best_row = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    for r in 0..stft.grid.rows() {
        let v = stft.grid.get(r, cols / 2).unwrap();
        if v > best_val {
            best_val = v;
            best_row = r;
        }
    }
    assert!(
        (stft.freqs[best_row] - 125.0).abs() < 4.5,
        "peak at {} Hz",
        stft.freqs[best_row]
    );
    assert!(best_val > -1.5 && best_val < 1.0, "peak dB = {best_val}");

    // 2. Bode + Nyquist on H(s) = 1 / (s^3 + 3 s^2 + 2 s) -> phase crosses -180 at w = sqrt(2), |H| = 1/6 (< 1)
    let freqs_rad: Vec<f64> = (0..200)
        .map(|i| 10.0_f64.powf(-1.5 + 3.0 * i as f64 / 199.0))
        .collect();
    let bode_plot = BodePlot::from_transfer_function(
        "plant",
        &[1.0],
        &[1.0, 3.0, 2.0, 0.0],
        &freqs_rad,
    );
    let data = bode_plot.data();
    let gm = data.margins.gain_margin_db.expect("expected gain margin");
    let pc = data.margins.phase_crossover_freq.expect("expected phase crossover");
    assert!((pc - 2.0_f64.sqrt()).abs() < 0.08, "w_pc={pc}");
    assert!((gm - 20.0 * 6.0_f64.log10()).abs() < 0.6, "gm={gm}");
    assert!(data.margins.phase_margin_deg.unwrap() > 40.0);

    let nyquist = NyquistPlot::from_transfer_function(
        "plant_nyq",
        &[1.0],
        &[1.0, 3.0, 2.0, 0.0],
        &freqs_rad[20..],
    );

    run_headless(|ui| {
        bode_plot.show(ui);
        Plot::new("nyq_plot").data_aspect(1.0).show(ui, |plot_ui| {
            plot_ui.nyquist_plot(nyquist);
        });
    });

    #[cfg(feature = "colormaps")]
    {
        let spec_lin = Spectrogram::from_stft("spec_lin", stft);
        let spec_log = Spectrogram::new("spec_log", &signal, cfg).log_frequency(true);
        let _cb = spec_lin.colorbar();
        run_headless(|ui| {
            Plot::new("spec_lin_plot").show(ui, |plot_ui| {
                plot_ui.spectrogram(&spec_lin);
            });
            PlotExt::new("spec_log_plot")
                .y_scale(AxisScale::log10())
                .configure(|p| p)
                .show(ui, |plot_ui| {
                    plot_ui.spectrogram(&spec_log);
                });
        });
    }
}
