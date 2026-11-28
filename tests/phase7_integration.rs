//! Phase 7 integration tests for `egui_plot_ext::plot3d`.

#![cfg(feature = "plot3d")]

use egui::Color32;
use egui_plot_ext::prelude::*;

#[test]
fn camera_projection_orthographic_and_perspective_depth_order() {
    let bounds = Bounds3D {
        min: [-1.0, -1.0, -1.0],
        max: [1.0, 1.0, 1.0],
    };

    for proj in [
        Projection3D::Orthographic,
        Projection3D::Perspective { fov_y_deg: 42.0 },
    ] {
        let cam = Camera3D::default().yaw(0.0).pitch(0.0).projection(proj);
        let view = ViewTransform3D::new(cam, [400, 300]);
        // At yaw = 0, pitch = 0, viewer sits on -Y looking toward +Y.
        let near_pt = view.project_data(&bounds, [0.0, -0.8, 0.0]).unwrap();
        let far_pt = view.project_data(&bounds, [0.0, 0.8, 0.0]).unwrap();
        assert!(
            near_pt[2] > far_pt[2],
            "near point depth ({}) must exceed far depth ({}) in {proj}",
            near_pt[2],
            far_pt[2]
        );
    }

    // Z-buffer overwrites far triangles when nearer triangles are drawn afterwards.
    let mut canvas = SoftwareCanvas3D::new(32, 32, Color32::WHITE);
    canvas.draw_triangle_flat(
        [[2.0, 2.0, 0.2], [28.0, 2.0, 0.2], [2.0, 28.0, 0.2]],
        Color32::BLUE,
        0.0,
    );
    canvas.draw_triangle_flat(
        [[2.0, 2.0, 0.9], [28.0, 2.0, 0.9], [2.0, 28.0, 0.9]],
        Color32::RED,
        0.0,
    );
    let idx = (6 * canvas.width() + 6) * 4;
    assert_eq!(&canvas.pixels()[idx..idx + 3], &[255, 0, 0]);
}

#[test]
fn surface_shading_wireframe_surfc_and_drag_lod() {
    let n = 64usize;
    let xs: Vec<f64> = (0..n).map(|i| -3.0 + 6.0 * (i as f64) / ((n - 1) as f64)).collect();
    let ys = xs.clone();
    let mut z = Vec::with_capacity(n * n);
    for &y in &ys {
        for &x in &xs {
            let r = (x * x + y * y).sqrt();
            z.push((r * 2.0).cos() * (-0.18 * r).exp());
        }
    }
    let grid = GridBuffer::from_vec(z, n);

    let plot = Plot3D::new("surface_surfc")
        .title("Damped Cosine Surface")
        .surface(
            SurfaceExt::new(xs.clone(), ys.clone(), grid.clone())
                .colormap(Colormap::Plasma)
                .shading(ShadingMode::SurfaceWithContours)
                .wireframe_overlay(true)
                .resolution_caps(64, 16),
        );

    let idle_frame = plot.render_rgba([320, 240], Camera3D::default(), false);
    let drag_frame = plot.render_rgba([320, 240], Camera3D::default(), true);
    assert_eq!(idle_frame.pixels.len(), 320 * 240 * 4);
    assert_eq!(drag_frame.pixels.len(), 320 * 240 * 4);
    assert!(idle_frame.colorbar.is_some());
    assert!(!idle_frame.labels.is_empty());
    // Coarse drag LOD vs fine idle resolution yields distinct rasterized pixels.
    assert_ne!(idle_frame.pixels, drag_frame.pixels);

    let wf_plot = Plot3D::new("wireframe_test").wireframe(
        Wireframe3D::new(xs, ys, grid)
            .colormap(Colormap::Turbo)
            .label("mesh"),
    );
    let wf_frame = wf_plot.render_rgba([240, 180], Camera3D::default(), false);
    assert!(wf_frame.pixels.as_chunks::<4>().0.iter().any(|px| px[..3] != [255, 255, 255]));
}

#[test]
fn mesh3d_quiver3d_bar3d_volume_slice_and_isosurface() {
    // 1. Sphere SDF -> Isosurface at r = 0.65
    let m = 16usize;
    let axis: Vec<f64> = (0..m).map(|i| -1.0 + 2.0 * (i as f64) / ((m - 1) as f64)).collect();
    let mut sdf = Vec::with_capacity(m * m * m);
    for &z in &axis {
        for &y in &axis {
            for &x in &axis {
                sdf.push((x * x + y * y + z * z).sqrt());
            }
        }
    }
    let radius = 0.65_f64;
    let iso = Isosurface::new(&axis, &axis, &axis, &sdf, radius).color(Color32::from_rgb(70, 150, 220));
    assert!(!iso.mesh().indices.is_empty());
    for &v in &iso.mesh().vertices {
        let r = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        assert!(
            (r - radius).abs() < 0.12,
            "isosurface vertex radius {r} deviated from target {radius}"
        );
    }

    // 2. VolumeSlice + Quiver3D + Bar3D + Contour3D inside one scene
    let vs = VolumeSlice::new(axis.clone(), axis.clone(), axis.clone(), sdf)
        .z_slice(0.0)
        .x_slice(0.0)
        .colormap(Colormap::Inferno);
    let bars = Bar3D::from_grid(
        &[-0.5, 0.5],
        &[-0.5, 0.5],
        &GridBuffer::from_vec(vec![0.2, 0.5, 0.4, 0.8], 2),
    );
    let quiver = Quiver3D::new(
        vec![0.0, 0.2],
        vec![0.0, -0.2],
        vec![0.1, 0.3],
        vec![0.3, -0.2],
        vec![0.2, 0.3],
        vec![0.4, 0.1],
    );
    let plot = Plot3D::new("composite_3d")
        .isosurface(iso)
        .volume_slice(vs)
        .bar3(bars)
        .quiver(quiver);
    let frame = plot.render_rgba([300, 240], Camera3D::default(), false);
    assert!(frame.pixels.as_chunks::<4>().0.iter().any(|px| px[..3] != [255, 255, 255]));
}

#[test]
fn plot3d_widget_interactive_cache_svg_and_png_export() {
    let xs = vec![-1.0, 0.0, 1.0];
    let ys = vec![-1.0, 0.0, 1.0];
    let grid = GridBuffer::from_vec(vec![0.0, 0.5, 1.0, 0.5, 1.2, 0.5, 1.0, 0.5, 0.0], 3);
    let plot = Plot3D::new("widget_3d")
        .title("3D Saddle & Helix")
        .theme(PlotTheme::dark_ide())
        .surface(SurfaceExt::new(xs, ys, grid).colormap(Colormap::Viridis))
        .line(Line3D::from_vecs(
            "helix",
            vec![-0.5, 0.0, 0.5],
            vec![-0.5, 0.5, -0.5],
            vec![0.2, 0.8, 1.1],
        ))
        .scatter(Scatter3D::from_vecs(
            "pts",
            vec![0.0, 0.6],
            vec![0.0, -0.4],
            vec![1.2, 0.9],
        ));

    let ctx = egui::Context::default();
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(520.0, 360.0))),
        ..Default::default()
    };
    let mut out1 = ctx.run_ui(input.clone(), |ui| {
        plot.clone().show(ui);
    });
    out1.textures_delta.clear();
    assert!(!out1.shapes.is_empty());

    // Second identical frame hits the texture cache without re-uploading.
    let mut out2 = ctx.run_ui(input, |ui| {
        plot.clone().show(ui);
    });
    assert!(out2.textures_delta.set.is_empty());
    out2.textures_delta.clear();

    #[cfg(feature = "export-svg")]
    {
        let svg = plot.to_svg(600.0, 420.0, Camera3D::default());
        assert!(svg.contains("<svg "));
        assert!(svg.contains("3D Saddle &amp; Helix"));
        assert!(svg.contains("data:image/png;base64,"));
        assert!(svg.contains("linearGradient"));
    }

    #[cfg(feature = "export-png")]
    {
        let png = plot.to_png(600.0, 420.0, 2.0, Camera3D::default()).unwrap();
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(png.len() > 2_000);
    }
}

#[cfg(feature = "plot3d-wgpu")]
#[test]
fn wgpu_backend_renders_or_falls_back_cleanly() {
    let xs = vec![0.0, 1.0, 2.0];
    let ys = vec![0.0, 1.0, 2.0];
    let grid = GridBuffer::from_vec(vec![0.0, 1.0, 0.5, 1.0, 2.0, 1.0, 0.5, 1.0, 0.0], 3);
    let plot = Plot3D::new("wgpu_3d")
        .backend(RenderBackend3D::WgpuAuto)
        .surface(SurfaceExt::new(xs, ys, grid));
    let frame = plot.render_rgba([200, 160], Camera3D::default(), false);
    assert_eq!(frame.pixels.len(), 200 * 160 * 4);
    assert_eq!(frame.used_gpu, Wgpu3DRenderer::cached_adapter_info().is_ok());
}

#[cfg(feature = "plot3d-wgpu")]
#[test]
fn wgpu_renderer_depth_and_surface_match_cpu() {
    let renderer = match Wgpu3DRenderer::try_new() {
        Ok(r) => r,
        Err(Wgpu3DError::NoAdapter) => {
            eprintln!("skipping strict GPU assertions: Wgpu3DError::NoAdapter");
            return;
        }
        Err(err) => panic!("unexpected wgpu initialization error: {err}"),
    };
    println!("wgpu adapter: {}", renderer.adapter_info());

    // 1. Direct offscreen Z-buffer occlusion check (far blue quad then near red quad -> center pixel red).
    let cam = Camera3D::default().yaw(0.0).pitch(0.0);
    let view = ViewTransform3D::new(cam, [64, 64]);
    let mut mesh = GpuMeshData::default();
    let far_y = 0.6_f32;
    let near_y = -0.6_f32;
    let blue = [0.0_f32, 0.0, 1.0, 1.0];
    let red = [1.0_f32, 0.0, 0.0, 1.0];
    let far_quad = [
        [-0.7_f32, far_y, -0.7],
        [0.7, far_y, -0.7],
        [0.7, far_y, 0.7],
        [-0.7, far_y, 0.7],
    ];
    let near_quad = [
        [-0.7_f32, near_y, -0.7],
        [0.7, near_y, -0.7],
        [0.7, near_y, 0.7],
        [-0.7, near_y, 0.7],
    ];
    for idx in [0usize, 1, 2, 0, 2, 3] {
        let p = far_quad[idx];
        mesh.tri_vertices
            .push([p[0], p[1], p[2], 0.0, 0.0, 0.0, blue[0], blue[1], blue[2], blue[3]]);
    }
    for idx in [0usize, 1, 2, 0, 2, 3] {
        let p = near_quad[idx];
        mesh.tri_vertices
            .push([p[0], p[1], p[2], 0.0, 0.0, 0.0, red[0], red[1], red[2], red[3]]);
    }
    let rgba = renderer
        .render_offscreen(
            [64, 64],
            Color32::WHITE,
            view.wgpu_mvp_col_major(),
            Lighting3D::default(),
            &mesh,
        )
        .expect("offscreen z-buffer render");
    let center = (32 * 64 + 32) * 4;
    assert_eq!(&rgba[center..center + 3], &[255, 0, 0]);

    // 2. Scene parity check vs CPU rasterizer under both Orthographic and Perspective projections.
    let n = 48usize;
    let axis: Vec<f64> = (0..n).map(|i| -3.0 + 6.0 * (i as f64) / ((n - 1) as f64)).collect();
    let mut z = Vec::with_capacity(n * n);
    for &y in &axis {
        for &x in &axis {
            let r = (x * x + y * y).sqrt();
            z.push((r * 2.1).cos() * (-0.2 * r).exp());
        }
    }
    let grid = GridBuffer::from_vec(z, n);
    let bg = PlotTheme::publication_light().background.to_srgba_unmultiplied();

    for proj in [
        Projection3D::Orthographic,
        Projection3D::Perspective { fov_y_deg: 42.0 },
    ] {
        let cam = Camera3D::default().projection(proj);
        let base = Plot3D::new("parity_surface")
            .theme(PlotTheme::publication_light())
            .camera(cam)
            .surface(
                SurfaceExt::new(axis.clone(), axis.clone(), grid.clone())
                    .colormap(Colormap::Plasma)
                    .shading(ShadingMode::SurfaceWithContours)
                    .wireframe_overlay(true)
                    .resolution_caps(48, 24),
            );
        let cpu_frame = base.clone().backend(RenderBackend3D::Cpu).render_rgba([400, 300], cam, false);
        let gpu_frame = base.backend(RenderBackend3D::WgpuAuto).render_rgba([400, 300], cam, false);
        assert!(!cpu_frame.used_gpu);
        assert!(gpu_frame.used_gpu);
        assert!(!gpu_frame.labels.is_empty());

        let mut abs_diff_sum = 0_u64;
        let mut inter = 0_u64;
        let mut union = 0_u64;
        let mut gpu_fg = 0_u64;
        for (cpx, gpx) in cpu_frame
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .zip(gpu_frame.pixels.as_chunks::<4>().0.iter())
        {
            for ch in 0..3 {
                abs_diff_sum += u64::from(cpx[ch].abs_diff(gpx[ch]));
            }
            let c_fg = u16::from(cpx[0].abs_diff(bg[0]))
                + u16::from(cpx[1].abs_diff(bg[1]))
                + u16::from(cpx[2].abs_diff(bg[2]))
                > 6;
            let g_fg = u16::from(gpx[0].abs_diff(bg[0]))
                + u16::from(gpx[1].abs_diff(bg[1]))
                + u16::from(gpx[2].abs_diff(bg[2]))
                > 6;
            if g_fg {
                gpu_fg += 1;
            }
            if c_fg && g_fg {
                inter += 1;
            }
            if c_fg || g_fg {
                union += 1;
            }
        }
        let mean_diff = abs_diff_sum as f64 / (400.0 * 300.0 * 3.0);
        let iou = inter as f64 / (union.max(1) as f64);
        println!("proj={proj:?}: mean_rgb_diff={mean_diff:.2}, fg_iou={iou:.4}, gpu_fg={gpu_fg}");
        assert!(gpu_fg > 5_000, "GPU foreground too small ({gpu_fg})");
        assert!(mean_diff < 18.0, "CPU vs GPU mean RGB diff too large: {mean_diff:.2}");
        assert!(iou > 0.80, "CPU vs GPU foreground IoU too low: {iou:.4}");
    }
}
