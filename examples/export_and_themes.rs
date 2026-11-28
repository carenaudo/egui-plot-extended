//! Headless SVG and high-DPI PNG figure export across all 5 built-in `PlotThemePreset`s.
//!
//! Run with: `cargo run --example export_and_themes --features export-png`

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use egui::Color32;
use egui_plot_ext::plot3d::Camera3D;
use egui_plot_ext::prelude::*;

fn main() {
    let out_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/export_demo");
    fs::create_dir_all(&out_dir).expect("create output directory");

    let xs: Vec<f64> = (0..180).map(|i| i as f64 * 0.05).collect();
    let y1: Vec<f64> = xs.iter().map(|&x| (x * 1.3).sin()).collect();
    let y2: Vec<f64> = xs.iter().map(|&x| (x * 0.8).cos() * 0.8).collect();
    let obs: Arc<[f64]> = Arc::from((0..500).map(|i| (i as f64 * 0.13).sin() * 1.4).collect::<Vec<_>>());

    for preset in [
        PlotThemePreset::PublicationLight,
        PlotThemePreset::ClassicMatlab,
        PlotThemePreset::SeabornDarkgrid,
        PlotThemePreset::SeabornWhitegrid,
        PlotThemePreset::DarkIde,
    ] {
        let theme = PlotTheme::from_preset(preset);
        let mut fig = FigureExporter::new()
            .size(720.0, 440.0)
            .theme(theme.clone())
            .title(format!("Theme: {}", preset.as_str()))
            .xlabel("Time (s)")
            .ylabel("Amplitude")
            .item(
                LineExt::from_vecs("sin(1.3x)", xs.clone(), y1.clone())
                    .color(theme.color(0))
                    .width(2.0),
            )
            .item(
                LineExt::from_vecs("0.8 cos(0.8x)", xs.clone(), y2.clone())
                    .color(theme.color(1))
                    .width(2.0),
            );
        let _ = &mut fig;

        let svg_path = out_dir.join(format!("theme_{}.svg", preset.as_str()));
        fs::write(&svg_path, fig.to_svg()).expect("write svg");

        let png_path = out_dir.join(format!("theme_{}_2x.png", preset.as_str()));
        fs::write(&png_path, fig.to_png(2.0).expect("encode png")).expect("write png");
        println!("Wrote {} & {}", svg_path.display(), png_path.display());
    }

    // Export composed 1x2 subplot with Histogram + SurfaceExt 3D PNG
    let left = FigureExporter::new()
        .theme(PlotTheme::publication_light())
        .title("Sample Distribution")
        .xlabel("Value")
        .ylabel("Count")
        .item(Histogram::new("Samples", obs).bin_rule(BinRule::FreedmanDiaconis));
    let right = FigureExporter::new()
        .theme(PlotTheme::classic_matlab())
        .title("Damped Wave")
        .xlabel("x")
        .ylabel("y")
        .item(
            LineExt::from_vecs("wave", xs, y1)
                .color(Color32::from_rgb(0, 114, 189))
                .width(2.0),
        );

    let mut sub = SubplotExporter::new(1, 2);
    sub.set_panel(0, 0, left);
    sub.set_panel(0, 1, right);
    fs::write(out_dir.join("subplot_2x1.svg"), sub.to_svg()).expect("write subplot svg");
    fs::write(
        out_dir.join("subplot_2x1_2x.png"),
        sub.to_png(2.0).expect("encode subplot png"),
    )
    .expect("write subplot png");

    // Export 3D SurfaceExt to both SVG and high-DPI PNG
    let gx: Vec<f64> = (-12..=12).map(|i| i as f64 * 0.25).collect();
    let mut zv = Vec::with_capacity(gx.len() * gx.len());
    for &y in &gx {
        for &x in &gx {
            let r = (x * x + y * y).sqrt();
            zv.push((r * 1.8).cos() * (-0.2 * r).exp());
        }
    }
    let plot3d = Plot3D::new("export_3d")
        .title("3D Surface Export")
        .surface(
            SurfaceExt::new(gx.clone(), gx, GridBuffer::from_vec(zv, 25))
                .colormap(Colormap::Plasma)
                .shading(ShadingMode::SurfaceWithContours),
        );
    fs::write(
        out_dir.join("surface3d.svg"),
        plot3d.to_svg(640.0, 460.0, Camera3D::default()),
    )
    .expect("write 3d svg");
    fs::write(
        out_dir.join("surface3d_2x.png"),
        plot3d
            .to_png(640.0, 460.0, 2.0, Camera3D::default())
            .expect("encode 3d png"),
    )
    .expect("write 3d png");
    println!("Exported all themes, subplots, and 3D assets into {}", out_dir.display());
}
