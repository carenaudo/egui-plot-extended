//! Integration tests for `egui_plot_ext` Phase 6: theme presets, unified SVG/PNG export, and golden-image regression.

#[cfg(feature = "export-svg")]
use egui::Color32;
use egui::{Pos2, RawInput, Rect, vec2};
#[cfg(feature = "export-svg")]
use egui_plot::PlotBounds;
use egui_plot_ext::prelude::*;

fn run_headless(build: impl FnMut(&mut egui::Ui)) -> egui::FullOutput {
    let ctx = egui::Context::default();
    let input = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900.0, 560.0))),
        ..Default::default()
    };
    let mut out = ctx.run_ui(input, build);
    out.textures_delta.clear();
    out
}

#[test]
fn theme_presets_style_plot_ext_and_resolve_by_name() {
    let presets = [
        ("publication_light", PlotThemePreset::PublicationLight),
        ("classic_matlab", PlotThemePreset::ClassicMatlab),
        ("seaborn_darkgrid", PlotThemePreset::SeabornDarkgrid),
        ("seaborn_whitegrid", PlotThemePreset::SeabornWhitegrid),
        ("dark_ide", PlotThemePreset::DarkIde),
    ];

    for (name, preset) in presets {
        assert_eq!(PlotThemePreset::from_name(name), Some(preset));
        let theme = PlotTheme::from_preset(preset);
        assert_eq!(theme.is_dark, preset == PlotThemePreset::DarkIde);
        let out = run_headless(|ui| {
            PlotExt::new(name)
                .theme(theme.clone())
                .x_label("Time (s)")
                .y_label("Signal")
                .show(ui, |plot_ui| {
                    plot_ui.add(
                        LineExt::from_vecs("wave", vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 0.5])
                            .color(theme.color(0)),
                    );
                });
        });
        assert!(!out.shapes.is_empty());
    }
    assert_eq!(PlotThemePreset::from_name("dark"), Some(PlotThemePreset::DarkIde));
    assert_eq!(PlotThemePreset::from_name("matlab"), Some(PlotThemePreset::ClassicMatlab));
}

#[cfg(feature = "export-svg")]
#[test]
fn unified_svg_export_covers_plot_items_scales_colorbar_and_subplots() {
    use std::sync::Arc;

    let mut fig = FigureExporter::new()
        .size(800.0, 500.0)
        .theme(PlotTheme::publication_light())
        .title("Spectrum <1> & Fit")
        .xlabel("Frequency (Hz)")
        .ylabel("Amplitude")
        .x_scale(AxisScale::log10())
        .item(
            LineExt::from_vecs("sig <a&b>", vec![0.0, 1.0, 2.0], vec![0.2, 1.1, 0.7])
                .color(Color32::from_rgb(31, 119, 180)),
        )
        .item(PointsExt::from_vecs("peaks", vec![1.0], vec![1.1]).radius(4.0))
        .item(FilledAreaExt::from_vecs(
            "band",
            vec![0.0, 1.0, 2.0],
            vec![0.0, 0.2, 0.1],
            vec![0.4, 1.3, 0.9],
        ))
        .item(
            ErrorBars::new(
                "err",
                SeriesBuffer::from_vecs(vec![0.5, 1.5], vec![0.6, 0.9]),
            )
            .y_err(Arc::from(vec![0.1, 0.15])),
        )
        .item(ArrowsExt::new(
            "flow",
            vec![0.5, 1.5],
            vec![0.4, 0.5],
            vec![0.2, 0.2],
            vec![0.1, -0.1],
        ));

    #[cfg(feature = "stats")]
    {
        fig = fig
            .item(Histogram::new(
                "hist",
                Arc::from(vec![0.2, 0.4, 0.5, 0.9, 1.2, 1.5, 1.7]),
            ))
            .item(
                BoxPlotExt::new("boxes")
                    .group(0.3, Arc::from(vec![0.2, 0.5, 0.7, 0.9])),
            )
            .item(ViolinPlot::new("violin").group(
                1.6,
                Arc::from(vec![0.4, 0.6, 0.7, 0.8, 0.9, 1.1]),
                Color32::from_rgb(44, 160, 44),
            ));
    }

    #[cfg(feature = "colormaps")]
    {
        let grid = GridBuffer::from_vec(vec![0.1, 0.4, 0.7, 1.0], 2);
        fig = fig
            .item(
                HeatmapExt::new("grid", grid.clone())
                    .extent(0.0, 2.0, 0.0, 1.2)
                    .colormap(Colormap::Plasma),
            )
            .item(Contour::from_grid("iso", &grid, ContourLevels::Count(4)))
            .item(ContourF::from_grid("bands", &grid, ContourLevels::Count(4)))
            .colorbar(Colorbar::new(Colormap::Plasma, 0.1, 1.0).title("Power"));
    }

    #[cfg(feature = "triangulation")]
    {
        fig = fig.item(TriPlot::from_points(
            "mesh",
            &[[0.1, 0.2], [1.8, 0.2], [1.0, 1.0]],
        ));
    }

    fig = fig.bounds(PlotBounds::from_min_max([0.0, 0.0], [2.0, 1.4]));
    let svg = fig.to_svg();
    assert!(svg.starts_with("<svg "), "missing <svg> root");
    assert!(svg.contains("</svg>"));
    assert!(svg.contains("Spectrum &lt;1&gt; &amp; Fit"));
    assert!(svg.contains("sig &lt;a&amp;b&gt;"));
    assert!(svg.contains("<clipPath"));
    assert!(svg.contains("<path"));
    assert!(svg.contains("<line"));
    assert!(svg.contains("<polygon"));
    #[cfg(feature = "triangulation")]
    assert!(svg.contains("<circle"));
    assert!(svg.contains("rotate(-90.00"));
    #[cfg(feature = "colormaps")]
    {
        assert!(svg.contains("<linearGradient"));
        assert!(svg.contains("data:image/png;base64,"));
        assert!(svg.contains("Power"));
    }

    let mut sub = SubplotExporter::new(1, 2)
        .panel_size(800.0, 500.0)
        .panel(0, 0, fig)
        .panel(
            0,
            1,
            FigureExporter::new()
                .title("Panel B")
                .item(LineExt::from_vecs("b", vec![0.0, 1.0], vec![1.0, 0.0])),
        );
    let multi_svg = sub.to_svg();
    assert!(multi_svg.contains("x=\"800\""));
    assert!(multi_svg.contains("Panel B"));
}

#[cfg(feature = "export-svg")]
#[test]
fn widget_capture_exports_non_cartesian_and_hierarchical_to_svg() {
    let polar_svg = export_ui_to_svg(480.0, 400.0, &PlotTheme::seaborn_darkgrid(), |ui| {
        PolarPlot::new("polar")
            .add_series(PolarSeries::Line {
                name: "rose".into(),
                theta: (0..24).map(|k| k as f64 * 15.0).collect(),
                r: (0..24).map(|k| 1.0 + 0.5 * (k as f64 * 0.4).sin()).collect(),
                color: Color32::from_rgb(0, 114, 189),
                width: 1.5,
                closed: true,
                fill_alpha: Some(0.2),
            })
            .show(ui);
    });
    assert!(polar_svg.contains("<svg "));
    assert!(polar_svg.contains("<path "));

    let pie_svg = export_ui_to_svg(440.0, 360.0, &PlotTheme::publication_light(), |ui| {
        PieChart::new(
            "pie",
            vec!["A".into(), "B".into(), "C".into()],
            vec![40.0, 35.0, 25.0],
        )
        .show(ui);
    });
    assert!(pie_svg.contains("A"));
    assert!(pie_svg.contains("<polygon") || pie_svg.contains("<path"));
}

#[cfg(feature = "export-png")]
#[test]
fn golden_image_png_regression_light_and_dark_themes_and_high_dpi() {
    let make_fig = |theme: PlotTheme| {
        #[allow(unused_mut)]
        let mut fig = FigureExporter::new()
            .size(400.0, 260.0)
            .theme(theme.clone())
            .title("Golden Check")
            .xlabel("X")
            .ylabel("Y")
            .bounds(PlotBounds::from_min_max([0.0, 0.0], [10.0, 10.0]))
            .item(
                LineExt::from_vecs("y=x", vec![0.0, 5.0, 10.0], vec![0.0, 7.0, 9.0])
                    .color(theme.color(0))
                    .width(2.0),
            );
        #[cfg(feature = "colormaps")]
        {
            let grid = GridBuffer::from_vec(vec![0.0, 0.5, 0.5, 1.0], 2);
            fig = fig
                .item(
                    HeatmapExt::new("hm", grid)
                        .extent(1.0, 4.0, 1.0, 4.0)
                        .colormap(Colormap::Viridis),
                )
                .colorbar(Colorbar::new(Colormap::Viridis, 0.0, 1.0));
        }
        fig
    };

    // Light vs Dark background & deterministic repeatability at 1x
    let png_light_1 = make_fig(PlotTheme::publication_light()).to_png(1.0).unwrap();
    let png_light_2 = make_fig(PlotTheme::publication_light()).to_png(1.0).unwrap();
    assert_eq!(png_light_1, png_light_2, "PNG export must be deterministic");

    let img_light = image::load_from_memory(&png_light_1).unwrap().to_rgba8();
    assert_eq!(img_light.dimensions(), (400, 260));
    assert_eq!(img_light.get_pixel(2, 2).0, [255, 255, 255, 255]);
    assert!(img_light.pixels().any(|p| p.0 != [255, 255, 255, 255]));

    let png_dark = make_fig(PlotTheme::dark_ide()).to_png(2.0).unwrap();
    let img_dark = image::load_from_memory(&png_dark).unwrap().to_rgba8();
    assert_eq!(img_dark.dimensions(), (800, 520));
    assert_eq!(img_dark.get_pixel(4, 4).0, [22, 25, 31, 255]);
    assert!(img_dark.pixels().any(|p| p.0 != [22, 25, 31, 255]));

    // Widget PNG capture at 2x DPI (SankeyPlot)
    let sankey_png = export_ui_to_png(360.0, 240.0, 2.0, &PlotTheme::seaborn_whitegrid(), |ui| {
        let links = vec![
            SankeyLink {
                source: 0,
                target: 1,
                value: 10.0,
                color: None,
            },
            SankeyLink {
                source: 1,
                target: 2,
                value: 7.0,
                color: None,
            },
        ];
        SankeyPlot::new(
            "sankey",
            vec!["Input".into(), "Core".into(), "Out".into()],
            links.clone(),
        )
        .show(ui);
    })
    .unwrap();
    let sankey_img = image::load_from_memory(&sankey_png).unwrap().to_rgba8();
    assert_eq!(sankey_img.dimensions(), (720, 480));
    assert!(sankey_img.pixels().any(|p| p.0 != [255, 255, 255, 255]));
}
