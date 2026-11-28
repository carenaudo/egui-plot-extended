//! Grids, filled contours, hierarchical clustermaps, vector flow fields, and signal/control plots.

use eframe::egui;
use egui::{Color32, Stroke};
use egui_plot::{Corner, Legend};
use egui_plot_ext::prelude::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    ContoursAndMesh,
    FlowFields,
    Clustermap,
    SignalAndControl,
}

struct App {
    tab: Tab,
    spect_signal: Vec<f64>,
    freqs: Vec<f64>,
}

impl Default for App {
    fn default() -> Self {
        let fs = 1000.0;
        let spect_signal: Vec<f64> = (0..2048)
            .map(|i| {
                let t = i as f64 / fs;
                let chirp = 40.0 + 180.0 * t;
                (2.0 * std::f64::consts::PI * chirp * t).sin()
                    + 0.45 * (2.0 * std::f64::consts::PI * 310.0 * t).sin()
            })
            .collect();
        let freqs: Vec<f64> = (0..200)
            .map(|i| 10.0_f64.powf(-1.5 + 3.0 * (i as f64 / 199.0)))
            .collect();
        Self {
            tab: Tab::ContoursAndMesh,
            spect_signal,
            freqs,
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        egui::Panel::top("grid_tabs").show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut self.tab, Tab::ContoursAndMesh, "ContourF & PColorMesh");
                ui.selectable_value(&mut self.tab, Tab::FlowFields, "Quiver, Barbs & StreamPlot");
                ui.selectable_value(&mut self.tab, Tab::Clustermap, "Dendrogram & Clustermap");
                ui.selectable_value(
                    &mut self.tab,
                    Tab::SignalAndControl,
                    "Spectrogram, BodePlot & NyquistPlot",
                );
            });
        });

        egui::CentralPanel::default().show(ui, |ui| match self.tab {
            Tab::ContoursAndMesh => show_contours_and_mesh(ui),
            Tab::FlowFields => show_flow_fields(ui),
            Tab::Clustermap => show_clustermap(ui),
            Tab::SignalAndControl => self.show_signal_control(ui),
        });
    }
}

fn show_contours_and_mesh(ui: &mut egui::Ui) {
    let xs: Vec<f64> = (0..=40).map(|i| -3.0 + 0.15 * i as f64).collect();
    let ys: Vec<f64> = (0..=40).map(|i| -3.0 + 0.15 * i as f64).collect();
    let mut z = Vec::with_capacity(xs.len() * ys.len());
    for &y in &ys {
        for &x in &xs {
            z.push((x * 1.4).sin() * (y * 1.2).cos() + 0.15 * (x * x - y * y));
        }
    }
    let grid = GridBuffer::from_vec(z, xs.len());
    let cf = ContourF::new("wave", xs, ys, grid, ContourLevels::Count(10))
        .extend(ContourExtend::Both)
        .colormap(Colormap::RdBu)
        .line_overlay(true, Some(ClabelConfig::default()));

    ui.columns(2, |cols| {
        PlotExt::new("contourf_clabel")
            .theme(PlotTheme::publication_light())
            .x_label("x")
            .y_label("y")
            .colorbar(cf.colorbar(), ColorbarOrientation::Vertical)
            .show(&mut cols[0], |plot_ui| {
                plot_ui.contourf(cf);
            });

        let x_edges = vec![0.2, 0.5, 1.2, 2.6, 5.0, 9.0];
        let y_edges = vec![0.0, 1.0, 2.5, 4.5, 8.0];
        let pvals = GridBuffer::from_vec((0..20).map(|k| (k as f64 * 0.4).sin()).collect(), 5);
        PlotExt::new("pcolormesh_demo")
            .theme(PlotTheme::classic_matlab())
            .x_label("Stretched X")
            .y_label("Stretched Y")
            .show(&mut cols[1], |plot_ui| {
                plot_ui.pcolormesh(
                    PColorMesh::rectilinear("Rectilinear Mesh", x_edges, y_edges, pvals)
                        .colormap(Colormap::Viridis)
                        .edge_stroke(Some(Stroke::new(0.8, Color32::BLACK))),
                );
            });
    });
}

fn show_flow_fields(ui: &mut egui::Ui) {
    let coords: Vec<f64> = (-5..=5).map(|i| i as f64).collect();
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut u = Vec::new();
    let mut v = Vec::new();
    for &yv in &coords {
        for &xv in &coords {
            x.push(xv);
            y.push(yv);
            u.push(-yv);
            v.push(xv);
        }
    }
    let u_grid = GridBuffer::from_vec(u.clone(), coords.len());
    let v_grid = GridBuffer::from_vec(v.clone(), coords.len());

    ui.columns(2, |cols| {
        let arrows = ArrowsExt::new("Vortex Quiver", x, y, u, v)
            .pivot(ArrowPivot::Mid)
            .color_by_magnitude(Colormap::Viridis)
            .quiver_key(QuiverKey {
                length: 5.0,
                label: "5 m/s".into(),
                corner: Corner::RightTop,
            });
        PlotExt::new("quiver_plot")
            .configure(|p| p.data_aspect(1.0))
            .show(&mut cols[0], |plot_ui| {
                plot_ui.arrows_ext(arrows);
                plot_ui.barbs(Barbs::new(
                    "Wind Barbs",
                    vec![-4.0, 0.0, 4.0],
                    vec![-4.0, -4.0, -4.0],
                    vec![10.0, 25.0, 50.0],
                    vec![5.0, 10.0, -15.0],
                ));
            });

        let stream = StreamPlot::new(
            "Streamlines",
            &coords,
            &coords,
            &u_grid,
            &v_grid,
            StreamPlotConfig::default(),
        )
        .color_by_speed(Colormap::Plasma)
        .linewidth_by_speed(true);
        PlotExt::new("stream_plot")
            .theme(PlotTheme::dark_ide())
            .configure(|p| p.data_aspect(1.0))
            .show(&mut cols[1], |plot_ui| {
                plot_ui.stream_plot(stream);
            });
    });
}

fn show_clustermap(ui: &mut egui::Ui) {
    let data = [
        0.1, 0.2, 0.0, 8.5, 8.2,
        0.0, 0.1, 0.3, 8.1, 8.4,
        5.0, 4.8, 5.2, 1.2, 1.0,
        4.9, 5.1, 4.7, 1.1, 0.9,
        0.2, -0.1, 0.1, 7.9, 8.0,
        9.1, 8.9, 9.0, 0.3, 0.2,
    ];
    let grid = GridBuffer::from_vec(data.to_vec(), 5);
    Clustermap::new("clustermap_demo", grid)
        .row_labels((0..6).map(|i| format!("Gene {i}")).collect())
        .col_labels((0..5).map(|i| format!("Cond {i}")).collect())
        .z_score(ClusterScale::Cols)
        .show(ui);
}

impl App {
    fn show_signal_control(&self, ui: &mut egui::Ui) {
        let cfg = StftConfig {
            sample_rate: 1000.0,
            nfft: 256,
            hop: 48,
            window: WindowFunction::Hann,
            scale: StftScale::Db,
            db_floor: -80.0,
            max_time_bins: 512,
        };
        let spec = Spectrogram::new("Chirp STFT", &self.spect_signal, cfg);
        let bode =
            BodePlot::from_transfer_function("Plant H(s)", &[1.0], &[1.0, 3.0, 2.0, 0.0], &self.freqs);
        let nyq = NyquistPlot::from_transfer_function(
            "Nyquist",
            &[1.0],
            &[1.0, 3.0, 2.0, 0.0],
            &self.freqs[15..],
        );

        ui.columns(2, |cols| {
            PlotExt::new("spec_view")
                .theme(PlotTheme::dark_ide())
                .x_label("Time (s)")
                .y_label("Frequency (Hz)")
                .colorbar(spec.colorbar(), ColorbarOrientation::Vertical)
                .show(&mut cols[0], |plot_ui| {
                    plot_ui.spectrogram(&spec);
                });

            cols[1].vertical(|ui| {
                ui.allocate_ui(egui::vec2(ui.available_width(), ui.available_height() * 0.55), |ui| {
                    bode.show(ui);
                });
                PlotExt::new("nyquist_view")
                    .theme(PlotTheme::publication_light())
                    .x_label("Re(H)")
                    .y_label("Im(H)")
                    .configure(|p| p.data_aspect(1.0).legend(Legend::default()))
                    .show(ui, |plot_ui| {
                        plot_ui.nyquist_plot(nyq);
                    });
            });
        });
    }
}

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1160.0, 720.0]),
        renderer: eframe::Renderer::Glow,
        ..Default::default()
    };
    eframe::run_native(
        "egui_plot_ext — Grids, Contours, Flow & Signal/Control",
        options,
        Box::new(|_cc| Ok(Box::new(App::default()))),
    )
}
