//! Multi-plot layout engines: `Subplots`, `FacetGrid`, `JointGrid`, `PairGrid`/`CornerPlot`, and `StackedPlot`.

use std::sync::Arc;

use eframe::egui;
use egui::{Color32, vec2};
use egui_plot_ext::prelude::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    SubplotsGrid,
    Facet,
    Joint,
    Pair,
    Stacked,
}

struct App {
    tab: Tab,
    x: Arc<[f64]>,
    y: Arc<[f64]>,
    z: Arc<[f64]>,
    hue: Vec<String>,
}

impl Default for App {
    fn default() -> Self {
        let n = 160usize;
        let x: Vec<f64> = (0..n).map(|i| i as f64 * 0.04).collect();
        let y: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, &xv)| 0.8 * xv + ((i % 7) as f64 - 3.0) * 0.28)
            .collect();
        let z: Vec<f64> = x.iter().map(|&xv| (xv * 1.8).sin() + 0.3 * xv).collect();
        let hue: Vec<String> = (0..n)
            .map(|i| if i % 2 == 0 { "Group A" } else { "Group B" }.to_owned())
            .collect();
        Self {
            tab: Tab::SubplotsGrid,
            x: Arc::from(x),
            y: Arc::from(y),
            z: Arc::from(z),
            hue,
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        egui::Panel::top("layout_tabs").show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut self.tab, Tab::SubplotsGrid, "Subplots (GridSpec)");
                ui.selectable_value(&mut self.tab, Tab::Facet, "FacetGrid");
                ui.selectable_value(&mut self.tab, Tab::Joint, "JointGrid");
                ui.selectable_value(&mut self.tab, Tab::Pair, "PairGrid / CornerPlot");
                ui.selectable_value(&mut self.tab, Tab::Stacked, "StackedPlot");
            });
        });

        egui::CentralPanel::default().show(ui, |ui| match self.tab {
            Tab::SubplotsGrid => self.show_subplots(ui),
            Tab::Facet => self.show_facet_grid(ui),
            Tab::Joint => self.show_joint_grid(ui),
            Tab::Pair => self.show_pair_grid(ui),
            Tab::Stacked => self.show_stacked_plot(ui),
        });
    }
}

impl App {
    fn show_subplots(&self, ui: &mut egui::Ui) {
        let cells = [
            GridCell::span(0, 0, 1, 2),
            GridCell::new(0, 2),
            GridCell::new(1, 0),
            GridCell::span(1, 1, 1, 2),
        ];
        Subplots::new("subplots_demo", 2, 3)
            .width_ratios(vec![1.5, 1.0, 1.0])
            .spacing(vec2(10.0, 10.0))
            .share_x(ShareAxis::Cols)
            .title("GridSpec with Spanning Cells")
            .x_label("t")
            .y_label("Signal")
            .show_cells(ui, &cells, |ui, idx, _slot, plot| {
                let buf = SeriesBuffer::from_arcs(Arc::clone(&self.x), Arc::clone(&self.z));
                plot.show(ui, |plot_ui| {
                    plot_ui.line_ext(LineExt::new(format!("Channel {idx}"), buf));
                });
            });
    }

    fn show_facet_grid(&self, ui: &mut egui::Ui) {
        let n = 60usize;
        let rows: Vec<&str> = (0..n).map(|i| if i < 30 { "Train" } else { "Test" }).collect();
        let cols: Vec<&str> = (0..n)
            .map(|i| match i % 3 {
                0 => "Low",
                1 => "Med",
                _ => "High",
            })
            .collect();
        let hues: Vec<&str> = (0..n).map(|i| if i % 2 == 0 { "A" } else { "B" }).collect();
        let xs: Vec<f64> = (0..n).map(|i| i as f64 * 0.2).collect();
        let ys: Vec<f64> = xs.iter().map(|&v| (v * 0.7).sin() + 0.1 * v).collect();

        let prepared = FacetGrid::new("facet_demo", n)
            .row_var("Split", &rows)
            .col_var("Regime", &cols)
            .hue_var("Arm", &hues)
            .title("FacetGrid (2x3 with Hue)")
            .build()
            .expect("valid facet grid");

        prepared.show(ui, |plot_ui, slice| {
            for (gi, hg) in slice.hue_groups().iter().enumerate() {
                let gx = slice.gather_hue(&xs, gi);
                let gy = slice.gather_hue(&ys, gi);
                plot_ui.points_ext(
                    PointsExt::new(&hg.hue_key, SeriesBuffer::from_vecs(gx, gy))
                        .color(hg.color)
                        .radius(3.5)
                        .id(("facet_pt", slice.row_idx(), slice.col_idx(), gi)),
                );
            }
        });
    }

    fn show_joint_grid(&self, ui: &mut egui::Ui) {
        JointGrid::new("joint_demo", Arc::clone(&self.x), Arc::clone(&self.y))
            .hue(self.hue.clone())
            .kind(JointKind::Reg)
            .marginal_kind(MarginalKind::HistKde)
            .ratio(4.5)
            .title("JointGrid with Marginal Hist+KDE & Regression")
            .show(ui);
    }

    fn show_pair_grid(&self, ui: &mut egui::Ui) {
        PairGrid::new(
            "pair_corner_demo",
            vec![
                ("X", Arc::clone(&self.x)),
                ("Y", Arc::clone(&self.y)),
                ("Z", Arc::clone(&self.z)),
            ],
        )
        .hue(self.hue.clone())
        .corner(true)
        .lower_kind(PairOffDiagKind::Scatter)
        .build()
        .expect("valid pair grid")
        .show(ui);
    }

    fn show_stacked_plot(&self, ui: &mut egui::Ui) {
        StackedPlot::new("stacked_demo", Arc::clone(&self.x))
            .channel("Reference", Arc::clone(&self.y))
            .add_channel(
                StackedChannel::new("Oscillation", Arc::clone(&self.z))
                    .color(Color32::from_rgb(217, 83, 25))
                    .stroke_width(2.0),
            )
            .alternate_y_axes(true)
            .zero_gap(true)
            .x_label("Time (s)")
            .title("Synchronized Shared-X StackedPlot")
            .show(ui);
    }
}

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1100.0, 720.0]),
        renderer: eframe::Renderer::Glow,
        ..Default::default()
    };
    eframe::run_native(
        "egui_plot_ext — Multi-Plot Figure Layouts",
        options,
        Box::new(|_cc| Ok(Box::new(App::default()))),
    )
}
