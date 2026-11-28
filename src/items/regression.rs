use std::sync::Arc;

use egui::Color32;
use egui_plot::{HLine, PlotUi};

use crate::items::DEFAULT_PALETTE as PALETTE_MATLAB;
use crate::data::SeriesBuffer;
use crate::items::{ErrorBarStyle, ErrorBars, FilledAreaExt, LineExt, PointsExt};
use crate::stats::{RegMethod, compute_category_stat, BarError, BarEstimator, fit_regression};

/// Regression scatter + fitted smooth curve + optional confidence band (`sns.regplot`, `geom_smooth`).
pub struct RegPlot {
    name: String,
    x: Arc<[f64]>,
    y: Arc<[f64]>,
    method: RegMethod,
    ci_level: Option<f64>,
    show_scatter: bool,
    x_bins: Option<usize>,
    eval_points: usize,
    color: Color32,
}

impl RegPlot {
    /// Creates a [`RegPlot`] with OLS linear fit and 95% confidence band.
    #[must_use]
    pub fn new(name: impl Into<String>, x: Arc<[f64]>, y: Arc<[f64]>) -> Self {
        Self {
            name: name.into(),
            x,
            y,
            method: RegMethod::Ols,
            ci_level: Some(0.95),
            show_scatter: true,
            x_bins: None,
            eval_points: 120,
            color: PALETTE_MATLAB[0],
        }
    }

    /// Sets the [`RegMethod`] (`Ols`, `Polynomial`, `RobustHuber`, `Logistic`, `Loess`).
    #[must_use]
    pub const fn method(mut self, method: RegMethod) -> Self {
        self.method = method;
        self
    }

    /// Sets confidence interval level (e.g., `Some(0.95)`) or `None` to hide band.
    #[must_use]
    pub const fn ci_level(mut self, level: Option<f64>) -> Self {
        self.ci_level = level;
        self
    }

    /// Toggles raw scatter points (default `true`).
    #[must_use]
    pub const fn show_scatter(mut self, show: bool) -> Self {
        self.show_scatter = show;
        self
    }

    /// Bins observations into `bins` X-quantiles shown as mean ± SE error bars instead of raw points.
    #[must_use]
    pub const fn x_bins(mut self, bins: Option<usize>) -> Self {
        self.x_bins = bins;
        self
    }

    /// Sets color for points, fitted line, and CI band.
    #[must_use]
    pub fn color(mut self, color: impl Into<Color32>) -> Self {
        self.color = color.into();
        self
    }

    /// Fits the regression model and adds points/bins, CI band, and fitted curve to `plot_ui`.
    pub fn add_to(self, plot_ui: &mut PlotUi<'_>) {
        if self.show_scatter {
            if let Some(nbins) = self.x_bins.filter(|&b| b >= 2) {
                let mut pairs: Vec<(f64, f64)> = self
                    .x
                    .iter()
                    .copied()
                    .zip(self.y.iter().copied())
                    .filter(|(a, b)| a.is_finite() && b.is_finite())
                    .collect();
                pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
                if !pairs.is_empty() {
                    let chunk = pairs.len().div_ceil(nbins);
                    let mut bx = Vec::new();
                    let mut by = Vec::new();
                    let mut blo = Vec::new();
                    let mut bhi = Vec::new();
                    for c in pairs.chunks(chunk) {
                        let xm = c.iter().map(|p| p.0).sum::<f64>() / c.len() as f64;
                        let ys: Vec<f64> = c.iter().map(|p| p.1).collect();
                        if let Some(st) = compute_category_stat(&ys, BarEstimator::Mean, BarError::StdErr) {
                            bx.push(xm);
                            by.push(st.estimate);
                            blo.push(st.err_low);
                            bhi.push(st.err_high);
                        }
                    }
                    let buf = SeriesBuffer::from_vecs(bx, by);
                    plot_ui.add(
                        PointsExt::new(format!("{} (binned)", self.name), buf.clone())
                            .color(self.color)
                            .radius(3.5)
                            .id(("reg_bin_pts", &self.name)),
                    );
                    plot_ui.add(
                        ErrorBars::new(format!("{} (bin SE)", self.name), buf)
                            .y_err_asym(Arc::from(blo), Arc::from(bhi))
                            .style(ErrorBarStyle::Whisker)
                            .color(self.color)
                            .id(("reg_bin_err", &self.name)),
                    );
                }
            } else {
                plot_ui.add(
                    PointsExt::new(
                        format!("{} (data)", self.name),
                        SeriesBuffer::from_arcs(Arc::clone(&self.x), Arc::clone(&self.y)),
                    )
                    .color(self.color.linear_multiply(0.65))
                    .radius(2.8)
                    .id(("reg_pts", &self.name)),
                );
            }
        }

        if let Some(fit) = fit_regression(&self.x, &self.y, self.method, self.eval_points, self.ci_level) {
            let ex: Arc<[f64]> = Arc::from(fit.eval_x);
            let ey: Arc<[f64]> = Arc::from(fit.eval_y);
            if let (Some(lo), Some(hi)) = (fit.ci_low, fit.ci_high) {
                plot_ui.add(
                    FilledAreaExt::new(
                        format!("{} (CI)", self.name),
                        Arc::clone(&ex),
                        Arc::from(lo),
                        Arc::from(hi),
                    )
                    .fill_color(self.color.linear_multiply(0.2))
                    .id(("reg_ci", &self.name)),
                );
            }
            plot_ui.add(
                LineExt::new(self.name.clone(), SeriesBuffer::from_arcs(ex, ey))
                    .color(self.color)
                    .width(2.0)
                    .id(("reg_line", &self.name)),
            );
        }
    }
}

/// Regression residual diagnostic plot (`sns.residplot`).
pub struct ResidualPlot {
    name: String,
    x: Arc<[f64]>,
    y: Arc<[f64]>,
    method: RegMethod,
    standardized: bool,
    lowess: bool,
    color: Color32,
}

impl ResidualPlot {
    /// Creates a [`ResidualPlot`] fitting `method` (default `Ols`).
    #[must_use]
    pub fn new(name: impl Into<String>, x: Arc<[f64]>, y: Arc<[f64]>) -> Self {
        Self {
            name: name.into(),
            x,
            y,
            method: RegMethod::Ols,
            standardized: false,
            lowess: false,
            color: PALETTE_MATLAB[0],
        }
    }

    /// Sets regression [`RegMethod`] before computing residuals.
    #[must_use]
    pub const fn method(mut self, method: RegMethod) -> Self {
        self.method = method;
        self
    }

    /// Standardizes residuals by their sample standard deviation.
    #[must_use]
    pub const fn standardized(mut self, standardized: bool) -> Self {
        self.standardized = standardized;
        self
    }

    /// Overlays a LOESS smoother on the residuals.
    #[must_use]
    pub const fn lowess(mut self, lowess: bool) -> Self {
        self.lowess = lowess;
        self
    }

    /// Sets marker color.
    #[must_use]
    pub fn color(mut self, color: impl Into<Color32>) -> Self {
        self.color = color.into();
        self
    }

    /// Computes residuals and adds zero line, scatter, and optional LOESS curve to `plot_ui`.
    pub fn add_to(self, plot_ui: &mut PlotUi<'_>) {
        plot_ui.hline(
            HLine::new("zero", 0.0)
                .color(Color32::GRAY)
                .style(egui_plot::LineStyle::dashed_dense()),
        );
        let Some(fit) = fit_regression(&self.x, &self.y, self.method, 64, None) else {
            return;
        };
        let rx: Vec<f64> = fit.residuals.iter().map(|r| r[0]).collect();
        let mut ry: Vec<f64> = fit.residuals.iter().map(|r| r[1]).collect();
        if self.standardized && ry.len() > 1 {
            let mean = ry.iter().sum::<f64>() / ry.len() as f64;
            let sd = (ry.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (ry.len() - 1) as f64).sqrt();
            if sd > 1e-12 {
                for v in &mut ry {
                    *v /= sd;
                }
            }
        }
        if self.lowess
            && let Some(loess_fit) = fit_regression(
                &rx,
                &ry,
                RegMethod::Loess {
                    span: 0.66,
                    degree: 1,
                },
                100,
                None,
            )
        {
            plot_ui.add(
                LineExt::from_vecs(
                    format!("{} (LOESS)", self.name),
                    loess_fit.eval_x,
                    loess_fit.eval_y,
                )
                .color(Color32::from_rgb(220, 80, 60))
                .width(1.75)
                .id(("resid_loess", &self.name)),
            );
        }
        plot_ui.add(
            PointsExt::from_vecs(self.name.clone(), rx, ry)
                .color(self.color)
                .radius(2.8)
                .id(("resid_pts", &self.name)),
        );
    }
}
