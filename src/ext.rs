//! Extension trait adding `egui_plot_ext` items directly onto [`egui_plot::PlotUi`].

use egui_plot::PlotUi;

#[cfg(feature = "colormaps")]
use crate::items::{ContourF, DensityScatter, HeatmapExt, PColorMesh};
#[cfg(all(feature = "stats", feature = "colormaps"))]
use crate::items::{Hexbin, Histogram2D, Kde2D};
#[cfg(feature = "stats")]
use crate::items::{
    BarChartExt, BoxPlotExt, BoxenPlot, Dendrogram, EcdfPlot, Histogram, KdePlot, PointPlot,
    QqPlot, RaincloudPlot, RegPlot, ResidualPlot, RidgelinePlot, SurvivalPlot, SwarmPlot,
    ViolinPlot,
};
#[cfg(all(feature = "signal", feature = "colormaps"))]
use crate::items::Spectrogram;
#[cfg(feature = "signal")]
use crate::items::NyquistPlot;
#[cfg(all(feature = "triangulation", feature = "colormaps"))]
use crate::items::{TriContourF, TriPColor};
#[cfg(feature = "triangulation")]
use crate::items::{TriContour, TriPlot, VoronoiPlot};
use crate::items::{
    AbLine, AndrewsPlot, ArrowsExt, Barbs, Biplot, Candlestick, ConfidenceLine, Contour,
    ErrorBars, FilledAreaExt, LineExt, PointsExt, PolygonExt, RugPlot, StackedArea, StepLine,
    StreamPlot, WaterfallChart,
};

/// Extension methods on [`egui_plot::PlotUi`] for adding `egui_plot_ext` plot items alongside
/// built-in `egui_plot` items.
pub trait PlotUiExt<'a> {
    /// Adds a [`LineExt`] (retained `SeriesBuffer`, M4 LOD decimation, NaN-safe finite runs).
    fn line_ext(&mut self, line: LineExt);

    /// Adds a [`PointsExt`] (per-point color/size mapping, batched `Mesh`, viewport culling).
    fn points_ext(&mut self, points: PointsExt);

    /// Adds a [`DensityScatter`] (Datashader-style offscreen density rasterizer).
    #[cfg(feature = "colormaps")]
    fn density_scatter(&mut self, scatter: DensityScatter);

    /// Adds a [`HeatmapExt`] (GPU texture-backed heatmap with LOD annotations & `O(1)` hover).
    #[cfg(feature = "colormaps")]
    fn heatmap_ext(&mut self, heatmap: HeatmapExt);

    /// Adds a [`FilledAreaExt`] (NaN-safe, decimated, optional two-color crossing band).
    fn filled_area_ext(&mut self, area: FilledAreaExt);

    /// Adds a [`PolygonExt`] (arbitrary concave + holed polygon triangulation).
    fn polygon_ext(&mut self, polygon: PolygonExt);

    /// Adds a [`StepLine`] (staircase plot with `Pre` / `Post` / `Mid` transitions).
    fn step_line(&mut self, step: StepLine);

    /// Adds all layers of a [`StackedArea`] chart.
    fn stacked_area(&mut self, stacked: StackedArea);

    /// Adds a [`ConfidenceLine`] (shaded interval band + center curve).
    fn confidence_line(&mut self, line: ConfidenceLine);

    /// Adds an [`ErrorBars`] item (`Whisker`, `RangeBar`, `Crossbar`, `PointRange`).
    fn error_bars(&mut self, bars: ErrorBars);

    /// Adds an infinite slope-intercept [`AbLine`].
    fn ab_line(&mut self, line: AbLine);

    /// Adds marginal [`RugPlot`] ticks along a plot edge.
    fn rug_plot(&mut self, rug: RugPlot);

    /// Adds a 1D [`Histogram`].
    #[cfg(feature = "stats")]
    fn histogram(&mut self, hist: Histogram);

    /// Adds a 1D [`KdePlot`].
    #[cfg(feature = "stats")]
    fn kde_plot(&mut self, kde: KdePlot);

    /// Adds a [`RidgelinePlot`].
    #[cfg(feature = "stats")]
    fn ridgeline_plot(&mut self, ridge: RidgelinePlot);

    /// Adds a 2D [`Histogram2D`].
    #[cfg(all(feature = "stats", feature = "colormaps"))]
    fn histogram_2d(&mut self, hist2d: Histogram2D);

    /// Adds a [`Hexbin`] density plot.
    #[cfg(all(feature = "stats", feature = "colormaps"))]
    fn hexbin(&mut self, hexbin: Hexbin);

    /// Adds a 2D [`Kde2D`] plot.
    #[cfg(all(feature = "stats", feature = "colormaps"))]
    fn kde_2d(&mut self, kde2d: Kde2D);

    /// Adds an [`EcdfPlot`].
    #[cfg(feature = "stats")]
    fn ecdf_plot(&mut self, ecdf: EcdfPlot);

    /// Adds a Kaplan-Meier [`SurvivalPlot`].
    #[cfg(feature = "stats")]
    fn survival_plot(&mut self, surv: SurvivalPlot);

    /// Adds a [`QqPlot`].
    #[cfg(feature = "stats")]
    fn qq_plot(&mut self, qq: QqPlot);

    /// Adds a statistical [`BoxPlotExt`].
    #[cfg(feature = "stats")]
    fn box_plot_ext(&mut self, boxes: BoxPlotExt);

    /// Adds a grouped/aggregated [`BarChartExt`].
    #[cfg(feature = "stats")]
    fn bar_chart_ext(&mut self, bars: BarChartExt);

    /// Adds a [`ViolinPlot`].
    #[cfg(feature = "stats")]
    fn violin_plot(&mut self, violin: ViolinPlot);

    /// Adds a [`RaincloudPlot`].
    #[cfg(feature = "stats")]
    fn raincloud_plot(&mut self, raincloud: RaincloudPlot);

    /// Adds a letter-value [`BoxenPlot`].
    #[cfg(feature = "stats")]
    fn boxen_plot(&mut self, boxen: BoxenPlot);

    /// Adds a beeswarm [`SwarmPlot`].
    #[cfg(feature = "stats")]
    fn swarm_plot(&mut self, swarm: SwarmPlot);

    /// Adds a categorical [`PointPlot`].
    #[cfg(feature = "stats")]
    fn point_plot(&mut self, points: PointPlot);

    /// Adds a [`RegPlot`] scatter + fitted curve + CI band.
    #[cfg(feature = "stats")]
    fn reg_plot(&mut self, reg: RegPlot);

    /// Adds a [`ResidualPlot`].
    #[cfg(feature = "stats")]
    fn residual_plot(&mut self, resid: ResidualPlot);

    /// Adds a non-uniform or curvilinear [`PColorMesh`].
    #[cfg(feature = "colormaps")]
    fn pcolormesh(&mut self, mesh: PColorMesh);

    /// Adds a [`Contour`] isoline set (with optional rotated masked `clabel`s).
    fn contour(&mut self, contour: Contour);

    /// Adds a [`ContourF`] filled contour plot.
    #[cfg(feature = "colormaps")]
    fn contourf(&mut self, contourf: ContourF);

    /// Adds a hierarchical [`Dendrogram`].
    #[cfg(feature = "stats")]
    fn dendrogram(&mut self, dendrogram: Dendrogram);

    /// Adds an extended [`ArrowsExt`] quiver field.
    fn arrows_ext(&mut self, arrows: ArrowsExt);

    /// Adds meteorological [`Barbs`].
    fn barbs(&mut self, barbs: Barbs);

    /// Adds a [`StreamPlot`] RK4 flow field.
    fn stream_plot(&mut self, stream: StreamPlot);

    /// Adds an STFT [`Spectrogram`].
    #[cfg(all(feature = "signal", feature = "colormaps"))]
    fn spectrogram(&mut self, spec: &Spectrogram);

    /// Adds a [`NyquistPlot`] frequency-response locus.
    #[cfg(feature = "signal")]
    fn nyquist_plot(&mut self, nyquist: NyquistPlot);

    /// Adds an OHLC / [`Candlestick`] financial series.
    fn candlestick(&mut self, candle: Candlestick);

    /// Adds a cumulative [`WaterfallChart`].
    fn waterfall(&mut self, waterfall: WaterfallChart);

    /// Adds Fourier [`AndrewsPlot`] curves.
    fn andrews_plot(&mut self, andrews: AndrewsPlot);

    /// Adds a PCA [`Biplot`].
    fn biplot(&mut self, biplot: Biplot);

    /// Adds a Delaunay wireframe [`TriPlot`].
    #[cfg(feature = "triangulation")]
    fn tri_plot(&mut self, tri: TriPlot);

    /// Adds an unstructured [`TriPColor`] scalar mesh.
    #[cfg(all(feature = "triangulation", feature = "colormaps"))]
    fn tri_pcolor(&mut self, tp: TriPColor);

    /// Adds unstructured triangle [`TriContour`] isolines.
    #[cfg(feature = "triangulation")]
    fn tri_contour(&mut self, tc: TriContour);

    /// Adds unstructured filled [`TriContourF`] bands.
    #[cfg(all(feature = "triangulation", feature = "colormaps"))]
    fn tri_contourf(&mut self, tcf: TriContourF);

    /// Adds a clipped [`VoronoiPlot`].
    #[cfg(feature = "triangulation")]
    fn voronoi_plot(&mut self, vor: VoronoiPlot);
}

impl<'a> PlotUiExt<'a> for PlotUi<'a> {
    fn line_ext(&mut self, line: LineExt) {
        self.add(line);
    }

    fn points_ext(&mut self, points: PointsExt) {
        self.add(points);
    }

    #[cfg(feature = "colormaps")]
    fn density_scatter(&mut self, scatter: DensityScatter) {
        self.add(scatter);
    }

    #[cfg(feature = "colormaps")]
    fn heatmap_ext(&mut self, heatmap: HeatmapExt) {
        self.add(heatmap);
    }

    fn filled_area_ext(&mut self, area: FilledAreaExt) {
        self.add(area);
    }

    fn polygon_ext(&mut self, polygon: PolygonExt) {
        self.add(polygon);
    }

    fn step_line(&mut self, step: StepLine) {
        self.add(step);
    }

    fn stacked_area(&mut self, stacked: StackedArea) {
        stacked.add_to(self);
    }

    fn confidence_line(&mut self, line: ConfidenceLine) {
        line.add_to(self);
    }

    fn error_bars(&mut self, bars: ErrorBars) {
        self.add(bars);
    }

    fn ab_line(&mut self, line: AbLine) {
        self.add(line);
    }

    fn rug_plot(&mut self, rug: RugPlot) {
        self.add(rug);
    }

    #[cfg(feature = "stats")]
    fn histogram(&mut self, hist: Histogram) {
        hist.add_to(self);
    }

    #[cfg(feature = "stats")]
    fn kde_plot(&mut self, kde: KdePlot) {
        kde.add_to(self);
    }

    #[cfg(feature = "stats")]
    fn ridgeline_plot(&mut self, ridge: RidgelinePlot) {
        self.add(ridge);
    }

    #[cfg(all(feature = "stats", feature = "colormaps"))]
    fn histogram_2d(&mut self, hist2d: Histogram2D) {
        hist2d.add_to(self);
    }

    #[cfg(all(feature = "stats", feature = "colormaps"))]
    fn hexbin(&mut self, hexbin: Hexbin) {
        self.add(hexbin);
    }

    #[cfg(all(feature = "stats", feature = "colormaps"))]
    fn kde_2d(&mut self, kde2d: Kde2D) {
        kde2d.add_to(self);
    }

    #[cfg(feature = "stats")]
    fn ecdf_plot(&mut self, ecdf: EcdfPlot) {
        ecdf.add_to(self);
    }

    #[cfg(feature = "stats")]
    fn survival_plot(&mut self, surv: SurvivalPlot) {
        surv.add_to(self);
    }

    #[cfg(feature = "stats")]
    fn qq_plot(&mut self, qq: QqPlot) {
        qq.add_to(self);
    }

    #[cfg(feature = "stats")]
    fn box_plot_ext(&mut self, boxes: BoxPlotExt) {
        self.add(boxes);
    }

    #[cfg(feature = "stats")]
    fn bar_chart_ext(&mut self, bars: BarChartExt) {
        bars.add_to(self);
    }

    #[cfg(feature = "stats")]
    fn violin_plot(&mut self, violin: ViolinPlot) {
        self.add(violin);
    }

    #[cfg(feature = "stats")]
    fn raincloud_plot(&mut self, raincloud: RaincloudPlot) {
        raincloud.add_to(self);
    }

    #[cfg(feature = "stats")]
    fn boxen_plot(&mut self, boxen: BoxenPlot) {
        self.add(boxen);
    }

    #[cfg(feature = "stats")]
    fn swarm_plot(&mut self, swarm: SwarmPlot) {
        self.add(swarm);
    }

    #[cfg(feature = "stats")]
    fn point_plot(&mut self, points: PointPlot) {
        points.add_to(self);
    }

    #[cfg(feature = "stats")]
    fn reg_plot(&mut self, reg: RegPlot) {
        reg.add_to(self);
    }

    #[cfg(feature = "stats")]
    fn residual_plot(&mut self, resid: ResidualPlot) {
        resid.add_to(self);
    }

    #[cfg(feature = "colormaps")]
    fn pcolormesh(&mut self, mesh: PColorMesh) {
        self.add(mesh);
    }

    fn contour(&mut self, contour: Contour) {
        self.add(contour);
    }

    #[cfg(feature = "colormaps")]
    fn contourf(&mut self, contourf: ContourF) {
        self.add(contourf);
    }

    #[cfg(feature = "stats")]
    fn dendrogram(&mut self, dendrogram: Dendrogram) {
        self.add(dendrogram);
    }

    fn arrows_ext(&mut self, arrows: ArrowsExt) {
        self.add(arrows);
    }

    fn barbs(&mut self, barbs: Barbs) {
        self.add(barbs);
    }

    fn stream_plot(&mut self, stream: StreamPlot) {
        self.add(stream);
    }

    #[cfg(all(feature = "signal", feature = "colormaps"))]
    fn spectrogram(&mut self, spec: &Spectrogram) {
        spec.add_to(self);
    }

    #[cfg(feature = "signal")]
    fn nyquist_plot(&mut self, nyquist: NyquistPlot) {
        self.add(nyquist);
    }

    fn candlestick(&mut self, candle: Candlestick) {
        self.add(candle);
    }

    fn waterfall(&mut self, waterfall: WaterfallChart) {
        self.add(waterfall);
    }

    fn andrews_plot(&mut self, andrews: AndrewsPlot) {
        andrews.add_to(self);
    }

    fn biplot(&mut self, biplot: Biplot) {
        biplot.add_to(self);
    }

    #[cfg(feature = "triangulation")]
    fn tri_plot(&mut self, tri: TriPlot) {
        self.add(tri);
    }

    #[cfg(all(feature = "triangulation", feature = "colormaps"))]
    fn tri_pcolor(&mut self, tp: TriPColor) {
        self.add(tp);
    }

    #[cfg(feature = "triangulation")]
    fn tri_contour(&mut self, tc: TriContour) {
        self.add(tc);
    }

    #[cfg(all(feature = "triangulation", feature = "colormaps"))]
    fn tri_contourf(&mut self, tcf: TriContourF) {
        self.add(tcf);
    }

    #[cfg(feature = "triangulation")]
    fn voronoi_plot(&mut self, vor: VoronoiPlot) {
        self.add(vor);
    }
}
