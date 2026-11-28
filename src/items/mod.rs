//! Extended [`egui_plot::PlotItem`] implementations.

pub(crate) const DEFAULT_PALETTE: [egui::Color32; 7] = [
    egui::Color32::from_rgb(0, 114, 189),
    egui::Color32::from_rgb(217, 83, 25),
    egui::Color32::from_rgb(237, 177, 32),
    egui::Color32::from_rgb(126, 47, 142),
    egui::Color32::from_rgb(119, 172, 48),
    egui::Color32::from_rgb(77, 190, 238),
    egui::Color32::from_rgb(162, 20, 47),
];

/// Extended [`egui_plot::Arrows`], meteorological [`Barbs`], and RK4 [`StreamPlot`].
pub mod arrows_ext;
/// Statistical categorical items (`BoxPlotExt`, `BarChartExt`, `ViolinPlot`, `RaincloudPlot`, `BoxenPlot`, `SwarmPlot`, `PointPlot`).
#[cfg(feature = "stats")]
pub mod categorical;
/// Hierarchical clustering [`Dendrogram`] and clustered heatmap [`Clustermap`].
#[cfg(feature = "stats")]
pub mod cluster;
/// Contour isolines ([`Contour`]) with rotated masked `clabel`s and filled contour bands ([`ContourF`]).
pub mod contours;
/// Distribution plot items (`Histogram`, `KdePlot`, `RidgelinePlot`, `Histogram2D`, `Hexbin`, `Kde2D`, `EcdfPlot`, `SurvivalPlot`, `QqPlot`).
#[cfg(feature = "stats")]
pub mod distributions;
/// Extended [`egui_plot::FilledArea`] counterpart with NaN-gap splitting, M4 band LOD, and crossing fill.
pub mod filled_area_ext;
/// Financial charts (`Candlestick`, `CandlestickVolumePlot`), `WaterfallChart`, and `FunnelChart`.
pub mod financial;
/// Texture-backed heatmap counterpart to [`egui_plot::Heatmap`].
#[cfg(feature = "colormaps")]
pub mod heatmap_ext;
/// Hierarchical and flow-network charts (`Treemap`, `MosaicPlot`, `SankeyPlot`, `ChordPlot`, `NetworkPlot`).
pub mod hierarchical;
/// Error bars, range bars, crossbars, and point-ranges.
pub mod intervals;
/// Extended [`egui_plot::Line`] counterpart with M4 decimation and NaN-gap splitting.
pub mod line_ext;
/// Step lines, stacked areas, confidence lines, slope-intercept lines, and rug ticks.
pub mod lines_ext;
/// Machine-learning plots: weighted graphs, word clouds, labelled point clouds, PCA and Pareto helpers.
pub mod ml;
/// Multivariate plots (`ParallelCoordinates`, `AndrewsPlot`, `Biplot`, `compute_pca_2d`).
pub mod multivariate;
/// Non-Cartesian charts (`PolarPlot`, `RadarPlot`, `PieChart`, `TernaryPlot`).
pub mod non_cartesian;
/// Non-uniform rectilinear and curvilinear quadrilateral scalar mesh ([`PColorMesh`]).
#[cfg(feature = "colormaps")]
pub mod pcolormesh;
/// Extended [`egui_plot::Points`] counterpart with per-point styles, Mesh batching, and Datashader rasterization.
pub mod points_ext;
/// Extended [`egui_plot::Polygon`] counterpart with concave and holed ear-clipping triangulation.
pub mod polygon_ext;
/// Regression smoothers and residual diagnostic plots (`RegPlot`, `ResidualPlot`).
#[cfg(feature = "stats")]
pub mod regression;
/// Signal and control engineering plots ([`Spectrogram`], [`BodePlot`], [`NyquistPlot`]).
#[cfg(feature = "signal")]
pub mod signal_control;
/// Unstructured Delaunay triangulation and Voronoi tessellation plots (`triangulation` feature).
#[cfg(feature = "triangulation")]
pub mod triangulation;

pub use arrows_ext::{
    ArrowAngles, ArrowPivot, ArrowsExt, BarbIncrements, Barbs, IntegrationDirection, QuiverKey,
    StreamPlot, StreamPlotConfig, Streamline, compute_streamlines,
};
#[cfg(feature = "stats")]
pub use categorical::{
    BarChartExt, BoxPlotExt, BoxenPlot, PointPlot, RaincloudPlot, SwarmPlot, ViolinInner,
    ViolinPlot, ViolinScale, ViolinSide, compute_swarm_offsets,
};
#[cfg(all(feature = "stats", feature = "colormaps"))]
pub use cluster::Clustermap;
#[cfg(feature = "stats")]
pub use cluster::{Dendrogram, DendrogramSide};
#[cfg(feature = "colormaps")]
pub use contours::ContourF;
pub use contours::{
    ClabelConfig, Contour, ContourBandTriangles, ContourExtend, ContourLevels, ContourPolyline,
    extract_contour_bands, extract_contours, resolve_contour_levels,
};
#[cfg(all(feature = "stats", feature = "colormaps"))]
pub use distributions::{Hexbin, Histogram2D, Kde2D};
#[cfg(feature = "stats")]
pub use distributions::{EcdfPlot, HistElement, HistMultiple, Histogram, KdePlot, QqPlot, RidgelinePlot, SurvivalPlot};
pub use filled_area_ext::FilledAreaExt;
pub use financial::{
    Candlestick, CandlestickStyle, CandlestickVolumePlot, FunnelChart, FunnelStage, WaterfallBar,
    WaterfallChart, WaterfallMeasure, WaterfallStep, compute_waterfall_bars,
};
#[cfg(feature = "colormaps")]
pub use heatmap_ext::{AnnotMode, HeatmapExt};
pub use hierarchical::{
    ChordPlot, MosaicPlot, NetworkEdge, NetworkLayout, NetworkNode, NetworkPlot, SankeyError,
    SankeyLayout, SankeyLink, SankeyPlot, Treemap, TreemapNode, TreemapRect, TreemapTiling,
    compute_force_layout, compute_sankey_layout, layout_treemap,
};
pub use intervals::{ErrorBarStyle, ErrorBars};
pub use line_ext::LineExt;
pub use lines_ext::{
    AbLine, ConfidenceLine, ErrorMethod, Estimator, RugPlot, RugSide, StackBaseline, StackedArea,
    StepLine, StepWhere,
};
pub use ml::{
    GraphPlot, LabeledPoints, MAX_DRAWN_EDGES, WordCloud, WordPlacement, cosine_similarity, layout_words,
    pareto_front, pca_2d,
};
pub use multivariate::{
    AndrewsPlot, Biplot, ParCoordsScale, ParallelCoordinates, Pca2DResult, andrews_curve,
    compute_pca_2d,
};
pub use non_cartesian::{
    PieChart, PieLabelMode, PieSlice, PolarGridShape, PolarPlot, PolarSeries, RadarPlot,
    TernaryPlot, TernarySeries, ThetaDirection, ThetaUnit, ThetaZero, cartesian_to_ternary,
    polar_to_cartesian, ternary_to_cartesian,
};
#[cfg(feature = "colormaps")]
pub use pcolormesh::{PColorMesh, PColorShading};
#[cfg(feature = "colormaps")]
pub use points_ext::{DensityReduction, DensityScatter, TransferFn};
pub use points_ext::PointsExt;
pub use polygon_ext::{PolygonExt, triangulate_polygon};
#[cfg(feature = "stats")]
pub use regression::{RegPlot, ResidualPlot};
#[cfg(all(feature = "signal", feature = "colormaps"))]
pub use signal_control::Spectrogram;
#[cfg(feature = "signal")]
pub use signal_control::{BodePlot, NyquistPlot};
#[cfg(all(feature = "triangulation", feature = "colormaps"))]
pub use triangulation::{TriContourF, TriPColor};
#[cfg(feature = "triangulation")]
pub use triangulation::{
    DelaunayMesh, TriContour, TriPlot, VoronoiCell, VoronoiPlot, compute_voronoi_cells,
    delaunay_triangulate,
};
