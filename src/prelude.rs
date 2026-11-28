//! Convenience re-exports for downstream `egui_plot_ext` users.

#[cfg(feature = "colormaps")]
pub use crate::color::{
    ColorNorm, Colorbar, ColorbarOrientation, Colormap, PALETTE_MATLAB, PALETTE_TAB10,
};
pub use crate::data::{
    DIRECT_POINTS, GridBuffer, OhlcBar, PlotCache, SeriesBuffer, ViewKey, decimate_line,
    decimate_ohlc, decimate_scatter, decimate_step,
};
#[cfg(feature = "export-svg")]
pub use crate::export::{
    ExportError, FigureExporter, SubplotExporter, SvgCanvas, SvgExportContext, SvgExportable,
    export_ui_to_canvas, export_ui_to_svg,
};
#[cfg(feature = "export-png")]
pub use crate::export::export_ui_to_png;
pub use crate::ext::PlotUiExt;
#[cfg(feature = "plot3d")]
pub use crate::plot3d::{
    Bar3D, Bounds3D, Camera3D, Contour3D, Isosurface, Label3D, Lighting3D, Line3D, Mesh3D, Plot3D,
    PlotItem3D, Projection3D, Quiver3D, RenderBackend3D, RenderedFrame3D, Scatter3D, ShadingMode,
    SoftwareCanvas3D, SurfaceExt, ViewTransform3D, VolumeSlice, Wireframe3D, extract_isosurface,
};
#[cfg(feature = "plot3d-wgpu")]
pub use crate::plot3d::{GpuAdapterInfo, GpuMeshData, Wgpu3DError, Wgpu3DRenderer};
pub use crate::theme::{PlotTheme, PlotThemePreset};
#[cfg(feature = "stats")]
pub use crate::items::{
    BarChartExt, BoxPlotExt, BoxenPlot, Dendrogram, DendrogramSide, EcdfPlot, HistElement,
    HistMultiple, Histogram, KdePlot, PointPlot, QqPlot, RaincloudPlot, RegPlot, ResidualPlot,
    RidgelinePlot, SurvivalPlot, SwarmPlot, ViolinInner, ViolinPlot, ViolinScale, ViolinSide,
    compute_swarm_offsets,
};
#[cfg(all(feature = "stats", feature = "colormaps"))]
pub use crate::items::{Clustermap, Hexbin, Histogram2D, Kde2D};
#[cfg(feature = "colormaps")]
pub use crate::items::{
    AnnotMode, ContourF, DensityReduction, DensityScatter, HeatmapExt, PColorMesh, PColorShading,
    TransferFn,
};
#[cfg(all(feature = "signal", feature = "colormaps"))]
pub use crate::items::Spectrogram;
#[cfg(feature = "signal")]
pub use crate::items::{BodePlot, NyquistPlot};
#[cfg(all(feature = "triangulation", feature = "colormaps"))]
pub use crate::items::{TriContourF, TriPColor};
#[cfg(feature = "triangulation")]
pub use crate::items::{
    DelaunayMesh, TriContour, TriPlot, VoronoiCell, VoronoiPlot, compute_voronoi_cells,
    delaunay_triangulate,
};
pub use crate::items::{
    AbLine, AndrewsPlot, ArrowAngles, ArrowPivot, ArrowsExt, BarbIncrements, Barbs, Biplot,
    Candlestick, CandlestickStyle, CandlestickVolumePlot, ChordPlot, ClabelConfig,
    ConfidenceLine, Contour, ContourBandTriangles, ContourExtend, ContourLevels, ContourPolyline,
    ErrorBarStyle, ErrorBars, ErrorMethod, Estimator, FilledAreaExt, FunnelChart, FunnelStage,
    IntegrationDirection, LineExt, MosaicPlot, NetworkEdge, NetworkLayout, NetworkNode,
    NetworkPlot, ParCoordsScale, ParallelCoordinates, Pca2DResult, PieChart, PieLabelMode,
    PieSlice, PointsExt, PolarGridShape, PolarPlot, PolarSeries, PolygonExt, QuiverKey, RadarPlot,
    RugPlot, RugSide, SankeyError, SankeyLayout, SankeyLink, SankeyPlot, StackBaseline,
    StackedArea, StepLine, StepWhere, StreamPlot, StreamPlotConfig, Streamline, TernaryPlot,
    TernarySeries, ThetaDirection, ThetaUnit, ThetaZero, Treemap, TreemapNode, TreemapRect,
    TreemapTiling, WaterfallBar, WaterfallChart, WaterfallMeasure, WaterfallStep, andrews_curve,
    cartesian_to_ternary, compute_force_layout, compute_pca_2d, compute_sankey_layout,
    compute_streamlines, compute_waterfall_bars, extract_contour_bands, extract_contours,
    layout_treemap, polar_to_cartesian, resolve_contour_levels, ternary_to_cartesian,
};
#[cfg(feature = "stats")]
pub use crate::layout::{JointGrid, JointKind, MarginalKind};
pub use crate::layout::{
    CornerPlot, DEFAULT_MAX_FACETS, DEFAULT_MAX_PAIR_DIMS, FacetBucket, FacetError, FacetGrid,
    FacetHueGroup, FacetSlice, GridCell, PairColumn, PairDiagKind, PairGrid, PairGridError,
    PairOffDiagKind, PreparedFacetGrid, PreparedPairGrid, ShareAxis, StackedChannel, StackedPlot,
    SubplotSlot, Subplots,
};
pub use crate::plot_ext::PlotExt;
pub use crate::scales::{AxisScale, SecondaryAxis};
#[cfg(feature = "signal")]
pub use crate::signal::{
    BodeData, FreqUnit, StabilityMargins, StftConfig, StftResult, StftScale, WindowFunction,
    compute_bode, compute_stft, eval_transfer_function, unwrap_phase_deg,
};
#[cfg(feature = "stats")]
pub use crate::stats::{
    BandwidthRule, BarError, BarEstimator, BinRule, BinStat, BoxSummary, BoxenDepthRule,
    CategoryStat, ClusterError, ClusterScale, ClusterTree, DistanceMetric, EcdfStat, HistNorm,
    KaplanMeierResult, KdeKernel, LinkageMethod, LinkageStep, QqDistribution, QqLineFit, RegMethod,
    agglomerative_cluster, agglomerative_cluster_with_limit,
};
pub use egui_plot::{
    Legend, LineStyle, MarkerShape, Orientation, Plot, PlotBounds, PlotPoint, PlotPoints,
};
