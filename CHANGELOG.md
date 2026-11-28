# Changelog

All notable changes to `egui_plot_ext` are documented in this file.

## [0.1.0] - 2026-11-27

Initial release of `egui_plot_ext` (MIT, `#![forbid(unsafe_code)]`, Rust 2024 edition) extending `egui_plot` `0.38` on `egui` `0.37`.

### Added
- **Data, Cache & LOD:** `SeriesBuffer`, `GridBuffer`, `PlotCache`, M4/Step-M4/OHLC/scatter-cell decimation (`decimate_line`, `decimate_step`, `decimate_ohlc`, `decimate_scatter`), and `PlotUiExt`.
- **Scales, Axes & Themes:** `PlotExt` wrapper with `AxisScale` (`Linear`, `Log`, `SymLog`, `Logit`, `Sqrt`, `Categorical`, `DateTime`), `SecondaryAxis` (`twinx`/`twiny`), docked `Colorbar`, and 5 `PlotThemePreset` styles (`PublicationLight`, `ClassicMatlab`, `SeabornDarkgrid`, `SeabornWhitegrid`, `DarkIde`).
- **Colormaps:** `Viridis`, `Plasma`, `Inferno`, `Magma`, `Cividis`, `Turbo`, `Coolwarm`, `RdBu`, `Grayscale`, `Custom`, plus `ColorNorm` (`Linear`, `Log`, `SymLog`, `TwoSlope`, `Boundary`) and `PALETTE_MATLAB`.
- **Core 2D Items:** `LineExt`, `PointsExt`, `DensityScatter`, `HeatmapExt`, `FilledAreaExt`, `PolygonExt`, `StepLine`, `StackedArea`, `ConfidenceLine`, `AbLine`, `RugPlot`, and `ErrorBars` (`Whisker`, `RangeBar`, `Crossbar`, `PointRange`).
- **Statistical & Distribution Suite (`stats`):** `Histogram`, FFT-based `KdePlot`, `RidgelinePlot`, `Histogram2D`, `Hexbin`, `Kde2D`, `ViolinPlot`, `RaincloudPlot`, `BoxenPlot`, `BoxPlotExt`, `SwarmPlot`, `BarChartExt`, `PointPlot`, `EcdfPlot`, `SurvivalPlot` (Kaplan-Meier), `QqPlot`, `RegPlot`, and `ResidualPlot`.
- **Grids, Contours, Flow & Signal/Control (`signal`):** `PColorMesh`, `Contour`, `ContourF` (with `clabel`), `Dendrogram`, `Clustermap`, `ArrowsExt` + `QuiverKey`, `Barbs`, `StreamPlot`, `Spectrogram`, `BodePlot`, and `NyquistPlot`.
- **Multi-Plot Layouts:** `Subplots`, `FacetGrid`, `JointGrid`, `PairGrid`, `CornerPlot`, and `StackedPlot`.
- **Non-Cartesian, Financial, Multivariate & Structural (`triangulation`):** `PolarPlot`, `RadarPlot`, `PieChart`, `TernaryPlot`, `Candlestick`, `CandlestickVolumePlot`, `WaterfallChart`, `FunnelChart`, `ParallelCoordinates` (with brushing), `AndrewsPlot`, `Biplot`, `TriPlot`, `TriPColor`, `TriContour`, `TriContourF`, `VoronoiPlot`, `Treemap`, `MosaicPlot`, `SankeyPlot`, `ChordPlot`, and `NetworkPlot`.
- **3D Engine (`plot3d` + optional `plot3d-wgpu`):** `Plot3D`, `Camera3D`, `Projection3D`, `SoftwareCanvas3D`, `SurfaceExt`, `Wireframe3D`, `Mesh3D`, `Line3D`, `Scatter3D`, `Contour3D`, `Quiver3D`, `Bar3D`, `VolumeSlice`, Marching Tetrahedra `Isosurface`, and optional `Wgpu3DRenderer`.
- **Export (`export-svg`, `export-png`):** Vector SVG 1.1 and CPU-rasterized PNG via `FigureExporter`, `SubplotExporter`, `export_ui_to_svg`, `export_ui_to_png`, and `Plot3D::to_svg` / `Plot3D::to_png`.
