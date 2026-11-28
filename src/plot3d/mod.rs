//! 3D plotting module (`plot3d` feature).
//!
//! Provides a portable `#![forbid(unsafe_code)]` CPU Z-buffer renderer ([`crate::plot3d::SoftwareCanvas3D`]),
//! interactive orbit/pan/zoom camera ([`crate::plot3d::Camera3D`], [`crate::plot3d::Projection3D`]), 3D bounding box with ticks and
//! gridlines, drag-time LOD refinement, Watertight Marching Tetrahedra [`crate::plot3d::Isosurface`] extraction,
//! 10 composable 3D plot primitives ([`crate::plot3d::SurfaceExt`], [`crate::plot3d::Wireframe3D`], [`crate::plot3d::Mesh3D`], [`crate::plot3d::Line3D`],
//! [`crate::plot3d::Scatter3D`], [`crate::plot3d::Contour3D`], [`crate::plot3d::Quiver3D`], [`crate::plot3d::Bar3D`], [`crate::plot3d::VolumeSlice`], [`crate::plot3d::Isosurface`]), SVG/PNG
//! export, and an optional GPU `wgpu` offscreen backend (`plot3d-wgpu` feature).

pub mod camera;
pub mod items;
pub mod raster;
pub mod scene;
#[cfg(feature = "plot3d-wgpu")]
pub mod wgpu_backend;

pub use camera::{
    Bounds3D, Camera3D, Projection3D, ViewTransform3D, format_tick_3d, nice_ticks_3d,
};
pub use items::{
    Bar3D, Contour3D, Isosurface, Line3D, Mesh3D, PlotItem3D, Quiver3D, Scatter3D, SurfaceExt,
    VolumeSlice, Wireframe3D, extract_isosurface, sample_indices,
};
pub use raster::{Label3D, Lighting3D, ShadingMode, SoftwareCanvas3D};
pub use scene::{Plot3D, RenderBackend3D, RenderedFrame3D};
#[cfg(feature = "plot3d-wgpu")]
pub use wgpu_backend::{GpuAdapterInfo, GpuMeshData, Wgpu3DError, Wgpu3DRenderer};
