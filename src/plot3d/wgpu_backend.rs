//! Optional GPU offscreen `wgpu` rasterizer backend (`plot3d-wgpu` feature).
//!
//! Strictly safe (`#![forbid(unsafe_code)]`): serializes uniform and vertex buffers via
//! `f32::to_le_bytes()` without unsafe transmutes or `bytemuck` derive traits.

use std::fmt;
use std::sync::{LazyLock, Mutex, mpsc};

use egui::Color32;

use super::camera::normalize3;
use super::raster::Lighting3D;

/// Error returned when initializing or rendering with [`Wgpu3DRenderer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Wgpu3DError {
    /// No compatible GPU adapter is present on the host.
    NoAdapter,
    /// GPU device creation failed.
    DeviceRequest(String),
    /// Output staging buffer mapping failed.
    BufferMap(String),
    /// Invalid render target dimensions (`width == 0` or `height == 0`).
    InvalidDimensions,
}

/// Identifying metadata for the active `wgpu` adapter used by [`Wgpu3DRenderer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuAdapterInfo {
    /// Human-readable adapter name reported by the driver.
    pub name: String,
    /// Graphics backend API name (e.g., `Vulkan`, `Dx12`, `Metal`, `Gl`).
    pub backend: String,
    /// Adapter device class (e.g., `DiscreteGpu`, `IntegratedGpu`, `Cpu`).
    pub device_type: String,
}

impl fmt::Display for GpuAdapterInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({}, {})", self.name, self.backend, self.device_type)
    }
}

impl fmt::Display for Wgpu3DError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoAdapter => f.write_str("no compatible wgpu adapter available"),
            Self::DeviceRequest(msg) => write!(f, "wgpu device request failed: {msg}"),
            Self::BufferMap(msg) => write!(f, "wgpu staging buffer map failed: {msg}"),
            Self::InvalidDimensions => f.write_str("invalid zero wgpu offscreen dimensions"),
        }
    }
}

impl std::error::Error for Wgpu3DError {}

/// Packed CPU geometry uploaded to [`Wgpu3DRenderer`] in normalized `[-1, 1]^3` coordinates.
#[derive(Clone, Debug, Default)]
pub struct GpuMeshData {
    /// Triangle vertices `[px, py, pz, nx, ny, nz, r, g, b, a]`.
    pub tri_vertices: Vec<[f32; 10]>,
    /// Line vertices `[px, py, pz, r, g, b, a]`.
    pub line_vertices: Vec<[f32; 7]>,
}

struct TargetCache {
    size: [u32; 2],
    color_tex: wgpu::Texture,
    color_view: wgpu::TextureView,
    _depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    staging: wgpu::Buffer,
    padded_bpr: u32,
}

#[derive(Default)]
struct GpuFrameCache {
    target: Option<TargetCache>,
    tri_vb: Option<(wgpu::Buffer, u64)>,
    line_vb: Option<(wgpu::Buffer, u64)>,
    tri_scratch: Vec<u8>,
    line_scratch: Vec<u8>,
}

/// Offscreen `wgpu` renderer targeting an `Rgba8Unorm` texture + `Depth32Float` buffer.
pub struct Wgpu3DRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_info: GpuAdapterInfo,
    tri_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    cache: Mutex<GpuFrameCache>,
}

const SHADER_WGSL: &str = r#"
struct Uniforms {
    mvp: mat4x4<f32>,
    light_dir: vec4<f32>,
    light_params: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u_scene: Uniforms;

struct TriIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
};

struct TriOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_tri(in: TriIn) -> TriOut {
    var out: TriOut;
    out.clip_pos = u_scene.mvp * vec4<f32>(in.pos, 1.0);
    out.normal = in.normal;
    out.color = in.color;
    return out;
}

@fragment
fn fs_tri(in: TriOut) -> @location(0) vec4<f32> {
    let n_len = length(in.normal);
    if (n_len < 0.001) {
        return in.color;
    }
    let n = in.normal / n_len;
    var ndotl = dot(n, normalize(u_scene.light_dir.xyz));
    if (u_scene.light_params.z > 0.5) {
        ndotl = abs(ndotl);
    } else {
        ndotl = max(ndotl, 0.0);
    }
    let factor = clamp(u_scene.light_params.x + u_scene.light_params.y * ndotl, 0.0, 1.25);
    return vec4<f32>(clamp(in.color.rgb * factor, vec3<f32>(0.0), vec3<f32>(1.0)), in.color.a);
}

struct LineIn {
    @location(0) pos: vec3<f32>,
    @location(1) color: vec4<f32>,
};

struct LineOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_line(in: LineIn) -> LineOut {
    var out: LineOut;
    out.clip_pos = u_scene.mvp * vec4<f32>(in.pos, 1.0);
    // Small depth bias keeps wireframe overlays and contours crisp over surface triangles.
    out.clip_pos.z = out.clip_pos.z - 0.0002 * out.clip_pos.w;
    out.color = in.color;
    return out;
}

@fragment
fn fs_line(in: LineOut) -> @location(0) vec4<f32> {
    return in.color;
}
"#;

impl Wgpu3DRenderer {
    /// Initializes an offscreen headless `wgpu` device and compiles the 3D shader pipelines.
    pub fn try_new() -> Result<Self, Wgpu3DError> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .map_err(|_| Wgpu3DError::NoAdapter)?;

        let raw_info = adapter.get_info();
        let adapter_info = GpuAdapterInfo {
            name: raw_info.name,
            backend: format!("{:?}", raw_info.backend),
            device_type: format!("{:?}", raw_info.device_type),
        };

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("egui_plot_ext_plot3d"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults(),
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        }))
        .map_err(|e| Wgpu3DError::DeviceRequest(e.to_string()))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("plot3d_shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("plot3d_uniform_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("plot3d_uniforms"),
            size: 96,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("plot3d_uniform_bg"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("plot3d_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let tri_attrs = [
            wgpu::VertexAttribute {
                offset: 0,
                shader_location: 0,
                format: wgpu::VertexFormat::Float32x3,
            },
            wgpu::VertexAttribute {
                offset: 12,
                shader_location: 1,
                format: wgpu::VertexFormat::Float32x3,
            },
            wgpu::VertexAttribute {
                offset: 24,
                shader_location: 2,
                format: wgpu::VertexFormat::Float32x4,
            },
        ];

        let line_attrs = [
            wgpu::VertexAttribute {
                offset: 0,
                shader_location: 0,
                format: wgpu::VertexFormat::Float32x3,
            },
            wgpu::VertexAttribute {
                offset: 12,
                shader_location: 1,
                format: wgpu::VertexFormat::Float32x4,
            },
        ];

        let depth_state = Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        });

        let targets = [Some(wgpu::ColorTargetState {
            format: wgpu::TextureFormat::Rgba8Unorm,
            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        })];

        let tri_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("plot3d_tri_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_tri"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 40,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &tri_attrs,
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: depth_state.clone(),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_tri"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &targets,
            }),
            multiview_mask: None,
            cache: None,
        });

        let line_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("plot3d_line_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_line"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 28,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &line_attrs,
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: depth_state,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_line"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &targets,
            }),
            multiview_mask: None,
            cache: None,
        });

        Ok(Self {
            device,
            queue,
            adapter_info,
            tri_pipeline,
            line_pipeline,
            uniform_buf,
            bind_group,
            cache: Mutex::new(GpuFrameCache::default()),
        })
    }

    /// Returns metadata for the graphics adapter backing this renderer.
    #[must_use]
    pub fn adapter_info(&self) -> &GpuAdapterInfo {
        &self.adapter_info
    }

    /// Returns metadata for the process-cached adapter used by [`RenderBackend3D::WgpuAuto`](super::scene::RenderBackend3D).
    pub fn cached_adapter_info() -> Result<GpuAdapterInfo, Wgpu3DError> {
        match cached_renderer() {
            Ok(renderer) => Ok(renderer.adapter_info().clone()),
            Err(err) => Err(err.clone()),
        }
    }

    /// Renders `mesh` into a tight row-major straight-alpha RGBA8 byte vector of size `size[0] * size[1] * 4`.
    pub fn render_offscreen(
        &self,
        size: [u32; 2],
        background: Color32,
        mvp: [[f32; 4]; 4],
        lighting: Lighting3D,
        mesh: &GpuMeshData,
    ) -> Result<Vec<u8>, Wgpu3DError> {
        let [width, height] = size;
        if width == 0 || height == 0 {
            return Err(Wgpu3DError::InvalidDimensions);
        }

        let uniform_bytes = pack_uniforms(mvp, lighting);
        self.queue.write_buffer(&self.uniform_buf, 0, &uniform_bytes);

        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let target_mismatch = cache.target.as_ref().is_none_or(|t| t.size != size);
        if target_mismatch {
            let extent = wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            };
            let color_tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("plot3d_color_tex"),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let depth_tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("plot3d_depth_tex"),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

            let unpadded_bpr = width * 4;
            let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let padded_bpr = unpadded_bpr.div_ceil(align) * align;
            let staging_size = u64::from(padded_bpr) * u64::from(height);
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("plot3d_readback"),
                size: staging_size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            cache.target = Some(TargetCache {
                size,
                color_tex,
                color_view,
                _depth_tex: depth_tex,
                depth_view,
                staging,
                padded_bpr,
            });
        }

        let GpuFrameCache {
            target,
            tri_vb,
            line_vb,
            tri_scratch,
            line_scratch,
        } = &mut *cache;

        pack_f32_rows_into(&mesh.tri_vertices, tri_scratch);
        let tri_len = tri_scratch.len() as u64;
        if tri_len > 0 {
            ensure_vertex_buffer(&self.device, tri_vb, "plot3d_tri_vb", tri_len);
            if let Some((vb, _)) = tri_vb.as_ref() {
                self.queue.write_buffer(vb, 0, tri_scratch);
            }
        }

        pack_f32_rows_into(&mesh.line_vertices, line_scratch);
        let line_len = line_scratch.len() as u64;
        if line_len > 0 {
            ensure_vertex_buffer(&self.device, line_vb, "plot3d_line_vb", line_len);
            if let Some((vb, _)) = line_vb.as_ref() {
                self.queue.write_buffer(vb, 0, line_scratch);
            }
        }

        let target = target.as_ref().expect("render target initialized");
        let [br, bg, bb, ba] = background.to_srgba_unmultiplied();
        let clear = wgpu::Color {
            r: f64::from(br) / 255.0,
            g: f64::from(bg) / 255.0,
            b: f64::from(bb) / 255.0,
            a: f64::from(ba) / 255.0,
        };

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("plot3d_encoder"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("plot3d_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &target.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if tri_len > 0
                && let Some((vb, _)) = tri_vb.as_ref()
            {
                pass.set_pipeline(&self.tri_pipeline);
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.set_vertex_buffer(0, vb.slice(..tri_len));
                pass.draw(0..mesh.tri_vertices.len() as u32, 0..1);
            }
            if line_len > 0
                && let Some((vb, _)) = line_vb.as_ref()
            {
                pass.set_pipeline(&self.line_pipeline);
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.set_vertex_buffer(0, vb.slice(..line_len));
                pass.draw(0..mesh.line_vertices.len() as u32, 0..1);
            }
        }

        let extent = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target.color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &target.staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(target.padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            extent,
        );
        self.queue.submit([encoder.finish()]);

        let slice = target.staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| Wgpu3DError::BufferMap(e.to_string()))?
            .map_err(|e| Wgpu3DError::BufferMap(e.to_string()))?;

        let unpadded_bpr = (width * 4) as usize;
        let padded_bpr = target.padded_bpr as usize;
        let mapped = slice
            .get_mapped_range()
            .map_err(|e| Wgpu3DError::BufferMap(e.to_string()))?;
        let mut out = vec![0_u8; unpadded_bpr * height as usize];
        for row in 0..height as usize {
            let src_start = row * padded_bpr;
            let dst_start = row * unpadded_bpr;
            out[dst_start..dst_start + unpadded_bpr]
                .copy_from_slice(&mapped[src_start..src_start + unpadded_bpr]);
        }
        drop(mapped);
        target.staging.unmap();
        Ok(out)
    }
}

fn cached_renderer() -> &'static Result<Wgpu3DRenderer, Wgpu3DError> {
    static CACHED: LazyLock<Result<Wgpu3DRenderer, Wgpu3DError>> =
        LazyLock::new(Wgpu3DRenderer::try_new);
    &CACHED
}

pub(crate) fn render_with_cached_device(
    size: [u32; 2],
    background: Color32,
    mvp: [[f32; 4]; 4],
    lighting: Lighting3D,
    mesh: &GpuMeshData,
) -> Result<Vec<u8>, Wgpu3DError> {
    match cached_renderer() {
        Ok(renderer) => renderer.render_offscreen(size, background, mvp, lighting, mesh),
        Err(err) => Err(err.clone()),
    }
}

fn ensure_vertex_buffer(
    device: &wgpu::Device,
    slot: &mut Option<(wgpu::Buffer, u64)>,
    label: &str,
    required_bytes: u64,
) {
    let needs_alloc = slot.as_ref().is_none_or(|(_, cap)| *cap < required_bytes);
    if needs_alloc {
        let cap = (required_bytes as usize)
            .next_power_of_two()
            .max(4096) as u64;
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: cap,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        *slot = Some((buf, cap));
    }
}

fn pack_uniforms(mvp: [[f32; 4]; 4], lighting: Lighting3D) -> [u8; 96] {
    let dir = normalize3(lighting.direction);
    let mut out = [0_u8; 96];
    let mut off = 0_usize;
    let mut write_f32 = |val: f32| {
        out[off..off + 4].copy_from_slice(&val.to_le_bytes());
        off += 4;
    };
    for col in mvp {
        for f in col {
            write_f32(f);
        }
    }
    for d in [dir[0] as f32, dir[1] as f32, dir[2] as f32, 0.0] {
        write_f32(d);
    }
    let two_sided = if lighting.two_sided { 1.0_f32 } else { 0.0_f32 };
    for p in [lighting.ambient, lighting.diffuse, two_sided, 0.0] {
        write_f32(p);
    }
    out
}

fn pack_f32_rows_into<const N: usize>(rows: &[[f32; N]], out: &mut Vec<u8>) {
    out.clear();
    out.reserve(rows.len() * N * 4);
    for row in rows {
        for &v in row {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
}
