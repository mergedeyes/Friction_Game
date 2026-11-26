//! Draws the GPU solver's world into a texture the window shows.

use crate::gpu::GpuSim;
use crate::materials::MATERIALS;
use crate::render::{Camera, ViewMode};
use bytemuck::{Pod, Zeroable};

pub const TARGET_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ViewU {
    x0: f32, y0: f32, scale: f32, w: f32,
    h: f32, mode: u32, n: u32, side: u32,
    gas_side: u32, ncell: u32, gas_w: i32, gas_h: i32,
    dx: f32, flash: f32, pad1: f32, pad2: f32,
}

pub struct GpuDraw {
    background: wgpu::RenderPipeline,
    particles: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    view: wgpu::Buffer,
    colors: wgpu::Buffer,
    bind_group: Option<wgpu::BindGroup>,
    bound_core_id: u64,
}

impl GpuDraw {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("draw"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/draw.wgsl").into()),
        });
        let storage = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("draw"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage(1),
                storage(2),
                storage(3),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("draw"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |vs: &str, fs: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(vs),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(vs),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: TARGET_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let background = pipeline("bg_vs", "bg_fs");
        let particles = pipeline("p_vs", "p_fs");
        let view = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("view"),
            size: size_of::<ViewU>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let table: Vec<[f32; 4]> = MATERIALS
            .iter()
            .map(|m| {
                let c = m.color;
                [c[0] as f32, c[1] as f32, c[2] as f32, m.bonded as u8 as f32]
            })
            .collect();
        let colors = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("colors"),
            size: (table.len() * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&colors, 0, bytemuck::cast_slice(&table));
        GpuDraw {
            background,
            particles,
            layout,
            view,
            colors,
            bind_group: None,
            bound_core_id: u64::MAX,
        }
    }

    /// `flash` is the thermal flash's brightness from `render::Flash::update`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(&mut self, gpu: &GpuSim, cam: &Camera, mode: ViewMode, target: &wgpu::TextureView, w: u32, h: u32, flash: f32) {
        let (Some(core), Some(gas)) = (gpu.core_buffer(), gpu.gas_buffer()) else {
            return;
        };
        if self.bound_core_id != gpu.world_id() || self.bind_group.is_none() {
            self.bind_group = Some(gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("draw"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.view.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: core.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: gas.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.colors.as_entire_binding() },
                ],
            }));
            self.bound_core_id = gpu.world_id();
        }
        let s = &gpu.stats;
        let n = gpu.particle_count() as u32;
        let u = ViewU {
            x0: cam.x0 as f32,
            y0: cam.y0 as f32,
            scale: cam.scale as f32,
            w: w as f32,
            h: h as f32,
            mode: match mode {
                ViewMode::Material => 0,
                ViewMode::Temperature => 1,
                ViewMode::Stress => 2,
                ViewMode::Velocity => 3,
                ViewMode::Damage => 4,
            },
            n,
            side: s.latest_side,
            gas_side: s.gas_side,
            ncell: gpu.cell_count() as u32,
            gas_w: s.gas_w as i32,
            gas_h: s.gas_h as i32,
            dx: s.gas_dx as f32,
            flash: if mode == ViewMode::Material { flash } else { 0.0 },
            ..ViewU::zeroed()
        };
        gpu.queue.write_buffer(&self.view, 0, bytemuck::bytes_of(&u));
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("world"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_bind_group(0, self.bind_group.as_ref().unwrap(), &[]);
            pass.set_pipeline(&self.background);
            pass.draw(0..3, 0..1);
            pass.set_pipeline(&self.particles);
            pass.draw(0..6, 0..n);
        }
        gpu.queue.submit([enc.finish()]);
    }
}
