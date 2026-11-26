//! Runs the solver in `shaders/sim.wgsl`. The CPU keeps a `Sim` for everything that is awkward
//! on a GPU (spawning, tools, undo, saving, fission): state moves across with `load` and `store`.

use crate::gas::{self, Gas};
use crate::materials::MATERIALS;
use crate::sim::{self, Bond, Contact, Motor, Particle, STATIC_GROUP, Sim};
use bytemuck::{Pod, Zeroable};

/// Metres per position unit. Two to the 31st of these is 16 m, enough for the whole world.
pub const Q: f64 = 1.0 / (1u32 << 27) as f64;
const MAX_BONDS: usize = 8;
/// A particle in a violent crush has many neighbours in reach. Running out of slots would break
/// action and reaction, so `contact_overflows` counts it and the tests watch that count.
const MAX_CONTACTS: usize = 24;
pub const MAX_MOTORS: usize = 16;
/// Settled particles stop being worked out after this many steps of nothing happening around them.
const SLEEP_AFTER: u32 = 40000;
/// m/s. Well above the 2 mm/s that rounding noise keeps everything trembling at.
const SLEEP_SPEED: f64 = 0.01;
/// K. Hotter than this is still cooling or heating its neighbours.
const SLEEP_HOT: f64 = 350.0;
const SLEEP_AIR_SPEED: f64 = 1.0;
/// Pa over ambient.
const SLEEP_AIR_PRESSURE: f64 = 300.0;
/// What one particle adds to a cell's occupancy, so that exposed ones can be counted as well.
const OCCUPANT: f64 = 256.0;
const NONE: u32 = u32::MAX;
const F_ALIVE: u32 = 1 << 12;
const F_BURNING: u32 = 1 << 13;
const F_PENDING: u32 = 1 << 14;
const F_GRABBED: u32 = 1 << 16;
const F_STRIPE: u32 = 1 << 17;
const F_GROUP_SHIFT: u32 = 18;
const GPU_STATIC: u32 = 0x1fff;
/// The top bit of the flags: this particle slept through the last step.
const F_ASLEEP: u32 = 1 << 31;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CoreG {
    ix: i32, iy: i32, cx: f32, cy: f32,
    vx: f32, vy: f32, temp: f32, latent: f32,
    nx: f32, ny: f32, stress: f32, fuel: f32,
    size: f32, floor_fn: f32, floor_tx: f32, flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BondG {
    other: u32, rest: f32, strength: f32, stiffness: f32,
    f: f32, f_mean: f32, l_prev: f32, eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ContactG {
    other: u32, fnorm: f32, r_prev: f32, tx: f32,
    ty: f32, flat: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CellG { rho: f32, mx: f32, my: f32, e: f32, smoke: f32, count: f32, wx: f32, wy: f32 }

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MatG {
    density: f32, young: f32, k: f32, mass: f32,
    cap_t: f32, cap_c: f32, frac: f32, mu: f32,
    melt: f32, boil: f32, latent: f32, ignite: f32,
    burn_energy: f32, burn_rate: f32, burn_self: f32, residue: f32,
    cp: f32, cond: f32, cohesion: f32, damping: f32,
    contact_damping: f32, strain_limit: f32, vapor_mass: f32, det_energy: f32,
    det_velocity: f32, det_shock: f32, c_mat: f32, heat_cap: f32,
    k_eff: f32, damp: f32, relax: f32, hysteresis: f32,
    contact_zeta: f32, shock_q: f32, cond_reacted: f32, flash: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MotorG {
    cix: i32, ciy: i32, ccx: f32, ccy: f32,
    vx: f32, vy: f32, angle: f32, omega: f32,
    enabled: f32, stop_in: f32, clamp: f32, mass: f32,
    rx: f32, ry: f32, avg_x: f32, avg_y: f32,
    radius: f32, pad0: f32, pad1: f32, pad2: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Globals {
    n: u32, side: u32, contact_side: u32, gas_side: u32,
    steps: u32, time_ms: u32, time_frac: f32, dt: f32,
    c_eff: f32, c_floor: f32, gravity: f32, stop_frac: f32,
    moved: f32, gas_acc: f32, gas_dt: f32, max_wave: f32,
    wall_speed: f32, gas_speed: f32, gas_temp: f32, tmax: f32,
    v_touching: f32, v_any: f32, v_motor: f32, overload: f32,
    grab_ax: f32, grab_ay: f32, kinetic: f32, soft_dirty: u32,
    since_rebuild: u32, force_rebuild: u32, n_motors: u32, rebuilds: u32,
    fastest: f32, flying2: f32, full_search: u32, ncell: u32,
    gas_limit: f32, overflows: u32, travel_left: f32, free_dt: f32,
    can_sleep: u32, wake_until: u32, check_every: u32, mats_stale: u32,
    used_mats: u32, stop_ms: u32, halted: u32,
    rechoose: u32, wanted_every: u32, max_dt: f32,
}

/// The longest a choice of how often to look at contacts and air holds, in steps.
const BLOCK_STEPS: u64 = 512;

/// What the HUD needs each frame, without downloading the world.
#[derive(Clone, Copy, Default, Debug)]
pub struct GpuStats {
    pub dt: f64,
    /// The step the solver would take if no frame limit held it back.
    pub free_dt: f64,
    pub c_eff: f64,
    pub steps: u64,
    pub time: f64,
    pub tmax: f64,
    pub kinetic: f64,
    pub max_speed: f64,
    pub gas_temp: f64,
    pub rebuilds: u32,
    pub gas_limit: f64,
    /// Particles that ran out of contact slots so far. Should stay zero.
    pub contact_overflows: u32,
    /// Which side of the particle buffer holds the latest state.
    pub latest_side: u32,
    /// Steps between looks at contacts and air the world asked for at the last step.
    pub wanted_every: u32,
    /// The world needs looks more often than the current block plans.
    pub rechoose: bool,
    pub gas_side: u32,
    pub gas_w: u32,
    pub gas_h: u32,
    pub gas_dx: f64,
}

fn shader_source() -> String {
    let c = |name: &str, v: f64| format!("const {name}: f32 = {v:e};\n");
    let i = |name: &str, v: i64| format!("const {name}: i32 = {v};\n");
    let u = |name: &str, v: u64| format!("const {name}: u32 = {v}u;\n");
    let gas_probe = Gas::new(sim::WORLD_W, sim::WORLD_H, 3.0 * sim::H, sim::DEPTH);
    let mut head = String::new();
    head += &c("Q", Q);
    head += &c("H", sim::H);
    head += &c("ROW", sim::ROW);
    head += &c("DEPTH", sim::DEPTH);
    head += &c("WORLD_W", sim::WORLD_W);
    head += &c("WORLD_H", sim::WORLD_H);
    head += &c("T_ROOM", sim::T_ROOM);
    head += &c("C_MAX", sim::C_MAX);
    head += &c("C_PER_SPEED", sim::C_PER_SPEED);
    head += &c("CFL", sim::CFL);
    head += &c("SKIN", sim::SKIN);
    head += &c("DAMP_LIMIT", sim::DAMP_LIMIT);
    head += &c("MACHINE_CORE", sim::MACHINE_CORE);
    head += &u("SLEEP_AFTER", SLEEP_AFTER as u64);
    head += &c("SLEEP_SPEED", SLEEP_SPEED);
    head += &c("SLEEP_HOT", SLEEP_HOT);
    head += &c("SLEEP_AIR_SPEED", SLEEP_AIR_SPEED);
    head += &c("SLEEP_AIR_PRESSURE", SLEEP_AIR_PRESSURE);
    head += &c("BOND_NOISE_SPEED", sim::BOND_NOISE_SPEED);
    head += &c("SHOCK_BOIL_TIME", sim::SHOCK_BOIL_TIME);
    head += &c("SHOCK_SPEED_LOW", sim::SHOCK_SPEED_LOW);
    head += &c("SHOCK_SPEED_HIGH", sim::SHOCK_SPEED_HIGH);
    head += &c("MOLTEN_STIRRING", sim::MOLTEN_STIRRING);
    head += &c("FULL_SEARCH_SPEED", sim::FULL_SEARCH_SPEED);
    head += &c("MEAN_LOAD_TIME", sim::MEAN_LOAD_TIME);
    head += &c("THERMAL_ACCEL", sim::THERMAL_ACCEL);
    head += &c("HTC", sim::HTC);
    head += &c("HOT_SOLID_HTC", sim::HOT_SOLID_HTC);
    head += &c("STEFAN", sim::STEFAN);
    head += &c("FLAME_TEMP", sim::FLAME_TEMP);
    head += &c("GRID_CELL", sim::GRID_CELL);
    head += &c("GRID_X0", sim::GRID_X0);
    head += &c("GRID_Y0", sim::GRID_Y0);
    head += &i("GRID_W", sim::GRID_W as i64);
    head += &i("GRID_H", sim::GRID_H as i64);
    head += &u("BREAK_REBUILD_STEPS", sim::BREAK_REBUILD_STEPS as u64);
    head += &u("MAX_BONDS", MAX_BONDS as u64);
    head += &u("MAX_CONTACTS", MAX_CONTACTS as u64);
    head += &u("N_MAT", MATERIALS.len() as u64);
    head += &c("GAS_DX", gas_probe.dx);
    head += &i("GAS_W", gas_probe.w as i64);
    head += &i("GAS_H", gas_probe.h as i64);
    head += &c("GAMMA", gas::GAMMA);
    head += &c("R_AIR", gas::R_AIR);
    head += &c("P_AMBIENT", gas::P_AMBIENT);
    head += &c("T_AMBIENT", gas::T_AMBIENT);
    head += &c("RHO_AMBIENT", gas::RHO_AMBIENT);
    head += &c("WAVE_LIMIT", gas::WAVE_LIMIT);
    head += &c("PRODUCTS_RHO_LOW", gas::PRODUCTS_RHO_LOW);
    head += &c("PRODUCTS_RHO_HIGH", gas::PRODUCTS_RHO_HIGH);
    head += &c("PRODUCTS_EXTRA", gas::PRODUCTS_EXTRA);
    head += &c("OCCUPANT", OCCUPANT);
    head += &c("RHO_FLOOR", gas::RHO_FLOOR);
    head += &c("P_FLOOR", gas::P_FLOOR);
    head + include_str!("shaders/sim.wgsl")
}

struct Pipelines {
    control: wgpu::ComputePipeline,
    control_check: wgpu::ComputePipeline,
    grid_clear: wgpu::ComputePipeline,
    grid_insert: wgpu::ComputePipeline,
    contact_search: wgpu::ComputePipeline,
    step: wgpu::ComputePipeline,
    gas_occupancy: wgpu::ComputePipeline,
    gas_absorb: wgpu::ComputePipeline,
    gas_update: wgpu::ComputePipeline,
    gas_finish: wgpu::ComputePipeline,
}

struct World {
    bind_group: wgpu::BindGroup,
    control_group: wgpu::BindGroup,
    globals: wgpu::Buffer,
    air: wgpu::Buffer,
    core: wgpu::Buffer,
    bonds: wgpu::Buffer,
    contacts: wgpu::Buffer,
    gas: wgpu::Buffer,
    motors: wgpu::Buffer,
    indirect: wgpu::Buffer,
    stats_read: wgpu::Buffer,
    n: usize,
    ncell: usize,
}

pub struct GpuSim {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    pipelines: Pipelines,
    world: Option<World>,
    /// Steps between looks at contacts and air, and the step the current block began at.
    every: u32,
    block_start: Option<u64>,
    /// The longest step slow motion allows; see `set_step_cap`.
    step_cap: f32,
    pub stats: GpuStats,
    time_base: f64,
    world_id: u64,
    gas_dims: (u32, u32, f64),
    sleeping: bool,
    controls: Option<(f64, f64)>,
}

/// Limits the solver needs; ask for these when creating the device.
pub fn required_limits(adapter: &wgpu::Adapter) -> wgpu::Limits {
    let have = adapter.limits();
    let mut want = wgpu::Limits::default();
    want.max_storage_buffers_per_shader_stage = 13;
    want.max_storage_buffer_binding_size = have.max_storage_buffer_binding_size;
    want.max_buffer_size = have.max_buffer_size;
    want.max_compute_invocations_per_workgroup = 256;
    want.max_compute_workgroup_size_x = 256;
    want
}

/// GPU time one kind of pass took during `GpuSim::profile`.
#[derive(Clone, Copy, Debug)]
pub struct PassTime {
    pub name: &'static str,
    pub ms: f64,
    pub runs: u32,
}

enum Dispatch {
    Direct(u32),
    Indirect(u64),
}

/// One kind of pass in a solver step, in the order they run.
struct Stage<'a> {
    name: &'static str,
    pipeline: &'a wgpu::ComputePipeline,
    control: bool,
    only_on_check: bool,
    dispatch: Dispatch,
}

impl Stage<'_> {
    /// `bound` says which bind group the pass already has, to save setting it again.
    fn record(&self, pass: &mut wgpu::ComputePass<'_>, w: &World, bound: &mut Option<bool>) {
        if *bound != Some(self.control) {
            pass.set_bind_group(0, if self.control { &w.control_group } else { &w.bind_group }, &[]);
            *bound = Some(self.control);
        }
        pass.set_pipeline(self.pipeline);
        match self.dispatch {
            Dispatch::Direct(groups) => pass.dispatch_workgroups(groups, 1, 1),
            Dispatch::Indirect(at) => pass.dispatch_workgroups_indirect(&w.indirect, at),
        }
    }
}

impl World {
    fn stages<'a>(&self, p: &'a Pipelines) -> [Stage<'a>; 10] {
        let groups = (self.n as u32).div_ceil(64);
        let stage = |name, pipeline, control, only_on_check, dispatch| Stage { name, pipeline, control, only_on_check, dispatch };
        [
            stage("control", &p.control, true, false, Dispatch::Direct(1)),
            stage("control_check", &p.control_check, true, true, Dispatch::Direct(1)),
            stage("grid_clear", &p.grid_clear, false, true, Dispatch::Indirect(0)),
            stage("grid_insert", &p.grid_insert, false, true, Dispatch::Indirect(12)),
            stage("contact_search", &p.contact_search, false, true, Dispatch::Indirect(12)),
            stage("step", &p.step, false, false, Dispatch::Direct(groups)),
            stage("gas_occupancy", &p.gas_occupancy, false, true, Dispatch::Indirect(36)),
            stage("gas_absorb", &p.gas_absorb, false, true, Dispatch::Indirect(24)),
            stage("gas_update", &p.gas_update, false, true, Dispatch::Indirect(24)),
            stage("gas_finish", &p.gas_finish, false, true, Dispatch::Indirect(24)),
        ]
    }
}

impl GpuSim {
    /// Own device, for tests and tools without a window.
    pub fn headless() -> Result<Self, String> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        // The dispatch sizes come from our own shader, which is what this check would re-verify.
        desc.flags.remove(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL);
        let instance = wgpu::Instance::new(desc);
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .map_err(|e| format!("no GPU found: {e}"))?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("friction"),
            required_features: adapter.features() & wgpu::Features::TIMESTAMP_QUERY,
            required_limits: required_limits(&adapter),
            ..Default::default()
        }))
        .map_err(|e| format!("GPU refused the solver's limits: {e}"))?;
        Ok(Self::new(device, queue))
    }

    pub fn new(device: wgpu::Device, queue: wgpu::Queue) -> Self {
        // SAFETY: every index the shader uses comes from slot tables this module builds, all
        // within the buffers it sizes. Bounds checks on each access were costing real speed.
        let module = unsafe {
            device.create_shader_module_trusted(
                wgpu::ShaderModuleDescriptor {
                    label: Some("sim"),
                    source: wgpu::ShaderSource::Wgsl(shader_source().into()),
                },
                wgpu::ShaderRuntimeChecks::unchecked(),
            )
        };
        let entries: Vec<wgpu::BindGroupLayoutEntry> = (0..13)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let entries: Vec<_> = entries
            .into_iter()
            .map(|mut e| {
                e.visibility = wgpu::ShaderStages::COMPUTE;
                e
            })
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sim"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sim"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let make = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pipelines = Pipelines {
            control: make("control"),
            control_check: make("control_check"),
            grid_clear: make("grid_clear"),
            grid_insert: make("grid_insert"),
            contact_search: make("contact_search"),
            step: make("step_particle"),
            gas_occupancy: make("gas_occupancy"),
            gas_absorb: make("gas_absorb"),
            gas_update: make("gas_update"),
            gas_finish: make("gas_finish"),
        };
        GpuSim {
            device,
            queue,
            layout,
            pipelines,
            world: None,
            every: 1,
            block_start: None,
            step_cap: f32::MAX,
            sleeping: true,
            controls: None,
            stats: GpuStats::default(),
            time_base: 0.0,
            world_id: 0,
            gas_dims: (0, 0, 1.0),
        }
    }

    /// Changes whenever the buffers are replaced.
    pub fn world_id(&self) -> u64 {
        self.world_id
    }

    pub fn cell_count(&self) -> usize {
        self.world.as_ref().map_or(0, |w| w.ncell)
    }

    /// Just the particles and machine readings: cheap enough for readouts and for grabbing.
    /// Bonds and contacts in `sim` stay as they are, so follow up with `store` before editing.
    pub fn store_light(&mut self, sim: &mut Sim) {
        let Some(w) = self.world.as_ref() else { return };
        let n = w.n;
        if n == 0 || sim.particles.len() != n {
            return;
        }
        let side = self.stats.latest_side as u64;
        let bytes = (n * size_of::<CoreG>()) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("light"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let msize = (MAX_MOTORS * size_of::<MotorG>()) as u64;
        let mstaging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("light motors"),
            size: msize,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&w.core, side * bytes, &staging, 0, bytes);
        enc.copy_buffer_to_buffer(&w.motors, 0, &mstaging, 0, msize);
        self.queue.submit([enc.finish()]);
        let data = read_buffer(&self.device, &staging, bytes);
        let core: &[CoreG] = bytemuck::cast_slice(&data);
        for (p, c) in sim.particles.iter_mut().zip(core) {
            from_core(p, c);
        }
        sim.dead = sim.particles.iter().filter(|p| !p.alive).count();
        let mdata = read_buffer(&self.device, &mstaging, msize);
        let motors: &[MotorG] = bytemuck::cast_slice(&mdata);
        for (m, g) in sim.motors.iter_mut().zip(motors) {
            m.reaction = (g.rx as f64, g.ry as f64);
            m.reaction_avg = (g.avg_x as f64, g.avg_y as f64);
            m.enabled = g.enabled > 0.5;
        }
    }

    pub fn particle_count(&self) -> usize {
        self.world.as_ref().map_or(0, |w| w.n)
    }

    /// Buffer holding the particles, for drawing: entries are `Core`, two sides.
    pub fn core_buffer(&self) -> Option<&wgpu::Buffer> {
        self.world.as_ref().map(|w| &w.core)
    }
    pub fn gas_buffer(&self) -> Option<&wgpu::Buffer> {
        self.world.as_ref().map(|w| &w.gas)
    }
    pub fn globals_buffer(&self) -> Option<&wgpu::Buffer> {
        self.world.as_ref().map(|w| &w.globals)
    }

    /// Send a world to the GPU, replacing what is there.
    pub fn load(&mut self, sim: &mut Sim) {
        sim.ensure_lists();
        let n = sim.particles.len();
        let g = &sim.gas;
        let ncell = g.cells.len();

        let mut core: Vec<CoreG> = sim.particles.iter().map(to_core).collect();
        // Countdown to a scheduled detonation lives in `latent` while a particle waits.
        for &(at, i) in &sim.pending {
            let c = &mut core[i as usize];
            c.flags |= F_PENDING;
            c.latent = (at - sim.time).max(0.0) as f32;
        }

        let mut bond_count = vec![0u8; n];
        let mut bonds = vec![
            BondG { other: NONE, rest: 0.0, strength: 0.0, stiffness: 0.0, f: 0.0, f_mean: 0.0, l_prev: 0.0, eps: 0.0 };
            n * MAX_BONDS
        ];
        let mut put_bond = |at: u32, other: u32, b: &Bond| {
            let slot = bond_count[at as usize] as usize;
            if slot < MAX_BONDS {
                bonds[at as usize * MAX_BONDS + slot] = BondG {
                    other,
                    rest: b.rest,
                    strength: b.strength,
                    stiffness: b.stiffness,
                    f: b.f as f32,
                    f_mean: b.f_mean as f32,
                    l_prev: b.l_prev as f32,
                    eps: b.eps as f32,
                };
                bond_count[at as usize] += 1;
            }
        };
        for b in sim.bonds.iter().filter(|b| b.alive) {
            put_bond(b.i, b.j, b);
            put_bond(b.j, b.i, b);
        }

        let mut contact_count = vec![0u8; n];
        let empty = ContactG { other: NONE, fnorm: 0.0, r_prev: 0.0, tx: 0.0, ty: 0.0, flat: 0.0 };
        // Two sides: side 0 is what the first step reads.
        let mut contacts = vec![empty; n * MAX_CONTACTS * 2];
        let mut put_contact = |at: u32, other: u32, c: &Contact, sign: f64| {
            let slot = contact_count[at as usize] as usize;
            if slot < MAX_CONTACTS {
                contacts[at as usize * MAX_CONTACTS + slot] = ContactG {
                    other,
                    fnorm: c.fnorm as f32,
                    r_prev: c.r_prev as f32,
                    tx: (c.tx * sign) as f32,
                    ty: (c.ty * sign) as f32,
                    flat: c.flat as u8 as f32,
                };
                contact_count[at as usize] += 1;
            }
        };
        for c in &sim.contacts {
            // The CPU stores the shear force on j; each GPU slot stores the force on its owner.
            put_contact(c.i, c.j, c, -1.0);
            put_contact(c.j, c.i, c, 1.0);
        }

        let mut cells: Vec<CellG> = g
            .cells
            .iter()
            .enumerate()
            .map(|(i, c)| CellG {
                rho: c.rho as f32,
                mx: c.mx as f32,
                my: c.my as f32,
                e: c.e as f32,
                smoke: c.smoke as f32,
                count: g.count[i] as f32 + g.exposed[i] as f32 / OCCUPANT as f32,
                wx: g.wall_vel[i].0 as f32,
                wy: g.wall_vel[i].1 as f32,
            })
            .collect();
        let copy = cells.clone();
        cells.extend_from_slice(&copy);

        let mut locals = vec![[0i32; 2]; n];
        let mut motors = vec![MotorG::zeroed(); MAX_MOTORS];
        for (m, g) in sim.motors.iter().zip(motors.iter_mut()) {
            for &(i, x, y) in &m.members {
                locals[i as usize] = [(x / Q).round() as i32, (y / Q).round() as i32];
            }
            let radius = m.members.iter().fold(0.0f64, |r, e| r.max(e.1.hypot(e.2)));
            let reaction = m.reaction;
            *g = MotorG {
                cix: (m.cx / Q).round() as i32,
                ciy: (m.cy / Q).round() as i32,
                ccx: 0.0,
                ccy: 0.0,
                vx: m.vx as f32,
                vy: m.vy as f32,
                angle: m.angle as f32,
                omega: m.omega as f32,
                enabled: m.enabled as u8 as f32,
                stop_in: m.stop_at.map_or(2e9, |t| (t - sim.time) as f32),
                clamp: m.clamp_force.unwrap_or(0.0) as f32,
                mass: m.mass as f32,
                rx: reaction.0 as f32,
                ry: reaction.1 as f32,
                avg_x: m.reaction_avg.0 as f32,
                avg_y: m.reaction_avg.1 as f32,
                radius: radius as f32,
                ..MotorG::zeroed()
            };
        }

        let mats: Vec<MatG> = MATERIALS
            .iter()
            .map(|m| {
                let mass = sim::particle_mass(m);
                let lim = |v: f64| v.min(1e30) as f32;
                let (det_e, det_v, det_s) = m
                    .detonation
                    .map_or((0.0, 1.0, 1e30), |d| (d.energy, d.velocity, d.shock_stress));
                MatG {
                    density: m.density as f32,
                    young: m.young as f32,
                    k: (0.866 * m.young * sim::DEPTH) as f32,
                    mass: mass as f32,
                    cap_t: (0.866 * m.yield_t * sim::H * sim::DEPTH) as f32,
                    cap_c: (0.866 * m.yield_c * sim::H * sim::DEPTH) as f32,
                    frac: m.frac_strain as f32,
                    mu: m.mu as f32,
                    melt: lim(m.melt),
                    boil: lim(m.boil),
                    latent: lim(m.latent),
                    ignite: lim(m.ignite),
                    flash: lim(m.flash),
                    burn_energy: m.burn_energy as f32,
                    burn_rate: m.burn_rate as f32,
                    burn_self: m.burn_self as f32,
                    residue: m.burn_leaves_residue as u8 as f32,
                    cp: m.cp as f32,
                    cond: (m.conductivity * sim::DEPTH * sim::THERMAL_ACCEL) as f32,
                    cond_reacted: (m.reacted_conductivity * sim::DEPTH * sim::THERMAL_ACCEL) as f32,
                    cohesion: (m.cohesion * sim::H * sim::DEPTH) as f32,
                    damping: m.damping as f32,
                    contact_damping: m.contact_damping as f32,
                    strain_limit: (sim::OVERSTRAIN * m.yield_t / m.young).clamp(4e-4, 0.01) as f32,
                    vapor_mass: m.vapor_mass as f32,
                    det_energy: det_e as f32,
                    det_velocity: det_v as f32,
                    det_shock: det_s as f32,
                    c_mat: (m.young / m.density).sqrt() as f32,
                    heat_cap: (m.cp * mass) as f32,
                    ..MatG::zeroed()
                }
            })
            .collect();

        let globals = Globals {
            n: n as u32,
            ncell: ncell as u32,
            c_eff: sim.c_eff as f32,
            c_floor: sim.c_floor as f32,
            gravity: sim.gravity as f32,
            dt: sim.dt as f32,
            free_dt: sim.dt as f32,
            travel_left: f32::MAX,
            max_dt: self.step_cap,
            max_wave: g.max_wave as f32,
            wall_speed: g.wall_speed as f32,
            gas_speed: g.max_speed as f32,
            gas_temp: g.max_temp as f32,
            v_touching: sim.v_touching as f32,
            v_any: sim.v_any as f32,
            v_motor: sim.v_motor as f32,
            overload: sim.overload as f32,
            tmax: sim.max_temp as f32,
            kinetic: sim.kinetic as f32,
            n_motors: sim.motors.len().min(MAX_MOTORS) as u32,
            can_sleep: (self.sleeping && sim.motors.is_empty()) as u32,
            used_mats: sim.particles.iter().filter(|p| p.alive).fold(0, |set, p| set | 1u32 << p.mat),
            force_rebuild: 1,
            contact_side: 0,
            ..Globals::zeroed()
        };
        self.time_base = sim.time;
        self.block_start = None;
        self.world_id += 1;
        self.gas_dims = (g.w as u32, g.h as u32, g.dx);

        let device = &self.device;
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        // A window shares this device and needs the same limits; see `required_limits`.
        let make = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage,
                mapped_at_creation: false,
            })
        };
        let cap = n.max(1);
        let core_buf = make("core", (cap * 2 * size_of::<CoreG>()) as u64, usage);
        let bonds_buf = make("bonds", (cap * MAX_BONDS * size_of::<BondG>()) as u64, usage);
        let contacts_buf = make("contacts", (cap * 2 * MAX_CONTACTS * size_of::<ContactG>()) as u64, usage);
        let head = make("head", (sim::GRID_W * sim::GRID_H * 4) as u64, usage);
        let next = make("next", (cap * 4) as u64, usage);
        let gas_buf = make("gas", (ncell * 2 * size_of::<CellG>()) as u64, usage);
        let air = make("air", (ncell * 12 * 4) as u64, usage);
        let motors_buf = make("motors", (MAX_MOTORS * size_of::<MotorG>()) as u64, usage);
        let stats = make("stats", 48 + 32 * 4, usage);
        let indirect = make("indirect", 48, usage | wgpu::BufferUsages::INDIRECT);
        let locals_buf = make("locals", (cap * 8) as u64, usage);
        let globals_buf = make("globals", size_of::<Globals>() as u64, usage);
        let mats_buf = make("mats", (mats.len() * size_of::<MatG>()) as u64, usage);
        let stats_read = make(
            "stats_read",
            size_of::<Globals>() as u64,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );

        let q = &self.queue;
        // Reads come from side 0; the other side is written before anything reads it.
        let mut doubled = core.clone();
        doubled.extend_from_slice(&core);
        q.write_buffer(&core_buf, 0, bytemuck::cast_slice(&doubled));
        q.write_buffer(&bonds_buf, 0, bytemuck::cast_slice(&bonds));
        q.write_buffer(&contacts_buf, 0, bytemuck::cast_slice(&contacts));
        q.write_buffer(&gas_buf, 0, bytemuck::cast_slice(&cells));
        q.write_buffer(&motors_buf, 0, bytemuck::cast_slice(&motors));
        q.write_buffer(&locals_buf, 0, bytemuck::cast_slice(&locals));
        q.write_buffer(&mats_buf, 0, bytemuck::cast_slice(&mats));
        q.write_buffer(&globals_buf, 0, bytemuck::bytes_of(&globals));

        // Only `control` writes the dispatch arguments. A buffer cannot be writable and drive
        // a dispatch in the same bind group, so everyone else sees a placeholder there.
        let placeholder = make("indirect placeholder", 48, usage);
        let group = |slot_11: &wgpu::Buffer| {
            let buffers = [
                &globals_buf, &mats_buf, &core_buf, &bonds_buf, &contacts_buf, &head, &next, &gas_buf,
                &air, &motors_buf, &stats, slot_11, &locals_buf,
            ];
            let entries: Vec<wgpu::BindGroupEntry> = buffers
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: b.as_entire_binding(),
                })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sim"),
                layout: &self.layout,
                entries: &entries,
            })
        };
        let bind_group = group(&placeholder);
        let control_group = group(&indirect);
        self.world = Some(World {
            bind_group,
            control_group,
            globals: globals_buf,
            core: core_buf,
            bonds: bonds_buf,
            contacts: contacts_buf,
            gas: gas_buf,
            motors: motors_buf,
            air,
            indirect,
            stats_read,
            n,
            ncell,
        });
        self.read_stats();
    }

    /// Queue `steps` solver steps, stopping early once world time reaches `until`, and wait for them.
    pub fn run(&mut self, steps: u32, until: f64) {
        self.run_limited(steps, until, f64::MAX);
    }

    /// The same, also stopping once the fastest thing has moved `max_travel` metres. Speeds can jump
    /// mid-batch, so the batch has to enforce this itself. Steps are never shortened to fit, so the
    /// world goes through the same steps however they are split into batches.
    pub fn run_limited(&mut self, steps: u32, until: f64, max_travel: f64) {
        let Some(w) = self.world.as_ref() else { return };
        if w.n == 0 {
            return;
        }
        let left = (until - self.time_base).max(0.0);
        let ms = (left * 1e3).floor();
        let stop_ms = ms.min(u32::MAX as f64) as u32;
        let stop_frac = if ms < u32::MAX as f64 { (left - ms * 1e-3) as f32 } else { 0.0 };
        let offset = std::mem::offset_of!(Globals, stop_ms) as u64;
        self.queue.write_buffer(&w.globals, offset, bytemuck::bytes_of(&stop_ms));
        let offset = std::mem::offset_of!(Globals, stop_frac) as u64;
        self.queue.write_buffer(&w.globals, offset, bytemuck::bytes_of(&stop_frac));
        let offset = std::mem::offset_of!(Globals, travel_left) as u64;
        self.queue.write_buffer(&w.globals, offset, bytemuck::bytes_of(&(max_travel as f32)));

        let mut left = steps;
        while left > 0 {
            let done = self.stats.steps;
            match self.block_start {
                Some(start) if start > 0 && done - start < BLOCK_STEPS && !self.stats.rechoose => {}
                _ => self.start_block(),
            }
            let start = self.block_start.unwrap_or(done);
            // A world just loaded has no readings to choose from: its first step chooses again.
            let length = if start == 0 { 1 } else { BLOCK_STEPS };
            let n = left.min((length - (done - start)) as u32);
            let into = (done - start) as u32;
            self.run_within_block(n, into);
            let ran = (self.stats.steps - done) as u32;
            left -= ran;
            if ran < n && !self.stats.rechoose {
                break;
            }
        }
    }

    /// Each dispatch costs CPU time however few particles there are, so the contact list and the
    /// air are only looked at every few steps while nothing moves fast. The air's step must stay
    /// within its limit between looks. The world chooses, and a block keeps the choice for a while
    /// unless the world needs looks more often: then the batch stops and a new block begins.
    fn start_block(&mut self) {
        let Some(w) = self.world.as_ref() else { return };
        self.block_start = Some(self.stats.steps);
        self.every = self.stats.wanted_every;
        self.stats.rechoose = false;
        let offset = std::mem::offset_of!(Globals, check_every) as u64;
        self.queue.write_buffer(&w.globals, offset, bytemuck::bytes_of(&self.every));
        let offset = std::mem::offset_of!(Globals, rechoose) as u64;
        self.queue.write_buffer(&w.globals, offset, bytemuck::bytes_of(&0u32));
    }

    /// `n` steps that stay inside one block, starting `into` steps after its start.
    fn run_within_block(&mut self, n: u32, into: u32) {
        let every = self.every;
        let Some(w) = self.world.as_ref() else { return };
        let stages = w.stages(&self.pipelines);
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            let mut bound = None;
            for step in into..into + n {
                let check = step % every == 0;
                for stage in stages.iter().filter(|s| check || !s.only_on_check) {
                    stage.record(&mut pass, w, &mut bound);
                }
            }
        }
        enc.copy_buffer_to_buffer(&w.globals, 0, &w.stats_read, 0, size_of::<Globals>() as u64);
        self.queue.submit([enc.finish()]);
        self.read_stats();
    }

    /// Run some steps and time each kind of pass on the GPU, for finding what limits the speed.
    /// Every dispatch gets its own compute pass here, so this is a little slower than `run`.
    /// None when the device cannot time things; only `headless` asks for that.
    pub fn profile(&mut self, steps: u32) -> Option<Vec<PassTime>> {
        if !self.device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let w = self.world.as_ref()?;
        let stages = w.stages(&self.pipelines);
        let every = self.stats.wanted_every;
        let offset = std::mem::offset_of!(Globals, check_every) as u64;
        self.queue.write_buffer(&w.globals, offset, bytemuck::bytes_of(&every));
        self.every = every;
        self.block_start = Some(self.stats.steps);
        let mut order = Vec::new();
        for step in 0..steps {
            let check = step % every == 0;
            order.extend((0..stages.len()).filter(|&s| check || !stages[s].only_on_check));
        }
        let count = 2 * order.len() as u32;
        let queries = self.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("profile"),
            ty: wgpu::QueryType::Timestamp,
            count,
        });
        let bytes = count as u64 * 8;
        let resolve = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("profile resolve"),
            size: bytes,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("profile read"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        for (k, &s) in order.iter().enumerate() {
            let at = 2 * k as u32;
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                    query_set: &queries,
                    beginning_of_pass_write_index: Some(at),
                    end_of_pass_write_index: Some(at + 1),
                }),
            });
            stages[s].record(&mut pass, w, &mut None);
        }
        enc.resolve_query_set(&queries, 0..count, &resolve, 0);
        enc.copy_buffer_to_buffer(&resolve, 0, &staging, 0, bytes);
        self.queue.submit([enc.finish()]);
        let data = read_buffer(&self.device, &staging, bytes);
        let stamps: &[u64] = bytemuck::cast_slice(&data);
        let period = self.queue.get_timestamp_period() as f64 * 1e-6;
        let mut times: Vec<PassTime> =
            stages.iter().map(|s| PassTime { name: s.name, ms: 0.0, runs: 0 }).collect();
        for (k, &s) in order.iter().enumerate() {
            times[s].ms += stamps[2 * k + 1].saturating_sub(stamps[2 * k]) as f64 * period;
            times[s].runs += 1;
        }
        self.read_stats();
        Some(times)
    }

    /// The longest step, for slow motion: see `pace::step_cap`. Holds until changed, across loads.
    pub fn set_step_cap(&mut self, cap: f64) {
        self.step_cap = cap.min(f32::MAX as f64) as f32;
        if let Some(w) = self.world.as_ref() {
            let offset = std::mem::offset_of!(Globals, max_dt) as u64;
            self.queue.write_buffer(&w.globals, offset, bytemuck::bytes_of(&self.step_cap));
        }
    }

    /// Change something simple without a full reload.
    pub fn set_grab(&self, ax: f64, ay: f64) {
        if let Some(w) = self.world.as_ref() {
            let offset = std::mem::offset_of!(Globals, grab_ax) as u64;
            self.queue.write_buffer(&w.globals, offset, bytemuck::cast_slice(&[ax as f32, ay as f32]));
        }
    }
    pub fn set_controls(&mut self, gravity: f64, c_floor: f64) {
        let Some(w) = self.world.as_ref() else { return };
        // Whatever sleeps has to notice a new gravity or stiffness.
        let controls = (gravity, c_floor);
        if self.controls.is_some_and(|old| old != controls) {
            let offset = std::mem::offset_of!(Globals, wake_until) as u64;
            let until = self.stats.steps as u32 + SLEEP_AFTER;
            self.queue.write_buffer(&w.globals, offset, bytemuck::bytes_of(&until));
        }
        self.controls = Some(controls);
        let offset = std::mem::offset_of!(Globals, c_floor) as u64;
        self.queue.write_buffer(&w.globals, offset, bytemuck::cast_slice(&[c_floor as f32, gravity as f32]));
    }

    /// Whether settled particles may stop being worked out, from the next `load` on. On by default.
    pub fn set_sleeping(&mut self, on: bool) {
        self.sleeping = on;
    }

    /// How many particles were being worked out at the last read. Reads the world back: for tools.
    pub fn awake_share(&mut self, sim: &mut Sim) -> f64 {
        let Some(w) = self.world.as_ref() else { return 1.0 };
        if w.n == 0 {
            return 1.0;
        }
        let ncell = sim.gas.cells.len() as u64;
        let bytes = ncell * 12 * 4;
        let (steps, can_sleep) = (self.stats.steps as u32, self.sleeping && sim.motors.is_empty());
        if !can_sleep {
            return 1.0;
        }
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stirred"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&w.air, 0, &staging, 0, bytes);
        self.queue.submit([enc.finish()]);
        let data = read_buffer(&self.device, &staging, bytes);
        let air: &[i32] = bytemuck::cast_slice(&data);
        self.store_light(sim);
        let alive: Vec<_> = sim.particles.iter().filter(|p| p.alive).collect();
        let awake = alive.iter().filter(|p| match sim.gas.index(p.x, p.y) {
            Some(c) => steps <= air[c * 12 + 11] as u32 + SLEEP_AFTER,
            None => true,
        }).count();
        awake as f64 / alive.len().max(1) as f64
    }

    fn read_stats(&mut self) {
        let Some(w) = self.world.as_ref() else { return };
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&w.globals, 0, &w.stats_read, 0, size_of::<Globals>() as u64);
        self.queue.submit([enc.finish()]);
        let g: Globals = *bytemuck::from_bytes(&read_buffer(&self.device, &w.stats_read, size_of::<Globals>() as u64));
        self.stats = GpuStats {
            dt: g.dt as f64,
            free_dt: g.free_dt as f64,
            c_eff: g.c_eff as f64,
            steps: g.steps as u64,
            time: self.time_base + g.time_ms as f64 * 1e-3 + g.time_frac as f64,
            tmax: g.tmax as f64,
            kinetic: g.kinetic as f64,
            max_speed: g.v_touching.max(g.v_any) as f64,
            gas_temp: g.gas_temp as f64,
            rebuilds: g.rebuilds,
            gas_limit: g.gas_limit as f64,
            contact_overflows: g.overflows,
            latest_side: if g.steps > 0 { 1 - g.side } else { 0 },
            wanted_every: g.wanted_every.max(1),
            rechoose: g.rechoose != 0,
            gas_side: g.gas_side,
            gas_w: self.gas_dims.0,
            gas_h: self.gas_dims.1,
            gas_dx: self.gas_dims.2,
        };
    }

    /// Bring the GPU's world back into a `Sim`. Bonds and contacts are rebuilt from the slots.
    pub fn store(&mut self, sim: &mut Sim) {
        let Some(w) = self.world.as_ref() else { return };
        let (n, ncell) = (w.n, w.ncell);
        if n == 0 {
            return;
        }
        let device = &self.device;
        let staging = |size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("staging"),
                size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        };
        let copy = |pairs: &[(&wgpu::Buffer, &wgpu::Buffer, u64)]| {
            let mut enc = device.create_command_encoder(&Default::default());
            for (src, dst, size) in pairs {
                enc.copy_buffer_to_buffer(src, 0, dst, 0, *size);
            }
            self.queue.submit([enc.finish()]);
        };
        let sizes = (
            (n * 2 * size_of::<CoreG>()) as u64,
            (n * MAX_BONDS * size_of::<BondG>()) as u64,
            (n * 2 * MAX_CONTACTS * size_of::<ContactG>()) as u64,
            (ncell * 2 * size_of::<CellG>()) as u64,
            (MAX_MOTORS * size_of::<MotorG>()) as u64,
            size_of::<Globals>() as u64,
        );
        let (a, b, c, d, e, f) = (staging(sizes.0), staging(sizes.1), staging(sizes.2), staging(sizes.3), staging(sizes.4), staging(sizes.5));
        copy(&[
            (&w.core, &a, sizes.0),
            (&w.bonds, &b, sizes.1),
            (&w.contacts, &c, sizes.2),
            (&w.gas, &d, sizes.3),
            (&w.motors, &e, sizes.4),
            (&w.globals, &f, sizes.5),
        ]);
        let g: Globals = *bytemuck::from_bytes(&read_buffer(device, &f, sizes.5));
        let core_all = read_buffer(device, &a, sizes.0);
        let core: &[CoreG] = bytemuck::cast_slice(&core_all);
        let bonds_all = read_buffer(device, &b, sizes.1);
        let bonds: &[BondG] = bytemuck::cast_slice(&bonds_all);
        let contacts_all = read_buffer(device, &c, sizes.2);
        let contacts: &[ContactG] = bytemuck::cast_slice(&contacts_all);
        let gas_all = read_buffer(device, &d, sizes.3);
        let cells: &[CellG] = bytemuck::cast_slice(&gas_all);
        let motors_all = read_buffer(device, &e, sizes.4);
        let motors: &[MotorG] = bytemuck::cast_slice(&motors_all);

        // Before the first step the latest data is on side 0, afterwards on the written side.
        let side = if g.steps > 0 { 1 - g.side as usize } else { 0 };
        let current = &core[side * n..(side + 1) * n];
        sim.pending.clear();
        let time = self.time_base + g.time_ms as f64 * 1e-3 + g.time_frac as f64;
        for (i, (p, c)) in sim.particles.iter_mut().zip(current).enumerate() {
            from_core(p, c);
            if c.flags & F_PENDING != 0 && c.flags & F_ALIVE != 0 {
                p.det_pending = true;
                sim.pending.push((time + c.latent.max(0.0) as f64, i as u32));
                p.latent = 0.0;
            }
        }
        sim.dead = sim.particles.iter().filter(|p| !p.alive).count();

        sim.bonds.clear();
        for i in 0..n {
            for s in 0..MAX_BONDS {
                let b = &bonds[i * MAX_BONDS + s];
                if b.other != NONE && (b.other as usize) > i {
                    let mut bond = sim::new_bond(i as u32, b.other, b.rest as f64, b.strength, b.stiffness);
                    bond.f = b.f as f64;
                    bond.f_mean = b.f_mean as f64;
                    bond.l_prev = b.l_prev as f64;
                    bond.eps = b.eps as f64;
                    sim.bonds.push(bond);
                }
            }
        }
        let cs = g.contact_side as usize;
        let base = cs * n * MAX_CONTACTS;
        sim.contacts.clear();
        for i in 0..n {
            for s in 0..MAX_CONTACTS {
                let c = &contacts[base + i * MAX_CONTACTS + s];
                if c.other == NONE {
                    break;
                }
                if (c.other as usize) > i {
                    sim.contacts.push(Contact {
                        i: i as u32,
                        j: c.other,
                        fnorm: c.fnorm as f64,
                        r_prev: c.r_prev as f64,
                        tx: -c.tx as f64,
                        ty: -c.ty as f64,
                        out_fx: 0.0,
                        out_fy: 0.0,
                        out_heat: 0.0,
                        out_q: 0.0,
                        out_abs: 0.0,
                        touching: false,
                        flat: c.flat > 0.5,
                    });
                }
            }
        }
        sim.contacts.sort_unstable_by_key(|c| (c.i, c.j));

        let gside = g.gas_side as usize;
        for (i, cell) in sim.gas.cells.iter_mut().enumerate() {
            let c = &cells[gside * ncell + i];
            *cell = gas::Cell {
                rho: c.rho as f64,
                mx: c.mx as f64,
                my: c.my as f64,
                e: c.e as f64,
                smoke: c.smoke as f64,
                debris: 0.0,
            };
            sim.gas.count[i] = c.count as u16;
            sim.gas.exposed[i] = (c.count.fract() * OCCUPANT as f32).round() as u16;
            sim.gas.solid[i] = c.count >= 3.0;
            sim.gas.wall_vel[i] = (c.wx as f64, c.wy as f64);
        }
        sim.gas.max_wave = g.max_wave as f64;
        sim.gas.max_speed = g.gas_speed as f64;
        sim.gas.max_temp = g.gas_temp as f64;
        sim.gas.wall_speed = g.wall_speed as f64;
        sim.gas.awake = true;

        for (m, g2) in sim.motors.iter_mut().zip(motors.iter()) {
            write_motor(m, g2, time);
        }
        sim.time = time;
        sim.dt = g.dt as f64;
        sim.c_eff = g.c_eff as f64;
        sim.steps += g.steps as u64;
        sim.max_temp = g.tmax as f64;
        sim.kinetic = g.kinetic as f64;
        sim.max_speed = g.v_touching.max(g.v_any) as f64;
        sim.v_touching = g.v_touching as f64;
        sim.v_any = g.v_any as f64;
        sim.v_motor = g.v_motor as f64;
        sim.overload = g.overload as f64;
        sim.after_store();
    }
}

fn write_motor(m: &mut Motor, g: &MotorG, time: f64) {
    m.cx = (g.cix as f64 + g.ccx as f64) * Q;
    m.cy = (g.ciy as f64 + g.ccy as f64) * Q;
    m.vy = g.vy as f64;
    m.angle = g.angle as f64;
    m.enabled = g.enabled > 0.5;
    m.reaction = (g.rx as f64, g.ry as f64);
    m.reaction_avg = (g.avg_x as f64, g.avg_y as f64);
    if m.stop_at.is_some() {
        m.stop_at = Some(time + g.stop_in.max(0.0) as f64);
    }
}

fn to_core(p: &Particle) -> CoreG {
    let group = if p.group == STATIC_GROUP { GPU_STATIC } else { p.group as u32 };
    let mut flags = p.mat as u32 | ((p.nbonds as u32) << 8) | (group << F_GROUP_SHIFT);
    if p.alive { flags |= F_ALIVE; }
    if p.burning { flags |= F_BURNING; }
    if p.grabbed { flags |= F_GRABBED; }
    if p.mat == crate::materials::PLYWOOD && p.row.div_euclid(2) & 1 != 0 { flags |= F_STRIPE; }
    let (fx, fy) = (p.x / Q, p.y / Q);
    let (rx, ry) = (fx.round(), fy.round());
    CoreG {
        ix: rx as i32,
        iy: ry as i32,
        cx: (fx - rx) as f32,
        cy: (fy - ry) as f32,
        vx: p.vx as f32,
        vy: p.vy as f32,
        temp: p.temp as f32,
        latent: p.latent as f32,
        nx: p.nx,
        ny: p.ny,
        stress: p.stress,
        fuel: p.fuel,
        size: p.size,
        floor_fn: p.floor_fn as f32,
        floor_tx: p.floor_tx as f32,
        flags,
    }
}

fn from_core(p: &mut Particle, c: &CoreG) {
    p.x = (c.ix as f64 + c.cx as f64) * Q;
    p.y = (c.iy as f64 + c.cy as f64) * Q;
    p.vx = c.vx as f64;
    p.vy = c.vy as f64;
    p.temp = c.temp as f64;
    p.latent = c.latent as f64;
    p.nx = c.nx;
    p.ny = c.ny;
    p.stress = c.stress;
    p.fuel = c.fuel;
    p.floor_fn = c.floor_fn as f64;
    p.floor_tx = c.floor_tx as f64;
    p.nbonds = ((c.flags >> 8) & 15) as u8;
    p.alive = c.flags & F_ALIVE != 0;
    p.burning = c.flags & F_BURNING != 0;
    p.grabbed = c.flags & F_GRABBED != 0;
    p.heat = 0.0;
    let group = (c.flags & !F_ASLEEP) >> F_GROUP_SHIFT;
    p.group = if group == GPU_STATIC { STATIC_GROUP } else { group as u16 };
}

fn read_buffer(device: &wgpu::Device, buffer: &wgpu::Buffer, size: u64) -> Vec<u8> {
    let slice = buffer.slice(0..size);
    slice.map_async(wgpu::MapMode::Read, |r| r.expect("GPU buffer map failed"));
    device.poll(wgpu::PollType::wait_indefinitely()).expect("GPU lost");
    let bytes = slice.get_mapped_range().expect("GPU buffer not mapped").to_vec();
    buffer.unmap();
    bytes
}
