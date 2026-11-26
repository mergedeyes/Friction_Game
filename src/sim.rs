//! Bonded-particle solid mechanics.
//!
//! Matter is a triangular lattice of particles joined by bonds. Bonds carry a force
//! that is integrated incrementally, yield at the material's strength, harden nothing,
//! accumulate plastic strain and tear at the fracture strain. All plastic work goes to
//! heat. Unbonded neighbours interact through Cundall-Strack contacts, which give real
//! static and sliding Coulomb friction; slip work goes to heat as well.
//!
//! Time stepping: an explicit solver at steel's real sound speed needs a step of about
//! 0.4 us, which would make a falling brick take minutes. So the effective wave speed
//! `c_eff` follows the fastest thing in the world. Material stiffness is scaled down
//! when nothing is moving fast and comes back to its true value the moment something
//! is. Strength is never scaled, and because forces are incremental the stiffness can
//! change without popping. The player sees this as automatic bullet-time.

use crate::gas::{self, Gas};
use crate::materials::{MATERIALS, Material, NeutronRole};
use crate::neutron::Neutrons;
use crate::xray::Xrays;
use crate::shapes::Shape;
use rayon::prelude::*;

/// Particle spacing, m.
pub const H: f64 = 0.01;
/// Out-of-plane thickness of the world, m.
pub const DEPTH: f64 = H;
pub const WORLD_W: f64 = 12.8;
pub const WORLD_H: f64 = 7.2;
pub const ROW: f64 = 0.866_025_403_784_438_6 * H;
pub const T_ROOM: f64 = 293.0;

/// Wave-speed bounds of the adaptive scheme, m/s.
pub const C_MAX: f64 = 6000.0;
/// Default rigidity floor. A 2 m concrete roof sags well under a millimetre at this wave speed
/// and needs no more stiffness to carry its own bending, so it rests without hunting.
/// Lower runs faster but looks rubbery; the Rigidity slider trades one for the other.
pub const C_MIN: f64 = 1000.0;
/// `c_eff` is kept at this multiple of the fastest touching particle.
pub(crate) const C_PER_SPEED: f64 = 12.0;
/// Measured: 0.28 still passes the rest and sliding tests, at 0.30 resting blocks tear themselves apart.
pub(crate) const CFL: f64 = 0.25;
/// Softened material may reach at most this many times its true yield strain before stiffness
/// rises with the load. Otherwise brittle things bend far past where they should have snapped.
pub(crate) const OVERSTRAIN: f64 = 2.5;
/// Air takes heat from a hot solid without thermal acceleration: the slab of air is so thin
/// that speeding this up turns every hot fragment into a pressure blast.
pub(crate) const HOT_SOLID_HTC: f64 = 40.0;
pub(crate) const SKIN: f64 = 0.35 * H;
/// A broken bond can wait this many steps for the contact list to notice it.
pub(crate) const BREAK_REBUILD_STEPS: u32 = 8;
pub(crate) const R0: f64 = H;
pub(crate) const FULL_SEARCH_SPEED: f64 = 30.0;
/// Grid cells per side of the coarse map used to narrow the full contact search.
const COARSE: usize = 6;
const AIR_WAKE_SPEED: f64 = 10.0;
/// Solids barely move between gas steps, so their map of walled cells can be reused.
const OCCUPANCY_REUSE: u32 = 4;
pub(crate) const MEAN_LOAD_TIME: f64 = 0.01;
/// Heat diffusion and exchange run faster than reality; otherwise nothing ever warms up on screen.
pub(crate) const THERMAL_ACCEL: f64 = 25.0;
/// Share of the touching distance at which a machine's surface turns hard.
pub(crate) const MACHINE_CORE: f64 = 0.55;
/// The most of a bond's closing speed its damper may take out in one step, per unit of mass.
pub(crate) const DAMP_LIMIT: f64 = 0.25;
/// m/s. Closing speed of a bond below which its damping makes no heat.
pub(crate) const BOND_NOISE_SPEED: f64 = 0.01;
const RNG_SEED: u64 = 0x46_52_49_43;
/// How long before its moment the GPU solver's world is handed over to set off a timer. Timers this
/// close together share one handover, which saves reloading the world for each.
const TIMER_LEAD: f64 = 1e-3;
/// The GPU keeps time in f32 and may stop this much short of what was asked. Far below any step.
const TIMER_SLACK: f64 = 1e-9;
/// A particle boiling away faster than the first of these is in an impact, past the second wholly so.
pub(crate) const SHOCK_SPEED_LOW: f64 = 100.0;
pub(crate) const SHOCK_SPEED_HIGH: f64 = 500.0;
/// Boiling away in less than this is a shock, not a flame.
pub(crate) const SHOCK_BOIL_TIME: f64 = 1e-3;
/// Molten product pouring over a surface carries far more heat than still contact would. Tuned so
/// that burning thermite melts steel, as it really does.
pub(crate) const MOLTEN_STIRRING: f64 = 40.0;
/// Air-side heat-transfer coefficient (W/m^2/K) including radiation from flames.
pub(crate) const HTC: f64 = 400.0;
pub(crate) const STEFAN: f64 = 5.67e-8;
/// Flames are oxygen-limited; burning never heats air beyond this, K.
pub(crate) const FLAME_TEMP: f64 = 1500.0;

pub const STATIC_GROUP: u16 = u16::MAX;

#[derive(Clone, Copy)]
pub struct Particle {
    pub x: f64,
    pub y: f64,
    pub vx: f64,
    pub vy: f64,
    pub temp: f64,
    pub mass: f64,
    pub heat: f64,
    /// Latent heat paid so far on the way to vaporising, J.
    pub latent: f64,
    pub floor_fn: f64,
    pub floor_tx: f64,
    pub stress: f32,
    pub fuel: f32,
    /// Energy taken from outside that matters later, J. An ablator keeps the X-rays it has not
    /// yet spent boiling its surface off. Fusion fuel keeps the heat that reached it from outside
    /// before it was squeezed, X-rays or hot gas, which spoils it; f32::MAX marks it spoiled.
    pub absorbed: f32,
    /// Grain size relative to H. Loose matter varies, or it packs and cracks like a crystal.
    pub size: f32,
    pub nx: f32,
    pub ny: f32,
    pub group: u16,
    pub row: i16,
    pub mat: u8,
    pub nbonds: u8,
    pub alive: bool,
    pub burning: bool,
    pub grabbed: bool,
    pub det_pending: bool,
    pub touching: bool,
}

#[derive(Clone, Copy)]
pub struct Bond {
    pub i: u32,
    pub j: u32,
    pub rest: f32,
    pub strength: f32,
    pub stiffness: f32,
    pub alive: bool,
    pub f: f64,
    /// Slow average of `f`: the load the bond is steadily carrying.
    pub(crate) f_mean: f64,
    pub l_prev: f64,
    pub eps: f64,
    out_fx: f64,
    out_fy: f64,
    out_heat: f64,
    out_q: f64,
    out_nx: f32,
    out_ny: f32,
    out_abs: f32,
}

#[derive(Clone, Copy)]
pub struct Contact {
    pub i: u32,
    pub j: u32,
    pub(crate) fnorm: f64,
    pub(crate) r_prev: f64,
    pub(crate) tx: f64,
    pub(crate) ty: f64,
    pub(crate) out_fx: f64,
    pub(crate) out_fy: f64,
    pub(crate) out_heat: f64,
    pub(crate) out_q: f64,
    pub(crate) out_abs: f32,
    pub(crate) touching: bool,
    pub(crate) flat: bool,
}

#[derive(Clone, Copy, Default)]
struct MatRt {
    k_eff: f64,
    mass: f64,
    damp: f64,
    contact_zeta: f64,
    cap_t: f64,
    cap_c: f64,
    frac: f64,
    mu: f64,
    melt: f64,
    cond: f64,
    cond_reacted: f64,
    /// Softened for speed. Stiffening the world can only help a material that is.
    softened: bool,
    heat_cap: f64,
    cohesion: f64,
    area_stress: f64,
    strain_limit: f64,
    hysteresis: f64,
    shock_q: f64,
    /// Stored forces shrink by this when stiffness drops, so elastic energy f^2/2k never grows.
    relax: f64,
}

impl MatRt {
    fn conductance(&self, fuel: f32) -> f64 {
        if fuel < 1.0 { self.cond.max(self.cond_reacted) } else { self.cond }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct EnergyBudget {
    pub kinetic: f64,
    pub heat: f64,
    pub latent: f64,
    pub gas: f64,
    pub chemical: f64,
    pub potential: f64,
}

impl EnergyBudget {
    pub fn total(&self) -> f64 {
        self.kinetic + self.heat + self.latent + self.gas + self.chemical + self.potential
    }
}

#[derive(Clone)]
pub struct Motor {
    pub cx: f64,
    pub cy: f64,
    pub vx: f64,
    pub vy: f64,
    pub angle: f64,
    pub omega: f64,
    pub enabled: bool,
    /// Particle index plus coordinates in the motor's frame.
    pub members: Vec<(u32, f64, f64)>,
    /// Force the world applies to this motor at the last step, N.
    pub reaction: (f64, f64),
    /// Smoothed `reaction`, for readouts.
    pub reaction_avg: (f64, f64),
    /// Machine switches itself off at this simulation time.
    pub stop_at: Option<f64>,
    /// Constant vertical force (N): the machine is a clamp, free to follow the load.
    pub clamp_force: Option<f64>,
    pub mass: f64,
    /// Show measured friction on the readout: (label, index of the clamp motor).
    pub tribometer: Option<(String, usize)>,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum TimerKind {
    /// Sets off explosives and lights anything flammable in reach.
    Detonator,
    /// A burst of neutrons into the fissile fuel in reach.
    Initiator,
}

/// Something placed on the canvas that goes off at a set time.
#[derive(Clone, Copy, Debug)]
pub struct Timer {
    pub kind: TimerKind,
    pub x: f64,
    pub y: f64,
    pub radius: f64,
    /// World time.
    pub at: f64,
    pub fired: bool,
}

/// What an initiator adds to the population: enough to get the burst going at once.
const INITIATOR_NEUTRONS: f64 = 1e4;

/// A world state to go back to. Air and contact history are not kept: they rebuild at once.
pub struct Snapshot {
    particles: Vec<Particle>,
    bonds: Vec<Bond>,
    motors: Vec<Motor>,
    timers: Vec<Timer>,
    time: f64,
    gravity: f64,
    neutron_energy: f64,
    /// Plutonium, uranium-235, fusion, U-238.
    yield_parts: [f64; 4],
}

impl Snapshot {
    pub fn bytes(&self) -> usize {
        self.particles.len() * std::mem::size_of::<Particle>()
            + self.bonds.len() * std::mem::size_of::<Bond>()
    }
}

pub struct Grab {
    pub members: Vec<u32>,
    pub target: (f64, f64),
    pub ax: f64,
    pub ay: f64,
    pub strength: f64,
}

enum Event {
    /// With how much of it is an impact rather than boiling, from 0 to 1.
    Vaporize(u32, f64),
    Detonate(u32),
    /// Energy into the air, J, and the mass burnt into gas, kg.
    Burn(u32, f64, f64),
    Kill(u32),
}

#[derive(Default)]
struct Pass {
    v_touching: f64,
    v_any: f64,
    breaks: bool,
    events: Vec<Event>,
    ke: f64,
    tmax: f64,
    /// Largest bond or contact strain relative to the material's limit. Above 1 = stiffen.
    overload: f64,
}

pub struct Sim {
    pub particles: Vec<Particle>,
    pub bonds: Vec<Bond>,
    pub contacts: Vec<Contact>,
    pub timers: Vec<Timer>,
    pub gas: Gas,
    pub neutrons: Neutrons,
    pub xrays: Xrays,
    pub motors: Vec<Motor>,
    pub grab: Option<Grab>,
    pub time: f64,
    pub dt: f64,
    pub c_eff: f64,
    pub gravity: f64,
    /// World seconds per real second the player asked for, and whether bursts slow down further.
    /// In slow motion steps get shorter to match; see `pace::step_cap`.
    pub time_rate: f64,
    pub slow_bursts: bool,
    pub steps: u64,
    pub broken_bonds: u64,
    pub max_temp: f64,
    pub kinetic: f64,
    pub max_speed: f64,
    /// Total frictional + plastic heat generated, J.
    pub heat_generated: f64,
    pub chem_energy: f64,
    /// Lattice jitter and bond disorder. Seeded, so that the same build gives the same answer.
    rng: fastrand::Rng,

    bond_off: Vec<u32>,
    bond_adj: Vec<u32>,
    contact_off: Vec<u32>,
    contact_adj: Vec<u32>,
    surface: Vec<u32>,
    search: Vec<u32>,
    query: Vec<u32>,
    occupancy_age: u32,
    coarse: Vec<bool>,
    grid_head: Vec<u32>,
    grid_next: Vec<u32>,
    moved: f64,
    bonds_dirty: bool,
    topo_dirty: bool,
    /// Bonds broke or particles died; matters soon, but not this very step.
    soft_dirty: bool,
    steps_since_rebuild: u32,
    pub(crate) dead: usize,
    gas_acc: f64,
    pub(crate) pending: Vec<(f64, u32)>,
    rt: [MatRt; MATERIALS.len()],
    pub(crate) v_touching: f64,
    pub(crate) v_any: f64,
    pub(crate) v_motor: f64,
    pub(crate) overload: f64,
    pub rebuilds: u64,
    /// Tests and tools that hold particle indices across steps can turn this off.
    pub compaction: bool,
    /// Lower bound on c_eff. Lab tests set this to C_MAX to measure true stiffness.
    pub c_floor: f64,
}

pub(crate) const GRID_CELL: f64 = 1.7 * H;
pub(crate) const GRID_X0: f64 = -1.0;
pub(crate) const GRID_Y0: f64 = -0.5;
pub(crate) const GRID_W: usize = ((WORLD_W + 2.0) / GRID_CELL) as usize + 2;
pub(crate) const GRID_H: usize = ((WORLD_H + 3.0) / GRID_CELL) as usize + 2;

#[inline]
fn grid_coord(x: f64, y: f64) -> (usize, usize) {
    let cx = ((x - GRID_X0) / GRID_CELL) as isize;
    let cy = ((y - GRID_Y0) / GRID_CELL) as isize;
    (
        cx.clamp(0, GRID_W as isize - 1) as usize,
        cy.clamp(0, GRID_H as isize - 1) as usize,
    )
}

pub fn particle_mass(m: &Material) -> f64 {
    m.density * ROW * H * DEPTH
}

/// Strength scaling with temperature: full when cold, near zero at the melting point.
#[inline]
fn thermal_softening(t: f64, melt: f64) -> f64 {
    if t < 400.0 || melt == f64::MAX {
        1.0
    } else {
        ((melt - t) / (melt - T_ROOM)).clamp(0.02, 1.0)
    }
}

impl Default for Sim {
    fn default() -> Self {
        Self::new()
    }
}

impl Sim {
    pub fn new() -> Self {
        let mut s = Sim {
            particles: Vec::new(),
            bonds: Vec::new(),
            contacts: Vec::new(),
            timers: Vec::new(),
            gas: Gas::new(WORLD_W, WORLD_H, 3.0 * H, DEPTH),
            neutrons: Neutrons::new(),
            xrays: Xrays::new(),
            motors: Vec::new(),
            grab: None,
            time: 0.0,
            dt: CFL * H / C_MIN,
            c_eff: C_MIN,
            gravity: 9.81,
            time_rate: 1.0,
            slow_bursts: false,
            steps: 0,
            broken_bonds: 0,
            max_temp: T_ROOM,
            kinetic: 0.0,
            max_speed: 0.0,
            heat_generated: 0.0,
            chem_energy: 0.0,
            rng: fastrand::Rng::with_seed(RNG_SEED),
            bond_off: Vec::new(),
            bond_adj: Vec::new(),
            contact_off: Vec::new(),
            contact_adj: Vec::new(),
            surface: Vec::new(),
            search: Vec::new(),
            query: Vec::new(),
            occupancy_age: 0,
            coarse: Vec::new(),
            grid_head: vec![u32::MAX; GRID_W * GRID_H],
            grid_next: Vec::new(),
            moved: 0.0,
            bonds_dirty: true,
            topo_dirty: true,
            soft_dirty: false,
            steps_since_rebuild: 0,
            dead: 0,
            gas_acc: 0.0,
            pending: Vec::new(),
            rt: [MatRt::default(); MATERIALS.len()],
            v_touching: 0.0,
            v_any: 0.0,
            v_motor: 0.0,
            overload: 0.0,
            rebuilds: 0,
            compaction: true,
            c_floor: C_MIN,
        };
        s.update_runtime_materials();
        s
    }

    pub fn clear(&mut self) {
        let gravity = self.gravity;
        *self = Sim::new();
        self.gravity = gravity;
    }

    pub fn alive_count(&self) -> usize {
        self.particles.len() - self.dead
    }

    fn update_runtime_materials(&mut self) {
        for (rt, m) in self.rt.iter_mut().zip(MATERIALS.iter()) {
            // Triangular lattice of central springs: E = 2k / (sqrt(3) t).
            let k = 0.866 * m.young * DEPTH;
            let c_mat = (m.young / m.density).sqrt();
            let scale = ((self.c_eff / c_mat).powi(2)).min(1.0);
            let mass = particle_mass(m);
            let k_eff = k * scale;
            let relax = if rt.k_eff > 0.0 {
                (k_eff / rt.k_eff).sqrt().min(1.0)
            } else {
                1.0
            };
            *rt = MatRt {
                relax,
                k_eff,
                mass,
                // Softened bodies wobble far slower than the real thing would; damp that away.
                // More than the limit and a step's correction overshoots: rounding noise grows
                // until bonds fail. Tin at everyday stiffness tore itself apart that way.
                damp: (2.0 * (m.damping + 0.7 * (1.0 - scale.sqrt())) * (k_eff * mass * 0.5).sqrt())
                    .min(DAMP_LIMIT * mass * self.c_eff / (CFL * H)),
                contact_zeta: (m.contact_damping + 0.5 * (1.0 - scale.sqrt())).min(1.0),
                // A row of bonds carries the stress over one row spacing. Calibrated by the
                // tensile test in examples/validate.rs, which reads strength back to within 1%.
                cap_t: 0.866 * m.yield_t * H * DEPTH,
                cap_c: 0.866 * m.yield_c * H * DEPTH,
                frac: m.frac_strain,
                mu: m.mu,
                melt: m.melt,
                cond: m.conductivity * DEPTH * THERMAL_ACCEL,
                cond_reacted: m.reacted_conductivity * DEPTH * THERMAL_ACCEL,
                softened: scale < 1.0,
                heat_cap: m.cp * mass,
                cohesion: m.cohesion * H * DEPTH,
                area_stress: 1.0 / (H * DEPTH),
                hysteresis: 2.5 * (1.0 - scale.sqrt()),
                shock_q: 2.0 * m.density * H * DEPTH,
                strain_limit: (OVERSTRAIN * m.yield_t / m.young).clamp(4e-4, 0.01),
            };
        }
    }

    // ---------------------------------------------------------------- spawning

    /// Fill a shape with lattice points. `inside` gets coordinates in the shape's frame.
    /// `merge` also bonds to touching particles of the same material (brush strokes).
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_shape(
        &mut self,
        mat: u8,
        center: (f64, f64),
        half: (f64, f64),
        angle: f64,
        velocity: (f64, f64),
        group: u16,
        merge: bool,
        inside: &dyn Fn(f64, f64) -> bool,
    ) -> Vec<u32> {
        let m = &MATERIALS[mat as usize];
        let (sin, cos) = angle.sin_cos();
        // Unrotated shapes sit on one global lattice so that brush stamps line up.
        let (cx, cy) = if angle == 0.0 {
            (
                (center.0 / H).round() * H,
                (center.1 / (2.0 * ROW)).round() * 2.0 * ROW,
            )
        } else {
            center
        };
        let reach = half.0.max(half.1) * 1.5 + H;
        let rows = (reach / ROW) as i32 + 1;
        let cols = (reach / H) as i32 + 1;

        let world = self.build_spawn_grid();
        let mut new: Vec<(f64, f64, i16)> = Vec::new();
        for j in -rows..=rows {
            for i in -cols..=cols {
                let lx = (i as f64 + 0.5 * (j & 1) as f64) * H;
                let ly = j as f64 * ROW;
                if lx.abs() > half.0 + 1e-9 || ly.abs() > half.1 + 1e-9 || !inside(lx, ly) {
                    continue;
                }
                let x = cx + lx * cos - ly * sin;
                let y = cy + lx * sin + ly * cos;
                if y < 0.45 * H || !world.free(self, x, y, 0.85 * H) {
                    continue;
                }
                // Loose matter does not come in rows.
                let (x, y) = if m.bonded {
                    // Rest lengths are taken from the jittered positions, so this stores no stress.
                    // Only for rough, aggregate-like solids: it also roughens faces, which adds friction.
                    let amount = if m.disorder >= 0.5 { 0.12 * m.disorder * H } else { 0.0 };
                    (
                        x + (self.rng.f64() - 0.5) * amount,
                        y + (self.rng.f64() - 0.5) * amount,
                    )
                } else {
                    (
                        x + (self.rng.f64() - 0.5) * 0.3 * H,
                        y + (self.rng.f64() - 0.5) * 0.3 * H,
                    )
                };
                new.push((x, y, j as i16));
            }
        }

        // The very next step has to know about this speed, or its first move is a huge leap.
        self.v_any = self.v_any.max(velocity.0.hypot(velocity.1));
        let first = self.particles.len() as u32;
        for &(x, y, row) in &new {
            self.particles.push(Particle {
                x,
                y,
                vx: velocity.0,
                vy: velocity.1,
                // Anything that would melt at room temperature starts out frozen.
                // Near absolute zero, 20 K below is not a temperature.
                temp: if m.melt <= T_ROOM {
                    (m.melt - 20.0).max(0.8 * m.melt)
                } else if m.boil <= T_ROOM {
                    m.boil - 3.0
                } else {
                    T_ROOM
                },
                mass: particle_mass(m),
                heat: 0.0,
                latent: 0.0,
                floor_fn: 0.0,
                floor_tx: 0.0,
                stress: 0.0,
                fuel: 1.0,
                absorbed: 0.0,
                size: if m.bonded { 1.0 } else { 0.84 + 0.32 * self.rng.f32() },
                nx: 0.0,
                ny: 0.0,
                group,
                row,
                mat,
                nbonds: 0,
                alive: true,
                burning: false,
                grabbed: false,
                det_pending: false,
                touching: false,
            });
        }

        if m.bonded {
            let mut grid = world;
            let total = self.particles.len();
            grid.next.resize(total, u32::MAX);
            for i in first as usize..total {
                let p = self.particles[i];
                grid.insert(i as u32, p.x, p.y);
            }
            for i in first as usize..total {
                let pi = self.particles[i];
                grid.for_near(pi.x, pi.y, |j| {
                    let j = j as usize;
                    if j == i || (j >= first as usize && j < i) {
                        return;
                    }
                    if j < first as usize && !merge {
                        return;
                    }
                    let pj = self.particles[j];
                    if pj.mat != mat || !pj.alive {
                        return;
                    }
                    let (dx, dy) = (pj.x - pi.x, pj.y - pi.y);
                    let r = (dx * dx + dy * dy).sqrt();
                    if r < 1.15 * H {
                        let (st, kf) = bond_scale(mat, pi.row, pj.row);
                        let st = st * (1.0 + m.disorder as f32 * (self.rng.f32() - 0.5) * 2.0).max(0.1);
                        self.bonds.push(new_bond(i as u32, j as u32, r, st, kf));
                    }
                });
            }
        }

        self.bonds_dirty = true;
        self.topo_dirty = true;
        self.neutrons.mark_dirty();
        (first..self.particles.len() as u32).collect()
    }

    pub fn spawn_rect(
        &mut self,
        mat: u8,
        center: (f64, f64),
        size: (f64, f64),
        angle: f64,
        velocity: (f64, f64),
    ) -> Vec<u32> {
        let half = (size.0 * 0.5, size.1 * 0.5);
        self.spawn_shape(mat, center, half, angle, velocity, 0, false, &|_, _| true)
    }

    pub fn spawn_disc(
        &mut self,
        mat: u8,
        center: (f64, f64),
        radius: f64,
        velocity: (f64, f64),
        merge: bool,
    ) -> Vec<u32> {
        self.spawn_shape(
            mat,
            center,
            (radius, radius),
            0.0,
            velocity,
            0,
            merge,
            &move |x, y| x * x + y * y <= radius * radius,
        )
    }

    /// Turn particles into a motor whose motion is prescribed.
    pub fn add_motor(&mut self, members: Vec<u32>, velocity: (f64, f64), omega: f64) -> usize {
        let id = self.motors.len();
        let n = members.len().max(1) as f64;
        let (mut cx, mut cy) = (0.0, 0.0);
        for &m in &members {
            cx += self.particles[m as usize].x / n;
            cy += self.particles[m as usize].y / n;
        }
        let mut list = Vec::with_capacity(members.len());
        let mut mass = 0.0;
        for &m in &members {
            let p = &mut self.particles[m as usize];
            mass += p.mass;
            p.group = id as u16 + 1;
            list.push((m, p.x - cx, p.y - cy));
        }
        self.motors.push(Motor {
            cx,
            cy,
            vx: velocity.0,
            vy: velocity.1,
            angle: 0.0,
            omega,
            enabled: true,
            members: list,
            reaction: (0.0, 0.0),
            reaction_avg: (0.0, 0.0),
            stop_at: None,
            clamp_force: None,
            mass,
            tribometer: None,
        });
        id
    }

    pub fn anchor(&mut self, members: &[u32]) {
        for &m in members {
            let p = &mut self.particles[m as usize];
            p.group = STATIC_GROUP;
            p.vx = 0.0;
            p.vy = 0.0;
        }
    }

    fn build_spawn_grid(&self) -> SpawnGrid {
        let mut g = SpawnGrid::new(self.particles.len());
        for (i, p) in self.particles.iter().enumerate() {
            if p.alive {
                g.insert(i as u32, p.x, p.y);
            }
        }
        g
    }

    // ---------------------------------------------------------------- player tools

    pub fn erase(&mut self, x: f64, y: f64, radius: f64) {
        let r2 = radius * radius;
        let hits: Vec<u32> = self.within(x, y, r2);
        for i in hits {
            self.kill(i);
        }
    }

    /// Remove what lies inside a shape, along with any timers there.
    pub fn erase_shape(&mut self, x: f64, y: f64, radius: f64, shape: &Shape) {
        let hits = self.within(x, y, radius * radius);
        for i in hits {
            let p = &self.particles[i as usize];
            if shape.contains(p.x - x, p.y - y, radius) {
                self.kill(i);
            }
        }
        self.timers.retain(|t| !shape.contains(t.x - x, t.y - y, radius));
    }

    /// Something that goes off `delay` seconds from now.
    pub fn add_timer(&mut self, kind: TimerKind, x: f64, y: f64, radius: f64, delay: f64) {
        self.timers.push(Timer { kind, x, y, radius, at: self.time + delay, fired: false });
    }

    pub fn timers_due(&self, by: f64) -> bool {
        self.timers.iter().any(|t| !t.fired && t.at <= by)
    }

    /// When the GPU solver has to hand the world back for the next timer, or `goal` if that is sooner
    /// than any. It stops there exactly, as it cannot fire a timer in the middle of a batch.
    pub fn next_handover(&self, goal: f64) -> f64 {
        self.timers.iter().filter(|t| !t.fired).fold(goal, |soonest, t| soonest.min(t.at - TIMER_LEAD))
    }

    /// Timers the GPU solver has reached. They go off ahead of their moment and count down from here.
    /// Never in a world the CPU runs: its steps set timers off on time, and an initiator set off early
    /// sends its neutrons in before the squeeze, so the device fizzles.
    pub fn handover_due(&self) -> bool {
        !self.runs_on_cpu() && self.timers_due(self.time + TIMER_LEAD + TIMER_SLACK)
    }

    /// Monte Carlo neutrons do not suit a GPU, so worlds with fissile material run here.
    pub fn runs_on_cpu(&self) -> bool {
        self.particles.iter().any(|p| p.alive && MATERIALS[p.mat as usize].neutron == NeutronRole::Fissile)
    }

    pub fn fire_handover_timers(&mut self) {
        self.fire_timers(self.time + TIMER_LEAD + TIMER_SLACK);
    }

    /// Set off every timer due by `by`. Charges are scheduled for their exact moment, so that
    /// several detonators stay in step even if this only runs once a frame.
    pub fn fire_timers(&mut self, by: f64) {
        for n in 0..self.timers.len() {
            let t = self.timers[n];
            if t.fired || t.at > by {
                continue;
            }
            self.timers[n].fired = true;
            match t.kind {
                TimerKind::Detonator => {
                    self.trigger_at(t.at.max(self.time), t.x, t.y, t.radius);
                    for i in self.within(t.x, t.y, t.radius * t.radius) {
                        let p = &mut self.particles[i as usize];
                        let m = &MATERIALS[p.mat as usize];
                        if m.detonation.is_none() && m.ignite < f64::MAX {
                            p.temp = p.temp.max(m.ignite + 50.0);
                        }
                    }
                }
                TimerKind::Initiator => {
                    self.neutrons.inject(&self.particles, t.x, t.y, t.radius, INITIATOR_NEUTRONS);
                }
            }
        }
    }

    pub fn add_heat(&mut self, x: f64, y: f64, radius: f64, delta_t: f64) {
        let r2 = radius * radius;
        for p in self.particles.iter_mut() {
            if p.alive {
                let (dx, dy) = (p.x - x, p.y - y);
                if dx * dx + dy * dy < r2 {
                    p.temp = (p.temp + delta_t).max(4.0);
                }
            }
        }
    }

    fn within(&self, x: f64, y: f64, r2: f64) -> Vec<u32> {
        self.particles
            .iter()
            .enumerate()
            .filter(|(_, p)| {
                let (dx, dy) = (p.x - x, p.y - y);
                p.alive && dx * dx + dy * dy < r2
            })
            .map(|(i, _)| i as u32)
            .collect()
    }

    pub fn nearest(&self, x: f64, y: f64, max_r: f64) -> Option<usize> {
        let mut best = None;
        let mut best_d = max_r * max_r;
        for (i, p) in self.particles.iter().enumerate() {
            if p.alive {
                let (dx, dy) = (p.x - x, p.y - y);
                let d = dx * dx + dy * dy;
                if d < best_d {
                    best_d = d;
                    best = Some(i);
                }
            }
        }
        best
    }

    /// Take hold of the whole bonded body at a point.
    pub fn begin_grab(&mut self, x: f64, y: f64, strength: f64) -> bool {
        self.ensure_adjacency();
        let Some(start) = self.nearest(x, y, 4.0 * H) else {
            return false;
        };
        let mut members = Vec::new();
        let mut stack = vec![start as u32];
        self.particles[start].grabbed = true;
        while let Some(i) = stack.pop() {
            members.push(i);
            let (a, b) = (self.bond_off[i as usize], self.bond_off[i as usize + 1]);
            for e in &self.bond_adj[a as usize..b as usize] {
                let bond = &self.bonds[(e >> 1) as usize];
                if !bond.alive {
                    continue;
                }
                let other = if bond.i == i { bond.j } else { bond.i };
                let q = &mut self.particles[other as usize];
                if !q.grabbed && q.group == 0 {
                    q.grabbed = true;
                    stack.push(other);
                }
            }
        }
        self.grab = Some(Grab {
            members,
            target: (x, y),
            ax: 0.0,
            ay: 0.0,
            strength,
        });
        true
    }

    pub fn end_grab(&mut self) {
        if let Some(g) = self.grab.take() {
            for m in g.members {
                if let Some(p) = self.particles.get_mut(m as usize) {
                    p.grabbed = false;
                }
            }
        }
    }

    /// Mark a particle (and neighbours as the wave reaches them) for detonation.
    pub fn trigger(&mut self, x: f64, y: f64, radius: f64) {
        let hits = self.within(x, y, radius * radius);
        for i in hits {
            let p = &mut self.particles[i as usize];
            if MATERIALS[p.mat as usize].detonation.is_some() {
                if !p.det_pending {
                    p.det_pending = true;
                    self.pending.push((self.time, i));
                }
            } else if MATERIALS[p.mat as usize].ignite < f64::MAX {
                p.temp = p.temp.max(MATERIALS[p.mat as usize].ignite + 50.0);
            }
        }
    }

    /// Pin or release the whole bonded body at a point. Returns its new state.
    pub fn toggle_static(&mut self, x: f64, y: f64) -> Option<bool> {
        self.ensure_adjacency();
        let start = self.nearest(x, y, 4.0 * H)?;
        let pin = self.particles[start].group != STATIC_GROUP;
        let mut seen = vec![false; self.particles.len()];
        seen[start] = true;
        let mut stack = vec![start as u32];
        while let Some(i) = stack.pop() {
            let p = &mut self.particles[i as usize];
            if pin {
                if p.group == 0 {
                    p.group = STATIC_GROUP;
                    p.vx = 0.0;
                    p.vy = 0.0;
                }
            } else if p.group == STATIC_GROUP {
                p.group = 0;
            }
            let (a, b) = (self.bond_off[i as usize], self.bond_off[i as usize + 1]);
            for e in &self.bond_adj[a as usize..b as usize] {
                let bond = &self.bonds[(e >> 1) as usize];
                if bond.alive {
                    let other = if bond.i == i { bond.j } else { bond.i };
                    if !seen[other as usize] {
                        seen[other as usize] = true;
                        stack.push(other);
                    }
                }
            }
        }
        Some(pin)
    }

    /// Timed detonator: explosives near a point go off at simulation time `at`.
    pub fn trigger_at(&mut self, at: f64, x: f64, y: f64, radius: f64) {
        let hits = self.within(x, y, radius * radius);
        for i in hits {
            let p = &mut self.particles[i as usize];
            if MATERIALS[p.mat as usize].detonation.is_some() && !p.det_pending {
                p.det_pending = true;
                self.pending.push((at, i));
            }
        }
    }

    pub fn kill(&mut self, i: u32) {
        let p = &mut self.particles[i as usize];
        if !p.alive {
            return;
        }
        p.alive = false;
        p.grabbed = false;
        self.dead += 1;
        self.soft_dirty = true;
        self.neutrons.mark_dirty();
        if self.bonds_dirty {
            // Fresh particles have no adjacency yet: mark by scan.
            for b in self.bonds.iter_mut() {
                if b.i == i || b.j == i {
                    b.alive = false;
                }
            }
            return;
        }
        let (a, b) = (self.bond_off[i as usize], self.bond_off[i as usize + 1]);
        for e in a..b {
            let idx = (self.bond_adj[e as usize] >> 1) as usize;
            self.bonds[idx].alive = false;
        }
    }

    // ---------------------------------------------------------------- neighbour lists

    fn ensure_adjacency(&mut self) {
        if !self.bonds_dirty {
            return;
        }
        let n = self.particles.len();
        self.bond_off.clear();
        self.bond_off.resize(n + 1, 0);
        for b in &self.bonds {
            self.bond_off[b.i as usize + 1] += 1;
            self.bond_off[b.j as usize + 1] += 1;
        }
        for i in 0..n {
            self.bond_off[i + 1] += self.bond_off[i];
        }
        self.bond_adj.clear();
        self.bond_adj.resize(self.bonds.len() * 2, 0);
        let mut cursor = self.bond_off.clone();
        for (idx, b) in self.bonds.iter().enumerate() {
            let e = (idx as u32) << 1;
            self.bond_adj[cursor[b.i as usize] as usize] = e;
            cursor[b.i as usize] += 1;
            self.bond_adj[cursor[b.j as usize] as usize] = e | 1;
            cursor[b.j as usize] += 1;
        }
        // Initial bond counts, needed to pick surface particles before the first force pass.
        let bond_off = &self.bond_off;
        let bond_adj = &self.bond_adj;
        let bonds = &self.bonds;
        self.particles
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, p)| {
                let (a, b) = (bond_off[i] as usize, bond_off[i + 1] as usize);
                p.nbonds = bond_adj[a..b]
                    .iter()
                    .filter(|&&e| bonds[(e >> 1) as usize].alive)
                    .count() as u8;
            });
        self.bonds_dirty = false;
    }

    /// Drop dead particles and bonds, remapping every index that points at them.
    pub(crate) fn compact(&mut self) {
        let mut map = vec![u32::MAX; self.particles.len()];
        let mut next = 0u32;
        for (i, p) in self.particles.iter().enumerate() {
            if p.alive {
                map[i] = next;
                next += 1;
            }
        }
        self.particles.retain(|p| p.alive);
        // Bonds handed back by the GPU can still point at a particle that has died.
        self.bonds
            .retain(|b| b.alive && map[b.i as usize] != u32::MAX && map[b.j as usize] != u32::MAX);
        for b in self.bonds.iter_mut() {
            b.i = map[b.i as usize];
            b.j = map[b.j as usize];
        }
        self.contacts
            .retain(|c| map[c.i as usize] != u32::MAX && map[c.j as usize] != u32::MAX);
        for c in self.contacts.iter_mut() {
            c.i = map[c.i as usize];
            c.j = map[c.j as usize];
        }
        for motor in self.motors.iter_mut() {
            motor.members.retain(|m| map[m.0 as usize] != u32::MAX);
            for m in motor.members.iter_mut() {
                m.0 = map[m.0 as usize];
            }
        }
        if let Some(g) = self.grab.as_mut() {
            g.members.retain(|&m| map[m as usize] != u32::MAX);
            for m in g.members.iter_mut() {
                *m = map[*m as usize];
            }
        }
        self.pending.retain(|e| map[e.1 as usize] != u32::MAX);
        for e in self.pending.iter_mut() {
            e.1 = map[e.1 as usize];
        }
        self.dead = 0;
        self.bonds_dirty = true;
        self.neutrons.mark_dirty();
    }

    fn rebuild_lists(&mut self) {
        self.rebuilds += 1;
        if self.compaction && self.dead * 20 > self.particles.len().max(400) {
            self.compact();
        }
        self.ensure_adjacency();

        // Only surface particles can meet anything: interior ones are caged by six bonds.
        // When something moves fast, interiors can meet too: a projectile that outruns the
        // fracture of its target would otherwise pass through as a ghost. Then interiors near
        // anything that looks around join the grid, and surface or moving particles look.
        let fastest = self.v_touching.max(self.v_any).max(self.v_motor);
        let full = fastest > FULL_SEARCH_SPEED;
        let flying = FULL_SEARCH_SPEED.max(0.2 * fastest);
        let flying2 = flying * flying;
        // Plain loops on purpose: for work this small, handing it to threads costs more.
        let particles = &self.particles;
        self.surface.clear();
        self.query.clear();
        self.search.clear();
        for (i, p) in particles.iter().enumerate() {
            if p.alive && p.nbonds < 6 {
                self.surface.push(i as u32);
            }
            if full && p.alive && is_query(p, flying2) {
                self.query.push(i as u32);
            }
        }
        if full {
            // Coarse map of where looking particles are, spread by one coarse cell.
            let (cw, ch) = (GRID_W / COARSE + 1, GRID_H / COARSE + 1);
            self.coarse.clear();
            self.coarse.resize(cw * ch, false);
            for &i in &self.query {
                let p = &particles[i as usize];
                let (gx, gy) = grid_coord(p.x, p.y);
                let (cx, cy) = (gx / COARSE, gy / COARSE);
                for y in cy.saturating_sub(1)..=(cy + 1).min(ch - 1) {
                    for x in cx.saturating_sub(1)..=(cx + 1).min(cw - 1) {
                        self.coarse[y * cw + x] = true;
                    }
                }
            }
            for (i, p) in particles.iter().enumerate() {
                if p.alive {
                    let (gx, gy) = grid_coord(p.x, p.y);
                    if self.coarse[gy / COARSE * cw + gx / COARSE] {
                        self.search.push(i as u32);
                    }
                }
            }
        } else {
            self.search.extend_from_slice(&self.surface);
            self.query.extend_from_slice(&self.surface);
        }

        self.grid_head.fill(u32::MAX);
        self.grid_next.resize(self.particles.len(), u32::MAX);
        for &i in &self.search {
            let p = &self.particles[i as usize];
            let (cx, cy) = grid_coord(p.x, p.y);
            let c = cy * GRID_W + cx;
            self.grid_next[i as usize] = self.grid_head[c];
            self.grid_head[c] = i;
        }

        let particles = &self.particles;
        let grid_head = &self.grid_head;
        let grid_next = &self.grid_next;
        let bond_off = &self.bond_off;
        let bond_adj = &self.bond_adj;
        let bonds = &self.bonds;
        let rt = &self.rt;

        let mut pairs: Vec<(u32, u32)> = self
            .query
            .par_iter()
            .with_min_len(256)
            .flat_map_iter(|&i| {
                let pi = &particles[i as usize];
                let (cx, cy) = grid_coord(pi.x, pi.y);
                let mut out = Vec::new();
                for gy in cy.saturating_sub(1)..=(cy + 1).min(GRID_H - 1) {
                    for gx in cx.saturating_sub(1)..=(cx + 1).min(GRID_W - 1) {
                        let mut j = grid_head[gy * GRID_W + gx];
                        while j != u32::MAX {
                            // Each pair once: from its lower index, or from whichever end looks.
                            if j != i && (j > i || !is_query(&particles[j as usize], flying2)) {
                                let pj = &particles[j as usize];
                                let (dx, dy) = (pj.x - pi.x, pj.y - pi.y);
                                let cohesive = pi.mat == pj.mat
                                    && rt[pi.mat as usize].cohesion > 0.0;
                                let cut = if cohesive { 1.4 * R0 } else { 1.35 * R0 } + SKIN;
                                if dx * dx + dy * dy < cut * cut {
                                    let a = bond_off[i as usize] as usize;
                                    let b = bond_off[i as usize + 1] as usize;
                                    let bonded = bond_adj[a..b].iter().any(|&e| {
                                        let bd = &bonds[(e >> 1) as usize];
                                        bd.alive && (bd.i == j || bd.j == j)
                                    });
                                    if !bonded {
                                        out.push((i.min(j), i.max(j)));
                                    }
                                }
                            }
                            j = grid_next[j as usize];
                        }
                    }
                }
                out.into_iter()
            })
            .collect();
        pairs.par_sort_unstable();

        // Carry friction and load history over to the new list.
        let old = &self.contacts;
        let merged: Vec<Contact> = pairs
            .par_iter()
            .with_min_len(1024)
            .map(|&(i, j)| match old.binary_search_by_key(&(i, j), |c| (c.i, c.j)) {
                Ok(found) => old[found],
                Err(_) => Contact {
                    i,
                    j,
                    fnorm: 0.0,
                    r_prev: R0 * 2.0,
                    tx: 0.0,
                    ty: 0.0,
                    out_fx: 0.0,
                    out_fy: 0.0,
                    out_heat: 0.0,
                    out_q: 0.0,
                    out_abs: 0.0,
                    touching: false,
                    flat: false,
                },
            })
            .collect();
        self.contacts = merged;

        let n = self.particles.len();
        self.contact_off.clear();
        self.contact_off.resize(n + 1, 0);
        for c in &self.contacts {
            self.contact_off[c.i as usize + 1] += 1;
            self.contact_off[c.j as usize + 1] += 1;
        }
        for i in 0..n {
            self.contact_off[i + 1] += self.contact_off[i];
        }
        self.contact_adj.clear();
        self.contact_adj.resize(self.contacts.len() * 2, 0);
        let mut cursor = self.contact_off.clone();
        for (idx, c) in self.contacts.iter().enumerate() {
            let e = (idx as u32) << 1;
            self.contact_adj[cursor[c.i as usize] as usize] = e;
            cursor[c.i as usize] += 1;
            self.contact_adj[cursor[c.j as usize] as usize] = e | 1;
            cursor[c.j as usize] += 1;
        }
        self.moved = 0.0;
        self.topo_dirty = false;
    }

    // ---------------------------------------------------------------- stepping

    fn choose_dt(&mut self) {
        let mut target = (C_PER_SPEED * self.v_touching).max(2.0 * self.v_any).max(self.c_floor);
        if self.gas.awake {
            target = target.max(1.5 * self.gas.max_speed);
        }
        if self.neutrons.prompt_critical() {
            target = C_MAX;
        }
        // Under heavy load, stiffen until bonds are within the strain limit: strain scales
        // with 1/c^2 at a fixed force, but stored forces hold while it rises.
        if self.overload > 1.0 {
            target = target.max(self.c_eff * self.overload.sqrt().min(1.05));
        } else if self.overload > 0.5 {
            target = target.max(self.c_eff);
        }
        self.v_motor = 0.0;
        for m in &self.motors {
            if m.enabled {
                let mut radius = 0.0f64;
                if m.omega != 0.0 {
                    for member in &m.members {
                        radius = radius.max(member.1.hypot(member.2));
                    }
                }
                let v = m.vx.hypot(m.vy) + m.omega.abs() * radius;
                self.v_motor = self.v_motor.max(v);
                target = target.max(C_PER_SPEED * v);
            }
        }
        let target = target.min(C_MAX);
        // Stiffen instantly, relax gently, at a rate tied to physical time so that extreme
        // slow motion does not change what happens.
        let progress = (self.dt * self.c_eff / (CFL * H)).clamp(0.0, 1.0);
        self.c_eff = target.max(self.c_eff * (1.0 - 0.002 * progress));
        self.dt = CFL * H / self.c_eff;
        if self.gas.awake {
            self.dt = self.dt.min(3.0 * self.gas.stable_dt());
        }
        // Nothing may cross more than a fifth of a particle per step, however fast it flies.
        // Stiffness tops out at C_MAX, but a shot at 20 km/s must not skip through a wall.
        let fastest = self.v_touching.max(self.v_any).max(self.v_motor);
        if fastest > 0.0 {
            self.dt = self.dt.min(0.2 * H / fastest);
        }
        // Slow motion takes shorter steps, so that the world moves on a little every frame. The rate
        // is a setting and the burst a state of the world, so frame times still change nothing.
        let mut rate = self.time_rate;
        if self.slow_bursts && (self.neutrons.burst() || self.neutrons.fusion_burning) {
            rate = rate.min(crate::pace::BURST_RATE);
        }
        self.dt = self.dt.min(crate::pace::step_cap(rate));
    }

    pub fn step(&mut self) {
        self.choose_dt();
        self.update_runtime_materials();
        self.update_grab();
        self.steps_since_rebuild += 1;
        if self.topo_dirty
            || self.moved >= 0.45 * SKIN
            || (self.soft_dirty && self.steps_since_rebuild >= BREAK_REBUILD_STEPS)
        {
            self.rebuild_lists();
            self.soft_dirty = false;
            self.steps_since_rebuild = 0;
        }
        let dt = self.dt;
        self.compute_pairs(dt);
        let pass = self.gather_and_integrate(dt);
        self.v_touching = pass.v_touching;
        self.v_any = pass.v_any;
        self.overload = pass.overload;
        // Machines count as motion too, or contacts with them would never be found.
        self.moved += pass.v_any.max(pass.v_touching).max(self.v_motor) * dt;
        self.max_temp = pass.tmax;
        self.kinetic = pass.ke;
        self.max_speed = pass.v_any.max(pass.v_touching);
        if pass.breaks {
            self.soft_dirty = true;
        }
        self.drive_motors(dt);
        self.handle_events(pass.events);
        if self.timers_due(self.time) {
            self.fire_timers(self.time);
        }
        self.run_pending();
        self.gas_phase(dt);
        self.neutron_phase(dt);
        self.time += dt;
        self.steps += 1;
    }

    pub fn update_grab(&mut self) {
        let Some(grab) = self.grab.as_mut() else {
            return;
        };
        if grab.members.is_empty() {
            return;
        }
        let (mut cx, mut cy, mut vx, mut vy, mut n) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for &m in &grab.members {
            let p = &self.particles[m as usize];
            if p.alive {
                cx += p.x;
                cy += p.y;
                vx += p.vx;
                vy += p.vy;
                n += 1.0;
            }
        }
        if n == 0.0 {
            return;
        }
        let (cx, cy, vx, vy) = (cx / n, cy / n, vx / n, vy / n);
        let omega = 25.0 * grab.strength.sqrt();
        let mut ax = omega * omega * (grab.target.0 - cx) - 1.6 * omega * vx;
        let mut ay = omega * omega * (grab.target.1 - cy) - 1.6 * omega * vy + self.gravity;
        let limit = 800.0 * grab.strength;
        let mag = ax.hypot(ay);
        if mag > limit {
            ax *= limit / mag;
            ay *= limit / mag;
        }
        grab.ax = ax;
        grab.ay = ay;
    }

    fn compute_pairs(&mut self, dt: f64) {
        let particles = &self.particles;
        let rt = &self.rt;

        self.bonds
            .par_iter_mut()
            .with_min_len(512)
            .for_each(|b| {
                if !b.alive {
                    // The heat of the breaking step has been collected by now.
                    b.out_heat = 0.0;
                    return;
                }
                let pi = &particles[b.i as usize];
                let pj = &particles[b.j as usize];
                // Two held particles cannot move each other. Steel sheets, machine heads and
                // pinned plates are mostly this; heat still has to flow through them.
                if pi.group != 0 && pj.group != 0 {
                    let (dx, dy) = (pj.x - pi.x, pj.y - pi.y);
                    let r = (dx * dx + dy * dy).sqrt().max(1e-9);
                    b.out_fx = 0.0;
                    b.out_fy = 0.0;
                    b.out_heat = 0.0;
                    b.out_abs = 0.0;
                    b.out_q = rt[pi.mat as usize].cond * (pj.temp - pi.temp) * dt;
                    // Their surface normals still decide how others touch them.
                    b.out_nx = (dx / r) as f32;
                    b.out_ny = (dy / r) as f32;
                    return;
                }
                let m = &rt[pi.mat as usize];
                let (dx, dy) = (pj.x - pi.x, pj.y - pi.y);
                let r = (dx * dx + dy * dy).sqrt().max(1e-9);
                let (nx, ny) = (dx / r, dy / r);
                let t_avg = 0.5 * (pi.temp + pj.temp);
                if t_avg > m.melt {
                    b.alive = false;
                    b.out_fx = 0.0;
                    b.out_fy = 0.0;
                    b.out_heat = 0.0;
                    b.out_q = 0.0;
                    b.out_abs = 0.0;
                    return;
                }
                let soft = thermal_softening(t_avg, m.melt)
                    * (pi.fuel.min(pj.fuel) as f64).max(0.05);
                let k = m.k_eff * b.stiffness as f64;
                let stretch = r - b.l_prev;
                b.l_prev = r;
                let mut f = b.f * m.relax;
                let mut heat = 0.0;
                // Below this it is rounding noise being damped, not motion. Slower real vibration
                // holds next to no energy, so no heat is missed by leaving it out.
                let trembling = stretch.abs() < BOND_NOISE_SPEED * dt;
                // Structural damping: moving back towards the bond's mean load is stiffer than
                // moving away from it, so each vibration loses a fixed share of its energy
                // whatever its frequency, while a steady load is carried for ever. A softened
                // body would otherwise ring slowly and throw itself back off the ground.
                if m.hysteresis > 0.0 {
                    let wobble = f - b.f_mean;
                    if wobble * stretch < 0.0 {
                        let extra = k * m.hysteresis * stretch;
                        let limited = if extra.abs() > wobble.abs() { -wobble } else { extra };
                        if !trembling {
                            heat += (wobble * limited / k).abs();
                        }
                        f += limited;
                    }
                }
                f += k * stretch;
                let cap_t = m.cap_t * b.strength as f64 * soft;
                let cap_c = m.cap_c * b.strength as f64 * soft;
                if f > cap_t {
                    let plastic = (f - cap_t) / k;
                    f = cap_t;
                    heat += cap_t * plastic;
                    b.eps += plastic / b.rest as f64;
                } else if f < -cap_c * densify(r, b.rest as f64) {
                    // Solids barely change volume: squeezing bonds shut gets rapidly harder,
                    // which forces crushed material to flow sideways as real metal does.
                    let cap = cap_c * densify(r, b.rest as f64);
                    let plastic = (-cap - f) / k;
                    f = -cap;
                    heat += cap * plastic;
                    // Metal under pressure flows much further before it tears.
                    b.eps += 0.1 * plastic / b.rest as f64;
                }
                let dvn = (pj.vx - pi.vx) * nx + (pj.vy - pi.vy) * ny;
                let mut damp = m.damp * dvn;
                // Artificial viscosity (von Neumann-Richtmyer): a shock front is irreversible.
                // Without it a 2 km/s impact passes through as a clean elastic wave and leaves
                // the material cold. The limit keeps it stable at extreme closing speeds.
                if dvn < 0.0 {
                    let limit = 0.5 * m.mass / dt;
                    damp -= (m.shock_q * dvn * dvn).min(limit * -dvn);
                }
                if !trembling {
                    heat += damp * dvn * dt;
                }
                if b.eps > m.frac || (m.frac == 0.0 && heat > 0.0 && f.abs() >= cap_t.min(cap_c)) {
                    b.alive = false;
                    b.out_fx = 0.0;
                    b.out_fy = 0.0;
                    // The elastic energy in a bond that snaps ends up as heat too.
                    b.out_heat = heat + 0.5 * f * f / k;
                    b.out_q = 0.0;
                    b.out_abs = 0.0;
                    return;
                }
                b.f = f;
                b.f_mean += (f - b.f_mean) * (dt / MEAN_LOAD_TIME).min(1.0);
                let total = f + damp;
                b.out_fx = total * nx;
                b.out_fy = total * ny;
                b.out_heat = heat;
                b.out_q = m.conductance(pi.fuel).max(m.conductance(pj.fuel)) * (pj.temp - pi.temp) * dt;
                b.out_nx = nx as f32;
                b.out_ny = ny as f32;
                b.out_abs = f.abs() as f32;
            });

        let c_floor = self.c_floor;
        self.contacts
            .par_iter_mut()
            .with_min_len(256)
            .for_each(|c| {
                let pi = &particles[c.i as usize];
                let pj = &particles[c.j as usize];
                c.out_fx = 0.0;
                c.out_fy = 0.0;
                c.out_heat = 0.0;
                c.out_q = 0.0;
                c.out_abs = 0.0;
                c.touching = false;
                if !pi.alive || !pj.alive {
                    return;
                }
                let (dx, dy) = (pj.x - pi.x, pj.y - pi.y);
                let r2 = dx * dx + dy * dy;
                let mi = &rt[pi.mat as usize];
                let mj = &rt[pj.mat as usize];
                let k = mi.k_eff.min(mj.k_eff);

                // Two flat faces: measure the gap along their common normal and share the
                // load with a triangle kernel. Weights over a row of spacing H sum to one, so
                // the face feels no lattice bumps and Coulomb friction is what remains.
                let (sx, sy) = (pi.nx - pj.nx, pi.ny - pj.ny);
                let s2 = sx * sx + sy * sy;
                let dot = pi.nx * pj.nx + pi.ny * pj.ny;
                let mut flat = None;
                if s2 > 0.5 && dot < -0.1 && pi.nbonds >= 2 && pj.nbonds >= 2 {
                    // A corner against a face takes the face's normal, otherwise corners
                    // tilt the contact and act like a ramp.
                    let (ax, ay) = match (pi.nbonds == 4, pj.nbonds == 4) {
                        (true, false) => (pi.nx, pi.ny),
                        (false, true) => (-pj.nx, -pj.ny),
                        _ => (sx, sy),
                    };
                    let s = (ax * ax + ay * ay).sqrt().max(1e-6);
                    let (ux, uy) = ((ax / s) as f64, (ay / s) as f64);
                    let gap = dx * ux + dy * uy;
                    // Only for faces that are actually apart; a deep overlap is a violent
                    // collision, and the plain particle model handles that one better.
                    if gap > 0.75 * H && gap > 0.4 * gap.hypot(dx * uy - dy * ux) {
                        let tang = (dx * uy - dy * ux).abs();
                        flat = Some((ux, uy, gap, (1.0 - tang / H).max(0.0)));
                    }
                }

                // A machine's surface is smooth at any depth, with no gaps to lock into or slip through.
                let machine = |p: &Particle| p.group != 0 && p.group != STATIC_GROUP;
                let is_machine = machine(pi) || machine(pj);
                if machine(pi) != machine(pj) {
                    let (ax, ay) = if machine(pi) { (pi.nx, pi.ny) } else { (-pj.nx, -pj.ny) };
                    let s = ax.hypot(ay);
                    if s > 1e-3 {
                        let (ux, uy) = ((ax / s) as f64, (ay / s) as f64);
                        let tang = (dx * uy - dy * ux).abs();
                        flat = Some((ux, uy, dx * ux + dy * uy, (1.0 - tang / H).max(0.0)));
                    }
                }

                let (nx, ny, weight, gap, rest, core);
                if let Some((ux, uy, g, w)) = flat {
                    (nx, ny, weight, gap, rest, core) = (ux, uy, w, g, ROW, 0.5 * R0);
                } else {
                    let r = r2.sqrt().max(1e-9);
                    let touch = R0 * 0.5 * (pi.size + pj.size) as f64;
                    (nx, ny, weight, gap, rest, core) = (dx / r, dy / r, 1.0, r, touch, 0.6 * touch);
                }
                // Switching measure mid-contact keeps the load: only real motion may change it.
                if c.flat != flat.is_some() {
                    c.flat = flat.is_some();
                    if c.r_prev < R0 * 2.0 {
                        c.r_prev = gap;
                    }
                }

                let relax = mi.relax.min(mj.relax);
                c.fnorm *= relax;
                c.tx *= relax;
                c.ty *= relax;
                let same_liquid = pi.mat == pj.mat && mi.cohesion > 0.0;
                if gap >= rest || weight <= 0.0 {
                    if same_liquid && !c.flat && gap < 1.4 * rest {
                        let s = ((gap - rest) / (0.4 * rest) * std::f64::consts::PI).sin();
                        let f = mi.cohesion * s;
                        c.out_fx = -f * nx;
                        c.out_fy = -f * ny;
                    }
                    c.fnorm = 0.0;
                    c.tx = 0.0;
                    c.ty = 0.0;
                    c.r_prev = R0 * 2.0;
                    return;
                }
                if c.r_prev >= R0 * 2.0 {
                    // First touch carries no load. Particles meet at the rest distance, and a
                    // pair already closer (a bond just broke there) holds no stored energy; any
                    // force here would shatter brittle neighbours and start a chain reaction.
                    c.fnorm = 0.0;
                } else {
                    // Hard core: resistance climbs steeply when pressed deeper, but only with
                    // real motion. An absolute force here would create energy from nothing.
                    let stiff = if gap < core { 6.0 * k } else { k };
                    // A flat gap is measured along a normal that shakes with the lattice, so its
                    // changes are not all motion: the closing speed is.
                    let closed = if flat.is_some() {
                        ((pj.vx - pi.vx) * nx + (pj.vy - pi.vy) * ny) * dt
                    } else {
                        gap - c.r_prev
                    };
                    c.fnorm = (c.fnorm - stiff * closed).max(0.0);
                }
                c.r_prev = gap;

                let (vx, vy) = (pj.vx - pi.vx, pj.vy - pi.vy);
                let vn = vx * nx + vy * ny;
                let meff = mi.mass * mj.mass / (mi.mass + mj.mass);
                let zeta = mi.contact_zeta.max(mj.contact_zeta);
                let damp = 2.0 * zeta * (k * meff).sqrt();
                // A machine cannot give way, so it must not let anything into itself: contacts
                // as soft as gelatine, or starting out unloaded under sliding steel, let a press
                // head pass through. Depends on the distance alone and only for machines: a pair
                // inside ordinary material can find itself in here with nothing having paid for it.
                let hard = if is_machine {
                    5.0 * k.max(mi.mass.min(mj.mass) * (c_floor / H).powi(2))
                } else {
                    0.0
                };
                let pushed = c.fnorm + hard * (MACHINE_CORE * rest - gap).max(0.0);
                let loaded = (pushed - damp * vn).max(0.0);
                let fn_total = weight * loaded;
                // Exactly the work the damper did, also when the clamp above cut it short.
                let mut heat = (weight * (loaded - pushed) * vn * dt).abs();

                let (tx_v, ty_v) = (vx - vn * nx, vy - vn * ny);
                // Rotate stored shear force into the current tangent plane.
                let old_n = c.tx * nx + c.ty * ny;
                let mut tx = c.tx - old_n * nx - 0.5 * k * tx_v * dt;
                let mut ty = c.ty - old_n * ny - 0.5 * k * ty_v * dt;
                let mu_i = if pi.temp > mi.melt { mi.mu * 0.15 } else { mi.mu };
                let mu_j = if pj.temp > mj.melt { mj.mu * 0.15 } else { mj.mu };
                let cap = (mu_i * mu_j).sqrt() * fn_total;
                let mag = (tx * tx + ty * ty).sqrt();
                if mag > cap {
                    let scale = if mag > 0.0 { cap / mag } else { 0.0 };
                    tx *= scale;
                    ty *= scale;
                    heat += cap * (mag - cap) / (0.5 * k);
                }
                c.tx = tx;
                c.ty = ty;
                c.out_fx = fn_total * nx + tx;
                c.out_fy = fn_total * ny + ty;
                c.out_heat = heat;
                let (gi, gj) = (mi.conductance(pi.fuel), mj.conductance(pj.fuel));
                // A molten front soaks into its own unburnt charge; a different material is
                // limited by the poorer conductor.
                let molten = (mi.cond_reacted > 0.0 && pi.fuel < 1.0) || (mj.cond_reacted > 0.0 && pj.fuel < 1.0);
                let g = if pi.mat == pj.mat {
                    gi.max(gj)
                } else if molten {
                    MOLTEN_STIRRING * gi.max(gj)
                } else {
                    gi.min(gj)
                };
                c.out_q = 0.5 * g * (pj.temp - pi.temp) * dt;
                c.out_abs = fn_total as f32;
                c.touching = true;
            });
    }

    fn gather_and_integrate(&mut self, dt: f64) -> Pass {
        let burst = self.neutrons.holds_fuel();
        // Lithium deuteride squeezed hard is held by its own inertia while it is driven.
        let squeezed = &self.neutrons.squeezed;
        let gas = &self.gas;
        let bonds = &self.bonds;
        let contacts = &self.contacts;
        let bond_off = &self.bond_off;
        let bond_adj = &self.bond_adj;
        let contact_off = &self.contact_off;
        let contact_adj = &self.contact_adj;
        let rt = &self.rt;
        let gravity = self.gravity;
        let (grab_ax, grab_ay) = self
            .grab
            .as_ref()
            .map(|g| (g.ax, g.ay))
            .unwrap_or((0.0, 0.0));

        self.particles
            .par_iter_mut()
            .enumerate()
            .with_min_len(512)
            .fold(Pass::default, |mut pass, (i, p)| {
                if !p.alive {
                    return pass;
                }
                let m = &rt[p.mat as usize];
                let (mut fx, mut fy, mut heat, mut stress) = (0.0f64, 0.0f64, p.heat, 0.0f32);
                let (mut nx, mut ny, mut count) = (0.0f32, 0.0f32, 0u8);
                let (a, b) = (bond_off[i] as usize, bond_off[i + 1] as usize);
                for &e in &bond_adj[a..b] {
                    let bd = &bonds[(e >> 1) as usize];
                    heat += 0.5 * bd.out_heat;
                    if !bd.alive {
                        continue;
                    }
                    count += 1;
                    if e & 1 == 0 {
                        fx += bd.out_fx;
                        fy += bd.out_fy;
                        heat += bd.out_q;
                        nx -= bd.out_nx;
                        ny -= bd.out_ny;
                    } else {
                        fx -= bd.out_fx;
                        fy -= bd.out_fy;
                        heat -= bd.out_q;
                        nx += bd.out_nx;
                        ny += bd.out_ny;
                    }
                    stress += bd.out_abs;
                }
                let bond_load = stress as f64;
                if count != p.nbonds {
                    pass.breaks = true;
                }
                p.nbonds = count;
                if count > 0 && count < 6 {
                    let c = count as f32;
                    p.nx = nx / c;
                    p.ny = ny / c;
                } else {
                    p.nx = 0.0;
                    p.ny = 0.0;
                }
                let mut touching = count > 0;
                let mut contacts_touching = 0.0f64;
                if i + 1 < contact_off.len() {
                    let (a, b) = (contact_off[i] as usize, contact_off[i + 1] as usize);
                    for &e in &contact_adj[a..b] {
                        let c = &contacts[(e >> 1) as usize];
                        heat += 0.5 * c.out_heat;
                        if e & 1 == 0 {
                            fx -= c.out_fx;
                            fy -= c.out_fy;
                            heat += c.out_q;
                        } else {
                            fx += c.out_fx;
                            fy += c.out_fy;
                            heat -= c.out_q;
                        }
                        stress += c.out_abs;
                        touching |= c.touching;
                        if c.touching {
                            contacts_touching += 1.0;
                        }
                    }
                }
                p.stress = stress * m.area_stress as f32 * 0.5;
                // Mean load over the true stiffness at the moment tells how far it stretches.
                // Bonded solids answer to what their bonds carry; brief spikes at a contact are
                // not a sustained load. Loose matter only has contacts to go by.
                let (load, links) = if count > 0 {
                    (bond_load, count as f64)
                } else {
                    (stress as f64, contacts_touching.max(1.0))
                };
                if m.softened {
                    pass.overload = pass.overload.max(load / (links * m.k_eff * H * m.strain_limit));
                }

                // Ground: an analytic plane with its own Cundall-Strack contact.
                if p.group == 0 {
                    let overlap = 0.5 * H - p.y;
                    if overlap > 0.0 {
                        touching = true;
                        let k = m.k_eff;
                        if p.floor_fn <= 0.0 {
                            p.floor_fn = k * overlap;
                        } else {
                            p.floor_fn = (p.floor_fn * m.relax - k * p.vy * dt).max(0.0);
                        }
                        p.floor_fn = p.floor_fn.max(k * (overlap - 0.4 * H));
                        let damp = 2.0 * m.contact_zeta * (k * p.mass).sqrt();
                        let fnorm = (p.floor_fn - damp * p.vy).max(0.0);
                        let mut tx = p.floor_tx * m.relax - 0.5 * k * p.vx * dt;
                        let cap = (m.mu * 0.7).sqrt() * fnorm;
                        if tx.abs() > cap {
                            heat += cap * (tx.abs() - cap) / (0.5 * k);
                            tx = tx.signum() * cap;
                        }
                        heat += ((fnorm - p.floor_fn) * p.vy * dt).abs();
                        p.floor_tx = tx;
                        fx += tx;
                        fy += fnorm;
                    } else {
                        p.floor_fn = 0.0;
                        p.floor_tx = 0.0;
                    }
                }

                // Kinematic particles only record reaction forces.
                if p.group != 0 {
                    p.heat = 0.0;
                    p.temp += heat / m.heat_cap;
                    // Nothing stays bolted down above its melting point.
                    let release = MATERIALS[p.mat as usize].melt.min(MATERIALS[p.mat as usize].boil);
                    // Static means "does not fall", not "indestructible": what hits it hard
                    // enough knocks it loose, and it is free to crater from there.
                    let knocked =
                        p.group == STATIC_GROUP && stress as f64 - bond_load > 2.0 * m.cap_c;
                    if p.temp > release || knocked {
                        p.group = 0;
                        pass.breaks = true;
                    }
                    p.vx = if p.group == STATIC_GROUP { 0.0 } else { p.vx };
                    p.vy = if p.group == STATIC_GROUP { 0.0 } else { p.vy };
                    // Stash the force for the motor to sum.
                    p.floor_fn = fx;
                    p.floor_tx = fy;
                    pass.tmax = pass.tmax.max(p.temp);
                    return pass;
                }

                let inv = 1.0 / p.mass;
                let (mut ax, mut ay) = (fx * inv, fy * inv - gravity);
                if p.grabbed {
                    ax += grab_ax;
                    ay += grab_ay;
                }
                p.vx += ax * dt;
                p.vy += ay * dt;
                p.x += p.vx * dt;
                p.y += p.vy * dt;

                let speed2 = p.vx * p.vx + p.vy * p.vy;
                let speed = speed2.sqrt();
                if touching {
                    pass.v_touching = pass.v_touching.max(speed);
                } else {
                    pass.v_any = pass.v_any.max(speed);
                }
                p.touching = touching;
                pass.ke += 0.5 * p.mass * speed2;

                // Heat.
                let mut temp = p.temp + heat / m.heat_cap;
                if temp > 900.0 && count < 6 {
                    // Radiation from the visible surface.
                    let t2 = temp * temp;
                    let q = STEFAN * 0.8 * H * DEPTH * t2 * t2 * dt * THERMAL_ACCEL;
                    temp -= (q / m.heat_cap).min(0.2 * (temp - 300.0));
                }
                p.temp = temp;
                p.heat = 0.0;
                pass.tmax = pass.tmax.max(temp);

                // Phase change and chemistry.
                let mat = &MATERIALS[p.mat as usize];
                if p.x < -1.0 || p.x > WORLD_W + 1.0 || p.y > WORLD_H + 2.5 || p.y < -0.45 {
                    pass.events.push(Event::Kill(i as u32));
                    return pass;
                }
                if let Some(det) = mat.detonation {
                    if !p.det_pending
                        && (temp > mat.ignite || p.stress as f64 > det.shock_stress)
                    {
                        pass.events.push(Event::Detonate(i as u32));
                        return pass;
                    }
                }
                if temp > mat.boil {
                    // Boiling takes energy: stay at the boiling point until the latent heat is paid.
                    p.latent += (temp - mat.boil) * m.heat_cap;
                    p.temp = mat.boil;
                    temp = mat.boil;
                    let latent = mat.latent * p.mass;
                    // A burst is over in microseconds, and the fuel's own inertia holds it in place
                    // until then. Fuel that left the moment it boiled kept yields at what it takes
                    // to boil the core, whatever the design.
                    let held = (burst && mat.neutron != NeutronRole::None)
                        || (p.mat == crate::materials::LITHIUM_DEUTERIDE
                            && gas.index(p.x, p.y).is_some_and(|c| squeezed.get(c).copied().unwrap_or(false)));
                    if p.latent >= latent && !held {
                        // A torch takes seconds to boil a particle, a shock microseconds. Moving
                        // fast counts too: it is about to meet something or has just left it.
                        let speed = p.vx.hypot(p.vy);
                        let by_speed = (speed - SHOCK_SPEED_LOW) / (SHOCK_SPEED_HIGH - SHOCK_SPEED_LOW);
                        // Only what forces delivered this step: a torch adds its heat in frame-sized lumps.
                        let by_rate = heat / dt / (latent / SHOCK_BOIL_TIME) - 1.0;
                        let shocked = by_speed.max(by_rate).clamp(0.0, 1.0);
                        // A burning liquid at its boiling point is evaporating into its own flame, and
                        // burns away at its burn rate. Boiling off whole, fuel heated by its own flame
                        // left with four fifths of its energy unburnt, and no fire lasted.
                        if p.burning && !mat.burn_leaves_residue && shocked == 0.0 {
                            p.latent = latent;
                        } else {
                            pass.events.push(Event::Vaporize(i as u32, shocked));
                            return pass;
                        }
                    }
                }
                if p.burning {
                    let burned = (mat.burn_rate * dt) as f32;
                    p.fuel -= burned;
                    let energy = p.mass * mat.burn_energy * burned as f64;
                    p.temp += energy * mat.burn_self / m.heat_cap;
                    pass.events
                        .push(Event::Burn(
                            i as u32,
                            energy * (1.0 - mat.burn_self),
                            if mat.burn_leaves_residue { 0.0 } else { p.mass * burned as f64 },
                        ));
                    if p.fuel <= 0.0 {
                        if mat.burn_leaves_residue {
                            p.burning = false;
                            p.fuel = 0.05;
                        } else {
                            pass.events.push(Event::Kill(i as u32));
                        }
                    }
                } else if p.fuel > 0.5
                    && (temp > mat.ignite
                        || (temp > mat.flash
                            && count < 6
                            && gas.index(p.x, p.y).is_some_and(|c| gas.cells[c].temperature() > mat.ignite)))
                {
                    p.burning = true;
                }
                pass
            })
            .reduce(Pass::default, |mut a, mut b| {
                a.v_touching = a.v_touching.max(b.v_touching);
                a.v_any = a.v_any.max(b.v_any);
                a.breaks |= b.breaks;
                a.ke += b.ke;
                a.tmax = a.tmax.max(b.tmax);
                a.overload = a.overload.max(b.overload);
                // In particle order, however the work was split.
                a.events.append(&mut b.events);
                a
            })
    }

    fn drive_motors(&mut self, dt: f64) {
        for mi in 0..self.motors.len() {
            let motor = &mut self.motors[mi];
            let (mut rx, mut ry) = (0.0, 0.0);
            if motor.stop_at.is_some_and(|t| self.time >= t) {
                motor.enabled = false;
            }
            if let (Some(force), true) = (motor.clamp_force, motor.enabled) {
                motor.vy += (motor.reaction.1 + force) / motor.mass * dt;
                motor.vy *= 1.0 - (dt * 400.0).min(0.5);
            }
            if motor.enabled {
                motor.cx += motor.vx * dt;
                motor.cy += motor.vy * dt;
                motor.angle += motor.omega * dt;
            }
            let (sin, cos) = motor.angle.sin_cos();
            let on = motor.enabled;
            for &(i, lx, ly) in &motor.members {
                let p = &mut self.particles[i as usize];
                rx += p.floor_fn;
                ry += p.floor_tx;
                if !p.alive {
                    continue;
                }
                let (rx_l, ry_l) = (lx * cos - ly * sin, lx * sin + ly * cos);
                p.x = motor.cx + rx_l;
                p.y = motor.cy + ry_l;
                if on {
                    p.vx = motor.vx - motor.omega * ry_l;
                    p.vy = motor.vy + motor.omega * rx_l;
                } else {
                    p.vx = 0.0;
                    p.vy = 0.0;
                }
            }
            motor.reaction = (rx, ry);
            let blend = (dt * 300.0).min(1.0);
            motor.reaction_avg.0 += (rx - motor.reaction_avg.0) * blend;
            motor.reaction_avg.1 += (ry - motor.reaction_avg.1) * blend;
        }
    }

    fn handle_events(&mut self, events: Vec<Event>) {
        for ev in events {
            match ev {
                Event::Kill(i) => self.kill(i),
                Event::Detonate(i) => self.detonate(i),
                Event::Vaporize(i, shocked) => {
                    let p = self.particles[i as usize];
                    if !p.alive {
                        continue;
                    }
                    let mat = &MATERIALS[p.mat as usize];
                    // Ordinary boiling is quiet: vapour leaves at about one atmosphere and only
                    // warms the air. Energy far beyond the latent heat (a superheated particle,
                    // a fission pulse) is what makes it violent.
                    let latent = mat.latent * p.mass;
                    // A little overshoot is just the last step's heating, not an explosion.
                    let excess = (p.latent - 1.25 * latent).max(0.0);
                    let fume = p.mass * mat.vapor_mass;
                    // Boiling off inside an impact is not boiling: no heat may be shed here.
                    let speed = p.vx.hypot(p.vy);
                    self.gas.deposit_flame(p.x, p.y, latent * (1.0 - shocked), mat.boil, fume * 0.3);
                    let violent = (excess / (excess + latent)).max(shocked);
                    // What a fission core and its tamper boil into is the debris of a primary.
                    if matches!(mat.neutron, NeutronRole::Fissile | NeutronRole::Reflector) {
                        self.gas.tag_debris(p.x, p.y, p.mass);
                    }
                    // A burning drop flung apart burns as vapour: the fuel it had left goes into the air.
                    if p.burning && !mat.burn_leaves_residue && p.fuel > 0.0 {
                        let left = p.fuel as f64;
                        let energy = p.mass * mat.burn_energy * left;
                        self.chem_energy += energy;
                        self.burn_to_air(&p, p.mass * left, energy);
                    }
                    if violent > 0.0 {
                        // Flung apart, all of it goes into the air, moving as it was. Dropping
                        // this is how a 20 km/s shot lost 99% of its energy and left a clean hole.
                        let kinetic = 0.5 * p.mass * speed * speed;
                        let gone = p.mass * violent;
                        self.gas.deposit(p.x, p.y, gone, excess + latent * shocked + kinetic, 0.0);
                        self.gas.push(p.x, p.y, gone * p.vx, gone * p.vy);
                    }
                    self.kill(i);
                }
                Event::Burn(i, energy, mass) => {
                    let p = self.particles[i as usize];
                    if p.alive {
                        self.chem_energy += energy;
                        self.burn_to_air(&p, mass, energy);
                    }
                }
            }
        }
    }

    /// What burns becomes hot gas: the burnt mass joins the air at the flame temperature, moving as
    /// the particle did, and the rest of the energy heats the air around it up to that temperature.
    /// Without the mass, fuel burning in a chamber only warmed the air already there, and pushed nothing.
    fn burn_to_air(&mut self, p: &Particle, mass: f64, energy: f64) {
        let warm = (mass * gas::R_AIR / (gas::GAMMA - 1.0) * FLAME_TEMP).min(energy);
        if mass > 0.0 {
            let kinetic = 0.5 * mass * (p.vx * p.vx + p.vy * p.vy);
            self.gas.deposit(p.x, p.y, mass, warm + kinetic, 0.0);
            self.gas.push(p.x, p.y, mass * p.vx, mass * p.vy);
        }
        self.gas.deposit_flame(p.x, p.y, energy - warm, FLAME_TEMP, energy * 2e-8);
    }

    fn detonate(&mut self, i: u32) {
        let p = self.particles[i as usize];
        if !p.alive {
            return;
        }
        let Some(det) = MATERIALS[p.mat as usize].detonation else {
            return;
        };
        let energy = p.mass * det.energy;
        self.chem_energy += energy;
        // The blast has already been pushing the charge ahead of its front; that goes along too.
        let kinetic = 0.5 * p.mass * (p.vx * p.vx + p.vy * p.vy);
        self.gas.deposit(p.x, p.y, p.mass, energy + kinetic, p.mass * 0.15);
        self.gas.push(p.x, p.y, p.mass * p.vx, p.mass * p.vy);
        self.particles[i as usize].det_pending = true;

        // The front reaches the neighbours one lattice spacing later.
        let delay = H / det.velocity;
        let now = self.time;
        self.ensure_adjacency();
        let (a, b) = (self.bond_off[i as usize], self.bond_off[i as usize + 1]);
        for e in a..b {
            let bd = self.bonds[(self.bond_adj[e as usize] >> 1) as usize];
            let other = if bd.i == i { bd.j } else { bd.i };
            let q = &mut self.particles[other as usize];
            if q.alive && !q.det_pending {
                q.det_pending = true;
                self.pending.push((now + delay, other));
            }
        }
        if (i as usize) + 1 < self.contact_off.len() {
            let (a, b) = (self.contact_off[i as usize], self.contact_off[i as usize + 1]);
            for e in a..b {
                let c = self.contacts[(self.contact_adj[e as usize] >> 1) as usize];
                let other = if c.i == i { c.j } else { c.i };
                let q = &mut self.particles[other as usize];
                if q.alive && !q.det_pending && MATERIALS[q.mat as usize].detonation.is_some() {
                    q.det_pending = true;
                    self.pending.push((now + delay, other));
                }
            }
        }
        self.kill(i);
    }

    fn run_pending(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let now = self.time;
        let mut due = Vec::new();
        self.pending.retain(|&(t, i)| {
            if t <= now {
                due.push(i);
                false
            } else {
                true
            }
        });
        for i in due {
            self.detonate(i);
        }
    }

    // ---------------------------------------------------------------- air coupling

    fn gas_phase(&mut self, dt: f64) {
        // The air is always there. It only sleeps while nothing could disturb it.
        if self.v_touching.max(self.v_any).max(self.v_motor) > AIR_WAKE_SPEED {
            self.gas.awake = true;
        }
        if !self.gas.awake {
            self.gas_acc = 0.0;
            return;
        }
        self.gas_acc += dt;
        let limit = self.gas.stable_dt();
        if self.gas_acc < limit {
            return;
        }
        let substeps = ((self.gas_acc / limit).ceil() as usize).clamp(1, 4);
        let gas_dt = (self.gas_acc / substeps as f64).min(limit);
        self.gas_acc = 0.0;
        if self.occupancy_age == 0 || self.gas.wall_speed > 5.0 {
            self.update_gas_occupancy();
            self.occupancy_age = OCCUPANCY_REUSE;
        } else {
            self.occupancy_age -= 1;
        }
        for _ in 0..substeps {
            self.gas.step(gas_dt, self.gravity);
        }
        self.couple_gas(gas_dt * substeps as f64);
    }

    fn update_gas_occupancy(&mut self) {
        let gas = &mut self.gas;
        gas.count.fill(0);
        gas.exposed.fill(0);
        gas.wall_vel.fill((0.0, 0.0));
        for p in &self.particles {
            if !p.alive {
                continue;
            }
            if let Some(c) = gas.index(p.x, p.y) {
                // Loose grains feel the air like any exposed particle, but do not wall a cell off.
                if p.nbonds < 6 {
                    gas.exposed[c] = gas.exposed[c].saturating_add(1);
                }
                if p.nbonds > 0 {
                    gas.count[c] = gas.count[c].saturating_add(1);
                    gas.wall_vel[c].0 += p.vx;
                    gas.wall_vel[c].1 += p.vy;
                }
            }
        }
        let mut fastest = 0.0f64;
        for i in 0..gas.count.len() {
            let n = gas.count[i];
            gas.solid[i] = n >= 3;
            if n >= 3 {
                let v = &mut gas.wall_vel[i];
                v.0 /= n as f64;
                v.1 /= n as f64;
                fastest = fastest.max(v.0.hypot(v.1));
            }
        }
        gas.wall_speed = fastest;
    }

    fn couple_gas(&mut self, dt: f64) {
        let area = H * DEPTH;
        let vol = ROW * H * DEPTH;
        let cell_vol = self.gas.cell_volume();
        let dx = self.gas.dx;
        for k in 0..self.surface.len() {
            let i = self.surface[k] as usize;
            let Some(p) = self.particles.get(i) else {
                continue;
            };
            if !p.alive || p.group != 0 {
                continue;
            }
            let (px, py, pvx, pvy, ptemp, pmass, pmat) =
                (p.x, p.y, p.vx, p.vy, p.temp, p.mass, p.mat);
            let Some(c) = self.gas.index(px, py) else {
                continue;
            };
            let (cx, cy) = ((c % self.gas.w) as i64, (c / self.gas.w) as i64);
            let cell = self.gas.cells[c];
            let (mut fx, mut fy) = (0.0, 0.0);
            let is_wall = self.gas.solid[c];
            if is_wall {
                // Only exposed particles get this, so they carry the whole cell's face between them.
                let share = dx * DEPTH / self.gas.exposed[c].max(1) as f64;
                // The air at a wall already pays for the wall's mean speed. Exposed particles can
                // move much faster than that, and it pays the difference too.
                let w = self.gas.w;
                let (wx, wy) = self.gas.wall_vel[c];
                // At its mean speed over the step: it speeds up as it is pushed, and what that adds
                // grows with the square of the step.
                let half = 0.5 * dt / pmass;
                let pay = |g: f64, v: f64, w: f64| g * share * (v + half * g * share - w) * dt / cell_vol;
                if let Some(g) = self.gas.face_gauge(cx - 1, cy, 1.0, wx, true) {
                    fx += g * share;
                    self.gas.cells[c - 1].e -= pay(g, pvx, wx);
                }
                if let Some(g) = self.gas.face_gauge(cx + 1, cy, -1.0, wx, true) {
                    fx -= g * share;
                    self.gas.cells[c + 1].e -= pay(-g, pvx, wx);
                }
                if let Some(g) = self.gas.face_gauge(cx, cy - 1, 1.0, wy, false) {
                    fy += g * share;
                    self.gas.cells[c - w].e -= pay(g, pvy, wy);
                }
                if let Some(g) = self.gas.face_gauge(cx, cy + 1, -1.0, wy, false) {
                    fy -= g * share;
                    self.gas.cells[c + w].e -= pay(-g, pvy, wy);
                }
            } else {
                let here = cell.pressure() - gas::P_AMBIENT;
                let gl = self.gas.gauge(cx - 1, cy).unwrap_or(here);
                let gr = self.gas.gauge(cx + 1, cy).unwrap_or(here);
                let gb = self.gas.gauge(cx, cy - 1).unwrap_or(here);
                let gt = self.gas.gauge(cx, cy + 1).unwrap_or(here);
                fx -= (gr - gl) / (2.0 * dx) * vol;
                fy -= (gt - gb) / (2.0 * dx) * vol;
                // The air pays for what it pushes, or dense hot gas makes energy from nothing.
                let cm = &mut self.gas.cells[c];
                cm.mx -= fx * dt / cell_vol;
                cm.my -= fy * dt / cell_vol;
                let half = 0.5 * dt / pmass;
                cm.e -= (fx * (pvx + half * fx) + fy * (pvy + half * fy)) * dt / cell_vol;
                // Aerodynamic drag, returned to the air.
                let (ux, uy) = (cell.mx / cell.rho, cell.my / cell.rho);
                let (rx, ry) = (ux - pvx, uy - pvy);
                let rel = (rx * rx + ry * ry).sqrt();
                if rel > 0.5 {
                    let coef = (0.5 * cell.rho * rel * area * dt / pmass).min(0.5);
                    let (dvx, dvy) = (rx * coef, ry * coef);
                    let p = &mut self.particles[i];
                    p.vx += dvx;
                    p.vy += dvy;
                    let cm = &mut self.gas.cells[c];
                    cm.mx -= dvx * pmass / cell_vol;
                    cm.my -= dvy * pmass / cell_vol;
                    // What the particle gains the air pays for; its other losses become its heat.
                    cm.e -= (dvx * pvx + dvy * pvy) * pmass / cell_vol;
                }
            }
            if fx != 0.0 || fy != 0.0 {
                let p = &mut self.particles[i];
                p.vx += fx * dt / pmass;
                p.vy += fy * dt / pmass;
            }
            // Convective and radiative exchange with the local gas.
            let t_gas = cell.temperature();
            if (t_gas - ptemp).abs() > 5.0 {
                let cp = MATERIALS[pmat as usize].cp * pmass;
                let radiative = if t_gas > 1000.0 {
                    let tt = t_gas * t_gas;
                    STEFAN * 0.5 * tt * tt / t_gas
                } else {
                    0.0
                };
                let g = if t_gas > ptemp {
                    (HTC + radiative) * area * THERMAL_ACCEL * dt
                } else {
                    HOT_SOLID_HTC * area * dt
                };
                let cg = cell.rho * cell_vol * gas::R_AIR / (gas::GAMMA - 1.0);
                // Implicit exchange so it can never overshoot, whichever side is smaller.
                let mut q = (t_gas - ptemp) * g / (1.0 + g / cp + g / cg);
                // No more than the cell holds, as on the GPU where everyone draws at once.
                if q > 0.0 {
                    let holds = (cell.pressure() - gas::P_AMBIENT).max(0.0) / gas::gruneisen(cell.rho) * cell_vol;
                    q = q.min(holds / (8.0 * (self.gas.exposed[c] as f64 + 1.0)));
                }
                self.particles[i].temp += q / cp;
                self.gas.cells[c].e -= q / cell_vol;
                if q > 0.0 && pmat == crate::materials::LITHIUM_DEUTERIDE {
                    let p = &mut self.particles[i];
                    p.absorbed = (p.absorbed + q as f32).min(f32::MAX);
                }
            }
        }
    }

    fn neutron_phase(&mut self, dt: f64) {
        if self.neutrons.dirty {
            self.neutrons.rebuild_fissile_list(&self.particles);
        }
        if self.neutrons.fissile.is_empty() {
            // Nothing left to split: the burst is over, and whatever it was holding goes.
            self.neutrons.population = 0.0;
            self.neutrons.k_eff = 0.0;
            self.neutrons.power = 0.0;
        } else {
            let energy = self.neutrons.step(&self.particles, &self.gas, dt);
            if self.neutrons.first_burst.is_none() && self.neutrons.burst() {
                self.neutrons.first_burst = Some(self.time);
            }
            if energy > 0.0 {
                self.neutrons.deposit(&mut self.particles, energy);
            }
        }
        self.neutrons.fuse(&mut self.particles, &self.gas, dt, self.time);
        self.xrays.sources.append(&mut self.neutrons.xray_sources);
        self.xray_phase();
        self.neutrons.record(self.time);
    }

    /// Run until `sim_dt` of simulated time has passed or the wall budget is used up. Steps are
    /// never shortened to fit, so frame times only decide how far the world gets, not what it does.
    pub fn advance(&mut self, sim_dt: f64, budget: std::time::Duration) {
        self.advance_limited(sim_dt, budget, f64::MAX);
    }

    /// The same, stopping once the fastest thing has moved `max_travel` metres.
    pub fn advance_limited(&mut self, sim_dt: f64, budget: std::time::Duration, max_travel: f64) {
        let start = std::time::Instant::now();
        let goal = self.time + sim_dt;
        let mut travelled = 0.0;
        while self.time < goal && travelled < max_travel && start.elapsed() < budget {
            self.step();
            travelled += self.v_touching.max(self.v_any).max(self.v_motor) * self.dt;
        }
    }

    /// Where all the energy in the world is right now. Bond strain is left out: it is small and
    /// comes back as motion or heat. What leaves the map is gone from here too.
    pub fn energy_budget(&self) -> EnergyBudget {
        let mut b = EnergyBudget::default();
        for p in self.particles.iter().filter(|p| p.alive) {
            let m = &MATERIALS[p.mat as usize];
            b.kinetic += 0.5 * p.mass * (p.vx * p.vx + p.vy * p.vy);
            b.heat += p.mass * m.cp * (p.temp - T_ROOM);
            b.latent += p.latent;
            b.potential += p.mass * self.gravity * p.y;
            if let Some(det) = m.detonation {
                b.chemical += p.mass * det.energy;
            }
            b.chemical += p.mass * m.burn_energy * p.fuel.max(0.0) as f64;
        }
        let ambient = self.gas.cells.len() as f64 * gas::P_AMBIENT / (gas::GAMMA - 1.0);
        b.gas = (self.gas.cells.iter().map(|c| c.e).sum::<f64>() - ambient) * self.gas.cell_volume();
        b
    }

    pub fn total_energy_counts(&self) -> (f64, f64) {
        let mut heat = 0.0;
        for p in &self.particles {
            if p.alive {
                heat += p.mass * MATERIALS[p.mat as usize].cp * (p.temp - T_ROOM);
            }
        }
        (self.kinetic, heat)
    }

    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            particles: self.particles.clone(),
            bonds: self.bonds.clone(),
            motors: self.motors.clone(),
            timers: self.timers.clone(),
            time: self.time,
            gravity: self.gravity,
            neutron_energy: self.neutrons.total_energy,
            yield_parts: [
                self.neutrons.plutonium_energy,
                self.neutrons.uranium_energy,
                self.neutrons.fusion_energy,
                self.neutrons.fast_fission_energy,
            ],
        }
    }

    pub fn restore(&mut self, snap: &Snapshot) {
        let c_floor = self.c_floor;
        let compaction = self.compaction;
        *self = Sim::new();
        self.c_floor = c_floor;
        self.compaction = compaction;
        self.particles = snap.particles.clone();
        self.bonds = snap.bonds.clone();
        self.motors = snap.motors.clone();
        self.timers = snap.timers.clone();
        self.gravity = snap.gravity;
        self.neutrons.total_energy = snap.neutron_energy;
        [
            self.neutrons.plutonium_energy,
            self.neutrons.uranium_energy,
            self.neutrons.fusion_energy,
            self.neutrons.fast_fission_energy,
        ] = snap.yield_parts;
        for p in self.particles.iter_mut() {
            p.grabbed = false;
            p.det_pending = false;
        }
        self.after_load(snap.time);
    }

    /// Lists the GPU load path reads must be current.
    pub(crate) fn ensure_lists(&mut self) {
        self.ensure_adjacency();
        if self.topo_dirty {
            self.rebuild_lists();
            self.soft_dirty = false;
        }
    }

    /// The GPU has replaced particles and bonds.
    pub(crate) fn after_store(&mut self) {
        self.bonds_dirty = true;
        self.topo_dirty = true;
        self.neutrons.mark_dirty();
    }

    /// Bring every derived list back in line after particles and bonds were replaced wholesale.
    pub fn after_load(&mut self, time: f64) {
        self.time = time;
        self.dead = self.particles.iter().filter(|p| !p.alive).count();
        self.bonds_dirty = true;
        self.topo_dirty = true;
        self.neutrons.mark_dirty();
    }

    pub fn neutron_role(&self, i: usize) -> NeutronRole {
        MATERIALS[self.particles[i].mat as usize].neutron
    }
}

/// Does this particle need to look for contacts? Surfaces always do. Caged interiors only when
/// really flying: a stress wave shakes thousands of them without letting any of them out.
#[inline]
fn is_query(p: &Particle, speed2: f64) -> bool {
    p.nbonds < 6 || p.vx * p.vx + p.vy * p.vy > speed2
}

#[inline]
fn densify(r: f64, rest: f64) -> f64 {
    let squeeze = 1.0 - r / rest;
    if squeeze < 0.03 {
        1.0
    } else {
        1.0 + (squeeze - 0.03) * 25.0
    }
}

fn bond_scale(mat: u8, row_i: i16, row_j: i16) -> (f32, f32) {
    if mat == crate::materials::PLYWOOD {
        if row_i == row_j {
            // Alternating veneers: fibres along the sheet, then across it.
            if row_i.div_euclid(2) & 1 == 0 {
                (1.0, 1.0)
            } else {
                (0.3, 0.3)
            }
        } else {
            // Glue line between rows.
            (0.25, 0.35)
        }
    } else {
        (1.0, 1.0)
    }
}

pub fn new_bond(i: u32, j: u32, r: f64, strength: f32, stiffness: f32) -> Bond {
    Bond {
        i,
        j,
        rest: r as f32,
        strength,
        stiffness,
        alive: true,
        f: 0.0,
        f_mean: 0.0,
        l_prev: r,
        eps: 0.0,
        out_fx: 0.0,
        out_fy: 0.0,
        out_heat: 0.0,
        out_q: 0.0,
        out_nx: 0.0,
        out_ny: 0.0,
        out_abs: 0.0,
    }
}

/// Hash grid used only while spawning.
struct SpawnGrid {
    head: Vec<u32>,
    next: Vec<u32>,
}

impl SpawnGrid {
    fn new(n: usize) -> Self {
        SpawnGrid {
            head: vec![u32::MAX; GRID_W * GRID_H],
            next: vec![u32::MAX; n],
        }
    }
    fn insert(&mut self, i: u32, x: f64, y: f64) {
        let (cx, cy) = grid_coord(x, y);
        let c = cy * GRID_W + cx;
        self.next[i as usize] = self.head[c];
        self.head[c] = i;
    }
    fn for_near(&self, x: f64, y: f64, mut f: impl FnMut(u32)) {
        let (cx, cy) = grid_coord(x, y);
        for gy in cy.saturating_sub(1)..=(cy + 1).min(GRID_H - 1) {
            for gx in cx.saturating_sub(1)..=(cx + 1).min(GRID_W - 1) {
                let mut j = self.head[gy * GRID_W + gx];
                while j != u32::MAX {
                    f(j);
                    j = self.next[j as usize];
                }
            }
        }
    }
    fn free(&self, sim: &Sim, x: f64, y: f64, radius: f64) -> bool {
        let mut ok = true;
        self.for_near(x, y, |j| {
            let p = &sim.particles[j as usize];
            let (dx, dy) = (p.x - x, p.y - y);
            if dx * dx + dy * dy < radius * radius {
                ok = false;
            }
        });
        ok
    }
}
