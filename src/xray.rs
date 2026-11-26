//! X-rays from fission and fusion.
//!
//! Most of the energy a burst sets free leaves the burning fuel as X-rays. Light crosses this
//! whole world in about 40 ns, far less than one solver step, so rays are traced from end to end
//! within the step that made them. What they meet decides what happens:
//!
//! - lead and gold throw them back like a mirror, keeping a few percent as heat;
//! - polystyrene foam takes part of each ray per layer, so it burns through layer by layer and
//!   becomes plasma, which is hot gas in the air grid and pushes on everything around it;
//! - U-238 and tungsten store what they take until their surface particle boils off. It leaves
//!   outwards, and what is behind it is pushed inwards just as hard: the rocket effect;
//! - beryllium and deuterium let them through, and so does fuel that is burning;
//! - anything else takes them at its surface as heat.
//!
//! Air takes no part. In this 1 cm slab a cell of air holds so little that a few joules make it
//! white hot, and X-rays that heated it and then passed through the hot air ran ahead by one cell
//! every step, whatever the step: a burst lit up the whole map's air at once, faster the shorter
//! the steps. So a ray that meets nothing solid gives its energy back to the fuel that sent it,
//! and that leaves with the rest when the burst ends, as it always did. In the open a bare core
//! behaves exactly as before; inside a case the X-rays do their work.
//!
//! The rules and every number here are tuned for the game and its 2D, 1 cm world. They are not
//! opacities or real weapon data.

use crate::materials::{LITHIUM_DEUTERIDE, MATERIALS, Xray};
use crate::sim::{H, Sim, T_ROOM, WORLD_H, WORLD_W};
use rayon::prelude::*;

/// Share of fission and fusion energy that leaves as X-rays rather than heating the fuel.
pub const XRAY_SHARE: f64 = 0.7;
/// Rays traced per step while something emits.
const RAYS: usize = 768;
/// Ray march step, m.
const STEP: f64 = 0.5 * H;
/// Bounces before a ray gives up its last energy where it is.
const MAX_BOUNCES: u32 = 64;
/// Share a mirror keeps as heat at each bounce.
const MIRROR_LOSS: f64 = 0.04;
/// Mirrors are not perfect: the angle out is off by up to this, radians.
const MIRROR_SPREAD: f64 = 0.12;
/// Share of a ray each foam particle takes as it passes.
const FOAM_TAKE: f64 = 0.45;
/// A ray with less than this share of its energy left is used up where it is.
const SPENT: f64 = 0.01;
/// Energy an ablator takes per kilogram before its surface particle boils off, J/kg.
const ABLATE_SPECIFIC: f64 = 1.5e6;
/// Share of what an ablator takes that goes into heating it rather than boiling off.
const ABLATE_HEAT: f64 = 0.15;
/// Share of the energy of a boiled-off particle that becomes motion: its own outwards and that of
/// the particles behind it inwards. The rest heats the vapour.
const ABLATE_EFFICIENCY: f64 = 0.6;
/// Rays kept for drawing.
const DRAWN: usize = 40;

const NONE: u32 = u32::MAX;
const GW: usize = (WORLD_W / H) as usize + 1;
const GH: usize = (WORLD_H / H) as usize + 1;

#[derive(Clone, Copy, PartialEq)]
enum Hit {
    Heat,
    Ablate,
}

pub struct Xrays {
    /// Where X-rays start this step: emitting particle and energy, J. Filled by the neutron code.
    pub sources: Vec<(u32, f64)>,
    /// One particle per 1 cm cell, the last one in it, or NONE. Kept between steps and reset only
    /// at the cells touched last time, so a long burst does not clear a million entries each step.
    grid: Vec<u32>,
    grid_set: Vec<u32>,
    /// Energy sent out so far, J.
    pub emitted: f64,
    /// ...and where it went, J. `returned` met nothing solid and went back to the fuel it came from.
    pub to_mirrors: f64,
    pub to_foam: f64,
    pub to_ablators: f64,
    pub to_other: f64,
    pub returned: f64,
    /// Energy taken as heat, per material, J.
    pub by_material: Vec<f64>,
    /// Surface particles boiled off by X-rays so far.
    pub ablated: u64,
    /// X-ray power at the last step that had any, W.
    pub power: f64,
    /// A few ray paths of the last emitting step, for drawing.
    pub paths: Vec<Vec<(f32, f32)>>,
    /// World time X-rays first reached the fusion fuel or the ablator around it.
    pub reached_secondary: Option<f64>,
    seed: u64,
}

impl Default for Xrays {
    fn default() -> Self {
        Self::new()
    }
}

impl Xrays {
    pub fn new() -> Self {
        Xrays {
            sources: Vec::new(),
            grid: Vec::new(),
            grid_set: Vec::new(),
            emitted: 0.0,
            to_mirrors: 0.0,
            to_foam: 0.0,
            to_ablators: 0.0,
            to_other: 0.0,
            returned: 0.0,
            by_material: vec![0.0; MATERIALS.len()],
            ablated: 0,
            power: 0.0,
            paths: Vec::new(),
            reached_secondary: None,
            seed: 0x7a7,
        }
    }
}

#[inline]
fn cell_of(x: f64, y: f64) -> Option<usize> {
    if x < 0.0 || y < 0.0 {
        return None;
    }
    let (cx, cy) = ((x / H) as usize, (y / H) as usize);
    (cx < GW && cy < GH).then_some(cy * GW + cx)
}

/// Outward normal of the surface at a cell, from which of the cells around it are filled.
fn surface_normal(grid: &[u32], cell: usize, fallback: (f64, f64)) -> (f64, f64) {
    let (cx, cy) = ((cell % GW) as i64, (cell / GW) as i64);
    let (mut nx, mut ny) = (0.0, 0.0);
    for oy in -2i64..=2 {
        for ox in -2i64..=2 {
            let (x, y) = (cx + ox, cy + oy);
            if x < 0 || y < 0 || x >= GW as i64 || y >= GH as i64 {
                continue;
            }
            if grid[y as usize * GW + x as usize] != NONE {
                nx -= ox as f64;
                ny -= oy as f64;
            }
        }
    }
    let len = (nx * nx + ny * ny).sqrt();
    if len < 0.5 { fallback } else { (nx / len, ny / len) }
}

struct Traced {
    hits: Vec<(u32, f64, Hit)>,
    /// Energy that met nothing solid, and the particle it goes back to.
    returned: f64,
    source: u32,
    path: Vec<(f32, f32)>,
}

impl Sim {
    /// Trace the X-rays made this step and hand their energy to whatever takes it.
    pub(crate) fn xray_phase(&mut self) {
        let sources = std::mem::take(&mut self.xrays.sources);
        let total: f64 = sources.iter().map(|s| s.1).sum();
        if total <= 0.0 {
            self.xrays.paths.clear();
            self.xrays.sources = sources;
            self.xrays.sources.clear();
            return;
        }
        self.xrays.emitted += total;
        self.xrays.power = total / self.dt.max(1e-12);

        // Who is in the way. Burning fuel is plasma already and lets them through.
        let mut grid = std::mem::take(&mut self.xrays.grid);
        let mut grid_set = std::mem::take(&mut self.xrays.grid_set);
        if grid.len() != GW * GH {
            grid = vec![NONE; GW * GH];
            grid_set.clear();
        } else {
            for &c in &grid_set {
                grid[c as usize] = NONE;
            }
            grid_set.clear();
        }
        let mut emitting = vec![false; self.particles.len()];
        for &(i, _) in &sources {
            emitting[i as usize] = true;
        }
        let mut fuel_box = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
        // Everything a ray could still meet lies in here.
        let mut solid_box = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
        // While a burst runs the whole core is plasma, not only the parts giving off X-rays now.
        let core_clear = self.neutrons.holds_fuel();
        for (i, p) in self.particles.iter().enumerate() {
            let fissile = MATERIALS[p.mat as usize].neutron == crate::materials::NeutronRole::Fissile;
            if !p.alive || emitting[i] || (core_clear && fissile) {
                continue;
            }
            if p.mat == LITHIUM_DEUTERIDE {
                fuel_box = (fuel_box.0.min(p.x), fuel_box.1.min(p.y), fuel_box.2.max(p.x), fuel_box.3.max(p.y));
            }
            if MATERIALS[p.mat as usize].xray == Xray::Clear {
                continue;
            }
            if let Some(c) = cell_of(p.x, p.y) {
                if grid[c] == NONE {
                    grid_set.push(c as u32);
                }
                grid[c] = i as u32;
                solid_box = (solid_box.0.min(p.x), solid_box.1.min(p.y), solid_box.2.max(p.x), solid_box.3.max(p.y));
            }
        }
        let solid_box = (solid_box.0 - H, solid_box.1 - H, solid_box.2 + H, solid_box.3 + H);
        // The secondary: the fusion fuel and what is wrapped closely around it.
        let reach = 0.08;
        let fuel_box = (fuel_box.0 - reach, fuel_box.1 - reach, fuel_box.2 + reach, fuel_box.3 + reach);

        // Rays go out in proportion to what each particle emits.
        let mut cumulative = Vec::with_capacity(sources.len());
        let mut acc = 0.0;
        for s in &sources {
            acc += s.1;
            cumulative.push(acc);
        }
        self.xrays.seed = self.xrays.seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let seed = self.xrays.seed;
        let per_ray = total / RAYS as f64;
        let particles = &self.particles;
        let grid_ref = &grid;
        let traced: Vec<Traced> = (0..RAYS)
            .into_par_iter()
            .map(|n| {
                let mut rng = fastrand::Rng::with_seed(seed ^ (n as u64).wrapping_mul(0x2545_f491_4f6c_dd1d));
                let pick = rng.f64() * acc;
                let k = cumulative.partition_point(|&c| c < pick).min(sources.len() - 1);
                let source = sources[k].0;
                let src = &particles[source as usize];
                let (mut x, mut y) = (src.x + (rng.f64() - 0.5) * H, src.y + (rng.f64() - 0.5) * H);
                let a = rng.f64() * std::f64::consts::TAU;
                let (mut dy, mut dx) = a.sin_cos();
                let mut e = per_ray;
                let mut out = Traced { hits: Vec::new(), returned: 0.0, source, path: Vec::new() };
                let drawn = n < DRAWN;
                if drawn {
                    out.path.push((x as f32, y as f32));
                }
                let mut last = cell_of(x, y);
                let mut bounces = 0;
                loop {
                    let (px, py) = (x, y);
                    x += dx * STEP;
                    y += dy * STEP;
                    // Out of the world, or heading away from everything solid: a straight line that
                    // has left a box never comes back into it.
                    let leaving = (x < solid_box.0 && dx <= 0.0)
                        || (x > solid_box.2 && dx >= 0.0)
                        || (y < solid_box.1 && dy <= 0.0)
                        || (y > solid_box.3 && dy >= 0.0);
                    let cell = cell_of(x, y);
                    if leaving || cell.is_none() {
                        out.returned += e;
                        if drawn {
                            out.path.push((x as f32, y as f32));
                        }
                        return out;
                    }
                    let cell = cell.unwrap();
                    if Some(cell) == last {
                        continue;
                    }
                    last = Some(cell);
                    let i = grid_ref[cell];
                    if i == NONE {
                        continue;
                    }
                    let p = &particles[i as usize];
                    match MATERIALS[p.mat as usize].xray {
                        Xray::Clear => {}
                        Xray::Mirror if bounces < MAX_BOUNCES => {
                            let loss = e * MIRROR_LOSS;
                            out.hits.push((i, loss, Hit::Heat));
                            e -= loss;
                            let (nx, ny) = surface_normal(grid_ref, cell, (-dx, -dy));
                            let dot = dx * nx + dy * ny;
                            if dot >= 0.0 {
                                // Grazing the inside of a corner: send it back.
                                (dx, dy) = (-dx, -dy);
                            } else {
                                (dx, dy) = (dx - 2.0 * dot * nx, dy - 2.0 * dot * ny);
                            }
                            let turn = (rng.f64() - 0.5) * 2.0 * MIRROR_SPREAD;
                            let (s, c) = turn.sin_cos();
                            (dx, dy) = (dx * c - dy * s, dx * s + dy * c);
                            (x, y) = (px, py);
                            last = cell_of(x, y);
                            bounces += 1;
                            if drawn {
                                out.path.push((x as f32, y as f32));
                            }
                        }
                        Xray::Foam => {
                            let take = e * FOAM_TAKE;
                            out.hits.push((i, take, Hit::Heat));
                            e -= take;
                            if e < SPENT * per_ray {
                                out.hits.push((i, e, Hit::Heat));
                                if drawn {
                                    out.path.push((x as f32, y as f32));
                                }
                                return out;
                            }
                        }
                        Xray::Ablator => {
                            out.hits.push((i, e, Hit::Ablate));
                            if drawn {
                                out.path.push((x as f32, y as f32));
                            }
                            return out;
                        }
                        _ => {
                            out.hits.push((i, e, Hit::Heat));
                            if drawn {
                                out.path.push((x as f32, y as f32));
                            }
                            return out;
                        }
                    }
                }
            })
            .collect();

        // Hand the energy over.
        let mut ablating = Vec::new();
        self.xrays.paths.clear();
        for t in traced {
            if !t.path.is_empty() {
                self.xrays.paths.push(t.path);
            }
            if t.returned > 0.0 {
                self.particles[t.source as usize].heat += t.returned;
                self.xrays.returned += t.returned;
            }
            for (i, e, kind) in t.hits {
                let p = &mut self.particles[i as usize];
                let xr = MATERIALS[p.mat as usize].xray;
                let near_fuel =
                    p.x > fuel_box.0 && p.x < fuel_box.2 && p.y > fuel_box.1 && p.y < fuel_box.3;
                if near_fuel && (xr == Xray::Ablator || p.mat == LITHIUM_DEUTERIDE) && self.xrays.reached_secondary.is_none() {
                    self.xrays.reached_secondary = Some(self.time);
                }
                match kind {
                    Hit::Heat => {
                        p.heat += e;
                        self.xrays.by_material[p.mat as usize] += e;
                        if p.mat == LITHIUM_DEUTERIDE {
                            p.absorbed = (p.absorbed + e as f32).min(f32::MAX);
                        }
                        match xr {
                            Xray::Mirror => self.xrays.to_mirrors += e,
                            Xray::Foam => self.xrays.to_foam += e,
                            _ => self.xrays.to_other += e,
                        }
                    }
                    Hit::Ablate => {
                        p.heat += e * ABLATE_HEAT;
                        p.absorbed += (e * (1.0 - ABLATE_HEAT)) as f32;
                        self.xrays.to_ablators += e;
                        if p.absorbed as f64 >= ABLATE_SPECIFIC * p.mass {
                            ablating.push(i);
                        }
                    }
                }
            }
        }
        ablating.sort_unstable();
        ablating.dedup();
        for i in ablating {
            self.ablate(i, &grid);
        }
        self.xrays.grid = grid;
        self.xrays.grid_set = grid_set;
        self.xrays.sources = sources;
        self.xrays.sources.clear();
    }

    /// Boil a surface particle off: it leaves outwards as vapour, and the particles right behind it
    /// take the same momentum inwards.
    fn ablate(&mut self, i: u32, grid: &[u32]) {
        let p = self.particles[i as usize];
        if !p.alive {
            return;
        }
        let Some(cell) = cell_of(p.x, p.y) else { return };
        let (nx, ny) = surface_normal(grid, cell, (0.0, 1.0));
        // Who is behind it.
        let (cx, cy) = ((cell % GW) as i64, (cell / GW) as i64);
        let mut behind = Vec::new();
        for oy in -2i64..=2 {
            for ox in -2i64..=2 {
                let (x, y) = (cx + ox, cy + oy);
                if x < 0 || y < 0 || x >= GW as i64 || y >= GH as i64 {
                    continue;
                }
                let j = grid[y as usize * GW + x as usize];
                if j == NONE || j == i {
                    continue;
                }
                let q = &self.particles[j as usize];
                // Only the rest of the ablator is pushed. Once it has boiled through, what is
                // behind it is out in the open.
                if !q.alive || MATERIALS[q.mat as usize].xray != Xray::Ablator {
                    continue;
                }
                let (rx, ry) = (q.x - p.x, q.y - p.y);
                let d = (rx * rx + ry * ry).sqrt();
                if d < 1.6 * H && rx * nx + ry * ny < -0.25 * H {
                    behind.push(j);
                }
            }
        }
        let energy = p.absorbed as f64;
        let m = p.mass;
        let big_m: f64 = behind.iter().map(|&j| self.particles[j as usize].mass).sum();
        // Momentum m U each way; energy shared as 1/2 m U^2 (1 + m / M).
        let share = if big_m > 0.0 { 1.0 + m / big_m } else { 1.0 };
        let u = (2.0 * ABLATE_EFFICIENCY * energy / (m * share)).sqrt();
        let mut given = 0.0;
        if big_m > 0.0 {
            let dv = m * u / big_m;
            for &j in &behind {
                let q = &mut self.particles[j as usize];
                q.vx -= nx * dv;
                q.vy -= ny * dv;
            }
            given = 0.5 * big_m * dv * dv;
        }
        let sensible = m * MATERIALS[p.mat as usize].cp * (p.temp - T_ROOM) + p.latent;
        let (vx, vy) = (p.vx + nx * u, p.vy + ny * u);
        let kinetic_before = 0.5 * m * (p.vx * p.vx + p.vy * p.vy);
        // The vapour carries the rest: its motion, which the air takes as momentum, and its heat.
        self.gas.deposit(p.x, p.y, m, (energy - given).max(0.0) + sensible.max(0.0) + kinetic_before, 0.0);
        self.gas.push(p.x, p.y, m * vx, m * vy);
        self.xrays.ablated += 1;
        self.kill(i);
    }
}
