//! Monte Carlo neutron transport. Criticality is not a rule: k-effective comes out of the
//! geometry, so pushing two sub-critical lumps together really does what you fear.
//! Cross sections are game-tuned, because the world is far smaller than real critical masses.

use crate::gas::Gas;
use crate::materials::{LITHIUM_DEUTERIDE, MATERIALS, NeutronRole, PLUTONIUM, URANIUM};
use crate::sim::{Particle, H, ROW};
use crate::xray::XRAY_SHARE;
use rayon::prelude::*;

/// Mean free path in solid fuel, m.
const LAMBDA_FUEL: f64 = 0.055;
const LAMBDA_PLUTONIUM: f64 = 0.075;
const LAMBDA_FUSION: f64 = 0.05;
const LAMBDA_FAST_FISSILE: f64 = 0.05;
const LAMBDA_REFLECTOR: f64 = 0.04;
const LAMBDA_ABSORBER: f64 = 0.012;
const P_FISSION: f64 = 0.42;
const P_CAPTURE: f64 = 0.10;
const P_REFLECTOR_ABSORB: f64 = 0.02;
const NU: f64 = 2.5;
const NU_PLUTONIUM: f64 = 3.0;
/// Reactivity lost per kelvin of fuel heating. Hot fuel expands and leaks more neutrons, which
/// is why a barely prompt-critical lump flashes and stops instead of detonating.
const THERMAL_FEEDBACK: f64 = 1.5e-4;
/// Heating only removes reactivity once the fuel has had time to expand, about one sound
/// crossing of the core, s. A fast enough excursion outruns it: that is what makes a bomb.
const EXPANSION_TIME: f64 = 200e-6;

const PACKETS: usize = 192;
/// A quiet core is looked at rarely, and one unlucky look holds for many generations.
const QUIET_PACKETS: usize = 768;
/// Share of neutrons born where the last ones caused fission. The rest start anywhere in the fuel,
/// so that a second lump still gets noticed. k belongs to the chain reaction, not to all the fuel:
/// averaged over every lump, a critical one looks subcritical and two far apart seem to help.
const FROM_LAST_FISSIONS: f64 = 0.9;
/// Fission energy represented by one population unit, J.
const ENERGY_PER_UNIT: f64 = 2e-3;
/// Spontaneous source, population per fissile particle per second.
const SOURCE_RATE: f64 = 500.0;
/// Plutonium's is far higher: what makes it go off too early unless assembled quickly.
const SOURCE_RATE_PLUTONIUM: f64 = 5000.0;
/// Energy a kilogram of fuel can release, J/kg. Far below the real value so that
/// a bomb stops at breaking the map rather than the numerics.
const BURNUP_LIMIT: f64 = 2e7;
/// The same for fusion fuel. Game-tuned too, so that a little of it matters.
const FUSION_BURNUP_LIMIT: f64 = 1e9;
/// Energy of one fusion event against one fission.
const FUSION_ENERGY: f64 = 0.1;
/// Share of a lit cell's fuel that burns per second at normal density.
const FUSION_RATE: f64 = 5e4;
/// A neutron counts this much towards lighting pure deuterium, against one that breeds tritium in
/// lithium. Deuterium is far harder to burn, which is what makes it mainly a booster.
const DD_RATE: f64 = 0.02;
/// Neutrons into a cell of fuel that light it.
const IGNITION: f64 = 2e6;
/// How long a lit cell burns before it lights the ones next to it, s.
const SPREAD_TIME: f64 = 2e-6;
const PROMPT_POPULATION: f64 = 2e3;
/// Generations never run faster than this, s.
const MIN_GENERATION: f64 = 0.4e-6;

// Lithium deuteride does not light from neutrons alone: it has to be squeezed and hot first. A
// cell that is both is ready, and a neutron reaching a ready cell lights it. Densities are
// particles per 3 cm cell against an uncompressed one, temperatures count the heat a particle has
// put into boiling as if it had kept rising. Game-tuned, like everything here.
/// Squeeze a cell of lithium deuteride needs before it can light.
pub const LID_DENSITY: f64 = 1.6;
/// ...and how hot it has to be, K.
pub const LID_TEMP: f64 = 1200.0;
/// A burn moves on only into lithium deuteride squeezed at least this much. Squeezed this far, the
/// fuel also stays put while it is driven, held by its own inertia like fuel in a burst.
pub const LID_BURN_DENSITY: f64 = 1.2;
/// Neutrons into a ready cell, over the whole burst, that light it.
const LID_SPARK: f64 = 2e4;
/// Debris of a primary at this density, kg/m^3, around fuel that is not ready yet tears it up.
const DEBRIS_REACH: f64 = 0.5;
/// Fuel heated from outside before it is ready, by X-rays or by hot gas, no longer squeezes: past
/// this much per kilogram, J/kg, the cell is spoiled. A tamper that boils through, or a shield that
/// leaves a line of sight, does this. The heat that counts is what the squeeze itself makes.
const PREHEAT_LIMIT: f64 = 3e5;

// Fast neutrons from fusion. They are followed on their own, because only they split U-238, and
// they get to it across the fuel and gaps rather than only where it touches.
const FAST_PACKETS: usize = 128;
/// Chance that a fast neutron hitting U-238 splits it. Otherwise it has slowed down.
const P_FAST_SPLIT: f64 = 0.45;
/// Chance that bouncing off a light nucleus slows a fast neutron too much to split anything.
const P_SLOWED_LIGHT: f64 = 0.25;
/// Neutrons followed for drawing, per generation.
const TRACKS: usize = 160;

/// When things happened to the fusion fuel, for the timing check: X-rays must squeeze and heat
/// the fuel before the debris of the primary gets there and tears it up.
#[derive(Clone, Copy, Debug, Default)]
pub struct Secondary {
    /// World time the debris of a primary first reached fusion fuel.
    pub debris_at: Option<f64>,
    /// ...the first cell of fuel became ready: squeezed and hot enough.
    pub ready_at: Option<f64>,
    /// ...the first cell of lithium deuteride lit.
    pub lit_at: Option<f64>,
    /// World time heat from outside first spoiled fuel.
    pub preheat_at: Option<f64>,
    /// Particles of fuel torn up by debris, and spoiled by heat from outside, before they were
    /// ready; and cells that got ready.
    pub torn: u32,
    pub preheated: u32,
    pub ready_cells: u32,
    /// Highest squeeze any cell of lithium deuteride has reached, and the highest temperature of
    /// one squeezed enough to burn.
    pub best_density: f64,
    pub best_temp: f64,
}

pub struct Neutrons {
    pub dirty: bool,
    pub fissile: Vec<u32>,
    /// Everything neutrons interact with: fuel, reflectors, absorbers.
    active: Vec<u32>,
    pub population: f64,
    pub k_eff: f64,
    pub power: f64,
    pub total_energy: f64,
    /// Recent fission sites, for drawing.
    pub flashes: Vec<(f32, f32)>,
    occupancy: Vec<[f32; SLOTS]>,
    /// Bred so far, or the same for deuterium's heating, per cell.
    tritium: Vec<f64>,
    /// How long each cell has been burning, s. Zero: not lit. Negative: burnt out.
    lit_for: Vec<f64>,
    pub fusion_burning: bool,
    /// Which fuel a neutron met in a cell during the last generation.
    fuel_hits: Vec<(usize, usize)>,
    packets_used: usize,
    /// Population per second that appears by itself.
    source_rate: f64,
    pub fusion_energy: f64,
    pub fast_fission_energy: f64,
    pub plutonium_energy: f64,
    pub uranium_energy: f64,
    /// X-rays this step: emitting particle and energy, J. Collected by the X-ray code.
    pub xray_sources: Vec<(u32, f64)>,
    /// A sample of where neutrons are right now, for drawing: position, and true if fast.
    pub tracks: Vec<(f32, f32, bool)>,
    pub secondary: Secondary,
    /// World time the primary first became a real burst, so secondary timings read relative to it.
    pub first_burst: Option<f64>,
    /// Yield over time, for the graph: world time, total and fusion energy, J. A point is kept
    /// whenever the total has grown by a little, so the burst gets as many as it needs.
    pub history: Vec<(f64, f32, f32)>,
    /// Highest fission power so far, W.
    pub peak_power: f64,
    /// Per cell: ever ready, and squeezed enough to be held.
    was_ready: Vec<bool>,
    pub squeezed: Vec<bool>,
    fission_cells: Vec<f64>,
    bbox: (i32, i32, i32, i32),
    acc: f64,
    estimate_due: u32,
    pub seed: u64,
    last_sites: Vec<(usize, f32, f32, f32)>,
    last_fission_fraction: f64,
    /// Fuel temperature as far as expansion has caught up with it, K.
    expanded_t: f64,
}

// What occupies a cell, as far as neutrons care.
const S_URANIUM: usize = 0;
const S_REFLECTOR: usize = 1;
const S_ABSORBER: usize = 2;
const S_PLUTONIUM: usize = 3;
const S_DEUTERIUM: usize = 4;
const S_LITHIUM: usize = 5;
const S_FAST: usize = 6;
const SLOTS: usize = 7;

/// A squeezed core is what makes an implosion work. A 2D core gets narrower only with the square
/// root of its density, so plain particle counts would move its k far less than a real one's.
/// Particles per cell scatter by about this much in uncompressed metal.
const NORMAL_DENSITY: f64 = 1.15;
fn squeezed(density: f64) -> f64 {
    density * (1.0 + (density - NORMAL_DENSITY).max(0.0))
}

impl Default for Neutrons {
    fn default() -> Self {
        Self::new()
    }
}

impl Neutrons {
    pub fn new() -> Self {
        Neutrons {
            dirty: true,
            fissile: Vec::new(),
            active: Vec::new(),
            population: 0.0,
            k_eff: 0.0,
            power: 0.0,
            total_energy: 0.0,
            flashes: Vec::new(),
            occupancy: Vec::new(),
            tritium: Vec::new(),
            lit_for: Vec::new(),
            fusion_burning: false,
            fuel_hits: Vec::new(),
            packets_used: PACKETS,
            source_rate: 0.0,
            fusion_energy: 0.0,
            fast_fission_energy: 0.0,
            plutonium_energy: 0.0,
            uranium_energy: 0.0,
            xray_sources: Vec::new(),
            tracks: Vec::new(),
            secondary: Secondary::default(),
            first_burst: None,
            history: Vec::new(),
            peak_power: 0.0,
            was_ready: Vec::new(),
            squeezed: Vec::new(),
            fission_cells: Vec::new(),
            bbox: (0, 0, 0, 0),
            acc: 0.0,
            estimate_due: 0,
            seed: 0x5eed,
            last_sites: Vec::new(),
            last_fission_fraction: 0.0,
            expanded_t: 293.0,
        }
    }

    pub fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    pub fn prompt_critical(&self) -> bool {
        self.population > PROMPT_POPULATION && self.k_eff > 1.0
    }

    /// A real power excursion, as opposed to a core simmering around k = 1.
    pub fn burst(&self) -> bool {
        self.population > 1e5 && self.k_eff > 1.0
    }

    /// Fuel stays where it is, held by its own inertia: microseconds, while the burst lasts. Not
    /// let go at the first dip below one, which is only a noisy look at k.
    pub fn holds_fuel(&self) -> bool {
        self.fusion_burning || (self.population > 1e5 && self.k_eff > 0.85)
    }

    pub fn rebuild_fissile_list(&mut self, particles: &[Particle]) {
        self.fissile.clear();
        self.active.clear();
        self.source_rate = 0.0;
        for (i, p) in particles.iter().enumerate() {
            if p.alive && MATERIALS[p.mat as usize].neutron != NeutronRole::None {
                self.active.push(i as u32);
            }
            if p.alive && MATERIALS[p.mat as usize].neutron == NeutronRole::Fissile && p.fuel > 0.0
            {
                self.fissile.push(i as u32);
                self.source_rate += if p.mat == PLUTONIUM { SOURCE_RATE_PLUTONIUM } else { SOURCE_RATE };
            }
        }
        self.dirty = false;
    }

    fn build_occupancy(&mut self, particles: &[Particle], gas: &Gas) {
        self.occupancy.clear();
        self.occupancy.resize(gas.w * gas.h, [0.0; SLOTS]);
        let unit = (ROW * H / (gas.dx * gas.dx)) as f32;
        let mut bbox = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
        for &i in &self.active {
            let p = &particles[i as usize];
            if !p.alive {
                continue;
            }
            let slot = match MATERIALS[p.mat as usize].neutron {
                NeutronRole::None => continue,
                NeutronRole::Fissile if p.mat == PLUTONIUM => S_PLUTONIUM,
                NeutronRole::Fissile => S_URANIUM,
                NeutronRole::Reflector => S_REFLECTOR,
                NeutronRole::Absorber => S_ABSORBER,
                NeutronRole::Fusion if p.mat == LITHIUM_DEUTERIDE => S_LITHIUM,
                NeutronRole::Fusion => S_DEUTERIUM,
                NeutronRole::FastFissile => S_FAST,
            };
            if let Some(c) = gas.index(p.x, p.y) {
                self.occupancy[c][slot] += unit;
                let (x, y) = ((c % gas.w) as i32, (c / gas.w) as i32);
                bbox.0 = bbox.0.min(x);
                bbox.1 = bbox.1.min(y);
                bbox.2 = bbox.2.max(x);
                bbox.3 = bbox.3.max(y);
            }
        }
        self.bbox = bbox;
    }

    /// Follow neutrons born in the fuel; returns the neutrons born per neutron started (k)
    /// and the sites where they caused fission.
    fn transport(&mut self, particles: &[Particle], gas: &Gas, packets: usize) -> f64 {
        self.seed = self.seed.wrapping_add(0x9e37_79b9);
        let seed = self.seed;
        let occupancy = &self.occupancy;
        let fissile = &self.fissile;
        let bbox = self.bbox;
        let dx = gas.dx;
        let w = gas.w as i32;
        let ds = 0.5 * dx;

        let sites = &self.last_sites;
        // Neutrons slow down and bounce off fusion fuel and U-238 without being used up.
        type Packet = (Option<(usize, f32, f32, f32)>, Vec<(usize, usize)>, Vec<(f32, f32)>);
        let results: Vec<Packet> = (0..packets)
            .into_par_iter()
            .map(|n| {
                let mut rng = fastrand::Rng::with_seed(seed.wrapping_mul(n as u64 * 2 + 1));
                let (mut x, mut y) = if sites.len() >= 8 && rng.f64() < FROM_LAST_FISSIONS {
                    let site = sites[rng.usize(..sites.len())];
                    (site.1 as f64, site.2 as f64)
                } else {
                    let start = &particles[fissile[rng.usize(..fissile.len())] as usize];
                    (start.x, start.y)
                };
                let angle = rng.f64() * std::f64::consts::TAU;
                let (mut dy, mut dx_dir) = angle.sin_cos();
                let mut hits = Vec::new();
                let mut trail = Vec::new();
                let mut walked = 0u32;
                loop {
                    x += dx_dir * ds;
                    y += dy * ds;
                    if n < TRACKS && walked % 5 == 0 && trail.len() < 4 {
                        trail.push((x as f32, y as f32));
                    }
                    walked += 1;
                    let cx = (x / dx).floor() as i32;
                    let cy = (y / dx).floor() as i32;
                    if cx < bbox.0 || cy < bbox.1 || cx > bbox.2 || cy > bbox.3 {
                        return (None, hits, trail);
                    }
                    let o = occupancy[(cy * w + cx) as usize];
                    let sig_u = squeezed(o[S_URANIUM] as f64) / LAMBDA_FUEL;
                    let sig_pu = squeezed(o[S_PLUTONIUM] as f64) / LAMBDA_PLUTONIUM;
                    let sig_f = sig_u + sig_pu;
                    let sig_r = o[S_REFLECTOR] as f64 / LAMBDA_REFLECTOR;
                    let sig_a = o[S_ABSORBER] as f64 / LAMBDA_ABSORBER;
                    let sig_d = o[S_DEUTERIUM] as f64 / LAMBDA_FUSION;
                    let sig_li = o[S_LITHIUM] as f64 / LAMBDA_FUSION;
                    let sig_fast = o[S_FAST] as f64 / LAMBDA_FAST_FISSILE;
                    let total = sig_f + sig_r + sig_a + sig_d + sig_li + sig_fast;
                    if total <= 0.0 {
                        continue;
                    }
                    if rng.f64() >= 1.0 - (-total * ds).exp() {
                        continue;
                    }
                    let what = rng.f64() * total;
                    let cell = (cy * w + cx) as usize;
                    let scatter = if what < sig_a {
                        return (None, hits, trail);
                    } else if what < sig_a + sig_r {
                        if rng.f64() < P_REFLECTOR_ABSORB {
                            return (None, hits, trail);
                        }
                        true
                    } else if what < sig_a + sig_r + sig_d {
                        hits.push((cell, S_DEUTERIUM));
                        true
                    } else if what < sig_a + sig_r + sig_d + sig_li {
                        // Lithium takes the neutron and leaves tritium.
                        hits.push((cell, S_LITHIUM));
                        return (None, hits, trail);
                    } else if what < sig_a + sig_r + sig_d + sig_li + sig_fast {
                        hits.push((cell, S_FAST));
                        true
                    } else {
                        let u = rng.f64();
                        if u < P_FISSION {
                            let nu = if rng.f64() * sig_f < sig_pu { NU_PLUTONIUM } else { NU } as f32;
                            return (Some((cell, x as f32, y as f32, nu)), hits, trail);
                        }
                        if u < P_FISSION + P_CAPTURE {
                            return (None, hits, trail);
                        }
                        true
                    };
                    if scatter {
                        let a = rng.f64() * std::f64::consts::TAU;
                        (dy, dx_dir) = a.sin_cos();
                    }
                }
            })
            .collect();

        self.last_sites.clear();
        self.fuel_hits.clear();
        self.packets_used = packets;
        self.tracks.clear();
        for (site, hits, trail) in results {
            self.last_sites.extend(site);
            self.fuel_hits.extend(hits);
            self.tracks.extend(trail.into_iter().map(|(x, y)| (x, y, false)));
        }
        // Neutrons born per neutron started.
        self.last_sites.iter().map(|s| s.3 as f64).sum::<f64>() / packets as f64
    }

    /// Advance one generation if it is due. Returns the fission energy released, J.
    pub fn step(&mut self, particles: &[Particle], gas: &Gas, dt: f64) -> f64 {
        self.acc += dt;
        if self.acc < MIN_GENERATION {
            return 0.0;
        }
        let gen_dt = self.acc;
        self.acc = 0.0;

        // A quiet core only needs an occasional look; a hot one needs every generation.
        let hot = self.prompt_critical() || self.population > 1e3;
        if self.estimate_due == 0 || hot {
            self.build_occupancy(particles, gas);
            let frac = self.transport(particles, gas, if hot { PACKETS } else { QUIET_PACKETS });
            let mean_t = self
                .fissile
                .iter()
                .map(|&i| particles[i as usize].temp)
                .sum::<f64>()
                / self.fissile.len() as f64;
            self.expanded_t += (mean_t - self.expanded_t) * (gen_dt / EXPANSION_TIME).min(1.0);
            let k = frac * (1.0 - THERMAL_FEEDBACK * (self.expanded_t - 293.0)).max(0.0);
            self.last_fission_fraction = frac;
            self.k_eff = if self.k_eff == 0.0 {
                k
            } else if hot {
                self.k_eff * 0.7 + k * 0.3
            } else {
                self.k_eff * 0.5 + k * 0.5
            };
            // A core simmering near k = 1 changes slowly; its k holds for a few generations.
            self.estimate_due = if hot { 0 } else { 16 };
        } else {
            self.estimate_due -= 1;
        }

        let source = self.source_rate * gen_dt;
        self.population = self.population * self.k_eff.max(0.0) + source;
        self.population = self.population.min(1e16);
        // Neutrons per fission of what has been fissioning lately.
        let nu = if self.last_sites.is_empty() {
            NU
        } else {
            self.last_sites.iter().map(|s| s.3 as f64).sum::<f64>() / self.last_sites.len() as f64
        };
        let fissions = self.population * (self.k_eff / nu);
        let energy = fissions * ENERGY_PER_UNIT;
        self.power = energy / gen_dt;
        self.total_energy += energy;
        energy
    }

    /// Hand the energy to the fuel where fissions happened; burn up the fuel.
    pub fn deposit(&mut self, particles: &mut [Particle], energy: f64) {
        if self.fissile.is_empty() {
            return;
        }
        // Fission density follows the last transport sites.
        let cells = &mut self.fission_cells;
        cells.clear();
        cells.resize(self.occupancy.len(), 0.0);
        let sites = self.last_sites.len();
        if sites == 0 {
            self.total_energy -= energy;
            return;
        }
        for s in &self.last_sites {
            cells[s.0] += 1.0 / sites as f64;
        }
        self.flashes.clear();
        for s in self.last_sites.iter().take(64) {
            self.flashes.push((s.1, s.2));
        }
        // Count fuel per cell, then share each cell's energy.
        let gas_dx = 3.0 * H;
        let cols = (self.occupancy.len() as f64).sqrt(); // only for the assert below
        debug_assert!(cols > 0.0);
        let mut count = vec![0u32; cells.len()];
        let index = |p: &Particle, w: usize| -> Option<usize> {
            let cx = (p.x / gas_dx).floor();
            let cy = (p.y / gas_dx).floor();
            if cx < 0.0 || cy < 0.0 || cx >= w as f64 {
                return None;
            }
            Some(cy as usize * w + cx as usize)
        };
        let w = (crate::sim::WORLD_W / gas_dx).ceil() as usize;
        for &i in &self.fissile {
            if let Some(c) = index(&particles[i as usize], w) {
                if c < count.len() {
                    count[c] += 1;
                }
            }
        }
        // Only what the fuel can actually give counts as released.
        let mut released = 0.0;
        for &i in &self.fissile {
            let p = &mut particles[i as usize];
            if !p.alive || p.fuel <= 0.0 {
                continue;
            }
            let Some(c) = index(p, w) else { continue };
            if c >= count.len() || count[c] == 0 {
                continue;
            }
            let e = (energy * cells[c] / count[c] as f64).min(p.fuel as f64 * p.mass * BURNUP_LIMIT);
            released += e;
            p.heat += e * (1.0 - XRAY_SHARE);
            self.xray_sources.push((i, e * XRAY_SHARE));
            if p.mat == PLUTONIUM {
                self.plutonium_energy += e;
            } else {
                self.uranium_energy += e;
            }
            p.fuel -= (e / (p.mass * BURNUP_LIMIT)) as f32;
            if p.fuel <= 0.0 {
                p.fuel = 0.0;
                self.dirty = true;
            }
        }
        self.total_energy += released - energy;
    }

    /// A burst of neutrons from an initiator, into the fuel within reach. False if there is none.
    pub fn inject(&mut self, particles: &[Particle], x: f64, y: f64, radius: f64, neutrons: f64) -> bool {
        if self.dirty {
            self.rebuild_fissile_list(particles);
        }
        let near: Vec<(usize, f32, f32, f32)> = self
            .fissile
            .iter()
            .map(|&i| &particles[i as usize])
            .filter(|p| (p.x - x).hypot(p.y - y) <= radius)
            .map(|p| (0, p.x as f32, p.y as f32, if p.mat == URANIUM { NU } else { NU_PLUTONIUM } as f32))
            .collect();
        if near.is_empty() {
            return false;
        }
        self.population += neutrons;
        // The chain starts here. Cells are worked out again at the next look.
        self.last_sites = near;
        self.estimate_due = 0;
        true
    }

    /// Fusion fuel and the fast neutrons it makes.
    ///
    /// Deuterium is lit by the neutrons of a burst, as a booster beside a core. Lithium deuteride
    /// is not: neutrons breed tritium in it, but a cell only lights once it is ready, squeezed and
    /// hot enough, and has had neutrons. Debris of a primary that reaches fuel before that tears it
    /// up for good. A lit cell burns by itself, faster when squeezed, and the burn moves on into
    /// fuel next to it that is squeezed too.
    ///
    /// Fusion makes fast neutrons, followed on their own: they split U-238 wherever they reach it.
    /// Note the yield so far for the graph. Called once a step.
    pub fn record(&mut self, time: f64) {
        self.peak_power = self.peak_power.max(self.power);
        let total = self.total_energy;
        if total <= 0.0 {
            return;
        }
        let grown = match self.history.last() {
            None => true,
            Some(&(_, last, _)) => total > last as f64 * 1.002,
        };
        if grown {
            self.history.push((time, total as f32, self.fusion_energy as f32));
            // Keep it bounded: halve the points, keeping the first and the last.
            if self.history.len() > 4000 {
                let last = *self.history.last().unwrap();
                let kept: Vec<_> = self.history.iter().copied().step_by(2).collect();
                self.history = kept;
                if self.history.last().map(|p| p.0) != Some(last.0) {
                    self.history.push(last);
                }
            }
        }
    }

    pub fn fuse(&mut self, particles: &mut [Particle], gas: &Gas, dt: f64, time: f64) {
        let cells = gas.w * gas.h;
        self.tritium.resize(cells, 0.0);
        self.lit_for.resize(cells, 0.0);
        self.was_ready.resize(cells, false);
        self.squeezed.clear();
        self.squeezed.resize(cells, false);
        let hits = std::mem::take(&mut self.fuel_hits);
        if self.burst() {
            let per_hit = self.population / self.packets_used as f64;
            for &(cell, kind) in &hits {
                match kind {
                    S_LITHIUM => self.tritium[cell] += per_hit,
                    S_DEUTERIUM => self.tritium[cell] += per_hit * DD_RATE,
                    _ => {}
                }
            }
        }
        // What each cell holds, and how hot its lithium deuteride is.
        // Spoiled fuel counts for nothing.
        let mut lithium = vec![0u32; cells];
        let mut deuterium = vec![0u32; cells];
        let mut heat = vec![0.0f64; cells];
        let mut any = false;
        for &i in &self.active {
            let p = &particles[i as usize];
            if !p.alive || p.fuel <= 0.0 || MATERIALS[p.mat as usize].neutron != NeutronRole::Fusion {
                continue;
            }
            let Some(c) = gas.index(p.x, p.y) else { continue };
            any = true;
            if p.mat == LITHIUM_DEUTERIDE {
                if p.absorbed == f32::MAX {
                    continue;
                }
                lithium[c] += 1;
                let m = &MATERIALS[p.mat as usize];
                heat[c] += p.temp + p.latent / (m.cp * p.mass);
            } else {
                deuterium[c] += 1;
            }
        }
        if !any {
            self.fusion_burning = false;
            return;
        }
        let unit = (ROW * H / (gas.dx * gas.dx)) as f64;
        let w = gas.w;
        let debris_near = |c: usize| {
            let mut d = gas.cells[c].debris;
            for n in [c.wrapping_sub(1), c + 1, c.wrapping_sub(w), c + w] {
                if n < cells {
                    d = d.max(gas.cells[n].debris);
                }
            }
            d
        };

        // The timing check: debris, or heat from outside, reaching fuel that is not ready yet
        // spoils it for good.
        let lid_mass = crate::sim::particle_mass(&MATERIALS[LITHIUM_DEUTERIDE as usize]);
        for &i in &self.active {
            let p = &mut particles[i as usize];
            if !p.alive || p.fuel <= 0.0 || p.mat != LITHIUM_DEUTERIDE || p.absorbed == f32::MAX {
                continue;
            }
            let Some(c) = gas.index(p.x, p.y) else { continue };
            if self.was_ready[c] || self.lit_for[c] != 0.0 {
                continue;
            }
            // Once it burns, the burn's own heat runs ahead of it: that is how it spreads.
            if self.secondary.lit_at.is_some() {
                p.absorbed = 0.0;
            }
            if debris_near(c) > DEBRIS_REACH {
                p.absorbed = f32::MAX;
                self.secondary.torn += 1;
                self.secondary.debris_at.get_or_insert(time);
            } else if p.absorbed as f64 > PREHEAT_LIMIT * lid_mass {
                p.absorbed = f32::MAX;
                self.secondary.preheated += 1;
                self.secondary.preheat_at.get_or_insert(time);
            }
            if p.absorbed == f32::MAX {
                lithium[c] -= 1;
                heat[c] -= p.temp + p.latent / (MATERIALS[p.mat as usize].cp * p.mass);
            }
        }
        for c in 0..cells {
            self.squeezed[c] = lithium[c] as f64 * unit >= LID_BURN_DENSITY;
        }
        // Which cells are ready. Squeeze and heat are judged over the block of nine cells around
        // each one, 9 cm across, so that a sliver slammed by one side of a lopsided drive does not
        // count: the bulk of the fuel has to be squeezed.
        let mut ready = vec![false; cells];
        let h = gas.h;
        for c in 0..cells {
            if lithium[c] == 0 {
                continue;
            }
            let (cx, cy) = (c % w, c / w);
            if cx == 0 || cy == 0 || cx + 1 >= w || cy + 1 >= h {
                continue;
            }
            let (mut count, mut warmth) = (0u32, 0.0);
            for oy in 0..3 {
                for ox in 0..3 {
                    let n = (cy + oy - 1) * w + cx + ox - 1;
                    count += lithium[n];
                    warmth += heat[n];
                }
            }
            let density = count as f64 * unit / 9.0;
            let temp = warmth / count.max(1) as f64;
            self.secondary.best_density = self.secondary.best_density.max(density);
            if density >= LID_BURN_DENSITY {
                self.secondary.best_temp = self.secondary.best_temp.max(temp);
            }
            if density >= LID_DENSITY && temp >= LID_TEMP {
                ready[c] = true;
                if !self.was_ready[c] {
                    self.was_ready[c] = true;
                    self.secondary.ready_cells += 1;
                    self.secondary.ready_at.get_or_insert(time);
                }
            }
        }

        // Lighting.
        for c in 0..cells {
            if self.lit_for[c] != 0.0 {
                continue;
            }
            let lit_lithium = ready[c] && self.tritium[c] > LID_SPARK;
            let lit_deuterium = deuterium[c] > 0 && self.tritium[c] > IGNITION;
            if lit_lithium || lit_deuterium {
                self.lit_for[c] = 1e-12;
                if lit_lithium {
                    self.secondary.lit_at.get_or_insert(time);
                }
            }
        }
        // The burn front moves on, into squeezed lithium deuteride or into deuterium.
        let can_burn = |c: usize| deuterium[c] > 0 || lithium[c] as f64 * unit >= LID_BURN_DENSITY;
        let spread: Vec<usize> = (0..cells)
            .filter(|&c| self.lit_for[c] > SPREAD_TIME && (lithium[c] > 0 || deuterium[c] > 0))
            .collect();
        for c in spread {
            for n in [c.wrapping_sub(1), c + 1, c.wrapping_sub(w), c + w] {
                if n < cells && self.lit_for[n] == 0.0 && can_burn(n) {
                    self.lit_for[n] = 1e-12;
                    if lithium[n] > 0 {
                        self.secondary.lit_at.get_or_insert(time);
                    }
                }
            }
        }
        let mut burning = false;
        for c in 0..cells {
            if self.lit_for[c] > 0.0 {
                if lithium[c] > 0 || deuterium[c] > 0 {
                    self.lit_for[c] += dt;
                    burning = true;
                } else {
                    self.lit_for[c] = -1.0;
                }
            }
        }
        self.fusion_burning = burning;
        if !burning {
            return;
        }
        let mut fused = 0.0;
        let mut by_cell: Vec<(usize, f64)> = Vec::new();
        let mut cell_energy = vec![0.0f64; cells];
        for &i in &self.active {
            let p = &mut particles[i as usize];
            if !p.alive || p.fuel <= 0.0 || MATERIALS[p.mat as usize].neutron != NeutronRole::Fusion || p.absorbed == f32::MAX {
                continue;
            }
            let Some(c) = gas.index(p.x, p.y) else { continue };
            if self.lit_for[c] <= 0.0 {
                continue;
            }
            // Squeezed fuel burns with the square of its density.
            let density = (lithium[c] + deuterium[c]) as f64 * unit;
            let burnt = (dt * FUSION_RATE * density * density).min(p.fuel as f64);
            let e = burnt * p.mass * FUSION_BURNUP_LIMIT;
            p.heat += e * (1.0 - XRAY_SHARE);
            self.xray_sources.push((i, e * XRAY_SHARE));
            p.fuel -= burnt as f32;
            fused += e;
            cell_energy[c] += e;
        }
        for (c, &e) in cell_energy.iter().enumerate() {
            if e > 0.0 {
                by_cell.push((c, e));
            }
        }
        self.fusion_energy += fused;
        self.total_energy += fused;
        let made = fused / (ENERGY_PER_UNIT * FUSION_ENERGY);
        self.population = (self.population + made).min(1e16);
        if made > 0.0 {
            self.fast_neutrons(particles, gas, &by_cell, made);
        }
    }

    /// Follow the fast neutrons fusion made this step from where it burns. Those that reach U-238
    /// while still fast split it; the energy and neutrons that gives join the rest.
    fn fast_neutrons(&mut self, particles: &mut [Particle], gas: &Gas, sources: &[(usize, f64)], neutrons: f64) {
        // Where things are may have moved on since the last generation.
        self.build_occupancy(particles, gas);
        self.seed = self.seed.wrapping_add(0x6a09_e667);
        let seed = self.seed;
        let total: f64 = sources.iter().map(|s| s.1).sum();
        let mut cumulative = Vec::with_capacity(sources.len());
        let mut acc = 0.0;
        for s in sources {
            acc += s.1;
            cumulative.push(acc);
        }
        let occupancy = &self.occupancy;
        let bbox = self.bbox;
        let dx = gas.dx;
        let w = gas.w as i32;
        let ds = 0.5 * dx;
        // Each packet: the cell where it split U-238, if it did, and where it went.
        let results: Vec<(Option<usize>, Vec<(f32, f32)>)> = (0..FAST_PACKETS)
            .into_par_iter()
            .map(|n| {
                let mut rng = fastrand::Rng::with_seed(seed.wrapping_mul(n as u64 * 2 + 1));
                let pick = rng.f64() * total;
                let k = cumulative.partition_point(|&c| c < pick).min(sources.len() - 1);
                let start = sources[k].0;
                let mut x = ((start % gas.w) as f64 + rng.f64()) * dx;
                let mut y = ((start / gas.w) as f64 + rng.f64()) * dx;
                let a = rng.f64() * std::f64::consts::TAU;
                let (mut dy, mut dx_dir) = a.sin_cos();
                let mut trail = Vec::new();
                let mut walked = 0u32;
                loop {
                    x += dx_dir * ds;
                    y += dy * ds;
                    if n < TRACKS / 2 && walked % 5 == 0 && trail.len() < 4 {
                        trail.push((x as f32, y as f32));
                    }
                    walked += 1;
                    let cx = (x / dx).floor() as i32;
                    let cy = (y / dx).floor() as i32;
                    if cx < bbox.0 || cy < bbox.1 || cx > bbox.2 || cy > bbox.3 {
                        return (None, trail);
                    }
                    let o = occupancy[(cy * w + cx) as usize];
                    let sig_fast = o[S_FAST] as f64 / LAMBDA_FAST_FISSILE;
                    let sig_light = (o[S_LITHIUM] + o[S_DEUTERIUM]) as f64 / LAMBDA_FUSION
                        + o[S_REFLECTOR] as f64 / LAMBDA_REFLECTOR;
                    let sig_a = o[S_ABSORBER] as f64 / LAMBDA_ABSORBER;
                    let sig_f = o[S_URANIUM] as f64 / LAMBDA_FUEL + o[S_PLUTONIUM] as f64 / LAMBDA_PLUTONIUM;
                    let total = sig_fast + sig_light + sig_a + sig_f;
                    if total <= 0.0 || rng.f64() >= 1.0 - (-total * ds).exp() {
                        continue;
                    }
                    let what = rng.f64() * total;
                    if what < sig_fast {
                        if rng.f64() < P_FAST_SPLIT {
                            return (Some((cy * w + cx) as usize), trail);
                        }
                        return (None, trail);
                    }
                    if what < sig_fast + sig_light {
                        if rng.f64() < P_SLOWED_LIGHT {
                            return (None, trail);
                        }
                        let a = rng.f64() * std::f64::consts::TAU;
                        (dy, dx_dir) = a.sin_cos();
                        continue;
                    }
                    // Absorbed, or joins the chain in fissile fuel: already counted there.
                    return (None, trail);
                }
            })
            .collect();

        let per_packet = neutrons / FAST_PACKETS as f64;
        let mut split_cells = vec![0.0f64; gas.w * gas.h];
        let mut splits = 0.0;
        for (hit, trail) in results {
            self.tracks.extend(trail.into_iter().map(|(x, y)| (x, y, true)));
            if let Some(c) = hit {
                split_cells[c] += per_packet;
                splits += per_packet;
            }
        }
        if splits == 0.0 {
            return;
        }
        let mut count = vec![0u32; split_cells.len()];
        for &i in &self.active {
            let p = &particles[i as usize];
            if p.alive && p.fuel > 0.0 && MATERIALS[p.mat as usize].neutron == NeutronRole::FastFissile {
                if let Some(c) = gas.index(p.x, p.y) {
                    count[c] += 1;
                }
            }
        }
        let mut released = 0.0;
        for &i in &self.active {
            let p = &mut particles[i as usize];
            if !p.alive || p.fuel <= 0.0 || MATERIALS[p.mat as usize].neutron != NeutronRole::FastFissile {
                continue;
            }
            let Some(c) = gas.index(p.x, p.y) else { continue };
            if split_cells[c] == 0.0 || count[c] == 0 {
                continue;
            }
            let e = (split_cells[c] * ENERGY_PER_UNIT / count[c] as f64).min(p.fuel as f64 * p.mass * BURNUP_LIMIT);
            p.heat += e * (1.0 - XRAY_SHARE);
            self.xray_sources.push((i, e * XRAY_SHARE));
            p.fuel -= (e / (p.mass * BURNUP_LIMIT)) as f32;
            if p.fuel <= 0.0 {
                p.fuel = 0.0;
            }
            released += e;
        }
        self.fast_fission_energy += released;
        self.total_energy += released;
        // What split adds to the chain.
        self.population = (self.population + released / ENERGY_PER_UNIT * NU).min(1e16);
    }
}
