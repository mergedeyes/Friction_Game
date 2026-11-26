//! Compressible air on a coarse Eulerian grid (2D Euler equations, HLL fluxes).
//! Blast waves, fire and smoke live here. Solids block cells and get pushed by pressure.

use rayon::prelude::*;

pub const GAMMA: f64 = 1.4;
pub const R_AIR: f64 = 287.0;
pub const P_AMBIENT: f64 = 101_325.0;
pub const T_AMBIENT: f64 = 293.0;
pub const RHO_AMBIENT: f64 = P_AMBIENT / (R_AIR * T_AMBIENT);
/// Hard limit on |u| + c. Stops one absurd cell from collapsing the time step.
pub(crate) const WAVE_LIMIT: f64 = 40_000.0;
pub(crate) const RHO_FLOOR: f64 = 1e-3;
pub(crate) const P_FLOOR: f64 = 10.0;

/// Blast shocks in air compress it at most about sevenfold, so up to here the gas is exactly air.
pub const PRODUCTS_RHO_LOW: f64 = 10.0;
/// From here on it is dense detonation products, whose gamma is near 3 rather than 1.4.
pub const PRODUCTS_RHO_HIGH: f64 = 500.0;
pub const PRODUCTS_EXTRA: f64 = 1.6;

/// Pressure per unit of internal energy density, gamma - 1. It depends only on density, so the gas
/// still has a proper isentrope: this is a Mie-Gruneisen gas rather than an ideal one.
#[inline]
pub fn gruneisen(rho: f64) -> f64 {
    let s = ((rho - PRODUCTS_RHO_LOW) / (PRODUCTS_RHO_HIGH - PRODUCTS_RHO_LOW)).clamp(0.0, 1.0);
    GAMMA - 1.0 + PRODUCTS_EXTRA * s * s * (3.0 - 2.0 * s)
}

/// Sound speed of that gas: c^2 = (p / rho) * (G + 1 + rho * G'(rho) / G).
#[inline]
pub fn sound_speed(rho: f64, p: f64) -> f64 {
    let g = gruneisen(rho);
    let s = ((rho - PRODUCTS_RHO_LOW) / (PRODUCTS_RHO_HIGH - PRODUCTS_RHO_LOW)).clamp(0.0, 1.0);
    let slope = PRODUCTS_EXTRA * 6.0 * s * (1.0 - s) / (PRODUCTS_RHO_HIGH - PRODUCTS_RHO_LOW);
    (p / rho * (g + 1.0 + rho * slope / g)).sqrt()
}

#[derive(Clone, Copy, Default)]
pub struct Cell {
    pub rho: f64,
    pub mx: f64,
    pub my: f64,
    pub e: f64,
    /// Smoke mass per unit volume, advected with the flow.
    pub smoke: f64,
    /// Vapour of a fission core per unit volume, advected the same way, so that one can tell
    /// when the debris of a primary reaches something. Only the CPU solver has fission.
    pub debris: f64,
}

impl Cell {
    fn ambient() -> Self {
        Cell {
            rho: RHO_AMBIENT,
            mx: 0.0,
            my: 0.0,
            e: P_AMBIENT / (GAMMA - 1.0),
            smoke: 0.0,
            debris: 0.0,
        }
    }
    #[inline]
    pub fn pressure(&self) -> f64 {
        (gruneisen(self.rho) * (self.e - 0.5 * (self.mx * self.mx + self.my * self.my) / self.rho))
            .max(P_FLOOR)
    }
    #[inline]
    pub fn temperature(&self) -> f64 {
        // Compression raises the products' pressure, not their heat: count it as air.
        self.pressure() * (GAMMA - 1.0) / gruneisen(self.rho) / (self.rho * R_AIR)
    }
    #[inline]
    fn wave(&self) -> f64 {
        let speed = (self.mx * self.mx + self.my * self.my).sqrt() / self.rho;
        speed + sound_speed(self.rho, self.pressure())
    }
}

/// HLL flux across a face with normal +x. `y` axis faces swap momentum components.
#[inline]
fn hll(l: &Cell, r: &Cell) -> [f64; 6] {
    let pl = l.pressure();
    let pr = r.pressure();
    let ul = l.mx / l.rho;
    let ur = r.mx / r.rho;
    let cl = sound_speed(l.rho, pl);
    let cr = sound_speed(r.rho, pr);
    let sl = (ul - cl).min(ur - cr);
    let sr = (ul + cl).max(ur + cr);
    let fl = [
        l.mx,
        l.mx * ul + pl,
        l.my * ul,
        (l.e + pl) * ul,
        l.smoke * ul,
        l.debris * ul,
    ];
    if sl >= 0.0 {
        return fl;
    }
    let fr = [
        r.mx,
        r.mx * ur + pr,
        r.my * ur,
        (r.e + pr) * ur,
        r.smoke * ur,
        r.debris * ur,
    ];
    if sr <= 0.0 {
        return fr;
    }
    let ul_c = [l.rho, l.mx, l.my, l.e, l.smoke, l.debris];
    let ur_c = [r.rho, r.mx, r.my, r.e, r.smoke, r.debris];
    let inv = 1.0 / (sr - sl);
    let mut out = [0.0; 6];
    for k in 0..6 {
        out[k] = (sr * fl[k] - sl * fr[k] + sl * sr * (ur_c[k] - ul_c[k])) * inv;
    }
    out
}

/// Pressure on a wall: what a mirror image of the air behind it would give. `closing` is how fast
/// air and wall approach each other.
#[inline]
fn wall_pressure(rho: f64, p: f64, closing: f64) -> f64 {
    let s = sound_speed(rho, p) + closing.abs();
    (p + rho * closing * (closing + s)).max(0.0)
}

/// Flux across a wall moving at `w` along the face normal. `toward` is the sign of the velocity that
/// heads for it. Nothing passes through a wall. A plain mirror image lets mass through at the wall's
/// speed, and dense hot gas then gains or loses billions of joules per cubic metre that way.
#[inline]
fn wall_flux(c: &Cell, toward: f64, w: f64) -> [f64; 6] {
    let p = wall_pressure(c.rho, c.pressure(), toward * (c.mx / c.rho - w));
    [0.0, p, 0.0, p * w, 0.0, 0.0]
}

#[inline]
fn swap_axes(c: &Cell) -> Cell {
    Cell {
        mx: c.my,
        my: c.mx,
        ..*c
    }
}

pub struct Gas {
    pub w: usize,
    pub h: usize,
    pub dx: f64,
    pub depth: f64,
    pub cells: Vec<Cell>,
    next: Vec<Cell>,
    fx: Vec<[f64; 6]>,
    fy: Vec<[f64; 6]>,
    /// Cell is walled off by a solid.
    pub solid: Vec<bool>,
    /// Bonded particles in each cell.
    pub count: Vec<u16>,
    /// How many of those have open sides. Only these feel the air.
    pub exposed: Vec<u16>,
    /// Mean velocity of the solid walling each cell, so moving bodies push the air.
    pub wall_vel: Vec<(f64, f64)>,
    /// Fastest wall; the air's time step has to keep up with it.
    pub wall_speed: f64,
    pub awake: bool,
    /// Largest |u|+c at the last step.
    pub max_wave: f64,
    /// Largest flow speed at the last step.
    pub max_speed: f64,
    /// Hottest open cell at the last step, K.
    pub max_temp: f64,
}

impl Gas {
    pub fn new(world_w: f64, world_h: f64, dx: f64, depth: f64) -> Self {
        let w = (world_w / dx).ceil() as usize;
        let h = (world_h / dx).ceil() as usize;
        let n = w * h;
        Gas {
            w,
            h,
            dx,
            depth,
            cells: vec![Cell::ambient(); n],
            next: vec![Cell::ambient(); n],
            fx: vec![[0.0; 6]; (w + 1) * h],
            fy: vec![[0.0; 6]; w * (h + 1)],
            solid: vec![false; n],
            count: vec![0; n],
            exposed: vec![0; n],
            wall_vel: vec![(0.0, 0.0); n],
            wall_speed: 0.0,
            awake: false,
            max_wave: 340.0,
            max_speed: 0.0,
            max_temp: T_AMBIENT,
        }
    }

    pub fn reset(&mut self) {
        self.cells.fill(Cell::ambient());
        self.awake = false;
        self.max_wave = 340.0;
        self.max_speed = 0.0;
    }

    #[inline]
    pub fn index(&self, x: f64, y: f64) -> Option<usize> {
        let cx = (x / self.dx).floor();
        let cy = (y / self.dx).floor();
        if cx < 0.0 || cy < 0.0 || cx >= self.w as f64 || cy >= self.h as f64 {
            None
        } else {
            Some(cy as usize * self.w + cx as usize)
        }
    }

    #[inline]
    pub fn cell_volume(&self) -> f64 {
        self.dx * self.dx * self.depth
    }

    pub fn stable_dt(&self) -> f64 {
        0.4 * self.dx / self.max_wave.max(340.0 + self.wall_speed)
    }

    /// Add mass (kg), thermal energy (J) and smoke (kg) at a point.
    pub fn deposit(&mut self, x: f64, y: f64, mass: f64, energy: f64, smoke: f64) {
        let Some(i) = self.index(x, y) else { return };
        let v = self.cell_volume();
        let c = &mut self.cells[i];
        // New mass brings no momentum of its own here: giving it the cell's speed would create
        // momentum and energy from nothing, and a whole vaporised particle is a lot of mass.
        c.rho += mass / v;
        c.e += energy / v;
        c.smoke += smoke / v;
        self.awake = true;
        // A freshly charged cell must shorten the next time step straight away.
        let wave = self.cells[i].wave().min(WAVE_LIMIT);
        self.max_wave = self.max_wave.max(wave);
        self.max_speed = self.max_speed.max(wave * 0.7);
    }

    /// Mark mass (kg) at a point as fission debris. It is already in the cell; this only tags it.
    pub fn tag_debris(&mut self, x: f64, y: f64, mass: f64) {
        let Some(i) = self.index(x, y) else { return };
        self.cells[i].debris += mass / self.cell_volume();
    }

    /// Hand over momentum (kg m/s) at a point. The energy that goes with it is the caller's to add.
    pub fn push(&mut self, x: f64, y: f64, px: f64, py: f64) {
        let Some(i) = self.index(x, y) else { return };
        let v = self.cell_volume();
        self.cells[i].mx += px / v;
        self.cells[i].my += py / v;
    }

    /// Heat air from burning: at most up to the flame temperature, the rest is lost to
    /// the third dimension this slab-shaped world does not have.
    pub fn deposit_flame(&mut self, x: f64, y: f64, energy: f64, flame_temp: f64, smoke: f64) {
        let Some(i) = self.index(x, y) else { return };
        let v = self.cell_volume();
        let c = &mut self.cells[i];
        let room = ((flame_temp - c.temperature()) * c.rho * R_AIR / (GAMMA - 1.0)).max(0.0);
        c.e += (energy / v).min(room);
        c.smoke += smoke / v;
        self.awake = true;
    }

    pub fn step(&mut self, dt: f64, gravity: f64) {
        let (w, h) = (self.w, self.h);
        let (cells, solid, wall_vel) = (&self.cells, &self.solid, &self.wall_vel);

        // x faces: (w + 1) per row.
        self.fx
            .par_chunks_mut(w + 1)
            .enumerate()
            .for_each(|(y, row)| {
                let line = &cells[y * w..(y + 1) * w];
                let walls = &solid[y * w..(y + 1) * w];
                let vel = &wall_vel[y * w..(y + 1) * w];
                for x in 0..=w {
                    let l = x.checked_sub(1).map(|i| &line[i]);
                    let r = line.get(x);
                    let wl = x > 0 && walls[x - 1];
                    let wr = x < w && walls[x];
                    row[x] = match (l, r) {
                        (Some(a), Some(b)) if !wl && !wr => hll(a, b),
                        (Some(a), Some(_)) if !wl => wall_flux(a, 1.0, vel[x].0),
                        (Some(_), Some(b)) if !wr => wall_flux(b, -1.0, vel[x - 1].0),
                        (Some(_), Some(_)) => [0.0; 6],
                        // Open side boundaries.
                        (Some(a), None) => hll(a, a),
                        (None, Some(b)) => hll(b, b),
                        _ => [0.0; 6],
                    };
                }
            });

        // y faces: h + 1 rows of w faces.
        self.fy.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for x in 0..w {
                let below = (y > 0).then(|| (y - 1) * w + x);
                let above = (y < h).then(|| y * w + x);
                let wall = |i: Option<usize>| i.map(|i| solid[i]).unwrap_or(false);
                row[x] = match (below, above) {
                    (Some(a), Some(b)) => {
                        if !wall(below) && !wall(above) {
                            hll(&swap_axes(&cells[a]), &swap_axes(&cells[b]))
                        } else if !wall(below) {
                            wall_flux(&swap_axes(&cells[a]), 1.0, wall_vel[b].1)
                        } else if !wall(above) {
                            wall_flux(&swap_axes(&cells[b]), -1.0, wall_vel[a].1)
                        } else {
                            [0.0; 6]
                        }
                    }
                    // Sky is open.
                    (Some(a), None) => {
                        let c = swap_axes(&cells[a]);
                        hll(&c, &c)
                    }
                    // The ground reflects.
                    (None, Some(b)) => [0.0, cells[b].pressure(), 0.0, 0.0, 0.0, 0.0],
                    _ => [0.0; 6],
                };
            }
        });

        // Update.
        let lambda = dt / self.dx;
        let (fx, fy) = (&self.fx, &self.fy);
        let (max_wave, max_speed, max_temp, quiet) = self
            .next
            .par_chunks_mut(w)
            .enumerate()
            .map(|(y, row)| {
                let mut wave = 0.0f64;
                let mut speed = 0.0f64;
                let mut hottest = T_AMBIENT;
                let mut calm = true;
                for x in 0..w {
                    let i = y * w + x;
                    let mut c = cells[i];
                    if solid[i] {
                        row[x] = c;
                        continue;
                    }
                    let (l, r) = (&fx[y * (w + 1) + x], &fx[y * (w + 1) + x + 1]);
                    let (b, t) = (&fy[y * w + x], &fy[(y + 1) * w + x]);
                    c.rho += lambda * (l[0] - r[0] + b[0] - t[0]);
                    c.mx += lambda * (l[1] - r[1] + b[2] - t[2]);
                    c.my += lambda * (l[2] - r[2] + b[1] - t[1]);
                    c.e += lambda * (l[3] - r[3] + b[3] - t[3]);
                    c.smoke += lambda * (l[4] - r[4] + b[4] - t[4]);
                    c.debris = (c.debris + lambda * (l[5] - r[5] + b[5] - t[5])).max(0.0);

                    // Buoyancy only: the uniform ambient column stays exactly at rest.
                    let buoy = (RHO_AMBIENT - c.rho) * gravity * dt;
                    c.my += buoy;
                    c.e += buoy * c.my / c.rho.max(RHO_FLOOR);

                    c.rho = c.rho.max(RHO_FLOOR);
                    c.smoke = (c.smoke * (1.0 - 0.15 * dt)).max(0.0);
                    let kin = 0.5 * (c.mx * c.mx + c.my * c.my) / c.rho;
                    let mut internal = c.e - kin;

                    // Hot gas radiates away, so fireballs fade instead of cooking the world.
                    let t_now = internal * (GAMMA - 1.0) / (c.rho * R_AIR);
                    if t_now > 450.0 {
                        let target = c.rho * R_AIR * T_AMBIENT / (GAMMA - 1.0);
                        internal = target + (internal - target) * (1.0 - (1.5 * dt).min(0.5));
                    }
                    internal = internal.max(P_FLOOR / gruneisen(c.rho));
                    c.e = internal + kin;

                    let mut wv = c.wave();
                    if wv > WAVE_LIMIT {
                        let scale = WAVE_LIMIT / wv;
                        c.mx *= scale;
                        c.my *= scale;
                        c.e = internal * scale * scale
                            + 0.5 * (c.mx * c.mx + c.my * c.my) / c.rho;
                        wv = WAVE_LIMIT;
                    }
                    wave = wave.max(wv);
                    speed = speed.max((c.mx * c.mx + c.my * c.my).sqrt() / c.rho);
                    let temp = c.temperature();
                    hottest = hottest.max(temp);
                    // Close to ambient everywhere means the air can go back to sleep.
                    calm = calm
                        && (c.pressure() - P_AMBIENT).abs() < 200.0
                        && c.mx.abs() < 0.5
                        && c.my.abs() < 0.5
                        && temp < 320.0
                        && c.smoke < 2e-3;
                    row[x] = c;
                }
                (wave, speed, hottest, calm)
            })
            .reduce(
                || (0.0, 0.0, T_AMBIENT, true),
                |a, b| (a.0.max(b.0), a.1.max(b.1), a.2.max(b.2), a.3 && b.3),
            );
        std::mem::swap(&mut self.cells, &mut self.next);
        self.max_wave = max_wave.max(340.0);
        self.max_speed = max_speed;
        self.max_temp = max_temp;
        if quiet {
            self.awake = false;
        }
    }

    /// Gauge pressure of an open cell.
    #[inline]
    /// Pressure on a wall as `wall_flux` sees it, for an open cell next to the wall. Pushing a solid
    /// with the cell's mean pressure instead pays out more than the air gives up when the wall recedes.
    pub fn face_gauge(&self, x: i64, y: i64, toward: f64, w: f64, along_x: bool) -> Option<f64> {
        self.gauge(x, y)?;
        let c = &self.cells[y as usize * self.w + x as usize];
        let p = c.pressure();
        let closing = toward * (if along_x { c.mx } else { c.my } / c.rho - w);
        Some(wall_pressure(c.rho, p, closing) - P_AMBIENT)
    }

    pub fn gauge(&self, x: i64, y: i64) -> Option<f64> {
        if x < 0 || y < 0 || x >= self.w as i64 || y >= self.h as i64 {
            return None;
        }
        let i = y as usize * self.w + x as usize;
        if self.solid[i] {
            None
        } else {
            Some(self.cells[i].pressure() - P_AMBIENT)
        }
    }
}
