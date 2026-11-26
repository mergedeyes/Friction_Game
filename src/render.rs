//! CPU renderer: gas field underneath, particles on top, into an RGBA buffer.

use crate::gas::{Cell, P_AMBIENT};
use crate::materials::{MATERIALS, NeutronRole, PLYWOOD};
use crate::sim::{H, Sim, WORLD_H, WORLD_W};
use rayon::prelude::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ViewMode {
    Material,
    Temperature,
    Stress,
    Velocity,
    Damage,
}

impl ViewMode {
    pub const ALL: [ViewMode; 5] = [
        ViewMode::Material,
        ViewMode::Temperature,
        ViewMode::Stress,
        ViewMode::Velocity,
        ViewMode::Damage,
    ];
    pub fn name(self) -> &'static str {
        match self {
            ViewMode::Material => "Material",
            ViewMode::Temperature => "Temperature",
            ViewMode::Stress => "Stress",
            ViewMode::Velocity => "Velocity",
            ViewMode::Damage => "Damage",
        }
    }
}

#[derive(Clone, Copy)]
pub struct Camera {
    pub x0: f64,
    pub y0: f64,
    /// Pixels per metre.
    pub scale: f64,
}

impl Camera {
    pub fn fit(w: usize, h: usize) -> Self {
        let scale = (w as f64 / WORLD_W).min(h as f64 / WORLD_H);
        Camera {
            x0: 0.0,
            y0: 0.0,
            scale,
        }
    }
    #[inline]
    pub fn to_screen(&self, x: f64, y: f64, h: usize) -> (f64, f64) {
        (
            (x - self.x0) * self.scale,
            h as f64 - (y - self.y0) * self.scale,
        )
    }
    #[inline]
    pub fn to_world(&self, sx: f64, sy: f64, h: usize) -> (f64, f64) {
        (
            sx / self.scale + self.x0,
            (h as f64 - sy) / self.scale + self.y0,
        )
    }
}

const SKY: [f32; 3] = [17.0, 20.0, 27.0];
const GROUND: [f32; 3] = [46.0, 42.0, 40.0];

#[inline]
fn mix(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// Incandescence colour of a hot body, roughly matching blackbody appearance.
#[inline]
pub fn glow_color(t: f64) -> [f32; 3] {
    let t = t as f32;
    if t < 1100.0 {
        mix([120.0, 15.0, 0.0], [255.0, 70.0, 10.0], (t - 750.0) / 350.0)
    } else if t < 1800.0 {
        mix([255.0, 70.0, 10.0], [255.0, 190.0, 60.0], (t - 1100.0) / 700.0)
    } else {
        mix([255.0, 190.0, 60.0], [255.0, 250.0, 235.0], (t - 1800.0) / 1500.0)
    }
}

/// Perceptually smooth rainbow for the data views.
#[inline]
fn heat_map(v: f32) -> [f32; 3] {
    const STOPS: [[f32; 3]; 6] = [
        [32.0, 30.0, 70.0],
        [40.0, 110.0, 190.0],
        [40.0, 190.0, 150.0],
        [220.0, 210.0, 60.0],
        [240.0, 100.0, 40.0],
        [255.0, 245.0, 240.0],
    ];
    let t = v.clamp(0.0, 1.0) * 5.0;
    let i = (t as usize).min(4);
    mix(STOPS[i], STOPS[i + 1], t - i as f32)
}

/// How white a fireball this hot washes the view at its brightest, 0 to 1. Nothing below a
/// dull-red fireball flashes.
pub fn thermal_flash(gas_temp: f64) -> f32 {
    (((gas_temp - 2000.0) / 12000.0) as f32).clamp(0.0, 1.0)
}

/// Seconds of real time a thermal flash takes to fade to a third.
const FLASH_FADE: f64 = 0.35;

/// The thermal flash of a big explosion. It goes off when the hottest air reaches a new peak and
/// fades in real time, however slowly the world is running: a fireball that stays hot for a
/// second of world time is a flash, not a white screen.
#[derive(Default)]
pub struct Flash {
    level: f32,
    peak: f64,
}

impl Flash {
    /// Brightness for this frame, from the hottest air and the real time since the last frame.
    pub fn update(&mut self, gas_temp: f64, wall: f64) -> f32 {
        let fade = (-wall / FLASH_FADE).exp();
        // The last peak is forgotten as quickly, so a second explosion flashes again.
        self.peak = (self.peak * fade).max(1000.0);
        if gas_temp > 1.1 * self.peak {
            self.level = self.level.max(thermal_flash(gas_temp));
            self.peak = gas_temp;
        }
        self.level *= fade as f32;
        if self.level < 0.01 {
            self.level = 0.0;
        }
        self.level
    }
}

/// `flash` is the thermal flash's brightness from `Flash::update`.
pub fn render(sim: &Sim, cam: &Camera, mode: ViewMode, buf: &mut [[u8; 4]], w: usize, h: usize, flash: f32) {
    let ground_y = cam.to_screen(0.0, 0.0, h).1;
    draw_gas(sim, cam, mode, buf, w, h, ground_y, flash);
    draw_particles(sim, cam, mode, buf, w, h);
    if mode == ViewMode::Material || mode == ViewMode::Temperature {
        draw_rays(sim, cam, buf, w, h);
    }
}

/// X-ray paths (faint, straight) and neutrons (dots: red slow, blue fast). Only fission scenes,
/// on this CPU renderer, have either.
fn draw_rays(sim: &Sim, cam: &Camera, buf: &mut [[u8; 4]], w: usize, h: usize) {
    let add = |buf: &mut [[u8; 4]], x: isize, y: isize, c: [f32; 3]| {
        if x < 0 || y < 0 || x >= w as isize || y >= h as isize {
            return;
        }
        let px = &mut buf[y as usize * w + x as usize];
        for k in 0..3 {
            px[k] = (px[k] as f32 + c[k]).min(255.0) as u8;
        }
    };
    // X-ray paths, drawn faint so a burst does not become a solid white fan.
    if sim.xrays.power > 0.0 {
        for path in &sim.xrays.paths {
            for seg in path.windows(2) {
                let (ax, ay) = cam.to_screen(seg[0].0 as f64, seg[0].1 as f64, h);
                let (bx, by) = cam.to_screen(seg[1].0 as f64, seg[1].1 as f64, h);
                let steps = ((ax - bx).abs().max((ay - by).abs()) as usize).clamp(1, 400);
                for t in 0..=steps {
                    let f = t as f64 / steps as f64;
                    add(buf, (ax + (bx - ax) * f) as isize, (ay + (by - ay) * f) as isize, [34.0, 40.0, 26.0]);
                }
            }
        }
    }
    // Neutrons: a thin, flickering population made visible as dots over the maths.
    for &(x, y, fast) in &sim.neutrons.tracks {
        let (sx, sy) = cam.to_screen(x as f64, y as f64, h);
        let col = if fast { [80.0, 150.0, 255.0] } else { [255.0, 90.0, 70.0] };
        add(buf, sx as isize, sy as isize, col);
    }
}

/// Position of a temperature on the view's scale, shared by solids and gas. Everyday heating
/// gets most of the range: 250-1500 K is linear over 70% of it, the rest up to 50 000 K is log.
#[inline]
pub fn temperature_scale(t: f64) -> f32 {
    if t < 1500.0 {
        (0.7 * (t - 250.0) / 1250.0).max(0.0) as f32
    } else {
        (0.7 + 0.3 * (t / 1500.0).ln() / (50_000.0f64 / 1500.0).ln()).min(1.0) as f32
    }
}

fn draw_gas(
    sim: &Sim,
    cam: &Camera,
    mode: ViewMode,
    buf: &mut [[u8; 4]],
    w: usize,
    h: usize,
    ground_y: f64,
    flash: f32,
) {
    let gas = &sim.gas;
    // Colour per cell: rgb emission plus smoke opacity; interpolated per pixel.
    let quiet_air: &[Cell] = if gas.awake { &gas.cells } else { &[] };
    let cells: Vec<[f32; 4]> = quiet_air
        .par_iter()
        .enumerate()
        .map(|(i, c)| {
            let t = c.temperature();
            if mode == ViewMode::Temperature {
                let a = (((t - 330.0) / 300.0) as f32).clamp(0.0, 1.0);
                let m = heat_map(temperature_scale(t));
                return [m[0] * a, m[1] * a, m[2] * a, 0.0];
            }
            let mut rgb = [0.0f32; 3];
            if t > 500.0 {
                let glow = glow_color(t.min(4000.0) * 0.8 + 500.0);
                let a = (((t - 500.0) / 1500.0) as f32).clamp(0.0, 1.0);
                rgb = [glow[0] * a, glow[1] * a, glow[2] * a];
            }
            // Pressure gradient: a schlieren-like view of the shock front.
            let (cx, cy) = (i % gas.w, i / gas.w);
            let p = c.pressure();
            let pr = gas.cells[cy * gas.w + (cx + 1).min(gas.w - 1)].pressure();
            let pu = gas.cells[(cy + 1).min(gas.h - 1) * gas.w + cx].pressure();
            let grad = (((pr - p).abs() + (pu - p).abs()) / P_AMBIENT) as f32;
            let shock = (grad * 0.35).min(1.0) * 110.0;
            rgb[0] += shock * 0.75;
            rgb[1] += shock * 0.85;
            rgb[2] += shock;
            let smoke = ((c.smoke * 8.0) as f32).clamp(0.0, 0.85);
            [rgb[0], rgb[1], rgb[2], smoke]
        })
        .collect();

    let (gw, gh) = (gas.w, gas.h);
    let dx = gas.dx;
    let awake = gas.awake;
    // Thermal flash: a big fireball washes the view white. Off in the data views.
    let flash = if mode == ViewMode::Material { flash } else { 0.0 };
    let (cx0, cy0, scale) = (cam.x0, cam.y0, cam.scale);
    buf.par_chunks_mut(w).enumerate().for_each(|(py, row)| {
        let world_y = (h as f64 - py as f64 - 0.5) / scale + cy0;
        for (px, out) in row.iter_mut().enumerate() {
            let base = if (py as f64) >= ground_y { GROUND } else { SKY };
            let mut c = base;
            let mut local = 0.0f32;
            if awake && world_y >= 0.0 {
                let world_x = (px as f64 + 0.5) / scale + cx0;
                let fx = world_x / dx - 0.5;
                let fy = world_y / dx - 0.5;
                if fx >= 0.0 && fy >= 0.0 && fx < (gw - 1) as f64 && fy < (gh - 1) as f64 {
                    let (ix, iy) = (fx as usize, fy as usize);
                    let (tx, ty) = ((fx - ix as f64) as f32, (fy - iy as f64) as f32);
                    let (a, b, d, e) = (
                        cells[iy * gw + ix],
                        cells[iy * gw + ix + 1],
                        cells[(iy + 1) * gw + ix],
                        cells[(iy + 1) * gw + ix + 1],
                    );
                    let mut s = [0.0f32; 4];
                    for k in 0..4 {
                        let top = d[k] + (e[k] - d[k]) * tx;
                        let bot = a[k] + (b[k] - a[k]) * tx;
                        s[k] = bot + (top - bot) * ty;
                    }
                    c = mix(c, [120.0, 118.0, 116.0], s[3]);
                    c[0] += s[0];
                    c[1] += s[1];
                    c[2] += s[2];
                    local = (s[0] + s[1] + s[2]) / 600.0;
                }
            }
            if flash > 0.0 {
                let bloom = (flash * (0.12 + 0.88 * local.min(1.0))).min(1.0);
                c = mix(c, [255.0, 252.0, 245.0], bloom);
            }
            *out = [
                c[0].min(255.0) as u8,
                c[1].min(255.0) as u8,
                c[2].min(255.0) as u8,
                255,
            ];
        }
    });
}

fn draw_particles(
    sim: &Sim,
    cam: &Camera,
    mode: ViewMode,
    buf: &mut [[u8; 4]],
    w: usize,
    h: usize,
) {
    // Slightly oversized so the lattice never shows moire gaps at low zoom.
    let size = (H * cam.scale * 1.2).ceil().max(1.0) as isize;
    let half = size / 2;
    for (i, p) in sim.particles.iter().enumerate() {
        if !p.alive {
            continue;
        }
        let (sx, sy) = cam.to_screen(p.x, p.y, h);
        let (sx, sy) = (sx as isize, sy as isize);
        if sx < -size || sy < -size || sx >= w as isize + size || sy >= h as isize + size {
            continue;
        }
        let m = &MATERIALS[p.mat as usize];
        let base = [m.color[0] as f32, m.color[1] as f32, m.color[2] as f32];
        let color: [f32; 3] = match mode {
            ViewMode::Material => {
                // Slight per-particle grain so large surfaces do not read as flat fills.
                let grain = 1.0 + (((i as u32).wrapping_mul(2654435761) >> 28) as f32 - 8.0) * 0.012;
                let mut c = [base[0] * grain, base[1] * grain, base[2] * grain];
                if p.mat == PLYWOOD && p.row.div_euclid(2) & 1 != 0 {
                    c = [c[0] * 0.8, c[1] * 0.76, c[2] * 0.68];
                }
                if p.burning {
                    c = mix(c, [40.0, 25.0, 15.0], 1.0 - p.fuel);
                }
                if m.neutron == NeutronRole::Fissile && sim.neutrons.population > 1.0 {
                    let g = ((sim.neutrons.population.log10() / 8.0) as f32).clamp(0.0, 1.0);
                    c = mix(c, [120.0, 180.0, 255.0], g);
                }
                if p.temp > 750.0 {
                    let g = ((p.temp - 750.0) / 500.0).min(1.0) as f32;
                    c = mix(c, glow_color(p.temp), g);
                }
                c
            }
            ViewMode::Temperature => {
                heat_map(temperature_scale(p.temp))
            }
            ViewMode::Stress => {
                let s = (((p.stress as f64).max(1e5).log10() - 5.0) / 5.0) as f32;
                heat_map(s)
            }
            ViewMode::Velocity => {
                let speed = p.vx.hypot(p.vy).max(0.01);
                heat_map(((speed.log10() + 1.0) / 4.5) as f32)
            }
            ViewMode::Damage => {
                let full = if m.bonded { 6.0 } else { 1.0 };
                heat_map(1.0 - (p.nbonds as f32 / full).min(1.0))
            }
        };
        let px = [
            color[0].clamp(0.0, 255.0) as u8,
            color[1].clamp(0.0, 255.0) as u8,
            color[2].clamp(0.0, 255.0) as u8,
            255,
        ];
        for y in (sy - half).max(0)..(sy - half + size).min(h as isize) {
            let row = &mut buf[y as usize * w..(y as usize + 1) * w];
            for x in (sx - half).max(0)..(sx - half + size).min(w as isize) {
                row[x as usize] = px;
            }
        }
    }
    // Fission flashes.
    if sim.neutrons.population > 1.0 {
        for &(x, y) in &sim.neutrons.flashes {
            let (sx, sy) = cam.to_screen(x as f64, y as f64, h);
            let (sx, sy) = (sx as isize, sy as isize);
            for oy in -1..=1 {
                for ox in -1..=1 {
                    let (px, py) = (sx + ox, sy + oy);
                    if px >= 0 && py >= 0 && px < w as isize && py < h as isize {
                        buf[py as usize * w + px as usize] = [200, 225, 255, 255];
                    }
                }
            }
        }
    }
}
