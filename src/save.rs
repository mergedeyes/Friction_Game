//! Canvases on disk: a small versioned text format, one record per line.
//! Air, contacts and neighbour lists are not saved; they rebuild themselves on load.

use crate::gpu::MAX_MOTORS;
use crate::materials::MATERIALS;
use crate::sim::{Motor, Particle, Sim, STATIC_GROUP, T_ROOM, Timer, TimerKind, new_bond};
use std::fmt::Write as _;
use std::io::{self, ErrorKind};
use std::path::Path;

const HEADER: &str = "friction-canvas 1";

fn bad(message: impl Into<String>) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, message.into())
}

pub fn to_text(sim: &Sim) -> String {
    // Index of each living particle in the file.
    let mut map = vec![u32::MAX; sim.particles.len()];
    let mut next = 0u32;
    for (i, p) in sim.particles.iter().enumerate() {
        if p.alive {
            map[i] = next;
            next += 1;
        }
    }
    let mut out = String::new();
    let _ = writeln!(out, "{HEADER}");
    let _ = writeln!(out, "time {}", sim.time);
    let _ = writeln!(out, "gravity {}", sim.gravity);
    for t in &sim.timers {
        let kind = if t.kind == TimerKind::Detonator { "detonator" } else { "initiator" };
        let _ = writeln!(out, "timer {kind} {} {} {} {} {}", t.x, t.y, t.radius, t.at, t.fired as u8);
    }
    for p in sim.particles.iter().filter(|p| p.alive) {
        let _ = writeln!(
            out,
            "p {} {} {} {} {} {} {} {} {} {} {}",
            p.x, p.y, p.vx, p.vy, p.temp, p.mat, p.group, p.row, p.size, p.fuel, p.burning as u8
        );
    }
    for b in sim.bonds.iter().filter(|b| b.alive) {
        let _ = writeln!(
            out,
            "b {} {} {} {} {} {} {}",
            map[b.i as usize], map[b.j as usize], b.rest, b.strength, b.stiffness, b.f, b.eps
        );
    }
    for m in &sim.motors {
        let _ = writeln!(
            out,
            "m {} {} {} {} {} {} {} {} {} {}",
            m.cx,
            m.cy,
            m.vx,
            m.vy,
            m.angle,
            m.omega,
            m.enabled as u8,
            m.mass,
            m.stop_at.map_or("-".to_string(), |v| v.to_string()),
            m.clamp_force.map_or("-".to_string(), |v| v.to_string()),
        );
        if let Some((label, clamp)) = &m.tribometer {
            let _ = writeln!(out, "t {clamp} {label}");
        }
        for &(i, x, y) in m.members.iter().filter(|e| map[e.0 as usize] != u32::MAX) {
            let _ = writeln!(out, "e {} {x} {y}", map[i as usize]);
        }
    }
    out
}

fn num<T: std::str::FromStr>(part: Option<&str>) -> io::Result<T> {
    part.and_then(|v| v.parse().ok())
        .ok_or_else(|| bad("malformed number"))
}

fn opt(part: Option<&str>) -> io::Result<Option<f64>> {
    match part {
        Some("-") => Ok(None),
        other => Ok(Some(num(other)?)),
    }
}

fn finite(v: f64) -> io::Result<f64> {
    if v.is_finite() { Ok(v) } else { Err(bad("non-finite value")) }
}

/// Parse a canvas. The current simulation is untouched if the file is bad.
pub fn from_text(text: &str) -> io::Result<Sim> {
    let mut lines = text.lines();
    if lines.next() != Some(HEADER) {
        return Err(bad("not a Friction canvas"));
    }
    let mut sim = Sim::new();
    let mut time = 0.0;
    for line in lines {
        let mut f = line.split_whitespace();
        match f.next() {
            Some("time") => time = finite(num(f.next())?)?,
            Some("gravity") => sim.gravity = finite(num(f.next())?)?,
            Some("p") => {
                let (x, y, vx, vy, temp): (f64, f64, f64, f64, f64) = (
                    finite(num(f.next())?)?,
                    finite(num(f.next())?)?,
                    finite(num(f.next())?)?,
                    finite(num(f.next())?)?,
                    finite(num(f.next())?)?,
                );
                let mat: u8 = num(f.next())?;
                let group: u16 = num(f.next())?;
                let row: i16 = num(f.next())?;
                let size: f32 = num(f.next())?;
                let fuel: f32 = num(f.next())?;
                let burning: u8 = num(f.next())?;
                if mat as usize >= MATERIALS.len() {
                    return Err(bad("unknown material"));
                }
                sim.particles.push(blank_particle(
                    x, y, vx, vy, temp, mat, group, row, size, fuel, burning != 0,
                ));
            }
            Some("b") => {
                let (i, j): (u32, u32) = (num(f.next())?, num(f.next())?);
                let n = sim.particles.len() as u32;
                if i >= n || j >= n || i == j {
                    return Err(bad("bond points at a missing particle"));
                }
                let rest: f32 = num(f.next())?;
                let strength: f32 = num(f.next())?;
                let stiffness: f32 = num(f.next())?;
                let mut bond = new_bond(i, j, rest as f64, strength, stiffness);
                bond.f = finite(num(f.next())?)?;
                bond.eps = finite(num(f.next())?)?;
                let (a, b) = (&sim.particles[i as usize], &sim.particles[j as usize]);
                bond.l_prev = (a.x - b.x).hypot(a.y - b.y);
                sim.bonds.push(bond);
            }
            Some("m") => {
                let motor = Motor {
                    cx: finite(num(f.next())?)?,
                    cy: finite(num(f.next())?)?,
                    vx: finite(num(f.next())?)?,
                    vy: finite(num(f.next())?)?,
                    angle: finite(num(f.next())?)?,
                    omega: finite(num(f.next())?)?,
                    enabled: num::<u8>(f.next())? != 0,
                    mass: finite(num(f.next())?)?,
                    stop_at: opt(f.next())?,
                    clamp_force: opt(f.next())?,
                    members: Vec::new(),
                    reaction: (0.0, 0.0),
                    reaction_avg: (0.0, 0.0),
                    tribometer: None,
                };
                sim.motors.push(motor);
            }
            Some("t") => {
                let clamp: usize = num(f.next())?;
                let label: Vec<&str> = f.collect();
                let m = sim.motors.last_mut().ok_or_else(|| bad("stray machine line"))?;
                m.tribometer = Some((label.join(" "), clamp));
            }
            Some("timer") => {
                let kind = match f.next() {
                    Some("detonator") => TimerKind::Detonator,
                    Some("initiator") => TimerKind::Initiator,
                    _ => return Err(bad("unknown timer")),
                };
                sim.timers.push(Timer {
                    kind,
                    x: finite(num(f.next())?)?,
                    y: finite(num(f.next())?)?,
                    radius: finite(num(f.next())?)?,
                    at: finite(num(f.next())?)?,
                    fired: num::<u8>(f.next())? != 0,
                });
            }
            Some("e") => {
                let i: u32 = num(f.next())?;
                let (x, y): (f64, f64) = (finite(num(f.next())?)?, finite(num(f.next())?)?);
                if i as usize >= sim.particles.len() {
                    return Err(bad("machine part points at a missing particle"));
                }
                let id = sim.motors.len();
                let m = sim.motors.last_mut().ok_or_else(|| bad("stray machine line"))?;
                m.members.push((i, x, y));
                sim.particles[i as usize].group = id as u16;
            }
            Some(_) => return Err(bad("unknown record")),
            None => {}
        }
    }
    let motors = sim.motors.len();
    // The GPU has room for this many; a particle of any further machine would read past the end.
    if motors > MAX_MOTORS {
        return Err(bad("too many machines"));
    }
    for m in &sim.motors {
        if m.tribometer.as_ref().is_some_and(|t| t.1 >= motors) {
            return Err(bad("friction readout points at a missing machine"));
        }
    }
    for p in &sim.particles {
        if p.group != 0 && p.group != STATIC_GROUP && p.group as usize > motors {
            return Err(bad("particle belongs to a missing machine"));
        }
    }
    sim.after_load(time);
    Ok(sim)
}

#[allow(clippy::too_many_arguments)]
fn blank_particle(
    x: f64,
    y: f64,
    vx: f64,
    vy: f64,
    temp: f64,
    mat: u8,
    group: u16,
    row: i16,
    size: f32,
    fuel: f32,
    burning: bool,
) -> Particle {
    let m = &MATERIALS[mat as usize];
    Particle {
        x,
        y,
        vx,
        vy,
        temp: if temp > 0.0 { temp } else { T_ROOM },
        mass: crate::sim::particle_mass(m),
        heat: 0.0,
        latent: 0.0,
        floor_fn: 0.0,
        floor_tx: 0.0,
        stress: 0.0,
        fuel,
        absorbed: 0.0,
        size,
        nx: 0.0,
        ny: 0.0,
        group,
        row,
        mat,
        nbonds: 0,
        alive: true,
        burning,
        grabbed: false,
        det_pending: false,
        touching: false,
    }
}

pub fn save(sim: &Sim, path: &Path) -> io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(path, to_text(sim))
}

pub fn load(path: &Path) -> io::Result<Sim> {
    from_text(&std::fs::read_to_string(path)?)
}
