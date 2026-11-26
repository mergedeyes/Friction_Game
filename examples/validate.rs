//! Virtual lab tests. Prints simulated vs reference value and % error.
//! References are the tabulated inputs (does the model deliver what it was given?)
//! and independent physics (Coulomb, ideal gas sound speed, Gurney equation).
//! Everything runs on both solvers under the same limits: the GPU is what the game plays.

use friction_game::gpu::GpuSim;
use friction_game::materials::*;
use friction_game::scenes;
use friction_game::sim::{C_MAX, ROW, H, Sim, T_ROOM};

static FAILED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Print a comparison; `tolerance` (percent) locks in the accuracy so regressions show up.
fn row(name: &str, sim: f64, reference: f64, unit: &str, tolerance: f64) {
    let error = (sim - reference) / reference * 100.0;
    let ok = error.abs() <= tolerance;
    if !ok {
        FAILED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    println!("{:<34} {:>11.4} {:>11.4} {:<6} {:>+7.1}%  (limit {:.0}%){}", name, sim, reference, unit, error, tolerance, if ok { "" } else { "  FAIL" });
}

fn lab() -> Sim {
    let mut s = Sim::new();
    s.gravity = 0.0;
    s.compaction = false;
    s.c_floor = C_MAX;
    s
}

/// One experiment, on whichever solver. The GPU works in batches and reads the world back after
/// each, so what the CPU sees every step it sees every `batch` steps.
struct Run<'a> {
    s: Sim,
    gpu: Option<&'a mut GpuSim>,
}

impl<'a> Run<'a> {
    fn new(mut s: Sim, mut gpu: Option<&'a mut GpuSim>) -> Self {
        if let Some(g) = gpu.as_deref_mut() {
            g.load(&mut s);
        }
        Run { s, gpu }
    }

    /// Returns how many steps went by.
    fn advance(&mut self, batch: u32) -> u32 {
        match self.gpu.as_deref_mut() {
            Some(g) => {
                g.run(batch, f64::MAX);
                g.store_light(&mut self.s);
                self.s.time = g.stats.time;
                batch
            }
            None => {
                self.s.step();
                1
            }
        }
    }

    fn until(&mut self, time: f64, batch: u32) {
        while self.s.time < time {
            self.advance(batch);
        }
    }

    /// Bring everything back to the `Sim`, change it, and send it on again.
    fn edit(&mut self, change: impl FnOnce(&mut Sim)) {
        if let Some(g) = self.gpu.as_deref_mut() {
            g.store(&mut self.s);
        }
        change(&mut self.s);
        if let Some(g) = self.gpu.as_deref_mut() {
            g.load(&mut self.s);
        }
    }

    fn finish(mut self) -> Sim {
        if let Some(g) = self.gpu.as_deref_mut() {
            g.store(&mut self.s);
        }
        self.s
    }
}

/// Pull a bar at constant speed between grips; returns (E, peak stress) in Pa.
fn tensile(mat: u8, gpu: Option<&mut GpuSim>) -> (f64, f64) {
    let m = &MATERIALS[mat as usize];
    let (length, height) = (0.5, 0.1);
    let mut s = lab();
    let bar = s.spawn_rect(mat, (2.0, 1.0), (length, height), 0.0, (0.0, 0.0));
    let (mut lo, mut hi) = (f64::MAX, f64::MIN);
    for &i in &bar { let x = s.particles[i as usize].x; lo = lo.min(x); hi = hi.max(x); }
    let grip = 0.03;
    let left: Vec<u32> = bar.iter().copied().filter(|&i| s.particles[i as usize].x < lo + grip).collect();
    let right: Vec<u32> = bar.iter().copied().filter(|&i| s.particles[i as usize].x > hi - grip).collect();
    let gauge = (hi - grip) - (lo + grip);
    let mut rows = 0;
    { let mut ys: Vec<i64> = bar.iter().map(|&i| (s.particles[i as usize].y / ROW).round() as i64).collect(); ys.sort(); ys.dedup(); rows += ys.len(); }
    let area = rows as f64 * ROW * H;
    s.anchor(&left);
    // Ramp strain rate so the yield strain is reached over many wave transits.
    let yield_strain = m.yield_t / m.young;
    let transit = gauge / (m.young / m.density).sqrt();
    // Reach yield over 20 wave transits so the bar stays in equilibrium, then pull to 4x yield.
    let speed = yield_strain * gauge / (20.0 * transit);
    let duration = 80.0 * transit;
    let motor = s.add_motor(right, (speed, 0.0), 0.0);
    let mut run = Run::new(s, gpu);
    let (mut samples, mut peak) = (Vec::new(), 0.0f64);
    let mut filt = 0.0;
    while run.s.time < duration {
        let steps = run.advance(10);
        let stress = run.s.motors[motor].reaction.0.abs() / area;
        filt += (stress - filt) * (1.0 - 0.98f64.powi(steps as i32));
        peak = peak.max(filt);
        samples.push((run.s.time * speed / gauge, filt));
    }
    // Chord modulus below 40% of strength (the ASTM C469 window), past the initial transient.
    // Disordered materials have weak bonds that give way well before the mean strength.
    let limit = yield_strain * 0.4;
    let (mut sx, mut sy, mut sxx, mut sxy, mut n) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for &(e, f) in samples.iter().filter(|p| p.0 > limit * 0.2 && p.0 < limit) {
        sx += e; sy += f; sxx += e * e; sxy += e * f; n += 1.0;
    }
    ((n * sxy - sx * sy) / (n * sxx - sx * sx), peak)
}

/// Kick one end of a long bar; time of arrival at the far end gives wave speed.
fn m_speed(mat: u8) -> f64 {
    let m = &MATERIALS[mat as usize];
    (m.young / m.density).sqrt()
}

fn wave_speed(mat: u8, gpu: Option<&mut GpuSim>) -> f64 {
    let mut s = lab();
    let length = 2.0;
    let bar = s.spawn_rect(mat, (3.0, 1.0), (length, 0.06), 0.0, (0.0, 0.0));
    let (mut lo, mut hi) = (f64::MAX, f64::MIN);
    for &i in &bar { let x = s.particles[i as usize].x; lo = lo.min(x); hi = hi.max(x); }
    let mid = lo + 0.5;
    let probe: Vec<u32> = bar.iter().copied().filter(|&i| s.particles[i as usize].x > hi - 0.5 - 0.02 && s.particles[i as usize].x < hi - 0.5).collect();
    let probe_a: Vec<u32> = bar.iter().copied().filter(|&i| { let x = s.particles[i as usize].x; x > mid && x < mid + 0.02 }).collect();
    for &i in &bar { if s.particles[i as usize].x < lo + 0.05 { s.particles[i as usize].vx = 1.0; } }
    let speed_at = |s: &Sim, l: &[u32]| { let n = l.len() as f64; l.iter().map(|&i| s.particles[i as usize].vx).sum::<f64>() / n };
    // Until the pulse has gone past the far probe and before its echo returns. A low threshold
    // catches the dispersive leading edge, which runs ahead of the pulse; time the half-rise.
    let travel = 2.0 * (length - 0.5) / m_speed(mat);
    let mut run = Run::new(s, gpu);
    let (mut a, mut b) = (Vec::new(), Vec::new());
    while run.s.time < travel {
        run.advance(4);
        a.push((run.s.time, speed_at(&run.s, &probe_a)));
        b.push((run.s.time, speed_at(&run.s, &probe)));
    }
    let half_rise = |series: &[(f64, f64)]| {
        // First peak: the arrival, not whatever the bar does later.
        let top = series.iter().fold(0.0f64, |m, e| m.max(e.1));
        let peak = series.iter().position(|e| e.1 >= 0.9 * top).unwrap();
        let k = series[..=peak].iter().position(|e| e.1 >= 0.5 * series[peak].1).unwrap().max(1);
        let ((t0, v0), (t1, v1)) = (series[k - 1], series[k]);
        t0 + (t1 - t0) * (0.5 * series[peak].1 - v0) / (v1 - v0).max(1e-12)
    };
    let dist = (hi - 0.5) - mid;
    dist / (half_rise(&b) - half_rise(&a))
}

fn friction(mat: u8, gpu: Option<&mut GpuSim>) -> f64 {
    let mut s = Sim::new();
    s.compaction = false;
    let block = s.spawn_rect(mat, (0.6, 0.11), (0.3, 0.2), 0.0, (0.0, 0.0));
    let mut run = Run::new(s, gpu);
    run.until(0.2, 200);
    run.edit(|s| for &i in &block { s.particles[i as usize].vx = 2.0; });
    let t0 = run.s.time;
    run.until(t0 + 0.1, 200);
    let s = run.finish();
    let vel = block.iter().map(|&i| s.particles[i as usize].vx).sum::<f64>() / block.len() as f64;
    (2.0 - vel) / (s.time - t0)
}

/// Sliding work -> temperature. Stop a block by friction, compare heat to lost kinetic energy.
fn friction_heat(gpu: Option<&mut GpuSim>) -> (f64, f64) {
    let mut s = Sim::new();
    s.compaction = false;
    let block = s.spawn_rect(STEEL, (0.6, 0.11), (0.3, 0.2), 0.0, (0.0, 0.0));
    let m: f64 = block.iter().map(|&i| s.particles[i as usize].mass).sum();
    let mut run = Run::new(s, gpu);
    run.until(0.2, 200);
    run.edit(|s| for &i in &block { s.particles[i as usize].vx = 2.0; });
    let (ke0, h0) = (0.5 * m * 4.0, run.s.total_energy_counts().1);
    run.until(0.2 + 0.6, 200);
    let (ke, h) = run.finish().total_energy_counts();
    (h - h0, ke0 - ke)
}

/// Pressure pulse in still air: speed of the front.
fn air_sound_speed(gpu: Option<&mut GpuSim>) -> f64 {
    let mut s = Sim::new();
    // The GPU has nothing to do in an empty world.
    s.spawn_rect(STEEL, (6.0, 0.1), (0.1, 0.1), 0.0, (0.0, 0.0));
    s.gas.deposit(1.0, 1.8, 0.0, 0.05, 0.0);
    let probe = s.gas.index(3.0, 1.8).unwrap();
    let start = s.gas.index(2.0, 1.8).unwrap();
    let Some(g) = gpu else {
        let (mut ta, mut tb) = (None, None);
        let mut t = 0.0;
        while t < 0.02 && tb.is_none() {
            let dt = s.gas.stable_dt();
            s.gas.step(dt, 0.0);
            t += dt;
            if ta.is_none() && s.gas.cells[start].pressure() > 101_325.0 + 0.5 { ta = Some(t); }
            if tb.is_none() && s.gas.cells[probe].pressure() > 101_325.0 + 0.5 { tb = Some(t); }
        }
        return 1.0 / (tb.unwrap() - ta.unwrap());
    };
    g.load(&mut s);
    let (mut ta, mut tb) = (None, None);
    while g.stats.time < 0.02 && tb.is_none() {
        g.run(8, f64::MAX);
        g.store(&mut s);
        let t = g.stats.time;
        if ta.is_none() && s.gas.cells[start].pressure() > 101_325.0 + 0.5 { ta = Some(t); }
        if tb.is_none() && s.gas.cells[probe].pressure() > 101_325.0 + 0.5 { tb = Some(t); }
    }
    1.0 / (tb.unwrap() - ta.unwrap())
}

/// TNT slab flush against a steel plate: Gurney open-faced sandwich, sqrt(2E) = 2440 m/s for TNT.
fn gurney(plate_t: f64, charge_t: f64, gpu: Option<&mut GpuSim>) -> (f64, f64) {
    let mut s = Sim::new();
    s.gravity = 0.0;
    s.compaction = false;
    let height = 1.2;
    let plate = s.spawn_rect(STEEL, (3.0 + plate_t / 2.0, 1.5), (plate_t, height), 0.0, (0.0, 0.0));
    s.spawn_rect(TNT, (3.0 - charge_t / 2.0 - H, 1.5), (charge_t, height), 0.0, (0.0, 0.0));
    s.trigger(3.0 - charge_t, 1.5, 0.04);
    let center: Vec<u32> = plate.iter().copied().filter(|&i| (s.particles[i as usize].y - 1.5).abs() < 0.2).collect();
    let v = |s: &Sim| center.iter().map(|&i| s.particles[i as usize].vx).sum::<f64>() / center.len() as f64;
    let mut run = Run::new(s, gpu);
    let mut peak = 0.0f64;
    while run.s.time < 0.0015 {
        run.advance(20);
        peak = peak.max(v(&run.s));
    }
    let r = (plate_t * 7850.0) / (charge_t * 1650.0);
    let a = 1.0 + 2.0 * r;
    let reference = 2440.0 * ((a * a * a + 1.0) / (6.0 * (1.0 + r)) + r).powf(-0.5);
    (peak, reference)
}

fn lab_tests(mut gpu: Option<&mut GpuSim>) {
    println!("--- Young's modulus (tensile test)");
    let list = [STEEL, ARMOR, TUNGSTEN, ALUMINIUM, LEAD, TIN, CONCRETE, GLASS, PLASTIC, BONE];
    let mut results = Vec::new();
    for &m in &list {
        let r = tensile(m, gpu.as_deref_mut());
        results.push(r);
        row(MATERIALS[m as usize].name, r.0 / 1e9, MATERIALS[m as usize].young / 1e9, "GPa", 10.0);
    }
    println!("--- Tensile strength (peak stress)");
    for (i, &m) in list.iter().enumerate() {
        // Brittle failure starts at the grips' stress concentration, as it does on a real test rig.
        let limit = if m == GLASS || m == CONCRETE || m == BONE { 35.0 } else { 5.0 };
        row(MATERIALS[m as usize].name, results[i].1 / 1e6, MATERIALS[m as usize].yield_t / 1e6, "MPa", limit);
    }
    println!("--- Bar wave speed, sqrt(E/rho)");
    for &m in &[STEEL, ALUMINIUM, LEAD, CONCRETE, GLASS, TIN] {
        let d = &MATERIALS[m as usize];
        row(d.name, wave_speed(m, gpu.as_deref_mut()), (d.young / d.density).sqrt(), "m/s", 7.0);
    }
    println!("--- Sliding deceleration, mu*g (ground mu = sqrt(mu_mat*0.7))");
    for &m in &[STEEL, ICE, RUBBER, PLASTIC] {
        let d = &MATERIALS[m as usize];
        row(d.name, friction(m, gpu.as_deref_mut()), (d.mu * 0.7).sqrt() * 9.81, "m/s2", if m == ICE { 30.0 } else if m == RUBBER { 15.0 } else { 10.0 });
    }
    println!("--- Clamped block, measured mu = ram force / (2 * clamp force)");
    for (mat, clamp, limit) in [(STEEL, 60e3, 35.0), (RUBBER, 8e3, 50.0), (ICE, 6e3, 50.0)] {
        let mut s = Sim::new();
        s.compaction = false;
        let (ram, plate, _) = scenes::friction_lane(&mut s, "lane", mat, 1.0, clamp, 3.0);
        let mut run = Run::new(s, gpu.as_deref_mut());
        run.until(0.05, 100);
        let (mut f, mut n) = (0.0, 0.0);
        while run.s.time < 0.15 {
            run.advance(100);
            f += run.s.motors[ram].reaction.0.abs();
            n += run.s.motors[plate].reaction.1.abs();
        }
        let expected = (MATERIALS[mat as usize].mu * 0.5).sqrt();
        row(MATERIALS[mat as usize].name, f / (2.0 * n), expected, "", limit);
    }
    println!("--- Energy");
    let (h, ke) = friction_heat(gpu.as_deref_mut());
    // Very slow bond damping makes no heat, to keep rounding noise from warming things up.
    row("Friction heat vs lost KE", h, ke, "J", 2.0);
    println!("--- Air");
    row("Speed of sound, 293 K", air_sound_speed(gpu.as_deref_mut()), (1.4f64 * 287.0 * T_ROOM).sqrt(), "m/s", 3.0);
    println!("--- Explosive plate launch (Gurney equation, TNT on steel)");
    for (p, c) in [(0.02, 0.05), (0.02, 0.10), (0.04, 0.20)] {
        let (v, r) = gurney(p, c, gpu.as_deref_mut());
        row(&format!("{:.0} cm plate, {:.0} cm TNT", p * 100.0, c * 100.0), v, r, "m/s", 15.0);
    }
}

fn main() {
    println!("{:<34} {:>11} {:>11} {:<6} {:>8}", "TEST", "SIMULATED", "REFERENCE", "", "ERROR");
    println!("=== CPU solver");
    lab_tests(None);
    println!("=== GPU solver");
    let mut gpu = GpuSim::headless().expect("this project needs a GPU");
    lab_tests(Some(&mut gpu));
    let failed = FAILED.load(std::sync::atomic::Ordering::Relaxed);
    println!("\n{}", if failed == 0 { "ALL WITHIN LIMITS".to_string() } else { format!("{failed} OUTSIDE LIMITS") });
    std::process::exit((failed > 0) as i32);
}
