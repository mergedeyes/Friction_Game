//! Steps per second on the GPU against the numbers the CPU managed.
use friction_game::gpu::GpuSim;
use friction_game::materials::*;
use friction_game::scenes::{Projectile, SCENES, fire};
use friction_game::sim::{C_MAX, Sim};
use std::time::Instant;
fn report(gpu: &mut GpuSim, name: &str, mut s: Sim, batch: u32) {
    gpu.load(&mut s);
    gpu.run(batch.min(100), f64::MAX);
    let t = Instant::now();
    let s0 = gpu.stats.steps;
    while t.elapsed().as_secs_f64() < 3.0 { gpu.run(batch, f64::MAX); }
    let e = t.elapsed().as_secs_f64();
    let n = (gpu.stats.steps - s0) as f64;
    let wall_ms = e * 1e3 / n;
    println!("{name:<24} {:>7} p {:>7.0} steps/s {:>6.0} M p-steps/s | dt {:.2}us c {:.0} rate 1s={:.2}ms vmax {:.0} T {:.0}", s.particles.len(), n/e, n/e*s.particles.len() as f64/1e6, gpu.stats.dt*1e6, gpu.stats.c_eff, n/e*gpu.stats.dt*1e3, gpu.stats.max_speed, gpu.stats.tmax);
    let steps = 64;
    if let Some(times) = gpu.profile(steps) {
        let total: f64 = times.iter().map(|t| t.ms).sum();
        let per_step = total / steps as f64;
        println!("    per step: {wall_ms:.3} ms on the clock, {per_step:.3} ms of GPU work, so {:.0}% goes elsewhere (CPU, waiting)", (1.0 - per_step / wall_ms).max(0.0) * 100.0);
        for t in times.iter().filter(|t| t.runs > 0) {
            println!("    {:<15} {:>6.1}%  {:>8.4} ms/step  ran {:>3} times", t.name, t.ms / total * 100.0, t.ms / steps as f64, t.runs);
        }
    }
}
fn main() {
    let mut gpu = GpuSim::headless().expect("GPU");
    for (w, h) in [(2.0, 1.6), (4.0, 1.6), (5.6, 2.4)] {
        let mut s = Sim::new(); s.c_floor = C_MAX; s.spawn_rect(CONCRETE, (3.2, h / 2.0 + 0.02), (w, h), 0.0, (0.0, 0.0));
        fire(&mut s, Projectile::TungstenDart, (3.2 - w / 2.0 - 0.3, h / 2.0), (1.0, 0.0), 1500.0);
        report(&mut gpu, "dart into concrete", s, 200);
    }
    for name in ["Sand and water", "Bunker demolition", "Fuel depot", "Hydraulic press", "Friction slide"] {
        let sc = SCENES.iter().find(|s| s.name == name).unwrap();
        let mut c = Sim::new(); (sc.build)(&mut c);
        report(&mut gpu, name, c, 200);
    }
}
