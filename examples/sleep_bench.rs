//! What particle sleeping buys, and what it costs in accuracy, on scenes left to settle.
use friction_game::gpu::GpuSim;
use friction_game::scenes::SCENES;
use friction_game::sim::Sim;
use std::time::Instant;
fn scene(name: &str) -> Sim {
    let mut s = Sim::new();
    (SCENES.iter().find(|c| c.name == name).unwrap().build)(&mut s);
    s
}
fn main() {
    let mut gpu = GpuSim::headless().expect("GPU");
    for name in ["Sand and water", "Thermite vs block", "Bunker demolition", "Slug vs plywood"] {
        for on in [false, true] {
            gpu.set_sleeping(on);
            let mut s = scene(name);
            gpu.load(&mut s);
            let until = 1.5;
            let start = Instant::now();
            let mut line = String::new();
            let mut next = 0.25;
            let (mut last_t, mut last_s) = (start.elapsed().as_secs_f64(), gpu.stats.steps);
            while gpu.stats.time < until {
                gpu.run(500, f64::MAX);
                if gpu.stats.time >= next {
                    let now = start.elapsed().as_secs_f64();
                    let cost = (now - last_t) * 1e3 / (gpu.stats.steps - last_s) as f64;
                    let share = gpu.awake_share(&mut s);
                    line += &format!(" {:.0}%/{:.3}ms", share * 100.0, cost);
                    next += 0.25;
                    last_t = start.elapsed().as_secs_f64();
                    last_s = gpu.stats.steps;
                }
            }
            gpu.store(&mut s);
            let y: f64 = s.particles.iter().filter(|p| p.alive).map(|p| p.y).sum::<f64>() / s.alive_count() as f64;
            let e = s.energy_budget();
            println!("{name:<20} sleep {:<5} {:6.1}s | awake/step cost per 0.25 s:{line} | mean y {y:.4} ke {:.3} J heat {:.3} kJ alive {}", on, start.elapsed().as_secs_f64(), e.kinetic, e.heat * 1e-3, s.alive_count());
        }
    }
}
