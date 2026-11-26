//! Where the energy of every scene and every kind of impact goes, on the GPU solver.
//! "gain" is how much energy appeared from nowhere, as a share of what was set free.
use friction_game::gpu::GpuSim;
use friction_game::materials::*;
use friction_game::materials::NeutronRole;
use friction_game::scenes::{Projectile, SCENES, fire};
use friction_game::sim::Sim;

fn watch(gpu: &mut GpuSim, name: &str, mut s: Sim, until: f64) {
    let e0 = s.energy_budget();
    let motors = !s.motors.is_empty();
    gpu.load(&mut s);
    let (mut peak_gain, mut freed_at_peak, mut last) = (0.0f64, 1.0f64, e0);
    let mut next = 0.0;
    while gpu.stats.time < until {
        gpu.run(100, f64::MAX);
        if gpu.stats.time >= next {
            next = gpu.stats.time + until / 40.0;
            gpu.store(&mut s);
            last = s.energy_budget();
            let freed = (e0.kinetic + (e0.chemical - last.chemical).max(0.0) + (e0.potential - last.potential).max(0.0)).max(1e3);
            let gain = last.total() - e0.total();
            if gain / freed > peak_gain / freed_at_peak {
                peak_gain = gain;
                freed_at_peak = freed;
            }
        }
    }
    let freed = (e0.kinetic + (e0.chemical - last.chemical).max(0.0) + (e0.potential - last.potential).max(0.0)).max(1e3);
    println!(
        "{name:<26} freed {:>9.3} MJ | gain peak {:>+7.1}% | at end: kept {:>6.1}% | ke {:>8.3} heat {:>8.3} latent {:>8.3} gas {:>8.3}{}",
        freed * 1e-6,
        peak_gain / freed_at_peak * 100.0,
        (last.total() - e0.total() + freed) / freed * 100.0,
        last.kinetic * 1e-6,
        last.heat * 1e-6,
        last.latent * 1e-6,
        last.gas * 1e-6,
        if motors { "  (machines add energy)" } else { "" },
    );
}

fn main() {
    let mut gpu = GpuSim::headless().expect("GPU");
    println!("--- Scenes, first 200 ms");
    for scene in SCENES {
        let mut s = Sim::new();
        (scene.build)(&mut s);
        if s.particles.iter().any(|p| MATERIALS[p.mat as usize].neutron == NeutronRole::Fissile) {
            println!("{:<26} on the CPU: neutrons", scene.name);
            continue;
        }
        watch(&mut gpu, scene.name, s, 0.2);
    }
    println!("--- Dart into a block, 1.5 ms");
    for (mat, name) in [(STEEL, "steel"), (CONCRETE, "concrete")] {
        for v in [1000.0, 3000.0, 5000.0, 7000.0, 10000.0, 20000.0] {
            let mut s = Sim::new();
            s.gravity = 0.0;
            s.spawn_rect(mat, (3.6, 1.8), (1.6, 2.4), 0.0, (0.0, 0.0));
            fire(&mut s, Projectile::TungstenDart, (2.4, 1.8), (1.0, 0.0), v);
            watch(&mut gpu, &format!("{name} {:.0} km/s", v * 1e-3), s, 1.5e-3);
        }
    }
    println!("--- Explosives in the open, 1.5 ms");
    let mut s = Sim::new();
    s.gravity = 0.0;
    s.spawn_rect(TNT, (3.2, 1.8), (0.3, 0.3), 0.0, (0.0, 0.0));
    s.trigger(3.2, 1.8, 0.04);
    watch(&mut gpu, "TNT block", s, 1.5e-3);
    let mut s = Sim::new();
    s.gravity = 0.0;
    s.spawn_rect(CONCRETE, (4.2, 1.8), (1.0, 2.0), 0.0, (0.0, 0.0));
    fire(&mut s, Projectile::HeShell, (3.0, 1.8), (1.0, 0.0), 800.0);
    watch(&mut gpu, "HE shell into concrete", s, 3e-3);
}
