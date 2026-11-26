//! The GPU solver against the same expectations as the CPU one. The game runs on this solver, so
//! a change to the physics has to keep both sides passing; see scripts/check.sh.

use friction_game::gpu::GpuSim;
use friction_game::materials::*;
use friction_game::scenes::{self, Projectile, fire};
use friction_game::sim::{C_MAX, H, ROW, Sim, T_ROOM};
use std::sync::{Mutex, OnceLock};

/// One device for the whole test run: tests take turns, the GPU is one resource.
fn gpu() -> std::sync::MutexGuard<'static, GpuSim> {
    static GPU: OnceLock<Mutex<GpuSim>> = OnceLock::new();
    GPU.get_or_init(|| Mutex::new(GpuSim::headless().expect("this project needs a GPU")))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

fn lab() -> Sim {
    let mut s = Sim::new();
    s.compaction = false;
    s
}

fn run(gpu: &mut GpuSim, sim: &mut Sim, time: f64) {
    gpu.load(sim);
    let mut guard = 0;
    while gpu.stats.time < time && guard < 4000 {
        gpu.run(200, f64::MAX);
        guard += 1;
    }
    gpu.store(sim);
}

fn mean_x(sim: &Sim, list: &[u32]) -> f64 {
    let alive: Vec<_> = list.iter().map(|&i| sim.particles[i as usize]).filter(|p| p.alive).collect();
    alive.iter().map(|p| p.x).sum::<f64>() / alive.len() as f64
}

fn mean_vx(sim: &Sim, list: &[u32]) -> f64 {
    let alive: Vec<_> = list.iter().map(|&i| sim.particles[i as usize]).filter(|p| p.alive).collect();
    alive.iter().map(|p| p.vx).sum::<f64>() / alive.len() as f64
}

fn pin_ends(sim: &mut Sim, list: &[u32], half: f64, y: f64) {
    let pin: Vec<u32> = list.iter().copied().filter(|&i| (sim.particles[i as usize].y - y).abs() > half).collect();
    sim.anchor(&pin);
}

#[test]
fn gpu_block_rests_on_the_ground() {
    let mut gpu = gpu();
    let mut sim = lab();
    let block = sim.spawn_rect(STEEL, (3.0, 0.21), (0.4, 0.4), 0.0, (0.0, 0.0));
    let bonds = sim.bonds.len();
    run(&mut gpu, &mut sim, 0.15);
    let y = block.iter().map(|&i| sim.particles[i as usize].y).sum::<f64>() / block.len() as f64;
    assert_eq!(sim.bonds.len(), bonds, "a resting block lost bonds");
    assert!((y - 0.205).abs() < 0.03, "centre at {y}");
    assert!(sim.max_speed < 1.0, "still moving at {}", sim.max_speed);
}

#[test]
fn gpu_thick_armor_stops_a_slug_thin_armor_does_not() {
    let mut gpu = gpu();
    let mut shoot = |thick: f64| {
        let mut sim = lab();
        let plate = sim.spawn_rect(ARMOR, (2.0, 1.0), (thick, 1.0), 0.0, (0.0, 0.0));
        pin_ends(&mut sim, &plate, 0.45, 1.0);
        let first = sim.particles.len() as u32;
        fire(&mut sim, Projectile::SteelSlug, (1.5, 1.0), (1.0, 0.0), 700.0);
        let slug: Vec<u32> = (first..sim.particles.len() as u32).collect();
        run(&mut gpu, &mut sim, 0.003);
        mean_x(&sim, &slug)
    };
    let thin = shoot(0.02);
    let thick = shoot(0.2);
    assert!(thin > 2.05, "thin plate stopped it at {thin}");
    assert!(thick < 2.0, "thick plate perforated: {thick}");
}

#[test]
fn gpu_slug_goes_through_plywood() {
    let mut gpu = gpu();
    let mut sim = lab();
    let sheet = sim.spawn_rect(PLYWOOD, (2.0, 1.0), (0.03, 1.0), 0.0, (0.0, 0.0));
    pin_ends(&mut sim, &sheet, 0.45, 1.0);
    let first = sim.particles.len() as u32;
    fire(&mut sim, Projectile::SteelSlug, (1.5, 1.0), (1.0, 0.0), 500.0);
    let slug: Vec<u32> = (first..sim.particles.len() as u32).collect();
    run(&mut gpu, &mut sim, 0.0025);
    let (x, v) = (mean_x(&sim, &slug), mean_vx(&sim, &slug));
    assert!(x > 2.2 && v > 300.0 && v < 499.0, "x {x}, exit speed {v}");
}

#[test]
fn gpu_impact_energy_becomes_heat_and_is_not_created() {
    let mut gpu = gpu();
    for mat in [STEEL, CONCRETE, PLYWOOD, LEAD, BERYLLIUM] {
        let mut sim = lab();
        sim.gravity = 0.0;
        let block = sim.spawn_rect(mat, (3.0, 1.2), (0.8, 1.6), 0.0, (0.0, 0.0));
        fire(&mut sim, Projectile::SteelSlug, (2.2, 1.2), (1.0, 0.0), 1500.0);
        sim.step();
        let ke = sim.kinetic;
        run(&mut gpu, &mut sim, 0.0015);
        let m = &MATERIALS[mat as usize];
        let mut target = 0.0f64;
        let mut hottest = 0.0f64;
        for &i in &block {
            let p = &sim.particles[i as usize];
            target += p.mass * m.cp * (p.temp - T_ROOM).max(0.0);
            hottest = hottest.max(p.temp - T_ROOM);
        }
        let (_, all_heat) = sim.total_energy_counts();
        let total = sim.kinetic + all_heat;
        assert!(target > 0.1 * ke, "{}: {:.1}% of {ke:.0} J heated it", m.name, 100.0 * target / ke);
        assert!(hottest > 50.0, "{}: hottest +{hottest:.0} K", m.name);
        assert!(total < 1.25 * ke, "{}: {ke:.0} J in, {total:.0} J out", m.name);
        assert_eq!(gpu.stats.contact_overflows, 0, "{}: ran out of contact slots", m.name);
    }
}

#[test]
fn gpu_fast_block_cannot_ghost_through_a_plate() {
    let mut gpu = gpu();
    let mut sim = lab();
    let plate = sim.spawn_rect(ARMOR, (3.0, 1.0), (0.15, 1.2), 0.0, (0.0, 0.0));
    pin_ends(&mut sim, &plate, 0.55, 1.0);
    let first = sim.particles.len() as u32;
    fire(&mut sim, Projectile::SteelBlock, (2.4, 1.0), (1.0, 0.0), 2000.0);
    let block: Vec<u32> = (first..sim.particles.len() as u32).collect();
    run(&mut gpu, &mut sim, 0.0007);
    let ghosts = block
        .iter()
        .filter(|&&i| {
            let p = &sim.particles[i as usize];
            p.alive && p.x > 3.1 && p.vx > 1800.0
        })
        .count();
    assert_eq!(ghosts, 0, "{ghosts}/{} particles passed at nearly full speed", block.len());
}

#[test]
fn gpu_shots_do_not_go_through_metres_of_concrete() {
    let mut gpu = gpu();
    for (kind, limit) in [(Projectile::SteelSlug, 0.6), (Projectile::TungstenDart, 1.3)] {
        let mut sim = lab();
        sim.spawn_rect(CONCRETE, (3.2, 1.02), (3.0, 2.0), 0.0, (0.0, 0.0));
        let first = sim.particles.len() as u32;
        fire(&mut sim, kind, (3.2, 2.5), (0.0, -1.0), 2000.0);
        let shot: Vec<u32> = (first..sim.particles.len() as u32).collect();
        run(&mut gpu, &mut sim, 0.005);
        let deepest = shot
            .iter()
            .map(|&i| &sim.particles[i as usize])
            .filter(|p| p.alive)
            .map(|p| p.y)
            .fold(f64::MAX, f64::min);
        assert!(2.02 - deepest < limit, "{kind:?} reached {:.2} m", 2.02 - deepest);
    }
}

#[test]
fn gpu_air_is_there_for_the_first_shot() {
    let mut gpu = gpu();
    let mut sim = lab();
    sim.gravity = 0.0;
    fire(&mut sim, Projectile::SteelBlock, (1.0, 1.8), (1.0, 0.0), 1500.0);
    run(&mut gpu, &mut sim, 0.0005);
    let peak = sim.gas.cells.iter().map(|c| c.pressure()).fold(0.0, f64::max);
    assert!(peak > 5.0 * 101_325.0, "no bow shock: peak {:.1} bar", peak / 1e5);
}

#[test]
fn gpu_structure_at_rest_stays_whole() {
    let mut gpu = gpu();
    let mut sim = lab();
    scenes::frame(&mut sim, CONCRETE);
    let bonds = sim.bonds.len();
    run(&mut gpu, &mut sim, 0.05);
    assert_eq!(sim.bonds.len(), bonds, "bonds broke with nothing touching it");
    assert!(sim.max_temp < T_ROOM + 5.0, "resting bunker heated to {} K", sim.max_temp);
}

#[test]
fn gpu_tnt_detonates_and_breaks_concrete() {
    let mut gpu = gpu();
    let mut sim = lab();
    let wall = sim.spawn_rect(CONCRETE, (3.0, 0.5), (0.2, 1.0), 0.0, (0.0, 0.0));
    sim.spawn_rect(TNT, (2.7, 0.25), (0.25, 0.4), 0.0, (0.0, 0.0));
    let before: Vec<u8> = {
        sim.step();
        wall.iter().map(|&i| sim.particles[i as usize].nbonds).collect()
    };
    sim.trigger(2.7, 0.25, 0.03);
    let t = sim.time;
    run(&mut gpu, &mut sim, t + 0.004);
    let left = sim.particles.iter().filter(|p| p.alive && p.mat == TNT).count();
    assert_eq!(left, 0, "{left} TNT particles did not go off");
    let damaged = wall
        .iter()
        .zip(&before)
        .filter(|&(&i, &b)| {
            let p = &sim.particles[i as usize];
            !p.alive || p.nbonds < b
        })
        .count();
    assert!(damaged > wall.len() / 10, "wall barely damaged: {damaged}/{}", wall.len());
}

#[test]
fn gpu_clamped_block_reads_friction() {
    let mut gpu = gpu();
    for (mat, clamp, tolerance) in [(STEEL, 60e3, 0.35), (RUBBER, 8e3, 0.6)] {
        let mut sim = lab();
        let (ram, plate, _) = scenes::friction_lane(&mut sim, "lane", mat, 1.0, clamp, 3.0);
        gpu.load(&mut sim);
        while gpu.stats.time < 0.05 {
            gpu.run(200, f64::MAX);
        }
        let (mut f, mut n) = (0.0, 0.0);
        while gpu.stats.time < 0.12 {
            gpu.run(200, f64::MAX);
            gpu.store_light(&mut sim);
            f += sim.motors[ram].reaction_avg.0.abs();
            n += sim.motors[plate].reaction_avg.1.abs();
        }
        let mu = f / (2.0 * n);
        let expected = (MATERIALS[mat as usize].mu * MATERIALS[STEEL as usize].mu).sqrt();
        let name = MATERIALS[mat as usize].name;
        assert!(
            (mu - expected).abs() / expected < tolerance,
            "{name}: measured {mu:.3}, expected {expected:.3}"
        );
    }
}

#[test]
fn gpu_tensile_test_reads_real_stiffness_and_strength() {
    let mut gpu = gpu();
    for mat in [STEEL, ALUMINIUM] {
        let m = &MATERIALS[mat as usize];
        let (length, height) = (0.5, 0.1);
        let mut s = lab();
        s.gravity = 0.0;
        s.c_floor = C_MAX;
        let bar = s.spawn_rect(mat, (2.0, 1.0), (length, height), 0.0, (0.0, 0.0));
        let (mut lo, mut hi) = (f64::MAX, f64::MIN);
        for &i in &bar {
            let x = s.particles[i as usize].x;
            lo = lo.min(x);
            hi = hi.max(x);
        }
        let grip = 0.03;
        let left: Vec<u32> = bar.iter().copied().filter(|&i| s.particles[i as usize].x < lo + grip).collect();
        let right: Vec<u32> = bar.iter().copied().filter(|&i| s.particles[i as usize].x > hi - grip).collect();
        let gauge = (hi - grip) - (lo + grip);
        let mut rows: Vec<i64> = bar.iter().map(|&i| (s.particles[i as usize].y / ROW).round() as i64).collect();
        rows.sort();
        rows.dedup();
        let area = rows.len() as f64 * ROW * H;
        s.anchor(&left);
        let yield_strain = m.yield_t / m.young;
        let transit = gauge / (m.young / m.density).sqrt();
        let speed = yield_strain * gauge / (20.0 * transit);
        let motor = s.add_motor(right, (speed, 0.0), 0.0);
        gpu.load(&mut s);
        let mut samples = Vec::new();
        let mut peak = 0.0f64;
        let mut filtered = 0.0f64;
        while gpu.stats.time < 60.0 * transit {
            gpu.run(50, f64::MAX);
            gpu.store_light(&mut s);
            filtered += (s.motors[motor].reaction.0.abs() / area - filtered) * 0.3;
            peak = peak.max(filtered);
            samples.push((gpu.stats.time * speed / gauge, filtered));
        }
        let limit = yield_strain * 0.4;
        let (mut sx, mut sy, mut sxx, mut sxy, mut n) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for &(e, f) in samples.iter().filter(|p| p.0 > limit * 0.2 && p.0 < limit) {
            sx += e;
            sy += f;
            sxx += e * e;
            sxy += e * f;
            n += 1.0;
        }
        let young = (n * sxy - sx * sy) / (n * sxx - sx * sx);
        let e_error = (young - m.young) / m.young;
        let s_error = (peak - m.yield_t) / m.yield_t;
        assert!(e_error.abs() < 0.15, "{}: E off by {:.1}%", m.name, e_error * 100.0);
        assert!(s_error.abs() < 0.1, "{}: strength off by {:.1}%", m.name, s_error * 100.0);
    }
}

#[test]
fn gpu_sand_and_water_settle_without_exploding() {
    let mut gpu = gpu();
    let scene = scenes::SCENES.iter().find(|s| s.name == "Sand and water").unwrap();
    let mut sim = lab();
    (scene.build)(&mut sim);
    let n = sim.alive_count();
    run(&mut gpu, &mut sim, 0.15);
    assert_eq!(sim.alive_count(), n, "matter vanished");
    assert!(sim.max_speed < 10.0, "something flies at {} m/s", sim.max_speed);
    assert!(sim.max_temp < T_ROOM + 40.0, "heated to {} K", sim.max_temp);
}

#[test]
fn gpu_handing_the_world_back_and_forth_changes_nothing_visible() {
    // Every tool use goes CPU -> GPU -> CPU; contact forces must survive, or stacks would jump.
    let mut gpu = gpu();
    let mut sim = lab();
    let lower = sim.spawn_rect(STEEL, (3.0, 0.11), (0.4, 0.2), 0.0, (0.0, 0.0));
    let upper = sim.spawn_rect(STEEL, (3.0, 0.33), (0.4, 0.2), 0.0, (0.0, 0.0));
    run(&mut gpu, &mut sim, 0.25);
    let mean_y = |s: &Sim| upper.iter().map(|&i| s.particles[i as usize].y).sum::<f64>() / upper.len() as f64;
    let before = mean_y(&sim);
    for _ in 0..5 {
        let t = sim.time;
        run(&mut gpu, &mut sim, t + 0.001);
    }
    assert!((before - mean_y(&sim)).abs() < 0.003, "stack moved");
    for &i in lower.iter().chain(upper.iter()) {
        let p = &sim.particles[i as usize];
        assert!(p.vx.hypot(p.vy) < 2.0, "stack particle jumped at {}", p.vx.hypot(p.vy));
    }
}

#[test]
fn gpu_static_block_stays_up_until_hit() {
    let mut gpu = gpu();
    let mut sim = lab();
    let block = sim.spawn_rect(CONCRETE, (3.0, 1.5), (1.2, 1.2), 0.0, (0.0, 0.0));
    sim.anchor(&block);
    run(&mut gpu, &mut sim, 0.01);
    assert!(block.iter().all(|&i| sim.particles[i as usize].group != 0));
    fire(&mut sim, Projectile::SteelSlug, (2.0, 1.5), (1.0, 0.0), 800.0);
    let t = sim.time;
    run(&mut gpu, &mut sim, t + 0.001);
    let loose = block.iter().filter(|&&i| sim.particles[i as usize].group == 0).count();
    assert!(loose > 5, "only {loose} particles knocked loose");
    assert!(loose < block.len() * 3 / 4, "{loose}/{} knocked loose", block.len());
}

#[test]
fn gpu_stalled_frame_does_not_throw_a_shot_across_the_map() {
    let mut gpu = gpu();
    let mut sim = lab();
    sim.gravity = 0.0;
    fire(&mut sim, Projectile::SteelSlug, (0.3, 1.8), (1.0, 0.0), 600.0);
    gpu.load(&mut sim);
    gpu.run(1, f64::MAX);
    // Steps this cheap are what a small scene really costs; the stalls are 100 ms and 500 ms.
    for wall in [1.0 / 60.0, 0.1, 1.0 / 60.0, 0.5, 1.0 / 60.0] {
        let t0 = gpu.stats.time;
        let st = gpu.stats;
        let plan = friction_game::pace::plan_frame(wall, 1.0, st.max_speed, st.free_dt, 0.017, 0.0);
        gpu.run_limited(plan.steps, t0 + plan.goal, plan.max_travel);
        let moved = (gpu.stats.time - t0) * 600.0;
        assert!(moved < 0.34 + 0.01, "moved {moved} m in a {wall} s frame");
        assert!(moved > 0.01, "the shot stopped: {moved} m");
    }
}

#[test]
fn gpu_travel_limit_holds_when_speeds_jump_inside_a_batch() {
    let mut gpu = gpu();
    let mut sim = lab();
    sim.gravity = 0.0;
    fire(&mut sim, Projectile::SteelSlug, (0.3, 1.8), (1.0, 0.0), 600.0);
    let first = sim.particles[0].x;
    gpu.load(&mut sim);
    // A long batch planned as if the world were quiet, as right before a detonation.
    gpu.run_limited(2000, f64::MAX, 0.1);
    gpu.store(&mut sim);
    let moved = sim.particles[0].x - first;
    assert!(moved > 0.05 && moved < 0.11, "moved {moved} m with 0.1 m allowed");
}

#[test]
fn gpu_blast_pushes_thick_plates_as_hard_as_thin_ones() {
    let mut gpu = gpu();
    let mut launch = |plate_t: f64, charge_t: f64| {
        let mut s = lab();
        s.gravity = 0.0;
        let plate = s.spawn_rect(STEEL, (3.0 + plate_t / 2.0, 1.5), (plate_t, 1.2), 0.0, (0.0, 0.0));
        s.spawn_rect(TNT, (3.0 - charge_t / 2.0 - H, 1.5), (charge_t, 1.2), 0.0, (0.0, 0.0));
        s.trigger(3.0 - charge_t, 1.5, 0.04);
        let mid: Vec<u32> = plate.iter().copied().filter(|&i| (s.particles[i as usize].y - 1.5).abs() < 0.2).collect();
        gpu.load(&mut s);
        let mut peak = 0.0f64;
        while gpu.stats.time < 0.0006 {
            gpu.run(50, f64::MAX);
            gpu.store_light(&mut s);
            peak = peak.max(mean_vx(&s, &mid));
        }
        peak
    };
    let (thin, thick) = (launch(0.02, 0.10), launch(0.04, 0.20));
    assert!((thin - thick).abs() < 0.2 * thin, "{thin} m/s against {thick} m/s");
    assert!(thick > 1380.0 * 0.85, "Gurney says 1380 m/s, got {thick}");
}

#[test]
fn gpu_detonation_energy_all_reaches_the_air() {
    // The air used to work out fluxes before neighbours had taken in what particles handed over,
    // so the two sides of a face disagreed and about a third of a charge's energy vanished.
    let mut gpu = gpu();
    let mut s = lab();
    s.gravity = 0.0;
    let tnt = s.spawn_rect(TNT, (3.0, 1.5), (0.1, 1.2), 0.0, (0.0, 0.0));
    let chemical = tnt.len() as f64 * s.particles[tnt[0] as usize].mass * 4.2e6;
    s.trigger(2.95, 1.5, 0.04);
    let before = s.gas.cells.iter().map(|c| c.e).sum::<f64>() * s.gas.cell_volume();
    gpu.load(&mut s);
    while gpu.stats.time < 1e-4 {
        gpu.run(20, f64::MAX);
    }
    gpu.store(&mut s);
    let gained = s.gas.cells.iter().map(|c| c.e).sum::<f64>() * s.gas.cell_volume() - before;
    assert!(gained > 0.85 * chemical && gained < 1.05 * chemical, "{gained} J of {chemical} J");
}

#[test]
fn gpu_editing_the_world_after_a_shot_does_not_crash() {
    // Using any tool hands the world back to the CPU and uploads it again. Once enough particles
    // had died the upload compacted them, and bonds still pointing at dead ones crashed the game.
    let mut gpu = gpu();
    let mut sim = Sim::new();
    (scenes::SCENES[0].build)(&mut sim);
    gpu.load(&mut sim);
    let alive_at_start = sim.alive_count();
    while gpu.stats.time < 0.06 {
        gpu.run(200, f64::MAX);
    }
    gpu.store(&mut sim);
    // What the shot hit, partly gone: bonds still point at the dead.
    let hit = sim.particles.iter().filter(|p| p.alive && p.vx.abs() < 50.0).nth(100).map(|p| (p.x, p.y)).unwrap();
    sim.erase(hit.0, hit.1, 0.2);
    let dead = sim.particles.iter().filter(|p| !p.alive).count();
    assert!(dead * 20 > sim.particles.len().max(400), "only {dead} of {} died, so no compaction", sim.particles.len());
    let alive = sim.alive_count();
    gpu.load(&mut sim);
    assert_eq!(sim.alive_count(), alive, "the upload changed who is alive (started with {alive_at_start})");
    gpu.run(50, f64::MAX);
    gpu.store(&mut sim);
    let n = sim.particles.len() as u32;
    assert!(sim.bonds.iter().all(|b| b.i < n && b.j < n), "a bond points outside the world");
}

#[test]
fn gpu_thermite_burns_up_and_melts_steel() {
    // Only the ignited corner used to burn: cold powder could not pass the reaction on, and 98% of
    // the fuel was still there long after, with the steel at room temperature.
    let mut gpu = gpu();
    let scene = scenes::SCENES.iter().find(|s| s.name == "Thermite vs block").unwrap();
    let mut sim = Sim::new();
    (scene.build)(&mut sim);
    gpu.load(&mut sim);
    let mut melted = 0;
    let mut next = 0.1;
    while gpu.stats.time < 1.6 {
        gpu.run(2000, f64::MAX);
        if gpu.stats.time >= next {
            next += 0.1;
            gpu.store(&mut sim);
            let now = sim.particles.iter().filter(|p| p.alive && p.mat == STEEL && p.temp > MATERIALS[STEEL as usize].melt).count();
            melted = melted.max(now);
        }
    }
    gpu.store(&mut sim);
    let thermite: Vec<_> = sim.particles.iter().filter(|p| p.alive && p.mat == THERMITE).collect();
    let fuel = thermite.iter().map(|p| p.fuel as f64).sum::<f64>() / thermite.len() as f64;
    assert!(fuel < 0.2, "{:.0}% of the fuel is left", fuel * 100.0);
    assert!(melted > 0, "no steel melted, hottest {} K", sim.max_temp);
}

#[test]
fn gpu_kinetic_energy_of_a_very_fast_shot_does_not_wrap_around() {
    // Counted in 32 bits of 0.1 J, this read about -210 MJ.
    let mut gpu = gpu();
    let mut sim = lab();
    sim.gravity = 0.0;
    fire(&mut sim, Projectile::TungstenDart, (0.5, 1.8), (1.0, 0.0), 20000.0);
    let expected: f64 = sim.particles.iter().map(|p| 0.5 * p.mass * (p.vx * p.vx + p.vy * p.vy)).sum();
    assert!(expected > 214e6, "the shot only holds {expected} J, which never overflowed");
    gpu.load(&mut sim);
    gpu.run(5, f64::MAX);
    assert!((gpu.stats.kinetic - expected).abs() < 0.1 * expected, "{} J, expected {expected} J", gpu.stats.kinetic);
}

#[test]
fn gpu_very_fast_shot_wrecks_the_block_instead_of_drilling_a_clean_hole() {
    // A shot that vaporised dropped its kinetic energy and momentum, and the air limit deleted the
    // rest: 99% of a 20 km/s dart vanished and the block never noticed. Budgets must stay bounded
    // too, because dense hot gas can just as easily create energy from nothing.
    let mut gpu = gpu();
    let mut sim = lab();
    sim.gravity = 0.0;
    sim.spawn_rect(STEEL, (3.6, 1.8), (1.6, 2.4), 0.0, (0.0, 0.0));
    let block = sim.particles.len();
    let bonds = sim.bonds.len();
    fire(&mut sim, Projectile::TungstenDart, (2.4, 1.8), (1.0, 0.0), 10000.0);
    let ke0: f64 = sim.particles.iter().map(|p| 0.5 * p.mass * (p.vx * p.vx + p.vy * p.vy)).sum();
    gpu.load(&mut sim);
    while gpu.stats.time < 1.0e-3 {
        gpu.run(100, f64::MAX);
    }
    gpu.store(&mut sim);
    let moved = sim.particles[..block].iter().filter(|p| p.alive && p.vx.hypot(p.vy) > 20.0).count();
    assert!(moved > 2000, "only {moved} particles of the block noticed");
    assert!(sim.bonds.len() < bonds * 97 / 100, "lost too few bonds: {} of {bonds}", sim.bonds.len());
    let in_solids: f64 = sim.particles.iter().filter(|p| p.alive)
        .map(|p| 0.5 * p.mass * (p.vx * p.vx + p.vy * p.vy) + p.mass * MATERIALS[p.mat as usize].cp * (p.temp - T_ROOM) + p.latent)
        .sum();
    assert!(in_solids > 0.25 * ke0 && in_solids < 1.5 * ke0, "solids hold {in_solids} J of {ke0} J");
}

/// Energy that appeared from nowhere, as a share of what was set free, at the worst moment.
/// `kept` at the end shows the other way to be wrong: energy that went missing.
fn energy_watch(gpu: &mut GpuSim, mut s: Sim, until: f64) -> (f64, f64) {
    let e0 = s.energy_budget();
    let freed = |e: &friction_game::sim::EnergyBudget| {
        (e0.kinetic + (e0.chemical - e.chemical).max(0.0) + (e0.potential - e.potential).max(0.0)).max(1e3)
    };
    gpu.load(&mut s);
    let (mut worst, mut last) = (0.0f64, e0);
    let mut next = 0.0;
    while gpu.stats.time < until {
        gpu.run(100, f64::MAX);
        if gpu.stats.time >= next {
            next = gpu.stats.time + until / 40.0;
            gpu.store(&mut s);
            last = s.energy_budget();
            worst = worst.max((last.total() - e0.total()) / freed(&last));
        }
    }
    (worst, (last.total() - e0.total() + freed(&last)) / freed(&last))
}

#[test]
fn gpu_no_scene_makes_energy_from_nothing() {
    let mut gpu = gpu();
    for scene in scenes::SCENES {
        let mut s = Sim::new();
        (scene.build)(&mut s);
        // Machines add energy for real, and neutrons run on the CPU.
        let fissile = s.particles.iter().any(|p| MATERIALS[p.mat as usize].neutron == NeutronRole::Fissile);
        if fissile || !s.motors.is_empty() {
            continue;
        }
        // Long enough for timed charges to go off: Bunker demolition's blows at 0.15 s.
        let (gain, _) = energy_watch(&mut gpu, s, 0.2);
        // They stay within about 3%. Wrecking ball once made 5 kJ on a 3 kJ shot.
        assert!(gain < 0.1, "{}: gained {:.0}% of the energy set free", scene.name, gain * 100.0);
    }
}

#[test]
fn gpu_press_head_stays_on_top_of_what_it_crushes() {
    // Contacts as soft as gelatine, or starting out unloaded under sliding steel, let the head
    // pass right through: it ended up with the blocks standing out above it.
    let mut gpu = gpu();
    for name in ["Hydraulic press", "Soft press"] {
        let scene = scenes::SCENES.iter().find(|s| s.name == name).unwrap();
        let mut s = Sim::new();
        (scene.build)(&mut s);
        gpu.load(&mut s);
        while gpu.stats.time < 0.13 {
            gpu.run(100, f64::MAX);
        }
        gpu.store(&mut s);
        let bottom = s.particles.iter().filter(|p| p.mat == BEDROCK).map(|p| p.y).fold(f64::MAX, f64::min);
        let past = s.particles.iter().filter(|p| p.alive && p.mat != BEDROCK && p.y > bottom + 0.5 * H).count();
        assert_eq!(past, 0, "{name}: particles got into or past the head");
    }
}

#[test]
fn gpu_timed_detonator_goes_off_on_time() {
    let mut gpu = gpu();
    let mut s = Sim::new();
    s.compaction = false;
    s.spawn_rect(TNT, (2.0, 0.2), (0.1, 0.1), 0.0, (0.0, 0.0));
    let n = s.particles.len();
    s.add_timer(friction_game::sim::TimerKind::Detonator, 2.0, 0.2, 0.03, 0.002);
    // As the game does: charges learn their moment ahead of time, and stay in step on the GPU.
    s.fire_timers(0.0025);
    gpu.load(&mut s);
    while gpu.stats.time < 0.0019 {
        gpu.run(5, f64::MAX);
    }
    gpu.store(&mut s);
    assert_eq!(s.particles.iter().filter(|p| p.alive).count(), n, "went off early");
    while gpu.stats.time < 0.0025 {
        gpu.run(5, f64::MAX);
    }
    gpu.store(&mut s);
    assert!(s.particles.iter().filter(|p| p.alive).count() < n, "never went off");
}

#[test]
fn gpu_ball_into_stacked_blocks_makes_no_energy() {
    // Flat contacts between blocks took their load from a gap that shakes with the lattice, and new
    // ones started out loaded: vibrating walls made more heat than the shot brought.
    let mut gpu = gpu();
    let mut s = Sim::new();
    for row in 0..3 {
        for column in 0..2 {
            s.spawn_rect(CONCRETE, (3.3 + column as f64 * 0.212, 0.06 + row as f64 * 0.112), (0.2, 0.1), 0.0, (0.0, 0.0));
        }
    }
    s.spawn_disc(STEEL, (3.0, 0.17), 0.08, (20.0, 0.0), false);
    let shot = s.energy_budget().kinetic;
    // The solids alone: a few cells of air opening up or closing hold tens of joules, either way.
    let solids = |s: &Sim| { let e = s.energy_budget(); e.kinetic + e.potential + e.heat + e.latent };
    let e0 = solids(&s);
    gpu.load(&mut s);
    while gpu.stats.time < 0.03 {
        gpu.run(100, f64::MAX);
    }
    gpu.store(&mut s);
    let gain = solids(&s) - e0;
    assert!(gain < 0.1 * shot, "gained {gain:.0} J on a {shot:.0} J shot");
}

#[test]
fn gpu_impacts_at_any_speed_keep_their_energy_budget() {
    // Each of these once went badly wrong: 99% of a 20 km/s shot vanished, and after that was
    // fixed badly, a 27 MJ shot made 28 GJ. They now stay within about 12%, 20% in steel at 20 km/s.
    let mut gpu = gpu();
    for (mat, name) in [(STEEL, "steel"), (CONCRETE, "concrete")] {
        for v in [1000.0, 3000.0, 5000.0, 7000.0, 10000.0, 20000.0] {
            let mut s = Sim::new();
            s.gravity = 0.0;
            s.spawn_rect(mat, (3.6, 1.8), (1.6, 2.4), 0.0, (0.0, 0.0));
            fire(&mut s, Projectile::TungstenDart, (2.4, 1.8), (1.0, 0.0), v);
            let (gain, kept) = energy_watch(&mut gpu, s, 1.5e-3);
            let limit = if v > 15000.0 { 0.6 } else { 0.2 };
            assert!(gain < limit, "{name} at {v} m/s gained {:.0}%", gain * 100.0);
            assert!(kept > 0.5, "{name} at {v} m/s kept only {:.0}%", kept * 100.0);
        }
    }
}

/// A steel block set down and left to settle, then heat gained over 0.6 s, with or without a push.
fn heat_gained_over_time(gpu: &mut GpuSim, push: f64) -> (f64, f64) {
    let mut sim = lab();
    let block = sim.spawn_rect(STEEL, (0.6, 0.11), (0.3, 0.2), 0.0, (0.0, 0.0));
    let mass: f64 = block.iter().map(|&i| sim.particles[i as usize].mass).sum();
    run(gpu, &mut sim, 0.2);
    let heat = |sim: &Sim| sim.particles.iter().map(|p| p.mass * MATERIALS[p.mat as usize].cp * (p.temp - T_ROOM)).sum::<f64>();
    let before = heat(&sim);
    for &i in &block {
        sim.particles[i as usize].vx = push;
    }
    let until = sim.time + 0.6;
    run(gpu, &mut sim, until);
    (heat(&sim) - before, 0.5 * mass * push * push - sim.kinetic)
}

#[test]
fn gpu_slow_sliding_makes_heat() {
    // Each step warms a sliding particle by far less than an f32 near 293 K can show, and all of
    // it used to round away: the block stopped and stayed cold.
    let mut gpu = gpu();
    let (sliding, lost) = heat_gained_over_time(&mut gpu, 2.0);
    let (resting, _) = heat_gained_over_time(&mut gpu, 0.0);
    let gained = sliding - resting;
    assert!((gained - lost).abs() < 0.25 * lost, "{gained} J of heat from {lost} J of sliding");
}

#[test]
fn gpu_resting_block_barely_warms() {
    // f32 noise keeps it trembling at 2 mm/s, and bond damping turned that into about 4 J of heat
    // in this time, from nothing.
    let mut gpu = gpu();
    let (resting, _) = heat_gained_over_time(&mut gpu, 0.0);
    assert!(resting.abs() < 0.5, "a block at rest gained {resting} J");
}

fn settled_steel(gpu: &mut GpuSim, sim: &mut Sim, until: f64) -> Vec<u32> {
    let block = sim.spawn_rect(STEEL, (4.0, 0.21), (0.4, 0.4), 0.0, (0.0, 0.0));
    gpu.load(sim);
    while gpu.stats.time < until {
        gpu.run(500, f64::MAX);
    }
    block
}

#[test]
fn gpu_sleeping_block_wakes_when_something_slow_hits_it() {
    let mut gpu = gpu();
    let mut sim = Sim::new();
    // Slow enough not to change the stiffness: only its own stirring can wake the block.
    fire(&mut sim, Projectile::SteelBlock, (1.5, 0.11), (1.0, 0.0), 8.0);
    let shot = sim.particles.len();
    let block = settled_steel(&mut gpu, &mut sim, 0.2);
    let asleep = 1.0 - gpu.awake_share(&mut sim);
    let on_block: Vec<u32> = block.iter().copied().filter(|&i| i as usize >= shot).collect();
    assert!(asleep > 0.5, "only {:.0}% asleep before the hit", asleep * 100.0);
    while gpu.stats.time < 0.4 {
        gpu.run(500, f64::MAX);
    }
    gpu.store(&mut sim);
    let moved = mean_x(&sim, &on_block) - 4.0;
    assert!(moved.abs() > 0.002, "the block moved only {moved} m");
}

#[test]
fn gpu_sleeping_block_wakes_in_a_blast() {
    let mut gpu = gpu();
    let mut sim = Sim::new();
    sim.spawn_rect(TNT, (3.4, 0.11), (0.1, 0.2), 0.0, (0.0, 0.0));
    sim.trigger_at(0.2, 3.4, 0.11, 0.03);
    let before = sim.particles.len();
    let block = settled_steel(&mut gpu, &mut sim, 0.19);
    let on_block: Vec<u32> = block.iter().copied().filter(|&i| i as usize >= before).collect();
    assert!(gpu.awake_share(&mut sim) < 0.5, "the block never went to sleep");
    while gpu.stats.time < 0.22 {
        gpu.run(200, f64::MAX);
    }
    gpu.store(&mut sim);
    let speed = mean_vx(&sim, &on_block);
    assert!(speed > 0.5, "the block only reached {speed} m/s");
}

#[test]
fn gpu_sleeping_does_not_change_how_a_scene_turns_out() {
    let mut gpu = gpu();
    let scene = scenes::SCENES.iter().find(|s| s.name == "Thermite vs block").unwrap();
    let mut finish = |sleep: bool| {
        gpu.set_sleeping(sleep);
        let mut s = Sim::new();
        (scene.build)(&mut s);
        gpu.load(&mut s);
        while gpu.stats.time < 0.6 {
            gpu.run(2000, f64::MAX);
        }
        gpu.store(&mut s);
        // The block, not the charge: thermite spatter differs by over a centimetre between
        // identical runs, while the block repeats to a fraction of a millimetre.
        let steel: Vec<f64> = s.particles.iter().filter(|p| p.alive && p.mat == STEEL).map(|p| p.y).collect();
        (steel.iter().sum::<f64>() / steel.len() as f64, s.energy_budget().heat)
    };
    let (awake, sleeping) = (finish(false), finish(true));
    gpu.set_sleeping(true);
    assert!((awake.0 - sleeping.0).abs() < 0.001, "block height {} against {}", awake.0, sleeping.0);
    assert!((awake.1 - sleeping.1).abs() < 0.03 * awake.1, "heat {} against {}", awake.1, sleeping.1);
}

#[test]
fn gpu_soft_material_stops_a_shot_without_making_energy() {
    // A particle full of contact candidates dropped them first come, first served, so a touching
    // pair could be held by one side only and push one way. A 25 kJ shot into gelatine ended at
    // 250 kJ, with everything flying. Rubber did the same.
    let mut gpu = gpu();
    for mat in [GELATINE, MUSCLE, RUBBER] {
        let mut s = Sim::new();
        s.gravity = 0.0;
        s.spawn_rect(mat, (3.6, 1.8), (1.6, 1.2), 0.0, (0.0, 0.0));
        let first = s.particles.len() as u32;
        fire(&mut s, Projectile::SteelSlug, (2.4, 1.8), (1.0, 0.0), 400.0);
        let slug: Vec<u32> = (first..s.particles.len() as u32).collect();
        let e0 = s.energy_budget();
        gpu.load(&mut s);
        while gpu.stats.time < 8e-3 {
            gpu.run(100, f64::MAX);
        }
        gpu.store(&mut s);
        let name = MATERIALS[mat as usize].name;
        let gained = s.energy_budget().total() - e0.total();
        assert!(gained.abs() < 0.2 * e0.kinetic, "{name}: {gained} J out of {} J", e0.kinetic);
        assert!(mean_vx(&s, &slug) < 120.0, "{name}: the slug is still doing {} m/s", mean_vx(&s, &slug));
    }
}

#[test]
fn gpu_bone_stands_up_to_what_gelatine_cannot() {
    let mut gpu = gpu();
    let mut slug_after = |mat: u8| {
        let mut s = Sim::new();
        s.gravity = 0.0;
        s.spawn_rect(mat, (3.6, 1.8), (1.6, 1.2), 0.0, (0.0, 0.0));
        let first = s.particles.len() as u32;
        fire(&mut s, Projectile::SteelSlug, (2.4, 1.8), (1.0, 0.0), 400.0);
        let slug: Vec<u32> = (first..s.particles.len() as u32).collect();
        gpu.load(&mut s);
        while gpu.stats.time < 3e-3 {
            gpu.run(100, f64::MAX);
        }
        gpu.store(&mut s);
        mean_x(&s, &slug)
    };
    let (gel, bone) = (slug_after(GELATINE), slug_after(BONE));
    assert!(gel > 3.2, "gelatine stopped it at {gel}");
    assert!(bone < 2.85, "bone let it reach {bone}");
}

#[test]
fn gpu_new_soft_blocks_stand_on_their_own() {
    let mut gpu = gpu();
    for mat in [GELATINE, MUSCLE, BONE] {
        let mut s = Sim::new();
        let block = s.spawn_rect(mat, (3.0, 0.26), (0.5, 0.5), 0.0, (0.0, 0.0));
        let bonds = s.bonds.len();
        run(&mut gpu, &mut s, 0.3);
        let top = block.iter().map(|&i| s.particles[i as usize].y).fold(0.0, f64::max);
        let name = MATERIALS[mat as usize].name;
        assert_eq!(s.bonds.len(), bonds, "{name} tore under its own weight");
        assert!(top > 0.45, "{name} slumped to {top} m");
    }
}

#[test]
fn gpu_no_material_tears_itself_apart_when_left_alone() {
    // Damping too strong for the time step lets rounding noise grow. On the CPU there is hardly any
    // noise to start it, so only the GPU showed it: floating tin reached 496 K with nothing touching it.
    let mut gpu = gpu();
    for (index, m) in MATERIALS.iter().enumerate() {
        if !m.bonded || m.detonation.is_some() || m.neutron == NeutronRole::Fissile || index as u8 == BEDROCK {
            continue;
        }
        let mut s = Sim::new();
        s.gravity = 0.0;
        s.spawn_rect(index as u8, (2.0, 1.5), (0.3, 0.3), 0.0, (0.0, 0.0));
        let (bonds, start) = (s.bonds.len(), s.particles[0].temp);
        run(&mut gpu, &mut s, 0.1);
        let hottest = s.particles.iter().map(|p| p.temp).fold(0.0, f64::max);
        assert_eq!(s.bonds.len(), bonds, "{} lost bonds", m.name);
        assert!(hottest - start < 1.0, "{} warmed to {hottest} K", m.name);
    }
}

#[test]
fn gpu_air_pays_for_the_heat_it_gives() {
    // A step's heat exchange is far below the hand-over's unit, and cut off to nothing the particle
    // got the heat for free: a line of dominoes with 4 J of motion in it made 5 kJ of heat.
    let mut gpu = gpu();
    let scene = scenes::SCENES.iter().find(|s| s.name == "Domino run").unwrap();
    let mut s = Sim::new();
    (scene.build)(&mut s);
    let e0 = s.energy_budget();
    run(&mut gpu, &mut s, 0.5);
    let gained = s.energy_budget().total() - e0.total();
    assert!(gained < 300.0, "the dominoes gained {gained} J");
}

#[test]
fn gpu_new_casing_materials_are_ordinary_solids() {
    // Gold, polystyrene foam and the interstage shield have no special behaviour on the GPU, where
    // there are no X-rays: they should just sit there as ordinary bonded solids, losing no bonds
    // and making no energy from nothing.
    let mut gpu = gpu();
    for mat in [GOLD, FOAM, INTERSTAGE] {
        let mut s = Sim::new();
        let block = s.spawn_rect(mat, (3.0, 0.4), (0.4, 0.3), 0.0, (0.0, 0.0));
        let (bonds, e0) = (s.bonds.len(), s.energy_budget());
        run(&mut gpu, &mut s, 0.2);
        let alive = block.iter().filter(|&&i| s.particles[i as usize].alive).count();
        let e1 = s.energy_budget();
        assert!(alive > block.len() * 9 / 10, "{} fell apart at rest", MATERIALS[mat as usize].name);
        assert_eq!(s.bonds.len(), bonds, "{} lost bonds", MATERIALS[mat as usize].name);
        assert!(e1.total() < e0.total() + 1e3, "{} made energy from nothing", MATERIALS[mat as usize].name);
    }
}

/// Everything about the particles and the air, bit for bit, after the solver's own numbers.
fn fingerprint(sim: &Sim) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut add = |bits: u64| hash = (hash ^ bits).wrapping_mul(0x0100_0000_01b3);
    for p in &sim.particles {
        for v in [p.x, p.y, p.vx, p.vy, p.temp] {
            add(v.to_bits());
        }
        add(p.alive as u64);
    }
    for c in &sim.gas.cells {
        add(c.e.to_bits());
    }
    add(sim.time.to_bits());
    hash
}

/// A scene run to `steps` steps, with batches as the game plans them from these frame lengths.
fn run_in_frames(gpu: &mut GpuSim, build: fn(&mut Sim), steps: u64, walls: &[f64], step_ms: f64) -> (u64, u64) {
    use friction_game::pace::{left_over, plan_frame};
    let mut sim = lab();
    build(&mut sim);
    gpu.load(&mut sim);
    let (mut owed, mut frame, mut before) = (0.0, 0, 0u64);
    let mut guard = 0;
    while before + gpu.stats.steps < steps && guard < 200_000 {
        guard += 1;
        sim.time = gpu.stats.time;
        if sim.handover_due() {
            before += gpu.stats.steps;
            gpu.store(&mut sim);
            sim.fire_handover_timers();
            gpu.load(&mut sim);
        }
        let wall = walls[frame % walls.len()];
        frame += 1;
        let st = gpu.stats;
        let plan = plan_frame(wall, 1.0, st.max_speed, st.free_dt, step_ms, owed);
        let wanted = plan.steps.min((steps - before - st.steps) as u32);
        let until = sim.next_handover(st.time + plan.goal);
        gpu.run_limited(wanted, until, plan.max_travel);
        owed = left_over(plan.goal, gpu.stats.time - st.time);
    }
    assert!(guard < 200_000, "the run stopped moving");
    gpu.store(&mut sim);
    (fingerprint(&sim), before + gpu.stats.steps)
}

#[test]
fn gpu_frame_times_do_not_change_the_world() {
    let mut gpu = gpu();
    let scene = |s: &mut Sim| {
        s.spawn_rect(TNT, (3.0, 1.0), (0.2, 0.2), 0.0, (0.0, 0.0));
        s.spawn_rect(CONCRETE, (3.3, 1.0), (0.2, 0.6), 0.0, (0.0, 0.0));
        fire(s, Projectile::SteelSlug, (2.4, 1.0), (1.0, 0.0), 800.0);
        s.add_timer(friction_game::sim::TimerKind::Detonator, 3.0, 1.0, 0.05, 2e-3);
    };
    let steady = run_in_frames(&mut gpu, scene, 3000, &[1.0 / 60.0], 0.05);
    for (walls, cost) in [
        (&[1.0 / 144.0][..], 0.05),
        (&[1.0 / 60.0, 0.1, 0.002, 0.5, 1.0 / 30.0][..], 0.05),
        (&[1.0 / 60.0][..], 2.0),
        (&[0.001][..], 0.5),
    ] {
        let other = run_in_frames(&mut gpu, scene, 3000, walls, cost);
        assert_eq!(steady, other, "frames {walls:?} at {cost} ms a step");
    }
}

#[test]
fn gpu_every_scene_runs_the_same_whatever_the_frames() {
    let mut gpu = gpu();
    for scene in friction_game::scenes::SCENES {
        let mut probe = lab();
        (scene.build)(&mut probe);
        if probe.particles.iter().any(|p| p.alive && MATERIALS[p.mat as usize].neutron == NeutronRole::Fissile) {
            continue; // The game runs these on the CPU.
        }
        let steady = run_in_frames(&mut gpu, scene.build, 2000, &[1.0 / 60.0], 0.05);
        let uneven = run_in_frames(&mut gpu, scene.build, 2000, &[0.1, 0.003, 1.0 / 30.0], 0.4);
        assert_eq!(steady, uneven, "{}", scene.name);
    }
}

#[test]
fn gpu_timer_goes_off_at_the_same_step_whatever_the_frames() {
    let mut gpu = gpu();
    let fired_at = |gpu: &mut GpuSim, walls: &[f64]| {
        let mut s = lab();
        s.gravity = 0.0;
        s.spawn_rect(STEEL, (3.0, 1.0), (0.1, 0.1), 0.0, (0.0, 0.0));
        s.add_timer(friction_game::sim::TimerKind::Detonator, 3.0, 1.0, 0.03, 0.004);
        gpu.load(&mut s);
        for frame in 0.. {
            let t = gpu.stats.time;
            let goal = walls[frame % walls.len()];
            let until = s.next_handover(t + goal);
            gpu.run(4000, until);
            s.time = gpu.stats.time;
            if s.handover_due() {
                return (gpu.stats.steps, gpu.stats.time);
            }
        }
        unreachable!()
    };
    let steady = fired_at(&mut gpu, &[0.001]);
    let uneven = fired_at(&mut gpu, &[0.0002, 0.0009, 1e-5, 0.1]);
    assert_eq!(steady, uneven);
    assert!((steady.1 - 0.003).abs() < 1e-4, "stopped at {} s", steady.1);
}

#[test]
fn gpu_previous_world_does_not_change_the_next() {
    let mut gpu = gpu();
    let scene = |s: &mut Sim| {
        s.spawn_rect(TNT, (3.0, 1.0), (0.2, 0.2), 0.0, (0.0, 0.0));
        s.add_timer(friction_game::sim::TimerKind::Detonator, 3.0, 1.0, 0.05, 2e-3);
    };
    let fresh = run_in_frames(&mut gpu, scene, 2000, &[1.0 / 60.0], 0.05);
    let shot = |s: &mut Sim| fire(s, Projectile::TungstenDart, (2.0, 1.0), (1.0, 0.0), 1500.0);
    run_in_frames(&mut gpu, shot, 1300, &[0.1], 0.5);
    let after = run_in_frames(&mut gpu, scene, 2000, &[1.0 / 60.0], 0.05);
    assert_eq!(fresh, after);
}

#[test]
fn gpu_slow_motion_moves_on_every_frame() {
    let mut gpu = gpu();
    let mut sim = lab();
    sim.gravity = 0.0;
    fire(&mut sim, Projectile::SteelSlug, (2.0, 1.0), (1.0, 0.0), 600.0);
    let cap = friction_game::pace::step_cap(1e-7);
    gpu.set_step_cap(cap);
    gpu.load(&mut sim);
    gpu.run(50, f64::MAX);
    let st = gpu.stats;
    gpu.set_step_cap(f64::MAX);
    assert!(st.dt <= cap * 1.0001, "{} s steps with {cap} s allowed", st.dt);
    assert!(st.free_dt > 10.0 * cap, "the cap did nothing here: free step {} s", st.free_dt);
}

/// A 30 cm steel trough of fuel, lit for its first 3 cm. Returns the fuel.
fn fuel_trough(sim: &mut Sim) -> Vec<u32> {
    sim.spawn_shape(STEEL, (3.0, 0.06), (0.17, 0.06), 0.0, (0.0, 0.0), 0, false, &|x, y| {
        y <= -0.04 || x.abs() >= 0.15
    });
    let fuel = sim.spawn_rect(FUEL, (3.0, 0.055), (0.28, 0.05), 0.0, (0.0, 0.0));
    for &i in &fuel {
        let p = &mut sim.particles[i as usize];
        if p.x < 2.88 {
            p.temp = 600.0;
            p.burning = true;
        }
    }
    fuel
}

#[test]
fn gpu_fuel_fire_spreads_across_a_pool() {
    let mut gpu = gpu();
    let mut sim = lab();
    let fuel = fuel_trough(&mut sim);
    run(&mut gpu, &mut sim, 0.25);
    let all = fuel.iter().map(|&i| sim.particles[i as usize]).filter(|p| !p.alive || p.burning).count();
    assert!(all > fuel.len() * 9 / 10, "only {all} of {} fuel particles caught", fuel.len());
}

#[test]
fn gpu_burning_fuel_lasts_until_it_has_burnt() {
    let mut gpu = gpu();
    let mut sim = lab();
    let fuel = sim.spawn_rect(FUEL, (3.0, 0.03), (0.06, 0.04), 0.0, (0.0, 0.0));
    for &i in &fuel {
        sim.particles[i as usize].temp = 600.0;
        sim.particles[i as usize].burning = true;
    }
    run(&mut gpu, &mut sim, 0.3);
    let lasting = fuel.iter().filter(|&&i| sim.particles[i as usize].alive).count();
    assert!(lasting > fuel.len() / 2, "only {lasting} of {} still burning after 0.3 s", fuel.len());
    run(&mut gpu, &mut sim, 0.8);
    assert!(fuel.iter().all(|&i| !sim.particles[i as usize].alive), "fuel left after 0.8 s");
}

#[test]
fn gpu_burning_fuel_pushes_a_rocket() {
    let mut gpu = gpu();
    let mut sim = lab();
    sim.gravity = 0.0;
    let tube = sim.spawn_shape(STEEL, (3.0, 2.0), (0.3, 0.08), 0.0, (0.0, 0.0), 0, false, &|x, y| {
        y.abs() >= 0.04 || x <= -0.26
    });
    let fuel = sim.spawn_rect(FUEL, (2.96, 2.0), (0.43, 0.055), 0.0, (0.0, 0.0));
    for &i in &fuel {
        let p = &mut sim.particles[i as usize];
        if p.x > 3.14 {
            p.temp = 600.0;
            p.burning = true;
        }
    }
    run(&mut gpu, &mut sim, 0.1);
    let vx = mean_vx(&sim, &tube);
    assert!(vx < -1.0, "tube at {vx:.2} m/s");
}

#[test]
fn gpu_every_projectile_leaves_the_muzzle_whole() {
    let mut gpu = gpu();
    for kind in Projectile::ALL {
        let mut sim = lab();
        let first = sim.particles.len() as u32;
        fire(&mut sim, kind, (3.0, 3.0), (1.0, 0.0), 300.0);
        let shot: Vec<u32> = (first..sim.particles.len() as u32).collect();
        assert!(!shot.is_empty(), "{kind:?} spawned nothing");
        run(&mut gpu, &mut sim, 0.004);
        assert!(shot.iter().all(|&i| sim.particles[i as usize].alive), "{kind:?} lost particles");
        let vx = mean_vx(&sim, &shot);
        assert!((vx - 300.0).abs() < 30.0, "{kind:?} at {vx:.0} m/s");
        let x = mean_x(&sim, &shot);
        let y = shot.iter().map(|&i| sim.particles[i as usize].y).sum::<f64>() / shot.len() as f64;
        let spread = shot.iter().map(|&i| {
            let p = &sim.particles[i as usize];
            (p.x - x).hypot(p.y - y)
        });
        let spread = spread.fold(0.0, f64::max);
        assert!(spread < 0.3, "{kind:?} came apart: {spread:.2} m across");
    }
}

#[test]
fn gpu_grenade_waits_for_its_fuse() {
    let mut gpu = gpu();
    let mut sim = lab();
    fire(&mut sim, Projectile::Grenade, (3.0, 0.06), (1.0, 0.0), 0.0);
    let charge: Vec<u32> = (0..sim.particles.len() as u32).filter(|&i| sim.particles[i as usize].mat == TNT).collect();
    run(&mut gpu, &mut sim, 0.1);
    assert!(charge.iter().all(|&i| sim.particles[i as usize].alive), "went off at once");
    run(&mut gpu, &mut sim, 0.4);
    assert!(charge.iter().all(|&i| !sim.particles[i as usize].alive), "the fuse did not set it off");
}
