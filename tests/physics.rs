//! Does the physics do what the real thing does? Each test states a real-world expectation.
//!
//! Most of these exist because the bug really happened. Keep them when changing the solver:
//! `scripts/check.sh` runs them together with the lab comparison in examples/validate.rs.

use friction_game::materials::*;
use friction_game::neutron::Neutrons;
use friction_game::save;
use friction_game::scenes::{self, Projectile, fire};
use friction_game::sim::{Sim, T_ROOM};

fn new_sim() -> Sim {
    let mut sim = Sim::new();
    // The tests keep particle indices across steps.
    sim.compaction = false;
    sim
}

fn run_until(sim: &mut Sim, time: f64, max_steps: u64) {
    let start = sim.steps;
    while sim.time < time && sim.steps - start < max_steps {
        sim.step();
    }
}

/// Mean x velocity and position of the particles in a list.
fn mean(sim: &Sim, list: &[u32]) -> (f64, f64, f64) {
    let (mut x, mut y, mut vx, mut n) = (0.0, 0.0, 0.0, 0.0);
    for &i in list {
        let p = &sim.particles[i as usize];
        if p.alive {
            x += p.x;
            y += p.y;
            vx += p.vx;
            n += 1.0;
        }
    }
    (x / n, y / n, vx / n)
}

fn pin_ends(sim: &mut Sim, list: &[u32], half: f64, y: f64) {
    let pinned: Vec<u32> = list
        .iter()
        .copied()
        .filter(|&p| (sim.particles[p as usize].y - y).abs() > half)
        .collect();
    sim.anchor(&pinned);
}

#[test]
fn block_rests_on_ground_without_blowing_up() {
    let mut sim = new_sim();
    let block = sim.spawn_rect(STEEL, (3.0, 0.21), (0.4, 0.4), 0.0, (0.0, 0.0));
    run_until(&mut sim, 0.5, 40_000);
    let (_, y, _) = mean(&sim, &block);
    assert!(sim.broken_bonds == 0);
    let alive_bonds = sim.bonds.iter().filter(|b| b.alive).count();
    assert_eq!(alive_bonds, sim.bonds.len(), "a resting block lost bonds");
    assert!((y - 0.205).abs() < 0.03, "block centre at {y}");
    assert!(sim.max_speed < 1.0, "still moving at {}", sim.max_speed);
}

#[test]
fn stack_does_not_pop_when_a_bullet_stiffens_the_world() {
    let mut sim = new_sim();
    let lower = sim.spawn_rect(STEEL, (5.0, 0.11), (0.4, 0.2), 0.0, (0.0, 0.0));
    let upper = sim.spawn_rect(STEEL, (5.0, 0.33), (0.4, 0.2), 0.0, (0.0, 0.0));
    run_until(&mut sim, 0.3, 30_000);
    let before = mean(&sim, &upper).1;
    // A far-away bullet forces c_eff up to the real value.
    fire(&mut sim, Projectile::SteelSlug, (0.5, 2.5), (1.0, 0.0), 800.0);
    for _ in 0..2000 {
        sim.step();
    }
    let after = mean(&sim, &upper).1;
    assert!(sim.c_eff > 5000.0, "c_eff {}", sim.c_eff);
    for &i in lower.iter().chain(upper.iter()) {
        let p = &sim.particles[i as usize];
        assert!(p.vx.hypot(p.vy) < 2.0, "stack particle jumped at {}", p.vx.hypot(p.vy));
    }
    assert!((before - after).abs() < 0.005, "stack moved {before} -> {after}");
}

/// Launch a block over a flat ground and measure the deceleration: a = mu * g.
fn sliding_deceleration(mat: u8) -> f64 {
    let mut sim = new_sim();
    sim.gravity = 9.81;
    let block = sim.spawn_rect(mat, (0.6, 0.11), (0.3, 0.2), 0.0, (0.0, 0.0));
    run_until(&mut sim, 0.1, 20_000);
    for &i in &block {
        sim.particles[i as usize].vx = 3.0;
    }
    let t0 = sim.time;
    run_until(&mut sim, t0 + 0.1, 40_000);
    let v = mean(&sim, &block).2;
    (3.0 - v) / (sim.time - t0)
}

#[test]
fn sliding_friction_follows_coulomb() {
    // Ground contact mu = sqrt(mu_material * 0.7).
    let steel = sliding_deceleration(STEEL);
    let expected = (0.5f64 * 0.7).sqrt() * 9.81;
    assert!(
        (steel - expected).abs() / expected < 0.25,
        "steel decel {steel}, expected {expected}"
    );
    let ice = sliding_deceleration(ICE);
    assert!(ice < steel * 0.5, "ice {ice} should slide much further than steel {steel}");
}

#[test]
fn friction_heats_the_sliding_surface() {
    let mut sim = new_sim();
    let block = sim.spawn_rect(STEEL, (0.6, 0.11), (0.3, 0.2), 0.0, (0.0, 0.0));
    run_until(&mut sim, 0.05, 5_000);
    for &i in &block {
        sim.particles[i as usize].vx = 25.0;
    }
    run_until(&mut sim, 0.2, 40_000);
    let bottom = block
        .iter()
        .map(|&i| sim.particles[i as usize].temp)
        .fold(0.0f64, f64::max);
    assert!(bottom > T_ROOM + 0.5, "sliding contact stayed at {bottom} K");
}

#[test]
fn block_on_block_slides_smoothly() {
    // Lattice bumps must not lock two flat faces together.
    let mut sim = new_sim();
    let base = sim.spawn_rect(STEEL, (3.0, 0.11), (5.0, 0.2), 0.0, (0.0, 0.0));
    sim.anchor(&base);
    let top = sim.spawn_rect(STEEL, (1.0, 0.33), (0.3, 0.2), 0.0, (0.0, 0.0));
    run_until(&mut sim, 0.3, 20_000);
    for &i in &top {
        sim.particles[i as usize].vx = 3.0;
    }
    let t0 = sim.time;
    run_until(&mut sim, t0 + 0.3, 40_000);
    let v = mean(&sim, &top).2;
    let decel = (3.0 - v) / (sim.time - t0);
    let expected = 0.5 * 9.81;
    assert!(
        (decel - expected).abs() / expected < 0.5,
        "block-on-block decel {decel}, expected about {expected}"
    );
}

#[test]
fn slug_goes_through_plywood_and_loses_speed() {
    let mut sim = new_sim();
    let sheet = sim.spawn_rect(PLYWOOD, (2.0, 1.0), (0.03, 1.0), 0.0, (0.0, 0.0));
    pin_ends(&mut sim, &sheet, 0.45, 1.0);
    sim.step();
    let bonds_before: Vec<u8> = sheet.iter().map(|&i| sim.particles[i as usize].nbonds).collect();
    let before = sim.particles.len();
    fire(&mut sim, Projectile::SteelSlug, (1.5, 1.0), (1.0, 0.0), 500.0);
    let slug: Vec<u32> = (before as u32..sim.particles.len() as u32).collect();
    run_until(&mut sim, 0.0025, 200_000);
    let (x, _, v) = mean(&sim, &slug);
    assert!(x > 2.2, "slug did not perforate: x = {x}");
    assert!(v > 300.0 && v < 499.0, "exit velocity {v}");
    let damaged = sheet
        .iter()
        .zip(&bonds_before)
        .filter(|&(&i, &b)| {
            let p = &sim.particles[i as usize];
            !p.alive || p.nbonds < b
        })
        .count();
    assert!(damaged > 10, "plywood barely damaged: {damaged}");
    // The hole is local: most of the sheet survives.
    assert!(damaged < sheet.len() / 3, "whole sheet shattered: {damaged}/{}", sheet.len());
}

#[test]
fn thick_armor_stops_a_slug_thin_armor_does_not() {
    let shoot = |thickness: f64| {
        let mut sim = new_sim();
        let plate = sim.spawn_rect(ARMOR, (2.0, 1.0), (thickness, 1.0), 0.0, (0.0, 0.0));
        pin_ends(&mut sim, &plate, 0.45, 1.0);
        let before = sim.particles.len();
        fire(&mut sim, Projectile::SteelSlug, (1.5, 1.0), (1.0, 0.0), 700.0);
        let slug: Vec<u32> = (before as u32..sim.particles.len() as u32).collect();
        run_until(&mut sim, 0.003, 300_000);
        let (x, _, v) = mean(&sim, &slug);
        (x, v)
    };
    let (x_thin, v_thin) = shoot(0.02);
    let (x_thick, v_thick) = shoot(0.20);
    assert!(x_thin > 2.05 && v_thin > 50.0, "thin plate: x {x_thin} v {v_thin}");
    assert!(x_thick < 2.0, "thick plate perforated: x {x_thick} v {v_thick}");
}

#[test]
fn penetration_heats_the_impact_zone() {
    let mut sim = new_sim();
    let plate = sim.spawn_rect(STEEL, (2.0, 1.0), (0.1, 1.0), 0.0, (0.0, 0.0));
    pin_ends(&mut sim, &plate, 0.45, 1.0);
    fire(&mut sim, Projectile::SteelSlug, (1.5, 1.0), (1.0, 0.0), 700.0);
    let mut hottest = 0.0f64;
    while sim.time < 0.002 && sim.steps < 100_000 {
        sim.step();
        hottest = hottest.max(sim.max_temp);
    }
    assert!(hottest > 500.0, "impact only reached {hottest} K");
}

#[test]
fn tnt_blast_breaks_concrete_and_shocks_air() {
    let mut sim = new_sim();
    let wall = sim.spawn_rect(CONCRETE, (3.0, 0.5), (0.2, 1.0), 0.0, (0.0, 0.0));
    let charge = sim.spawn_rect(TNT, (2.7, 0.25), (0.25, 0.4), 0.0, (0.0, 0.0));
    sim.trigger(2.7, 0.25, 0.03);
    assert!(!charge.is_empty());
    let mut p_max = 0.0f64;
    run_until(&mut sim, 0.0003, 5_000);
    for c in &sim.gas.cells {
        p_max = p_max.max(c.pressure());
    }
    assert!(p_max > 1e6, "peak pressure only {p_max} Pa");
    run_until(&mut sim, 0.004, 60_000);
    let tnt_left = sim
        .particles
        .iter()
        .filter(|p| p.alive && p.mat == TNT)
        .count();
    assert_eq!(tnt_left, 0, "TNT did not fully detonate");
    let damaged = wall
        .iter()
        .filter(|&&i| {
            let p = &sim.particles[i as usize];
            !p.alive || p.nbonds < 6
        })
        .count();
    assert!(damaged > wall.len() / 10, "wall barely damaged: {damaged}/{}", wall.len());
}

#[test]
fn hot_wood_burns_and_cold_wood_does_not() {
    let mut sim = new_sim();
    let cold = sim.spawn_rect(PLYWOOD, (1.0, 0.2), (0.3, 0.3), 0.0, (0.0, 0.0));
    let hot = sim.spawn_rect(PLYWOOD, (5.0, 0.2), (0.3, 0.3), 0.0, (0.0, 0.0));
    for &i in &hot {
        sim.particles[i as usize].temp = 800.0;
    }
    run_until(&mut sim, 0.4, 30_000);
    assert!(hot.iter().any(|&i| sim.particles[i as usize].burning));
    assert!(!cold.iter().any(|&i| sim.particles[i as usize].burning));
    assert!(sim.gas.awake, "fire should have stirred up the air");
}

fn k_of_disc(radius: f64) -> f64 {
    let mut sim = new_sim();
    sim.spawn_disc(URANIUM, (3.0, 1.0), radius, (0.0, 0.0), false);
    let mut total = 0.0;
    let mut n = Neutrons::new();
    n.rebuild_fissile_list(&sim.particles);
    for _ in 0..40 {
        n.step(&sim.particles, &sim.gas, 1e-3);
        total += n.k_eff;
    }
    // Skip estimator smoothing bias by averaging over repeats.
    let _ = &mut sim;
    total / 40.0
}

#[test]
fn criticality_depends_on_geometry() {
    let small = k_of_disc(0.08);
    let big = k_of_disc(0.30);
    assert!(small < 0.95, "small disc k = {small}");
    assert!(big > 1.05, "big disc k = {big}");
}

#[test]
fn absorber_kills_the_chain_reaction() {
    let measure = |with_boron: bool| {
        let mut sim = new_sim();
        if with_boron {
            sim.spawn_shape(
                BORON,
                (3.0, 1.0),
                (0.03, 0.3),
                0.0,
                (0.0, 0.0),
                0,
                false,
                &|_, _| true,
            );
        }
        sim.spawn_disc(URANIUM, (3.0, 1.0), 0.20, (0.0, 0.0), false);
        let mut n = Neutrons::new();
        n.rebuild_fissile_list(&sim.particles);
        let mut t = 0.0;
        for _ in 0..40 {
            n.step(&sim.particles, &sim.gas, 1e-3);
            t += n.k_eff;
        }
        t / 40.0
    };
    let free = measure(false);
    let rodded = measure(true);
    assert!(rodded < free * 0.9, "free {free}, with rod {rodded}");
}


#[test]
fn impacts_do_not_create_energy() {
    for (mat, thickness, speed) in [(ARMOR, 0.2, 700.0), (ARMOR, 0.02, 700.0), (PLYWOOD, 0.03, 500.0)] {
        let mut sim = new_sim();
        sim.gravity = 0.0;
        let plate = sim.spawn_rect(mat, (2.0, 1.0), (thickness, 1.0), 0.0, (0.0, 0.0));
        pin_ends(&mut sim, &plate, 0.45, 1.0);
        fire(&mut sim, Projectile::SteelSlug, (1.5, 1.0), (1.0, 0.0), speed);
        sim.step();
        let start = sim.total_energy_counts().0;
        let mut worst = 0.0f64;
        while sim.time < 0.004 && sim.steps < 30_000 {
            sim.step();
            let (ke, heat) = sim.total_energy_counts();
            worst = worst.max(ke + heat);
        }
        assert!(
            worst < 1.1 * start,
            "mat {mat} t {thickness}: {start:.0} J in, peak total {worst:.0} J"
        );
    }
}

#[test]
fn slow_press_yields_steel_at_its_real_strength() {
    // Slow crushing must reach the yield force even though quiet materials are softened.
    let mut sim = new_sim();
    sim.gravity = 0.0;
    let width = 0.3;
    let block = sim.spawn_rect(STEEL, (3.0, 0.21), (width, 0.4), 0.0, (0.0, 0.0));
    let extent = |sim: &Sim| {
        let (mut lo, mut hi) = (f64::MAX, f64::MIN);
        for &i in &block {
            let p = &sim.particles[i as usize];
            if p.alive {
                lo = lo.min(p.x);
                hi = hi.max(p.x);
            }
        }
        hi - lo
    };
    let width_before = extent(&sim);
    let head = sim.spawn_rect(BEDROCK, (3.0, 0.47), (0.8, 0.06), 0.0, (0.0, 0.0));
    let motor = sim.add_motor(head, (0.0, -2.0), 0.0);
    let mut peak = 0.0f64;
    let mut hottest = 0.0f64;
    while sim.time < 0.05 && sim.steps < 40_000 {
        sim.step();
        peak = peak.max(sim.motors[motor].reaction.1.abs());
        hottest = hottest.max(sim.max_temp);
    }
    let yield_force = MATERIALS[STEEL as usize].yield_c * width * 0.01;
    assert!(peak > 0.7 * yield_force, "peak {:.0} kN vs yield {:.0} kN", peak / 1e3, yield_force / 1e3);
    assert!(peak < 3.0 * yield_force, "peak {:.0} kN vs yield {:.0} kN", peak / 1e3, yield_force / 1e3);
    assert!(hottest > 300.0, "plastic work should warm the block, got {hottest} K");
    // Metal keeps its volume: losing a quarter of its height must push it outwards.
    let bulge = extent(&sim) / width_before - 1.0;
    assert!(bulge > 0.05, "block only widened by {:.1}%", bulge * 100.0);
}

#[test]
fn concrete_roof_does_not_sag_like_rubber() {
    let mut sim = new_sim();
    let roof = scenes::frame(&mut sim, CONCRETE);
    let mid = |sim: &Sim| {
        let (mut y, mut n) = (0.0, 0.0);
        for &i in &roof {
            let p = &sim.particles[i as usize];
            if (p.x - 3.8).abs() < 0.05 {
                y += p.y;
                n += 1.0;
            }
        }
        y / n
    };
    let edge = |sim: &Sim| {
        let (mut y, mut n) = (0.0, 0.0);
        for &i in &roof {
            let p = &sim.particles[i as usize];
            if (p.x - 3.0).abs() < 0.05 {
                y += p.y;
                n += 1.0;
            }
        }
        y / n
    };
    run_until(&mut sim, 0.25, 60_000);
    let sag = edge(&sim) - mid(&sim);
    assert!(sag.abs() < 0.006, "1.6 m span sagged {:.1} mm", sag * 1e3);
    // The roof lands from a few cm, so chipped corners are fine; a cracked structure is not.
    let broken = sim.bonds.iter().filter(|b| !b.alive).count();
    assert!(broken < sim.bonds.len() / 200, "{broken}/{} bonds broke", sim.bonds.len());
}

#[test]
fn hypervelocity_impact_is_not_a_bomb() {
    // 2 km/s is 2 MJ/kg: hot and violent, but far short of what vaporising metal costs,
    // so there is no fireball and the air stays below blast pressure away from the impact.
    for target in [ALUMINIUM, LEAD, RUBBER, GLASS, PLASTIC] {
        let mut sim = new_sim();
        sim.spawn_rect(target, (3.0, 1.0), (0.3, 1.0), 0.0, (0.0, 0.0));
        let total = sim.particles.len();
        fire(&mut sim, Projectile::TungstenDart, (2.3, 1.0), (1.0, 0.0), 2000.0);
        run_until(&mut sim, 0.0015, 12_000);
        let gone = sim.particles.iter().filter(|p| !p.alive).count();
        // Pressure one metre from the impact.
        let far = sim.gas.cells[sim.gas.index(1.5, 2.5).unwrap()].pressure();
        let name = MATERIALS[target as usize].name;
        assert!(far < 1.3e6, "{name}: {:.1} bar a metre and a half away", far / 1e5);
        assert!(gone < total / 10, "{name}: {gone}/{total} particles vaporised");
    }
}

#[test]
fn clamped_block_reads_the_real_friction_coefficient() {
    for (mat, clamp) in [(STEEL, 60e3), (RUBBER, 8e3), (ICE, 6e3)] {
        let mut sim = new_sim();
        let (ram, plate, _) = scenes::friction_lane(&mut sim, "lane", mat, 1.0, clamp, 3.0);
        // Let the machine take up the slack, then average over steady sliding.
        run_until(&mut sim, 0.05, 40_000);
        let (mut f, mut n, mut samples) = (0.0, 0.0, 0.0);
        while sim.time < 0.12 && samples < 40_000.0 {
            sim.step();
            f += sim.motors[ram].reaction.0.abs();
            n += sim.motors[plate].reaction.1.abs();
            samples += 1.0;
        }
        let mu = f / (2.0 * n);
        let expected = (MATERIALS[mat as usize].mu * MATERIALS[STEEL as usize].mu).sqrt();
        let name = MATERIALS[mat as usize].name;
        // Rubber sticks and slips in waves, which lowers its mean force. Ice is not asserted
        // here: it chips at the ram and reads 1.5 to 3.5 times too high from run to run.
        // That known error is what examples/validate.rs reports; this only keeps it below steel.
        if mat == ICE {
            assert!(mu < 0.5, "ice measured mu {mu:.3}");
            continue;
        }
        let tolerance = if mat == STEEL { 0.35 } else { 0.5 };
        assert!(
            (mu - expected).abs() / expected < tolerance,
            "{name}: measured mu {mu:.3}, expected {expected:.3}"
        );
    }
}

/// Drop a block and return the coefficient of restitution from the rebound height.
fn restitution(mat: u8) -> f64 {
    let mut sim = new_sim();
    let drop = 0.3;
    let block = sim.spawn_rect(mat, (3.0, 0.2 + drop), (0.3, 0.3), 0.0, (0.0, 0.0));
    let height = |sim: &Sim| mean(sim, &block).1;
    let start = height(&sim);
    let lowest_possible = {
        let lo = block.iter().map(|&i| sim.particles[i as usize].y).fold(f64::MAX, f64::min);
        start - lo + 0.005
    };
    let fell = start - lowest_possible;
    let mut touched = false;
    let mut peak = 0.0f64;
    let mut last = start;
    let start_steps = sim.steps;
    while sim.steps - start_steps < 200_000 {
        sim.step();
        let y = height(&sim);
        if !touched && y > last {
            touched = true;
        }
        if touched {
            peak = peak.max(y);
            if y < peak - 0.003 {
                break;
            }
            if sim.time > 2.0 {
                break;
            }
        }
        last = y;
    }
    ((peak - lowest_possible).max(0.0) / fell).sqrt()
}

#[test]
fn hard_things_thud_and_rubber_bounces() {
    for mat in [STEEL, LEAD, CONCRETE, PLYWOOD] {
        let e = restitution(mat);
        let name = MATERIALS[mat as usize].name;
        println!("{name}: e = {e:.2}");
        assert!(e < 0.5, "{name} rebounds with e = {e:.2}");
    }
    let rubber = restitution(RUBBER);
    assert!(rubber > 0.4, "rubber is dead: e = {rubber:.2}");
}

#[test]
fn slow_heating_boils_away_quietly() {
    // A torch on a block ends in vapour, not in a bomb.
    let mut sim = new_sim();
    sim.spawn_rect(ALUMINIUM, (3.0, 0.2), (0.3, 0.3), 0.0, (0.0, 0.0));
    let mut fastest = 0.0f64;
    let mut peak_p = 0.0f64;
    for n in 0..6000 {
        if n % 10 == 0 {
            sim.add_heat(3.0, 0.2, 0.4, 150.0);
        }
        sim.step();
        // Only metal that has not yet boiled away counts.
        fastest = fastest.max(sim.max_speed);
        for c in &sim.gas.cells {
            peak_p = peak_p.max(c.pressure());
        }
    }
    let gone = sim.particles.iter().filter(|p| !p.alive).count();
    assert!(gone > 100, "block did not boil: only {gone} particles gone");
    assert!(peak_p < 3e6, "boiling produced {:.0} bar", peak_p / 1e5);
    assert!(fastest < 100.0, "boiling threw particles at {fastest:.0} m/s");
}

#[test]
fn loose_grains_do_not_crack_like_a_crystal() {
    // A falling heap spreads into a pile; it has no long straight voids left in it.
    let mut sim = new_sim();
    let heap = sim.spawn_disc(SAND, (3.0, 0.6), 0.3, (0.0, 0.0), false);
    let sizes: Vec<f32> = heap.iter().map(|&i| sim.particles[i as usize].size).collect();
    let spread = sizes.iter().cloned().fold(0.0f32, f32::max) - sizes.iter().cloned().fold(9.0f32, f32::min);
    assert!(spread > 0.2, "grains are all the same size");
    run_until(&mut sim, 0.6, 100_000);
    assert!(sim.max_speed < 8.0, "heap still at {}", sim.max_speed);
}

#[test]
fn fast_block_cannot_ghost_through_a_plate() {
    let mut sim = new_sim();
    let plate = sim.spawn_rect(ARMOR, (3.0, 1.0), (0.15, 1.2), 0.0, (0.0, 0.0));
    pin_ends(&mut sim, &plate, 0.55, 1.0);
    let first = sim.particles.len() as u32;
    fire(&mut sim, Projectile::SteelBlock, (2.4, 1.0), (1.0, 0.0), 2000.0);
    let block: Vec<u32> = (first..sim.particles.len() as u32).collect();
    run_until(&mut sim, 0.0007, 8_000);
    // Everything that made it past the plate must have paid for it.
    let ghosts = block
        .iter()
        .filter(|&&i| {
            let p = &sim.particles[i as usize];
            p.alive && p.x > 3.1 && p.vx > 1800.0
        })
        .count();
    assert_eq!(ghosts, 0, "{ghosts}/{} block particles passed at nearly full speed", block.len());
}

#[test]
fn canvas_round_trip_keeps_the_world() {
    let mut sim = new_sim();
    let rock = sim.spawn_rect(CONCRETE, (2.0, 1.0), (0.3, 0.3), 0.0, (0.0, 0.0));
    sim.anchor(&rock);
    sim.spawn_rect(STEEL, (3.0, 0.3), (0.2, 0.2), 0.0, (1.0, 0.0));
    let head = sim.spawn_rect(BEDROCK, (4.0, 1.0), (0.2, 0.1), 0.0, (0.0, 0.0));
    sim.add_motor(head, (0.0, -1.0), 0.0);
    for _ in 0..200 {
        sim.step();
    }
    let text = save::to_text(&sim);
    let mut back = save::from_text(&text).expect("own output must load");
    assert_eq!(back.alive_count(), sim.alive_count());
    assert_eq!(back.bonds.len(), sim.bonds.len());
    assert_eq!(back.motors.len(), 1);
    assert_eq!(back.motors[0].members.len(), sim.motors[0].members.len());
    assert!(back.particles.iter().any(|p| p.group == friction_game::sim::STATIC_GROUP));
    // It must also keep running sensibly, with the pinned block staying put.
    let y0 = back.particles[0].y;
    for _ in 0..500 {
        back.step();
    }
    assert_eq!(back.particles[0].y, y0);
    assert!(back.max_speed < 50.0, "loaded world jumped: {}", back.max_speed);
}

#[test]
fn damaged_canvas_files_are_rejected_not_crashed_on() {
    for bad in [
        "not a canvas",
        "friction-canvas 1\np 1 2",
        "friction-canvas 1\np 1 1 0 0 300 200 0 0 1 1 0",
        "friction-canvas 1\nb 0 1 0.01 1 1 0 0",
        "friction-canvas 1\ne 5 0 0",
        "friction-canvas 1\np NaN 1 0 0 300 0 0 0 1 1 0",
    ] {
        assert!(save::from_text(bad).is_err(), "accepted: {bad}");
    }
}

#[test]
fn pinned_body_does_not_fall_and_release_lets_it_go() {
    let mut sim = new_sim();
    let block = sim.spawn_rect(STEEL, (3.0, 1.5), (0.2, 0.2), 0.0, (0.0, 0.0));
    assert_eq!(sim.toggle_static(3.0, 1.5), Some(true));
    let y0 = mean(&sim, &block).1;
    run_until(&mut sim, 0.05, 20_000);
    assert_eq!(mean(&sim, &block).1, y0);
    assert_eq!(sim.toggle_static(3.0, 1.5), Some(false));
    run_until(&mut sim, 0.15, 40_000);
    assert!(mean(&sim, &block).1 < y0 - 0.01, "released block did not fall");
}

#[test]
fn shock_heats_the_material_around_the_impact() {
    // Tungsten at 2 km/s into beryllium. Near the channel the shock should leave hundreds of
    // kelvin; far from it nothing much. Reference: shock heating is about u^2/2 per kg.
    let mut sim = new_sim();
    let target = sim.spawn_rect(BERYLLIUM, (3.0, 1.2), (0.5, 1.2), 0.0, (0.0, 0.0));
    fire(&mut sim, Projectile::TungstenDart, (2.4, 1.2), (1.0, 0.0), 2000.0);
    sim.gravity = 0.0;
    run_until(&mut sim, 0.0005, 6_000);
    let band = |lo: f64, hi: f64| {
        let mut temps: Vec<f64> = target
            .iter()
            .map(|&i| &sim.particles[i as usize])
            .filter(|p| p.alive && (p.y - 1.2).abs() >= lo && (p.y - 1.2).abs() < hi && p.x < 3.1)
            .map(|p| p.temp)
            .collect();
        temps.sort_by(f64::total_cmp);
        temps[temps.len() * 3 / 4]
    };
    let near = band(0.02, 0.06);
    let far = band(0.4, 0.6);
    assert!(near > T_ROOM + 200.0, "next to the hole only {near:.0} K");
    assert!(far < T_ROOM + 60.0, "far field {far:.0} K");
}

#[test]
fn snapshot_restores_the_world_exactly() {
    let mut sim = new_sim();
    sim.spawn_rect(STEEL, (3.0, 1.0), (0.2, 0.2), 0.0, (0.0, 0.0));
    for _ in 0..50 {
        sim.step();
    }
    let snap = sim.snapshot();
    let (y, t, n) = (sim.particles[10].y, sim.time, sim.particles.len());
    fire(&mut sim, Projectile::SteelSlug, (1.0, 1.0), (1.0, 0.0), 500.0);
    for _ in 0..500 {
        sim.step();
    }
    sim.restore(&snap);
    assert_eq!(sim.particles.len(), n);
    assert_eq!(sim.particles[10].y, y);
    assert_eq!(sim.time, t);
    sim.step();
    assert!(sim.max_speed < 5.0, "world jumped after restoring: {}", sim.max_speed);
}

#[test]
fn extreme_muzzle_speed_stays_finite_and_cannot_tunnel() {
    // 20 km/s is the top of the cannon slider.
    let mut sim = new_sim();
    let plate = sim.spawn_rect(ARMOR, (3.0, 1.0), (0.1, 1.2), 0.0, (0.0, 0.0));
    pin_ends(&mut sim, &plate, 0.55, 1.0);
    let first = sim.particles.len() as u32;
    fire(&mut sim, Projectile::SteelSlug, (2.0, 1.0), (1.0, 0.0), 20_000.0);
    let slug: Vec<u32> = (first..sim.particles.len() as u32).collect();
    let mut crossed = 0.0f64;
    while sim.time < 0.00008 && sim.steps < 8_000 {
        let before = sim.particles[slug[10] as usize].x;
        sim.step();
        crossed = crossed.max((sim.particles[slug[10] as usize].x - before).abs());
    }
    assert!(crossed < 0.5 * 0.01, "moved {:.1} mm in one step", crossed * 1e3);
    for p in sim.particles.iter().filter(|p| p.alive) {
        assert!(p.x.is_finite() && p.y.is_finite() && p.temp.is_finite());
    }
    for c in &sim.gas.cells {
        assert!(c.pressure().is_finite());
    }
    let damaged = plate
        .iter()
        .filter(|&&i| {
            let p = &sim.particles[i as usize];
            !p.alive || p.vx.abs() > 50.0
        })
        .count();
    assert!(damaged > 20, "a 20 km/s slug barely touched the plate: {damaged}");
}

// ------------------------------------------------------------------ bugs that really happened

#[test]
fn regression_impact_heat_is_visible_in_the_temperature_view() {
    // The view's scale once ran so wide that +100 K looked like nothing.
    use friction_game::render::temperature_scale;
    let shift = temperature_scale(393.0) - temperature_scale(293.0);
    assert!(shift > 0.05, "+100 K moves the colour by only {shift}");
    assert!(temperature_scale(50_000.0) <= 1.0);
    assert!(temperature_scale(6000.0) > temperature_scale(4000.0), "scale saturates in the kK range");
}

#[test]
fn regression_every_material_keeps_impact_energy_as_heat() {
    // Whatever is hit, the energy has to show up as heat, in the target as well as the shot.
    for mat in [STEEL, ALUMINIUM, LEAD, TIN, PLYWOOD, CONCRETE, GLASS, RUBBER, ICE, PLASTIC, BERYLLIUM] {
        let mut sim = new_sim();
        sim.gravity = 0.0;
        let block = sim.spawn_rect(mat, (3.0, 1.2), (0.8, 1.6), 0.0, (0.0, 0.0));
        let start: Vec<f64> = block.iter().map(|&i| sim.particles[i as usize].temp).collect();
        fire(&mut sim, Projectile::SteelSlug, (2.2, 1.2), (1.0, 0.0), 1500.0);
        sim.step();
        let ke = sim.total_energy_counts().0;
        run_until(&mut sim, 0.0015, 12_000);
        let m = &MATERIALS[mat as usize];
        let mut heated = 0.0;
        let mut hottest = 0.0f64;
        for (&i, &t0) in block.iter().zip(&start) {
            let p = &sim.particles[i as usize];
            heated += p.mass * m.cp * (p.temp - t0).max(0.0);
            hottest = hottest.max(p.temp - t0);
        }
        // Some flies off as debris or vapour; a tenth must stay in what is left of the target.
        assert!(heated > 0.1 * ke, "{}: only {:.1}% of {ke:.0} J heated it", m.name, 100.0 * heated / ke);
        assert!(hottest > 50.0, "{}: hottest point only +{hottest:.0} K", m.name);
    }
}

/// How far a shot gets into a 3 m wide, 2 m deep concrete block, from above.
fn depth_into_concrete(kind: Projectile, speed: f64, pinned: bool) -> f64 {
    let mut sim = new_sim();
    let block = sim.spawn_rect(CONCRETE, (3.2, 1.02), (3.0, 2.0), 0.0, (0.0, 0.0));
    if pinned {
        sim.anchor(&block);
    }
    let surface = 2.02;
    let first = sim.particles.len() as u32;
    fire(&mut sim, kind, (3.2, 2.5), (0.0, -1.0), speed);
    let shot: Vec<u32> = (first..sim.particles.len() as u32).collect();
    run_until(&mut sim, 0.005, 14_000);
    let deepest = shot
        .iter()
        .map(|&i| &sim.particles[i as usize])
        .filter(|p| p.alive)
        .map(|p| p.y)
        .fold(f64::MAX, f64::min);
    surface - deepest
}

#[test]
fn regression_shots_do_not_go_through_metres_of_concrete() {
    // A hydrodynamic estimate, L * sqrt(rho_p / rho_t), gives 18 cm for the slug, 67 cm for the dart.
    for pinned in [false, true] {
        let slug = depth_into_concrete(Projectile::SteelSlug, 2000.0, pinned);
        assert!(slug < 0.6, "slug at 2 km/s reached {slug:.2} m (pinned: {pinned})");
        let dart = depth_into_concrete(Projectile::TungstenDart, 2000.0, pinned);
        assert!(dart < 1.3, "dart at 2 km/s reached {dart:.2} m (pinned: {pinned})");
    }
}

#[test]
fn regression_static_blocks_stay_up_but_are_not_indestructible() {
    let mut sim = new_sim();
    let block = sim.spawn_rect(CONCRETE, (3.0, 1.5), (1.2, 1.2), 0.0, (0.0, 0.0));
    sim.anchor(&block);
    run_until(&mut sim, 0.02, 10_000);
    assert!(
        block.iter().all(|&i| sim.particles[i as usize].group != 0),
        "an undisturbed static block came loose"
    );
    fire(&mut sim, Projectile::SteelSlug, (2.0, 1.5), (1.0, 0.0), 800.0);
    let t = sim.time;
    run_until(&mut sim, t + 0.001, 6_000);
    let loose = block.iter().filter(|&&i| sim.particles[i as usize].group == 0).count();
    assert!(loose > 5, "a 1.5 km/s hit knocked only {loose} particles loose");
    assert!(loose < block.len() / 2, "the impact freed {loose}/{} particles", block.len());
}

#[test]
fn regression_air_is_there_for_the_first_shot() {
    // The first projectile once flew through vacuum: the air slept until something heated it.
    let mut sim = new_sim();
    sim.gravity = 0.0;
    fire(&mut sim, Projectile::SteelBlock, (1.0, 1.8), (1.0, 0.0), 1500.0);
    let mut peak = 0.0f64;
    for _ in 0..1500 {
        sim.step();
        for c in &sim.gas.cells {
            peak = peak.max(c.pressure());
        }
    }
    assert!(sim.gas.awake, "air never noticed a 1.5 km/s block");
    assert!(peak > 5.0 * 101_325.0, "no bow shock: peak {:.1} bar", peak / 1e5);
}

#[test]
fn regression_first_shot_feels_the_same_air_as_the_second() {
    let drag = |warm_air: bool| {
        let mut sim = new_sim();
        sim.gravity = 0.0;
        if warm_air {
            fire(&mut sim, Projectile::LeadBall, (0.5, 3.2), (1.0, 0.0), 300.0);
            for _ in 0..500 {
                sim.step();
            }
        }
        let first = sim.particles.len() as u32;
        fire(&mut sim, Projectile::SteelSlug, (1.0, 1.0), (1.0, 0.0), 1000.0);
        let shot: Vec<u32> = (first..sim.particles.len() as u32).collect();
        let t = sim.time;
        run_until(&mut sim, t + 0.002, 6_000);
        mean(&sim, &shot).2
    };
    let (a, b) = (drag(false), drag(true));
    assert!((a - b).abs() < 15.0, "first shot {a:.1} m/s, shot through stirred air {b:.1} m/s");
}

#[test]
fn regression_ice_starts_frozen() {
    let mut sim = new_sim();
    let ice = sim.spawn_rect(ICE, (3.0, 0.5), (0.3, 0.3), 0.0, (0.0, 0.0));
    run_until(&mut sim, 0.02, 10_000);
    assert!(sim.bonds.iter().all(|b| b.alive), "ice melted at spawn");
    assert!(sim.particles[ice[0] as usize].temp < 273.0);
}

#[test]
fn regression_structure_at_rest_does_not_crack() {
    // One broken bond once set off a chain reaction that shattered the whole bunker.
    let mut sim = new_sim();
    scenes::frame(&mut sim, CONCRETE);
    run_until(&mut sim, 0.1, 50_000);
    let broken = sim.bonds.iter().filter(|b| !b.alive).count();
    assert_eq!(broken, 0, "{broken} bonds broke with nothing touching it");
    assert!(sim.max_temp < T_ROOM + 5.0, "a resting bunker heated to {} K", sim.max_temp);
}

#[test]
fn regression_one_crack_does_not_shatter_a_block() {
    let mut sim = new_sim();
    sim.gravity = 0.0;
    sim.spawn_rect(CONCRETE, (3.0, 1.5), (1.0, 1.0), 0.0, (0.0, 0.0));
    let total = sim.bonds.len();
    let hit = sim.nearest(2.5, 1.5, 0.05).unwrap();
    sim.bonds.iter_mut().filter(|b| b.i as usize == hit || b.j as usize == hit).for_each(|b| b.alive = false);
    run_until(&mut sim, 0.002, 2_000);
    let broken = sim.bonds.iter().filter(|b| !b.alive).count();
    assert!(broken < 30, "removing one particle's bonds cracked {broken}/{total}");
}

#[test]
fn regression_slow_water_heating_does_not_blow_up() {
    let mut sim = new_sim();
    sim.spawn_rect(WATER, (3.0, 0.2), (0.3, 0.3), 0.0, (0.0, 0.0));
    let mut peak = 0.0f64;
    for n in 0..3000 {
        if n % 10 == 0 {
            sim.add_heat(3.0, 0.2, 0.4, 60.0);
        }
        sim.step();
        for c in &sim.gas.cells {
            peak = peak.max(c.pressure());
        }
    }
    assert!(sim.particles.iter().any(|p| !p.alive), "water never boiled");
    assert!(peak < 2e6, "boiling water made {:.0} bar", peak / 1e5);
}

fn k_of(sim: &Sim) -> f64 {
    let mut n = Neutrons::new();
    n.rebuild_fissile_list(&sim.particles);
    let (mut total, mut count) = (0.0, 0.0);
    for i in 0..200 {
        n.step(&sim.particles, &sim.gas, 1e-3);
        if i > 20 {
            total += n.k_eff;
            count += 1.0;
        }
    }
    total / count
}

#[test]
fn regression_bomb_scenes_are_not_critical_before_assembly() {
    let mut apart = new_sim();
    scenes::half_disc(&mut apart, URANIUM, (2.9, 0.45), scenes::DEMON_RADIUS, true);
    scenes::half_disc(&mut apart, URANIUM, (3.15, 0.45), scenes::DEMON_RADIUS, false);
    let mut touching = new_sim();
    scenes::half_disc(&mut touching, URANIUM, (2.9, 0.45), scenes::DEMON_RADIUS, true);
    scenes::half_disc(&mut touching, URANIUM, (2.91, 0.45), scenes::DEMON_RADIUS, false);
    assert!(k_of(&apart) < 0.98, "demon core critical while apart: {}", k_of(&apart));
    assert!(k_of(&touching) > 1.02, "demon core not critical touching: {}", k_of(&touching));

    let mut gun = new_sim();
    scenes::gun_assembly(&mut gun, scenes::GUN_TARGET_RADIUS, scenes::GUN_PLUG, false);
    let mut ready = new_sim();
    scenes::gun_assembly(&mut ready, scenes::GUN_TARGET_RADIUS, scenes::GUN_PLUG, true);
    assert!(k_of(&gun) < 1.0, "gun device critical before firing: {}", k_of(&gun));
    assert!(k_of(&ready) > 1.15, "gun device barely critical assembled: {}", k_of(&ready));
}

#[test]
fn regression_gun_device_fires_inside_the_target_every_time() {
    // k was averaged over all fuel, one noisy look held for 16 generations, and the fuel was close
    // to critical anyway: it fired a slug's length early, or fizzled and let the slug fly through.
    let mouth = 4.2 - scenes::GUN_TARGET_RADIUS - 0.09;
    for seed in 0..4 {
        let mut sim = new_sim();
        scenes::gun_assembly(&mut sim, scenes::GUN_TARGET_RADIUS, scenes::GUN_PLUG, false);
        let slug = sim.particles.iter().position(|p| p.mat == URANIUM && p.x < 3.5).unwrap();
        sim.neutrons.seed = 0x5eed + seed * 104729;
        let mut burst_at = None;
        while sim.time < 0.007 {
            sim.step();
            if burst_at.is_none() && sim.neutrons.population > 1e5 {
                burst_at = sim.particles[slug..].iter().filter(|p| p.alive && p.mat == URANIUM).map(|p| p.x).reduce(f64::max);
            }
        }
        let front = burst_at.expect("never went critical");
        assert!(front > mouth, "seed {seed}: fired with the slug at {front}, the target starts at {mouth}");
        let yield_kg = sim.neutrons.total_energy / 4.184e6;
        assert!(yield_kg > 2.0, "seed {seed}: fizzled at {yield_kg} kg of TNT");
    }
}

#[test]
fn regression_press_head_stays_on_top_of_what_it_crushes() {
    // Contacts as soft as gelatine, or starting out unloaded under sliding steel, let the head
    // pass right through: it ended up with the blocks standing out above it.
    for mat in [GELATINE, STEEL] {
        let mut sim = new_sim();
        let head = sim.spawn_rect(BEDROCK, (2.2, 0.205), (0.4, 0.06), 0.0, (0.0, 0.0));
        let motor = sim.add_motor(head, (0.0, -2.0), 0.0);
        sim.motors[motor].stop_at = Some(0.05);
        sim.spawn_rect(mat, (2.2, 0.09), (0.12, 0.16), 0.0, (0.0, 0.0));
        while sim.time < 0.06 {
            sim.step();
        }
        let bottom = sim.particles.iter().filter(|p| p.mat == BEDROCK).map(|p| p.y).fold(f64::MAX, f64::min);
        let past = sim.particles.iter().filter(|p| p.alive && p.mat == mat && p.y > bottom + 0.005).count();
        assert_eq!(past, 0, "{}: particles got into or past the head", MATERIALS[mat as usize].name);
    }
}

#[test]
fn regression_plutonium_core_goes_critical_only_when_squeezed() {
    let core = |squeeze: f64| {
        let mut sim = new_sim();
        sim.spawn_disc(PLUTONIUM, (3.0, 1.5), scenes::IMPLOSION_CORE, (0.0, 0.0), false);
        for p in sim.particles.iter_mut() {
            p.x = 3.0 + (p.x - 3.0) * squeeze;
            p.y = 1.5 + (p.y - 1.5) * squeeze;
        }
        k_of(&sim)
    };
    assert!(core(1.0) < 0.9, "critical without being squeezed: {}", core(1.0));
    assert!(core(0.7) > 1.05, "barely critical squeezed: {}", core(0.7));
}

#[test]
fn regression_implosion_device_stays_quiet_until_fired_and_then_goes_off() {
    let mut idle = new_sim();
    scenes::implosion_assembly(&mut idle, (3.2, 0.5), 1.0, 16, None);
    while idle.time < 0.002 {
        idle.step();
    }
    assert!(idle.neutrons.k_eff < 1.0, "critical with nothing squeezing it: {}", idle.neutrons.k_eff);
    assert!(idle.neutrons.population < 1e3, "runs away by itself: {}", idle.neutrons.population);

    // The neutrons arrive with the core at its tightest, so it does not depend on chance.
    for seed in 0..3 {
        let mut sim = new_sim();
        scenes::implosion_assembly(&mut sim, (3.2, 0.5), 1e-4, 16, Some(1e-4 + scenes::IMPLOSION_NEUTRONS_AFTER));
        sim.neutrons.seed = 0x5eed + seed * 7919;
        while sim.time < 6e-4 {
            sim.step();
        }
        let kg = sim.neutrons.total_energy / 4.184e6;
        assert!(kg > 5.0, "seed {seed}: fizzled at {kg} kg of TNT");
    }
}

#[test]
fn regression_yield_is_not_just_what_it_takes_to_boil_the_core() {
    // Fuel left the moment it boiled, so every design gave about 3 kg of TNT, however good.
    let mut sim = new_sim();
    scenes::gun_assembly(&mut sim, scenes::GUN_TARGET_RADIUS, scenes::GUN_PLUG, false);
    while sim.time < 0.008 {
        sim.step();
    }
    let kg = sim.neutrons.total_energy / 4.184e6;
    assert!(kg > 10.0, "{kg} kg of TNT");
    let fuel: f64 = 328.0 * 19000.0 * 8.66e-7 * 2e7 / 4.184e6;
    assert!(kg < 1.2 * fuel, "{kg} kg of TNT from fuel that holds {fuel}");
}

#[test]
fn regression_fusion_fuel_needs_a_burst_and_then_outdoes_it() {
    // The staged device lights its lithium deuteride through the squeeze-and-heat path, not from
    // bare neutrons, so this uses the full two-stage scene. Unfired, nothing in the secondary
    // happens; fired, fusion is the bulk of the yield and its fast neutrons split the U-238 tamper.
    let run = |fired: bool| {
        let mut sim = new_sim();
        let fire_at = if fired { 1e-4 } else { 1.0 };
        scenes::staged_assembly(&mut sim, scenes::STAGED_AT, fire_at, Some(GOLD), true, true);
        while sim.time < 4e-4 {
            sim.step();
        }
        (sim.neutrons.fusion_energy, sim.neutrons.fast_fission_energy, sim.neutrons.total_energy)
    };
    assert_eq!(run(false).0, 0.0, "fusion without a burst");
    let (fusion, fast, total) = run(true);
    assert!(fusion > 0.5 * total, "fusion gave {fusion} J of {total} J");
    assert!(fast > 0.0, "fusion neutrons did not split the U-238 tamper");
}

#[test]
fn regression_lithium_deuteride_needs_squeeze_not_just_neutrons() {
    // Before, a burst's neutrons alone lit lithium deuteride. Now it has to be squeezed and hot
    // first: a bare slab bathed in a primary's neutrons, with nothing compressing it, must stay
    // unlit. Deuterium is the booster that still lights straight from the neutrons.
    let mut sim = new_sim();
    scenes::implosion_assembly(&mut sim, (3.2, 0.5), 1e-4, 16, Some(1e-4 + scenes::IMPLOSION_NEUTRONS_AFTER));
    sim.spawn_rect(LITHIUM_DEUTERIDE, (3.95, 0.5), (0.18, 0.18), 0.0, (0.0, 0.0));
    while sim.time < 3e-4 {
        sim.step();
    }
    assert!(sim.neutrons.population > 1e5 || sim.neutrons.total_energy > 1e6, "primary never burst");
    assert_eq!(sim.neutrons.fusion_energy, 0.0, "unsqueezed lithium deuteride lit from neutrons alone");
    assert!(sim.neutrons.secondary.ready_cells == 0, "slab counted as ready without being squeezed");
}

#[test]
fn regression_staged_secondary_lights_only_inside_its_case() {
    // The case is what brings the primary's X-rays round to the secondary: its gold throws them
    // back until they reach the tamper. Without it the primary goes off just the same, but nothing
    // readies the fuel before the primary's debris gets there and tears it up, unburnt.
    let run = |case: Option<u8>| {
        let mut sim = new_sim();
        scenes::staged_assembly(&mut sim, scenes::STAGED_AT, 1e-4, case, true, true);
        while sim.time < 4e-4 {
            sim.step();
        }
        (sim.neutrons.total_energy, sim.neutrons.fusion_energy, sim.neutrons.secondary)
    };
    let (with_e, with_fus, with_sec) = run(Some(GOLD));
    let (without_e, without_fus, without_sec) = run(None);
    assert!(with_fus > 0.0 && with_sec.lit_at.is_some(), "secondary did not light inside its case");
    assert!(without_e > 1e7, "primary did not go off without a case: {without_e} J");
    assert_eq!(without_fus, 0.0, "secondary lit without a case");
    assert!(without_sec.torn > 0, "unlit fuel was not torn up by the primary's debris");
    assert!(with_e > 2.0 * without_e, "staging did not add yield: {with_e} vs {without_e}");
}

#[test]
fn regression_staged_device_goes_off_after_waiting_to_fire() {
    // The scene waits 20 ms before its charge goes off, and everything falls a little meanwhile.
    // Tests that fired at once missed that this was enough to fizzle the primary.
    let mut sim = new_sim();
    scenes::staged_assembly(&mut sim, scenes::STAGED_AT, 0.02, Some(GOLD), true, true);
    while sim.time < 0.02 + 3e-4 {
        sim.step();
    }
    assert!(sim.neutrons.secondary.lit_at.is_some(), "secondary did not light: {} J", sim.neutrons.total_energy);
}

#[test]
fn regression_xrays_do_not_set_the_whole_sky_alight() {
    // Air took X-rays and hot air let them through, so each step's rays ran one cell further out:
    // a gun-type burst had nearly every air cell on the map above 3000 K before it was over.
    let mut sim = new_sim();
    scenes::gun_assembly(&mut sim, scenes::GUN_TARGET_RADIUS, scenes::GUN_PLUG, false);
    let (mut seen, mut ended) = (false, false);
    while sim.time < 0.008 && !ended {
        sim.step();
        seen |= sim.neutrons.population > 1e5;
        ended = seen && sim.neutrons.population == 0.0;
    }
    assert!(ended, "the gun device never went off");
    let hot = sim.gas.cells.iter().filter(|c| c.temperature() > 3000.0).count();
    assert!(hot < sim.gas.cells.len() / 20, "{hot} of {} air cells above 3000 K as the burst ends", sim.gas.cells.len());
}

#[test]
fn regression_fast_neutrons_split_u238_across_a_gap() {
    // U-238 used to split only where it touched burning fusion fuel. Now the fast neutrons travel,
    // so a tamper standing off from the fuel across a gap still gets split.
    let mut sim = new_sim();
    scenes::staged_assembly(&mut sim, scenes::STAGED_AT, 1e-4, Some(GOLD), true, true);
    // A second U-238 plate set apart from the secondary, in its own right.
    let plate = sim.spawn_rect(URANIUM_238, (3.80, scenes::STAGED_AT.1), (0.04, 0.22), 0.0, (0.0, 0.0));
    let before: f32 = plate.iter().map(|&i| sim.particles[i as usize].fuel).sum();
    while sim.time < 4e-4 {
        sim.step();
    }
    let after: f32 = plate.iter().map(|&i| sim.particles[i as usize].fuel.max(0.0)).sum();
    assert!(sim.neutrons.fast_fission_energy > 0.0, "no fast fission at all");
    assert!(after < before * 0.999, "the standoff U-238 plate was never split from a distance");
}

#[test]
fn regression_yield_breakdown_separates_plutonium_and_uranium() {
    // The panel reports plutonium and uranium-235 fission apart. A plutonium implosion's yield
    // must land in the plutonium bucket and not the uranium one, and the parts must add up.
    let mut sim = new_sim();
    scenes::implosion_assembly(&mut sim, (3.2, 0.5), 1e-4, 16, Some(1e-4 + scenes::IMPLOSION_NEUTRONS_AFTER));
    while sim.time < 3e-4 {
        sim.step();
    }
    let n = &sim.neutrons;
    assert!(n.plutonium_energy > 1e6, "no plutonium yield recorded: {}", n.plutonium_energy);
    assert_eq!(n.uranium_energy, 0.0, "uranium yield recorded for a plutonium core");
    let parts = n.plutonium_energy + n.uranium_energy + n.fusion_energy + n.fast_fission_energy;
    assert!((parts - n.total_energy).abs() < 0.02 * n.total_energy.max(1.0), "parts {parts} do not sum to total {}", n.total_energy);
}

#[test]
fn regression_xrays_reflect_off_casing_and_ablate_the_tamper() {
    // X-rays from a burst reflect off a gold or lead case rather than being swallowed, and boil the
    // surface off a U-238 or tungsten tamper. Both must register, and the ablation must throw
    // particles off.
    let mut sim = new_sim();
    scenes::staged_assembly(&mut sim, scenes::STAGED_AT, 1e-4, Some(GOLD), true, true);
    while sim.time < 2.4e-4 {
        sim.step();
    }
    let x = &sim.xrays;
    assert!(x.emitted > 0.0, "no X-rays were emitted");
    assert!(x.to_mirrors > 0.0, "nothing reflected off the gold case");
    assert!(x.to_ablators > 0.0 && x.ablated > 0, "the tamper was not ablated");
}

#[test]
fn regression_thermal_flash_scales_with_the_fireball() {
    use friction_game::render::thermal_flash;
    // A general effect: cool air does not flash, a hot fireball washes the view white.
    assert_eq!(thermal_flash(400.0), 0.0, "room air flashed");
    assert!(thermal_flash(6000.0) > 0.0, "a 6000 K fireball did not flash");
    assert!(thermal_flash(50000.0) >= thermal_flash(6000.0), "flash did not grow with heat");
    assert!(thermal_flash(1e9) <= 1.0, "flash ran past full white");
}

#[test]
fn regression_deuterium_starts_cold_and_stays_put_for_a_while() {
    for (mat, name) in [(DEUTERIUM, "liquid"), (DEUTERIUM_ICE, "ice")] {
        let mut sim = new_sim();
        sim.spawn_rect(mat, (3.0, 0.2), (0.2, 0.2), 0.0, (0.0, 0.0));
        let n = sim.particles.len();
        assert!(sim.particles[0].temp < 23.7, "{name} starts at {} K", sim.particles[0].temp);
        while sim.time < 0.1 {
            sim.step();
        }
        let left = sim.particles.iter().filter(|p| p.alive).count();
        assert!(left > n * 9 / 10, "{name}: only {left} of {n} left after 0.1 s");
    }
}

#[test]
fn regression_timed_detonator_goes_off_on_time_and_survives_saving() {
    let mut sim = new_sim();
    sim.spawn_rect(TNT, (2.0, 0.2), (0.1, 0.1), 0.0, (0.0, 0.0));
    let n = sim.particles.len();
    sim.add_timer(friction_game::sim::TimerKind::Detonator, 2.0, 0.2, 0.03, 0.01);
    let mut loaded = save::from_text(&save::to_text(&sim)).expect("loads");
    assert_eq!(loaded.timers.len(), 1);
    loaded.compaction = false;
    while loaded.time < 0.009 {
        loaded.step();
    }
    assert_eq!(loaded.particles.iter().filter(|p| p.alive).count(), n, "went off early");
    while loaded.time < 0.012 {
        loaded.step();
    }
    assert!(loaded.particles.iter().filter(|p| p.alive).count() < n, "never went off");
}

#[test]
fn regression_erasing_a_shape_leaves_the_rest() {
    let mut sim = new_sim();
    sim.spawn_rect(STEEL, (2.0, 1.0), (0.6, 0.6), 0.0, (0.0, 0.0));
    let star = friction_game::shapes::Shape { kind: friction_game::shapes::ShapeKind::Star, points: 5, inner: 0.4, ..Default::default() };
    sim.add_timer(friction_game::sim::TimerKind::Detonator, 2.0, 1.0, 0.03, 1.0);
    sim.erase_shape(2.0, 1.0, 0.25, &star);
    assert!(sim.timers.is_empty(), "a device inside the shape stayed");
    for p in &sim.particles {
        assert_eq!(p.alive, !star.contains(p.x - 2.0, p.y - 1.0, 0.25));
    }
}

#[test]
fn regression_slow_motion_does_not_change_the_outcome() {
    let run = |frame: Option<f64>| {
        let mut sim = new_sim();
        sim.gravity = 0.0;
        fire(&mut sim, Projectile::SteelSlug, (2.0, 1.0), (1.0, 0.0), 500.0);
        let budget = std::time::Duration::from_secs(5);
        while sim.time < 0.0004 {
            match frame {
                Some(d) => sim.advance(d, budget),
                None => sim.step(),
            }
        }
        sim.particles[0].x
    };
    let normal = run(None);
    let slow = run(Some(2e-8));
    assert!((normal - slow).abs() < 1e-3, "{normal} vs {slow}");
}

#[test]
fn regression_stalled_frame_does_not_throw_a_shot_across_the_map() {
    let mut sim = new_sim();
    sim.gravity = 0.0;
    fire(&mut sim, Projectile::SteelSlug, (0.3, 1.8), (1.0, 0.0), 600.0);
    let budget = std::time::Duration::from_secs(5);
    sim.step();
    for wall in [1.0 / 60.0, 0.1, 1.0 / 60.0, 0.5] {
        let x = sim.particles[0].x;
        let goal = friction_game::pace::frame_goal(wall, 1.0, sim.max_speed);
        sim.advance_limited(goal, budget, friction_game::pace::frame_travel(wall));
        let moved = sim.particles[0].x - x;
        assert!(moved < 0.34 + 0.01, "moved {moved} m in a {wall} s frame");
        assert!(moved > 0.01, "the shot stopped: {moved} m");
    }
}

#[test]
fn regression_frame_after_a_stall_plans_for_what_steps_really_cost() {
    use friction_game::pace::{plan_frame, step_cost};
    // Quiet steps cost 0.017 ms; once a shot flies they cost 0.27 ms. One measurement must do.
    let cost = step_cost(0.017, 0.27);
    let steady = plan_frame(1.0 / 60.0, 1.0, 600.0, 3.3e-6, cost, 0.0).steps;
    let stalled = plan_frame(0.1, 1.0, 600.0, 3.3e-6, cost, 0.0).steps;
    assert!(stalled <= 2 * steady + 1, "{steady} steps normally, {stalled} after a stall");
    // Good news counts slowly, so one cheap frame does not bring the jump back.
    assert!(step_cost(0.27, 0.017) > 0.2);
}

#[test]
fn regression_travel_limit_holds_when_speeds_jump_inside_a_frame() {
    let mut sim = new_sim();
    sim.gravity = 0.0;
    fire(&mut sim, Projectile::SteelSlug, (0.3, 1.8), (1.0, 0.0), 600.0);
    let x = sim.particles[0].x;
    // Nothing has been measured yet, as right after a detonation: the goal alone would allow 10 m.
    sim.advance_limited(1.0 / 60.0, std::time::Duration::from_secs(5), 0.1);
    let moved = sim.particles[0].x - x;
    assert!(moved < 0.11, "moved {moved} m with 0.1 m allowed");
}

#[test]
fn regression_blast_pushes_thick_plates_as_hard_as_thin_ones() {
    use friction_game::sim::H;
    // Same mass ratio, so the same launch speed. Air force was shared among every particle in a
    // cell but given only to exposed ones, so a thick plate got a third of it.
    let launch = |plate_t: f64, charge_t: f64| {
        let mut s = new_sim();
        s.gravity = 0.0;
        let plate = s.spawn_rect(STEEL, (3.0 + plate_t / 2.0, 1.5), (plate_t, 1.2), 0.0, (0.0, 0.0));
        s.spawn_rect(TNT, (3.0 - charge_t / 2.0 - H, 1.5), (charge_t, 1.2), 0.0, (0.0, 0.0));
        s.trigger(3.0 - charge_t, 1.5, 0.04);
        let mid: Vec<u32> = plate.iter().copied().filter(|&i| (s.particles[i as usize].y - 1.5).abs() < 0.2).collect();
        let mut peak = 0.0f64;
        while s.time < 0.0006 {
            s.step();
            peak = peak.max(mid.iter().map(|&i| s.particles[i as usize].vx).sum::<f64>() / mid.len() as f64);
        }
        peak
    };
    let (thin, thick) = (launch(0.02, 0.10), launch(0.04, 0.20));
    assert!((thin - thick).abs() < 0.2 * thin, "{thin} m/s against {thick} m/s");
    assert!(thick > 1380.0 * 0.75, "Gurney says 1380 m/s, got {thick}");
}

#[test]
fn regression_save_with_too_many_machines_is_refused() {
    use friction_game::gpu::MAX_MOTORS;
    let mut sim = new_sim();
    for k in 0..=MAX_MOTORS {
        let list = sim.spawn_rect(STEEL, (0.5 + 0.2 * k as f64, 1.0), (0.1, 0.1), 0.0, (0.0, 0.0));
        sim.add_motor(list, (0.0, 0.0), 0.0);
    }
    let path = std::env::temp_dir().join(format!("friction_machines_{}.canvas", std::process::id()));
    friction_game::save::save(&sim, &path).unwrap();
    let loaded = friction_game::save::load(&path);
    std::fs::remove_file(&path).ok();
    assert!(loaded.is_err(), "a save with {} machines loaded", MAX_MOTORS + 1);
}

#[test]
fn regression_detonation_energy_all_reaches_the_air() {
    let mut s = new_sim();
    s.gravity = 0.0;
    let tnt = s.spawn_rect(TNT, (3.0, 1.5), (0.1, 1.2), 0.0, (0.0, 0.0));
    let chemical = tnt.len() as f64 * s.particles[tnt[0] as usize].mass * 4.2e6;
    s.trigger(2.95, 1.5, 0.04);
    let before = s.gas.cells.iter().map(|c| c.e).sum::<f64>() * s.gas.cell_volume();
    while s.time < 1e-4 {
        s.step();
    }
    let gained = s.gas.cells.iter().map(|c| c.e).sum::<f64>() * s.gas.cell_volume() - before;
    assert!(gained > 0.85 * chemical && gained < 1.05 * chemical, "{gained} J of {chemical} J");
}

#[test]
fn regression_thermite_passes_its_reaction_on() {
    let mut sim = new_sim();
    sim.spawn_rect(STEEL, (3.2, 0.1), (0.4, 0.2), 0.0, (0.0, 0.0));
    let charge = sim.spawn_rect(THERMITE, (3.2, 0.26), (0.2, 0.1), 0.0, (0.0, 0.0));
    for &c in charge.iter().take(10) {
        sim.particles[c as usize].temp = 1000.0;
    }
    while sim.time < 0.8 {
        sim.step();
    }
    let fuel = charge.iter().map(|&c| sim.particles[c as usize].fuel as f64).sum::<f64>() / charge.len() as f64;
    assert!(fuel < 0.5, "{:.0}% of the fuel is left", fuel * 100.0);
}

#[test]
fn regression_ball_into_stacked_blocks_makes_no_energy() {
    // Flat contacts between blocks took their load from a gap that shakes with the lattice, and new
    // ones started out loaded: vibrating walls made more heat than the shot brought.
    let mut sim = new_sim();
    for row in 0..3 {
        for column in 0..2 {
            sim.spawn_rect(CONCRETE, (3.3 + column as f64 * 0.212, 0.06 + row as f64 * 0.112), (0.2, 0.1), 0.0, (0.0, 0.0));
        }
    }
    sim.spawn_disc(STEEL, (3.0, 0.17), 0.08, (20.0, 0.0), false);
    let shot = sim.energy_budget().kinetic;
    // The solids alone: a few cells of air opening up or closing hold tens of joules, either way.
    let solids = |s: &Sim| { let e = s.energy_budget(); e.kinetic + e.potential + e.heat + e.latent };
    let e0 = solids(&sim);
    while sim.time < 0.03 {
        sim.step();
    }
    let gain = solids(&sim) - e0;
    assert!(gain < 0.1 * shot, "gained {gain:.0} J on a {shot:.0} J shot");
}

#[test]
fn regression_kinetic_energy_of_a_very_fast_shot_is_right() {
    let mut sim = new_sim();
    sim.gravity = 0.0;
    fire(&mut sim, Projectile::TungstenDart, (0.5, 1.8), (1.0, 0.0), 20000.0);
    let expected: f64 = sim.particles.iter().map(|p| 0.5 * p.mass * (p.vx * p.vx + p.vy * p.vy)).sum();
    sim.step();
    assert!((sim.kinetic - expected).abs() < 0.1 * expected, "{} J, expected {expected} J", sim.kinetic);
}

#[test]
fn regression_very_fast_shot_wrecks_the_block_instead_of_drilling_a_clean_hole() {
    let mut sim = new_sim();
    sim.gravity = 0.0;
    sim.spawn_rect(STEEL, (3.2, 1.8), (0.6, 0.8), 0.0, (0.0, 0.0));
    let block = sim.particles.len();
    fire(&mut sim, Projectile::TungstenDart, (2.5, 1.8), (1.0, 0.0), 10000.0);
    let ke0: f64 = sim.particles.iter().map(|p| 0.5 * p.mass * (p.vx * p.vx + p.vy * p.vy)).sum();
    while sim.time < 2.5e-4 {
        sim.step();
    }
    let moved = sim.particles[..block].iter().filter(|p| p.alive && p.vx.hypot(p.vy) > 20.0).count();
    assert!(moved > 300, "only {moved} particles of the block noticed");
    let in_solids: f64 = sim.particles.iter().filter(|p| p.alive)
        .map(|p| 0.5 * p.mass * (p.vx * p.vx + p.vy * p.vy) + p.mass * MATERIALS[p.mat as usize].cp * (p.temp - T_ROOM) + p.latent)
        .sum();
    assert!(in_solids > 0.15 * ke0 && in_solids < 1.5 * ke0, "solids hold {in_solids} J of {ke0} J");
}

#[test]
fn regression_impacts_keep_their_energy_budget() {
    for v in [3000.0, 10000.0] {
        let mut s = new_sim();
        s.gravity = 0.0;
        s.spawn_rect(STEEL, (3.2, 1.8), (0.6, 0.8), 0.0, (0.0, 0.0));
        fire(&mut s, Projectile::TungstenDart, (2.5, 1.8), (1.0, 0.0), v);
        let e0 = s.energy_budget();
        let mut worst = 0.0f64;
        while s.time < 2.5e-4 {
            s.step();
            worst = worst.max((s.energy_budget().total() - e0.total()) / e0.kinetic);
        }
        assert!(worst < 1.2, "at {v} m/s gained {:.0}% of the shot", worst * 100.0);
    }
}

#[test]
fn regression_same_build_gives_the_same_world() {
    let build = || {
        let mut s = new_sim();
        s.spawn_rect(CONCRETE, (3.0, 1.0), (0.3, 0.3), 0.0, (0.0, 0.0));
        s
    };
    let (a, b) = (build(), build());
    assert_eq!(a.bonds.len(), b.bonds.len());
    assert!(a.particles.iter().zip(&b.particles).all(|(p, q)| p.x == q.x && p.y == q.y));
    assert!(a.bonds.iter().zip(&b.bonds).all(|(p, q)| p.strength == q.strength));
}

#[test]
fn regression_soft_material_stops_a_shot_without_making_energy() {
    for mat in [GELATINE, MUSCLE] {
        let mut s = new_sim();
        s.gravity = 0.0;
        s.spawn_rect(mat, (3.2, 1.8), (0.8, 0.6), 0.0, (0.0, 0.0));
        let first = s.particles.len();
        fire(&mut s, Projectile::SteelSlug, (2.5, 1.8), (1.0, 0.0), 400.0);
        let e0 = s.energy_budget();
        while s.time < 2e-3 {
            s.step();
        }
        let name = MATERIALS[mat as usize].name;
        let gained = s.energy_budget().total() - e0.total();
        assert!(gained.abs() < 0.2 * e0.kinetic, "{name}: {gained} J out of {} J", e0.kinetic);
        let slug = &s.particles[first..];
        let v = slug.iter().map(|p| p.vx).sum::<f64>() / slug.len() as f64;
        assert!(v < 390.0, "{name} did not slow the slug: {v} m/s");
    }
}

#[test]
fn regression_yield_stays_on_record_after_the_fuel_is_gone() {
    // The panel only showed the yield while fissile fuel was left, so it vanished the moment the
    // burst used the last of it up. The record of it has to outlive the fuel, graph included.
    let mut sim = new_sim();
    scenes::implosion_assembly(&mut sim, (3.2, 0.5), 1e-4, 16, Some(1e-4 + scenes::IMPLOSION_NEUTRONS_AFTER));
    while sim.time < 4e-4 {
        sim.step();
    }
    let n = &sim.neutrons;
    assert!(n.fissile.is_empty(), "fuel left after the burst, so this tests nothing");
    assert!(n.total_energy > 1e6, "no yield: {}", n.total_energy);
    assert!(n.peak_power > 0.0, "peak power not kept");
    let last = n.history.last().expect("no yield history");
    assert!((last.1 as f64 - n.total_energy).abs() < 0.01 * n.total_energy, "history ends at {} of {}", last.1, n.total_energy);
    let burst: Vec<_> = n.history.iter().filter(|p| p.1 as f64 >= 1e-3 * n.total_energy).collect();
    assert!(burst.len() >= 10, "only {} points across the burst", burst.len());
}

/// Everything about the particles, bit for bit.
fn fingerprint(sim: &Sim) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut add = |bits: u64| hash = (hash ^ bits).wrapping_mul(0x0100_0000_01b3);
    for p in &sim.particles {
        for v in [p.x, p.y, p.vx, p.vy, p.temp, p.latent] {
            add(v.to_bits());
        }
        add(p.alive as u64);
    }
    add(sim.gas.cells.iter().map(|c| c.e).fold(0.0, |a: f64, b| a + b).to_bits());
    hash
}

/// A scene run to `steps` steps, in frames of the given lengths, the way the game drives it.
fn run_in_frames(build: fn(&mut Sim), steps: u64, walls: &[f64], rate: f64) -> (u64, f64) {
    use friction_game::pace::{frame_goal, frame_travel, left_over};
    let mut sim = new_sim();
    build(&mut sim);
    sim.time_rate = rate;
    let (mut owed, mut frame) = (0.0, 0);
    // A short wall budget cuts frames wherever the machine happens to be, which must not matter either.
    while sim.steps + 200 < steps {
        let wall = walls[frame % walls.len()];
        frame += 1;
        let goal = owed + frame_goal(wall, rate, sim.max_speed);
        let t0 = sim.time;
        sim.advance_limited(goal, std::time::Duration::from_micros(300), frame_travel(wall));
        owed = left_over(goal, sim.time - t0);
    }
    assert!(sim.steps <= steps, "a frame ran past the step to compare at");
    while sim.steps < steps {
        sim.step();
    }
    (fingerprint(&sim), sim.time)
}

fn shot_at_charge(s: &mut Sim) {
    s.gravity = 9.81;
    s.spawn_rect(TNT, (3.0, 1.0), (0.2, 0.2), 0.0, (0.0, 0.0));
    s.spawn_rect(CONCRETE, (3.3, 1.0), (0.2, 0.6), 0.0, (0.0, 0.0));
    fire(s, Projectile::SteelSlug, (2.4, 1.0), (1.0, 0.0), 800.0);
    s.add_timer(friction_game::sim::TimerKind::Detonator, 3.0, 1.0, 0.05, 2e-4);
}

#[test]
fn regression_frame_times_do_not_change_the_world() {
    // The time rate shortens steps in slow motion, so runs only compare at the same rate.
    for rate in [1.0, 1e-5, 1e-7] {
        let steady = run_in_frames(shot_at_charge, 1500, &[1.0 / 60.0], rate);
        for walls in [&[1.0 / 144.0][..], &[1.0 / 60.0, 0.1, 0.002, 0.5, 1.0 / 30.0][..]] {
            let other = run_in_frames(shot_at_charge, 1500, walls, rate);
            assert_eq!(steady, other, "frames {walls:?} at rate {rate}");
        }
    }
}

#[test]
fn regression_every_scene_runs_the_same_twice() {
    for scene in friction_game::scenes::SCENES {
        let first = run_in_frames(scene.build, 400, &[1.0 / 60.0], 1.0);
        let second = run_in_frames(scene.build, 400, &[1.0 / 144.0, 0.05], 1.0);
        assert_eq!(first, second, "{}", scene.name);
    }
}

#[test]
fn regression_extreme_slow_motion_still_moves_on_time() {
    use friction_game::pace::{left_over, plan_frame};
    // One step lasts many frames at this rate: the world takes it, then waits it out.
    let (dt, wall, rate) = (3e-6, 1.0 / 60.0, 1e-5);
    let (mut owed, mut time, mut frames_with_a_step) = (0.0, 0.0, 0);
    for _ in 0..6000 {
        let plan = plan_frame(wall, rate, 0.0, dt, 0.017, owed);
        let advanced = plan.steps as f64 * dt;
        frames_with_a_step += (plan.steps > 0) as u32;
        time += advanced;
        owed = left_over(plan.goal, advanced);
    }
    assert!((time - 6000.0 * wall * rate).abs() < 2.0 * dt, "{time} s of world time");
    assert!(frames_with_a_step > 300 && frames_with_a_step < 340, "{frames_with_a_step}");
}

#[test]
fn regression_initiator_waits_for_its_moment_after_a_gpu_scene() {
    // Coming from a scene without uranium, the first frame still took the GPU's early timer handover
    // and sent the initiator's neutrons in at once. They were gone long before the squeeze.
    let mut sim = new_sim();
    scenes::implosion_assembly(&mut sim, (3.2, 0.5), 0.02, 16, Some(0.02 + scenes::IMPLOSION_NEUTRONS_AFTER));
    sim.time = 0.02 - 1e-4;
    assert!(sim.runs_on_cpu());
    assert!(!sim.handover_due(), "a CPU world was handed over for its timers");
    sim.fire_handover_timers();
    assert!(sim.timers.iter().all(|t| !t.fired || t.at <= sim.time + 2e-3));
}

#[test]
fn regression_slow_motion_moves_on_every_frame() {
    // At 100 ns per real second a free step of 200 ns showed one picture every two seconds.
    use friction_game::pace::{BURST_RATE, step_cap};
    let mut sim = new_sim();
    sim.gravity = 0.0;
    fire(&mut sim, Projectile::SteelSlug, (2.0, 1.0), (1.0, 0.0), 600.0);
    sim.time_rate = 1e-7;
    for _ in 0..20 {
        sim.step();
    }
    assert!(sim.dt <= step_cap(1e-7) * 1.000_001, "{} s steps at 100 ns a second", sim.dt);
    // A burst slows down on its own only when asked to; with no burst on, the setting alone counts.
    sim.time_rate = 1.0;
    sim.slow_bursts = true;
    sim.step();
    assert!(sim.dt > step_cap(BURST_RATE), "slowed down without a burst");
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

/// A steel tube closed at its left end and open at its right, full of fuel lit at the open end.
/// Returns the tube.
fn fuel_rocket(sim: &mut Sim) -> Vec<u32> {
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
    tube
}

#[test]
fn regression_fuel_fire_spreads_across_a_pool() {
    // Fuel only caught once heated to 500 K, and air at flame temperature holds too little heat to
    // do that: the lit end burnt out and the rest of the pool never caught. Petrol's vapour does.
    let mut sim = new_sim();
    let fuel = fuel_trough(&mut sim);
    run_until(&mut sim, 0.25, 400_000);
    let caught = |p: &friction_game::sim::Particle| !p.alive || p.burning;
    let all = fuel.iter().filter(|&&i| caught(&sim.particles[i as usize])).count();
    assert!(all > fuel.len() * 9 / 10, "only {all} of {} fuel particles caught", fuel.len());
}

#[test]
fn regression_burning_fuel_gives_up_its_energy() {
    // A burning drop heated itself to boiling in a tenth of a second and boiled off with four
    // fifths of its fuel unburnt, so no fuel fire lasted.
    let mut sim = new_sim();
    let fuel = sim.spawn_rect(FUEL, (3.0, 0.03), (0.06, 0.04), 0.0, (0.0, 0.0));
    for &i in &fuel {
        sim.particles[i as usize].temp = 600.0;
        sim.particles[i as usize].burning = true;
    }
    let m = &MATERIALS[FUEL as usize];
    let to_air: f64 = fuel.iter().map(|&i| sim.particles[i as usize].mass).sum::<f64>() * m.burn_energy * (1.0 - m.burn_self);
    run_until(&mut sim, 0.3, 300_000);
    let lasting = fuel.iter().filter(|&&i| sim.particles[i as usize].alive).count();
    assert!(lasting > fuel.len() / 2, "only {lasting} of {} still burning after 0.3 s", fuel.len());
    run_until(&mut sim, 0.8, 1_200_000);
    assert!(fuel.iter().all(|&i| !sim.particles[i as usize].alive), "fuel left after 0.8 s");
    assert!(sim.chem_energy > 0.8 * to_air, "released {:.0} J of {to_air:.0}", sim.chem_energy);
}

#[test]
fn regression_burning_fuel_pushes_a_rocket() {
    // Burnt fuel vanished instead of becoming gas, so fuel burning in a tube only warmed the little
    // air inside it, and the tube barely moved.
    let mut sim = new_sim();
    let tube = fuel_rocket(&mut sim);
    run_until(&mut sim, 0.1, 400_000);
    let (_, _, vx) = mean(&sim, &tube);
    assert!(vx < -1.0, "tube at {vx:.2} m/s");
}

#[test]
fn every_projectile_leaves_the_muzzle_whole() {
    for kind in Projectile::ALL {
        let mut sim = new_sim();
        let first = sim.particles.len() as u32;
        fire(&mut sim, kind, (3.0, 3.0), (1.0, 0.0), 300.0);
        let shot: Vec<u32> = (first..sim.particles.len() as u32).collect();
        assert!(!shot.is_empty(), "{kind:?} spawned nothing");
        run_until(&mut sim, 0.004, 100_000);
        let (x, y, vx) = mean(&sim, &shot);
        assert!(shot.iter().all(|&i| sim.particles[i as usize].alive), "{kind:?} lost particles");
        assert!((vx - 300.0).abs() < 30.0, "{kind:?} at {vx:.0} m/s");
        let spread = shot.iter().map(|&i| {
            let p = &sim.particles[i as usize];
            (p.x - x).hypot(p.y - y)
        });
        let spread = spread.fold(0.0, f64::max);
        assert!(spread < 0.3, "{kind:?} came apart: {spread:.2} m across");
    }
}

#[test]
fn grenade_waits_for_its_fuse() {
    let mut sim = new_sim();
    fire(&mut sim, Projectile::Grenade, (3.0, 0.06), (1.0, 0.0), 0.0);
    let charge: Vec<u32> = (0..sim.particles.len() as u32).filter(|&i| sim.particles[i as usize].mat == TNT).collect();
    run_until(&mut sim, 0.1, 200_000);
    assert!(charge.iter().all(|&i| sim.particles[i as usize].alive), "went off at once");
    run_until(&mut sim, 0.4, 1_200_000);
    assert!(charge.iter().all(|&i| !sim.particles[i as usize].alive), "the fuse did not set it off");
}
