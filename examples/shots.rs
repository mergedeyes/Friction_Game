//! Run a scene headlessly and save PNGs at given simulated times, printing what happened.
//! cargo run --release --example shots -- <out_dir> <scene index> <t1> <t2> ... [mode]

use friction_game::render::{Camera, ViewMode, render};
use friction_game::scenes::SCENES;
use friction_game::sim::Sim;
use std::io::BufWriter;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out = &args[1];
    let index: usize = args[2].parse().unwrap();
    let mut mode = ViewMode::Material;
    let mut times = Vec::new();
    for a in &args[3..] {
        match a.as_str() {
            "temp" => mode = ViewMode::Temperature,
            "stress" => mode = ViewMode::Stress,
            "vel" => mode = ViewMode::Velocity,
            _ => times.push(a.parse::<f64>().unwrap()),
        }
    }
    let mut sim = Sim::new();
    (SCENES[index].build)(&mut sim);
    let (w, h) = (1280, 720);
    let mut buf = vec![[0u8; 4]; w * h];
    let cam = Camera::fit(w, h);
    println!("{}: {} particles, {} bonds", SCENES[index].name, sim.particles.len(), sim.bonds.len());
    for (n, &t) in times.iter().enumerate() {
        let start = Instant::now();
        let s0 = sim.steps;
        // Give up on a shot after a minute of wall time rather than hang.
        while sim.time < t && start.elapsed().as_secs() < 60 {
            sim.step();
        }
        let secs = start.elapsed().as_secs_f64();
        let steps = sim.steps - s0;
        println!(
            "t={:.6} alive={} contacts={} c_eff={:.0} dt={:.2}us vmax={:.0} Tmax={:.0} KE={:.0} k={:.3} pop={:.1e} fission={:.2e}J chem={:.2e}J | {} steps, {:.0} steps/s, {:.0} Mp-steps/s",
            sim.time, sim.alive_count(), sim.contacts.len(), sim.c_eff, sim.dt * 1e6, sim.max_speed, sim.max_temp, sim.kinetic,
            sim.neutrons.k_eff, sim.neutrons.population, sim.neutrons.total_energy, sim.chem_energy,
            steps, steps as f64 / secs.max(1e-9), steps as f64 * sim.alive_count() as f64 / secs.max(1e-9) / 1e6
        );
        let dead = sim.bonds.iter().filter(|b| !b.alive).count();
        println!("  bonds broken {}/{}", dead, sim.bonds.len());
        render(&sim, &cam, mode, &mut buf, w, h, 0.0);
        let path = format!("{out}/scene{index}_{n}.png");
        let file = std::fs::File::create(&path).unwrap();
        let mut enc = png::Encoder::new(BufWriter::new(file), w as u32, h as u32);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut wr = enc.write_header().unwrap();
        wr.write_image_data(buf.as_flattened()).unwrap();
    }
}
