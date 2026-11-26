//! Raw solver throughput on a big scene, at full stiffness (worst case).
use friction_game::materials::*;
use friction_game::scenes::{fire, Projectile};
use friction_game::sim::{C_MAX, Sim};
use std::time::Instant;
fn main() {
    for (w, h) in [(1.0, 0.8), (2.0, 1.6), (4.0, 1.6), (5.6, 2.4)] {
        let mut s = Sim::new();
        s.c_floor = C_MAX;
        s.spawn_rect(CONCRETE, (3.2, h / 2.0 + 0.02), (w, h), 0.0, (0.0, 0.0));
        fire(&mut s, Projectile::TungstenDart, (0.25, h / 2.0), (1.0, 0.0), 1500.0);
        for _ in 0..200 { s.step(); }
        let t = Instant::now();
        let s0 = s.steps;
        while t.elapsed().as_secs_f64() < 3.0 { s.step(); }
        let sps = (s.steps - s0) as f64 / t.elapsed().as_secs_f64();
        println!("{:>7} particles: {:>6.0} steps/s, {:>5.0} M particle-steps/s, {:.3} ms of world time per real second", s.alive_count(), sps, sps * s.alive_count() as f64 / 1e6, sps * s.dt * 1e3);
    }
}
