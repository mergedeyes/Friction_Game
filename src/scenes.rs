//! Projectiles and ready-made experiments.

use crate::materials::*;
use crate::shapes::{Shape, ShapeKind};
use crate::sim::{H, ROW, Sim, TimerKind};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Projectile {
    SteelSlug,
    Fifty,
    HollowPoint,
    TungstenDart,
    HeShell,
    SteelBlock,
    LeadBall,
    Buckshot,
    Flechettes,
    Apcr,
    Thermite,
    FireBottle,
    WaterBalloon,
    SawBlade,
    Boulder,
    RubberBall,
    Grenade,
}

/// How fast the saw blade's teeth go round, m/s, whatever speed it is thrown at. A real circular
/// saw runs at 60 to 80; much more and the hoop stress starts to stretch steel.
pub const SAW_RIM_SPEED: f64 = 80.0;

impl Projectile {
    pub const ALL: [Projectile; 17] = [
        Projectile::SteelSlug,
        Projectile::Fifty,
        Projectile::HollowPoint,
        Projectile::TungstenDart,
        Projectile::HeShell,
        Projectile::SteelBlock,
        Projectile::LeadBall,
        Projectile::Buckshot,
        Projectile::Flechettes,
        Projectile::Apcr,
        Projectile::Thermite,
        Projectile::FireBottle,
        Projectile::WaterBalloon,
        Projectile::SawBlade,
        Projectile::Boulder,
        Projectile::RubberBall,
        Projectile::Grenade,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Projectile::SteelSlug => "Steel slug 4x10 cm",
            Projectile::Fifty => ".50 cal bullet",
            Projectile::HollowPoint => "Hollow point 5x8 cm",
            Projectile::TungstenDart => "Tungsten dart 3x24 cm",
            Projectile::HeShell => "HE shell 8x20 cm",
            Projectile::SteelBlock => "Steel block 20x20 cm",
            Projectile::LeadBall => "Lead ball 8 cm",
            Projectile::Buckshot => "Buckshot, 9 lead pellets",
            Projectile::Flechettes => "Flechettes, 7 tungsten needles",
            Projectile::Apcr => "APCR 8x22 cm",
            Projectile::Thermite => "Thermite round 8x20 cm, burning",
            Projectile::FireBottle => "Fire bottle",
            Projectile::WaterBalloon => "Water balloon 16 cm",
            Projectile::SawBlade => "Saw blade 24 cm, spinning",
            Projectile::Boulder => "Concrete boulder 30 cm",
            Projectile::RubberBall => "Rubber ball 12 cm",
            Projectile::Grenade => "Grenade 10 cm, short fuse",
        }
    }
    /// What the cannon is set to when this is picked, m/s: about what the real thing flies at.
    pub fn default_speed(self) -> f64 {
        match self {
            Projectile::SteelSlug => 600.0,
            Projectile::Fifty => 890.0,
            Projectile::HollowPoint => 400.0,
            Projectile::TungstenDart => 1500.0,
            Projectile::HeShell => 800.0,
            Projectile::SteelBlock => 100.0,
            Projectile::LeadBall => 300.0,
            Projectile::Buckshot => 400.0,
            Projectile::Flechettes => 1200.0,
            Projectile::Apcr => 1000.0,
            Projectile::Thermite => 150.0,
            Projectile::FireBottle => 15.0,
            Projectile::WaterBalloon => 15.0,
            Projectile::SawBlade => 30.0,
            Projectile::Boulder => 60.0,
            Projectile::RubberBall => 20.0,
            Projectile::Grenade => 15.0,
        }
    }
    pub fn blurb(self) -> &'static str {
        match self {
            Projectile::SteelSlug => "A plain steel slug with a pointed nose.",
            Projectile::Fifty => {
                "12.7x58 mm: a steel core in lead, true to size, so only three particles across. Real muzzle speed about 890 m/s."
            }
            Projectile::HollowPoint => {
                "Soft lead with a deep hole in its nose, scaled up to show at 1 cm. It mushrooms open in what it hits."
            }
            Projectile::TungstenDart => "A long, heavy dart: all its momentum on a small face.",
            Projectile::HeShell => "A steel case around TNT. A hard enough hit sets it off.",
            Projectile::SteelBlock => "A big, blunt lump of steel.",
            Projectile::LeadBall => "Soft and heavy: it flattens on what it hits.",
            Projectile::Buckshot => "Nine loose pellets that spread out as they fly.",
            Projectile::Flechettes => "Seven thin tungsten needles flying side by side.",
            Projectile::Apcr => {
                "A tungsten core in a light aluminium body. The body peels off on impact and the core goes on."
            }
            Projectile::Thermite => {
                "An aluminium case of thermite, already burning. It splashes 2500 °C slag over what it hits and eats into steel."
            }
            Projectile::FireBottle => {
                "A glass bottle of fuel with a burning wick. The glass breaks, the fuel splashes and catches."
            }
            Projectile::WaterBalloon => "A thin skin full of water. It bursts and splashes.",
            Projectile::SawBlade => "A steel blade with 12 teeth, spinning at its rim speed whatever speed it is thrown at.",
            Projectile::Boulder => "A rough lump of concrete. Brittle: it cracks and shatters.",
            Projectile::RubberBall => "Solid rubber. It bounces.",
            Projectile::Grenade => {
                "A steel shell around TNT with a lit thermite fuse. Goes off about a quarter of a second after it is fired, or at once if hit hard enough."
            }
        }
    }
}

/// Launch a projectile from `at` along `dir` (need not be normalised).
pub fn fire(sim: &mut Sim, kind: Projectile, at: (f64, f64), dir: (f64, f64), speed: f64) {
    let len = dir.0.hypot(dir.1).max(1e-9);
    let (ux, uy) = (dir.0 / len, dir.1 / len);
    let angle = uy.atan2(ux);
    let v = (ux * speed, uy * speed);
    // The point `ahead` along the shot and `side` to its left of `at`.
    let place = |ahead: f64, side: f64| (at.0 + ahead * ux - side * uy, at.1 + ahead * uy + side * ux);
    // The velocity turned `by` radians and scaled by `factor`.
    let turned = |by: f64, factor: f64| {
        let (s, c) = by.sin_cos();
        (speed * factor * (ux * c - uy * s), speed * factor * (ux * s + uy * c))
    };
    match kind {
        Projectile::SteelSlug => {
            pointed(sim, STEEL, at, angle, v, 0.10, 0.02, 0.03);
        }
        Projectile::Fifty => {
            // The core is the middle row of particles; the lead around it stands in for the jacket.
            sim.spawn_shape(STEEL, at, (0.03, 0.004), angle, v, 0, false, &|x, _| (-0.024..=0.016).contains(&x));
            pointed(sim, LEAD, at, angle, v, 0.058, 0.009, 0.024);
        }
        Projectile::HollowPoint => {
            let (half, radius) = (0.04, 0.027);
            sim.spawn_shape(LEAD, at, (half, radius), angle, v, 0, false, &|x, y| {
                // Rounded shoulders at the mouth, and the hollow, three rows wide and 4 cm deep.
                let shoulder = x > half - 0.012 && y.abs() > radius - 0.009;
                !(shoulder || (x > 0.0 && y.abs() <= 0.009))
            });
        }
        Projectile::TungstenDart => {
            pointed(sim, TUNGSTEN, at, angle, v, 0.24, 0.015, 0.05);
        }
        Projectile::HeShell => {
            // Filler first so the casing wraps it.
            let (hl, hr) = (0.08, 0.025);
            sim.spawn_shape(TNT, at, (hl, hr), angle, v, 0, false, &|_, _| true);
            pointed(sim, STEEL, at, angle, v, 0.20, 0.04, 0.05);
        }
        Projectile::SteelBlock => {
            sim.spawn_rect(STEEL, at, (0.2, 0.2), angle, v);
        }
        Projectile::LeadBall => {
            sim.spawn_shape(LEAD, at, (0.04, 0.04), angle, v, 0, false, &|x, y| {
                x * x + y * y <= 0.04 * 0.04
            });
        }
        Projectile::Buckshot => {
            // Each pellet heads away from the axis as far as it sits off it, about 2.5 degrees at
            // the edge, and the front row is a little faster, so the cluster opens out.
            let r = 0.016;
            for ahead in [-0.045, 0.0, 0.045] {
                for side in [-0.045, 0.0, 0.045] {
                    let vel = turned(side / 0.045 * 2.5f64.to_radians(), 1.0 + 0.4 * ahead);
                    sim.spawn_shape(LEAD, place(ahead, side), (r, r), angle, vel, 0, false, &|x, y| {
                        x * x + y * y <= r * r
                    });
                }
            }
        }
        Projectile::Flechettes => {
            for i in 0..7 {
                let side = (i as f64 - 3.0) * 0.03;
                let ahead = if i % 2 == 1 { -0.04 } else { 0.0 };
                let vel = turned(side / 0.09 * 0.015, 1.0);
                pointed(sim, TUNGSTEN, place(ahead, side), angle, vel, 0.10, 0.01, 0.03);
            }
        }
        Projectile::Apcr => {
            pointed(sim, TUNGSTEN, at, angle, v, 0.16, 0.015, 0.03);
            pointed(sim, ALUMINIUM, at, angle, v, 0.22, 0.04, 0.06);
        }
        Projectile::Thermite => {
            let fill = sim.spawn_shape(THERMITE, at, (0.075, 0.03), angle, v, 0, false, &|_, _| true);
            pointed(sim, ALUMINIUM, at, angle, v, 0.20, 0.04, 0.05);
            light(sim, &fill, at, (ux, uy), f64::MAX);
        }
        Projectile::FireBottle => {
            // Bottom first, neck and wick trailing behind. Wick and fuel first so the glass wraps them.
            let body = |x: f64, y: f64| (-0.07..=0.10).contains(&x) && y.abs() <= 0.05;
            let neck = |x: f64, y: f64| (-0.14..-0.07).contains(&x) && y.abs() <= 0.022;
            let wick = sim.spawn_shape(PLYWOOD, at, (0.17, 0.01), angle, v, 0, false, &|x, y| {
                (-0.17..=-0.06).contains(&x) && y.abs() <= 0.005
            });
            sim.spawn_shape(FUEL, at, (0.08, 0.03), angle, v, 0, false, &|x, y| {
                (-0.05..=0.075).contains(&x) && y.abs() <= 0.028
            });
            sim.spawn_shape(GLASS, at, (0.14, 0.05), angle, v, 0, false, &move |x, y| {
                body(x, y) || neck(x, y)
            });
            light(sim, &wick, at, (ux, uy), -0.145);
        }
        Projectile::WaterBalloon => {
            // A real skin is a fifth of a millimetre of latex; one particle of rubber would be fifty
            // times too strong to burst. A centimetre of gelatine holds about what the latex does.
            sim.spawn_shape(WATER, at, (0.07, 0.07), angle, v, 0, false, &|x, y| {
                x * x + y * y <= 0.068 * 0.068
            });
            sim.spawn_shape(GELATINE, at, (0.08, 0.08), angle, v, 0, false, &|x, y| {
                x * x + y * y <= 0.08 * 0.08
            });
        }
        Projectile::SawBlade => {
            let radius = 0.12;
            let blade = Shape { kind: ShapeKind::Star, points: 12, inner: 0.82, hollow: 0.2, ..Default::default() };
            let list = sim.spawn_shape(STEEL, at, (radius, radius), angle, v, 0, false, &|x, y| {
                blade.contains(x, y, radius)
            });
            spin(sim, &list, SAW_RIM_SPEED / radius);
            sim.v_any = sim.v_any.max(speed + SAW_RIM_SPEED);
        }
        Projectile::Boulder => {
            // A lumpy outline, the same every time.
            let reach = |theta: f64| {
                0.15 * (1.0 + 0.10 * (3.0 * theta + 0.7).sin()
                    + 0.06 * (5.0 * theta + 2.1).sin()
                    + 0.04 * (7.0 * theta + 0.3).sin())
            };
            sim.spawn_shape(CONCRETE, at, (0.18, 0.18), angle, v, 0, false, &|x, y| {
                x.hypot(y) <= reach(y.atan2(x))
            });
        }
        Projectile::RubberBall => {
            sim.spawn_shape(RUBBER, at, (0.06, 0.06), angle, v, 0, false, &|x, y| {
                x * x + y * y <= 0.06 * 0.06
            });
        }
        Projectile::Grenade => {
            // The fuse runs in from behind through a hole in the shell, and is lit at its outer end.
            // It is thermite: a wood fuse loses its heat to the steel and goes out, but thermite
            // keeps its own heat, and molten it passes that on to the charge it touches.
            let charge = 0.032;
            let fuse = sim.spawn_shape(THERMITE, at, (GRENADE_FUSE, 0.01), angle, v, 0, false, &|x, y| {
                x <= -0.01 && y.abs() <= 0.005
            });
            sim.spawn_shape(TNT, at, (charge, charge), angle, v, 0, false, &|x, y| {
                x * x + y * y <= charge * charge
            });
            sim.spawn_shape(STEEL, at, (0.05, 0.05), angle, v, 0, false, &|x, y| x * x + y * y <= 0.05 * 0.05);
            light(sim, &fuse, at, (ux, uy), -GRENADE_FUSE + 0.012);
        }
    }
}

/// How far behind the grenade's centre its fuse reaches. Sets the delay, about a quarter of a
/// second; see `grenade_waits_for_its_fuse`.
pub const GRENADE_FUSE: f64 = 0.08;

/// Set alight the particles in `list` that sit further back than `behind` along the shot.
fn light(sim: &mut Sim, list: &[u32], at: (f64, f64), (ux, uy): (f64, f64), behind: f64) {
    for &i in list {
        let p = &mut sim.particles[i as usize];
        if (p.x - at.0) * ux + (p.y - at.1) * uy < behind {
            p.temp = p.temp.max(MATERIALS[p.mat as usize].ignite + 100.0);
            p.burning = true;
        }
    }
}

/// Turn the particles in `list` about their centre at `omega` rad/s, anticlockwise.
fn spin(sim: &mut Sim, list: &[u32], omega: f64) {
    let n = list.len().max(1) as f64;
    let cx = list.iter().map(|&i| sim.particles[i as usize].x).sum::<f64>() / n;
    let cy = list.iter().map(|&i| sim.particles[i as usize].y).sum::<f64>() / n;
    for &i in list {
        let p = &mut sim.particles[i as usize];
        p.vx -= omega * (p.y - cy);
        p.vy += omega * (p.x - cx);
    }
}

/// Cylinder with a tapered nose pointing along +x of its frame.
#[allow(clippy::too_many_arguments)]
fn pointed(
    sim: &mut Sim,
    mat: u8,
    at: (f64, f64),
    angle: f64,
    v: (f64, f64),
    length: f64,
    radius: f64,
    nose: f64,
) -> Vec<u32> {
    let half = length * 0.5;
    sim.spawn_shape(
        mat,
        at,
        (half, radius),
        angle,
        v,
        0,
        false,
        &move |x, y| {
            let to_tip = half - x;
            if to_tip < nose {
                y.abs() <= radius * (to_tip / nose) + 0.1 * H
            } else {
                true
            }
        },
    )
}

/// k is about 0.82 for one half, 0.92 with both 25 cm apart, 1.09 touching.
pub const DEMON_RADIUS: f64 = 0.12;
/// k is about 0.80 with the slug away, 0.91 at the tamper's mouth and 1.17 assembled. Any more fuel
/// and it goes critical before the slug arrives, and fizzles.
pub const GUN_TARGET_RADIUS: f64 = 0.10;
pub const GUN_PLUG: f64 = 0.07;
/// Well below critical by itself, even inside its beryllium. The explosive squeeze takes it past 1.
pub const IMPLOSION_CORE: f64 = 0.065;
/// How long after the charge goes off the initiator fires, seconds. Measured: at 60 to 75 µs this
/// always burns the core up; from about 95 µs stray neutrons often get there first, and it fizzles.
pub const IMPLOSION_NEUTRONS_AFTER: f64 = 70e-6;

/// How far the secondary sits from the primary, and the radius of its fuel.
pub const STAGED_SPACING: f64 = 0.85;
pub const STAGED_FUEL: f64 = 0.12;
/// Clear room between the primary's charge and the case or foam around it.
pub const STAGED_ROOM: f64 = 0.3;
/// Where the staged device's primary sits. Its core falls a couple of millimetres while the scene
/// waits to fire, and from 0.90 m up that was enough to fizzle it; from here it goes off.
pub const STAGED_AT: (f64, f64) = (2.6, 0.92);

pub struct Scene {
    pub name: &'static str,
    pub blurb: &'static str,
    pub build: fn(&mut Sim),
}

pub static SCENES: &[Scene] = &[
    Scene {
        name: "Slug vs plywood",
        blurb: "A steel slug at 500 m/s goes through three sheets of plywood. Splinters, scorching.",
        build: slug_vs_plywood,
    },
    Scene {
        name: "Armor test",
        blurb: "Tungsten dart and steel slug against sloped armor plate. Watch the stress view.",
        build: armor_test,
    },
    Scene {
        name: "Hydraulic press",
        blurb: "A press crushes a steel block, a concrete cube and a plywood stack.",
        build: press,
    },
    Scene {
        name: "Angle grinder",
        blurb: "A spinning wheel pressed into a plate: friction heat, glowing steel, sparks.",
        build: grinder,
    },
    Scene {
        name: "Friction slide",
        blurb: "Blocks clamped between steel sheets at a known force and rammed along. Reads friction live; use Temperature view for the heat.",
        build: friction_slide,
    },
    Scene {
        name: "Bunker demolition",
        blurb: "A TNT charge against a concrete bunker, on a short timer.",
        build: bunker,
    },
    Scene {
        name: "Fuel depot",
        blurb: "Fuel tanks and wooden crates. Incendiary slug from the left starts the trouble.",
        build: fuel_depot,
    },
    Scene {
        name: "Thermite vs block",
        blurb: "Burning thermite on a steel block, melting its way down.",
        build: thermite,
    },
    Scene {
        name: "Demon core",
        blurb: "Two sub-critical hemispheres on a slow screw. Watch k-eff climb as they meet.",
        build: demon_core,
    },
    Scene {
        name: "Implosion device",
        blurb: "A plutonium core, too small to go critical by itself, inside a ring of TNT with timed detonators. The squeeze makes it supercritical.",
        build: implosion,
    },
    Scene {
        name: "Staged device",
        blurb: "An implosion primary and a lithium deuteride secondary in one gold case, with an interstage shield and foam. X-rays from the primary burn the foam to plasma and boil the U-238 tamper off, squeezing the fuel until it lights.",
        build: staged,
    },
    Scene {
        name: "Gun-type device",
        blurb: "A uranium slug fired into a uranium target inside a beryllium tamper.",
        build: gun_device,
    },
    Scene {
        name: "Sand and water",
        blurb: "Block tower, sand heap, water pool. Grab things and push them around.",
        build: sandbox,
    },
    Scene {
        name: "Ballistic gelatine",
        blurb: "A steel slug at 400 m/s into a block of gelatine. Velocity view shows the wave; Damage shows the track.",
        build: ballistic_gelatine,
    },
    Scene {
        name: "Limb test",
        blurb: "A column of muscle around a bone, shot at 350 m/s. The soft part ripples, the bone fractures.",
        build: limb_test,
    },
    Scene {
        name: "Soft press",
        blurb: "A press squashes gelatine, muscle and bone. The first two bulge, the bone cracks.",
        build: soft_press,
    },
    Scene {
        name: "Jelly drop",
        blurb: "A steel ball onto a gelatine slab, with cubes of gelatine and rubber dropped beside it. Wobble and bounce.",
        build: jelly_drop,
    },
    Scene {
        name: "Wrecking ball",
        blurb: "A heavy steel ball at 20 m/s into a wall of loose concrete blocks.",
        build: wrecking_ball,
    },
    Scene {
        name: "Domino run",
        blurb: "A small ball tips the first of a line of plywood dominoes. Slow and quiet.",
        build: domino_run,
    },
];

fn slug_vs_plywood(sim: &mut Sim) {
    for (i, x) in [3.2, 3.8, 4.4].into_iter().enumerate() {
        let sheet = sim.spawn_rect(PLYWOOD, (x, 0.8), (0.03, 1.5), 0.0, (0.0, 0.0));
        // Clamp each sheet at top and bottom so it behaves like a mounted target.
        let pinned: Vec<u32> = sheet
            .iter()
            .copied()
            .filter(|&p| {
                let py = sim.particles[p as usize].y;
                py > 1.5 || py < 0.08
            })
            .collect();
        sim.anchor(&pinned);
        let _ = i;
    }
    fire(sim, Projectile::SteelSlug, (1.0, 0.8), (1.0, 0.0), 500.0);
}

fn armor_test(sim: &mut Sim) {
    for (y, angle, thick) in [(0.8f64, 0.5f64, 0.10f64), (2.3, 0.0, 0.06)] {
        let plate = sim.spawn_rect(ARMOR, (4.0, y), (thick, 1.1), angle, (0.0, 0.0));
        let pinned: Vec<u32> = plate
            .iter()
            .copied()
            .filter(|&p| (sim.particles[p as usize].y - y).abs() > 0.47)
            .collect();
        sim.anchor(&pinned);
    }
    fire(sim, Projectile::TungstenDart, (1.2, 0.8), (1.0, 0.0), 1500.0);
    fire(sim, Projectile::SteelSlug, (1.2, 2.3), (1.0, 0.0), 900.0);
}

fn press(sim: &mut Sim) {
    // Starts just above the blocks and stops once they are squashed to about half height.
    let head = sim.spawn_rect(BEDROCK, (3.2, 0.52), (3.0, 0.06), 0.0, (0.0, 0.0));
    let motor = sim.add_motor(head, (0.0, -2.0), 0.0);
    sim.motors[motor].stop_at = Some(0.11);
    sim.spawn_rect(STEEL, (2.2, 0.25), (0.3, 0.42), 0.0, (0.0, 0.0));
    sim.spawn_rect(CONCRETE, (3.2, 0.25), (0.3, 0.42), 0.0, (0.0, 0.0));
    sim.spawn_rect(PLYWOOD, (4.2, 0.25), (0.3, 0.42), 0.0, (0.0, 0.0));
}

fn grinder(sim: &mut Sim) {
    let radius = 0.3;
    let wheel = sim.spawn_disc(ARMOR, (3.2, 0.68 + radius), radius, (0.0, 0.0), false);
    // 80 m/s rim speed: a real cut-off wheel, feeding slowly down into the plate.
    sim.add_motor(wheel, (0.0, -0.6), 80.0 / radius);
    let plate = sim.spawn_rect(STEEL, (3.2, 0.5), (2.2, 0.3), 0.0, (0.0, 0.0));
    let pinned: Vec<u32> = plate
        .iter()
        .copied()
        .filter(|&p| sim.particles[p as usize].y < 0.40)
        .collect();
    sim.anchor(&pinned);
}

/// A block clamped between two steel sheets with no clearance and rammed in one direction.
/// The top sheet presses with a known force, so friction = ram force / (2 * clamp force).
/// Returns (ram motor, clamp motor, block particles).
pub fn friction_lane(
    sim: &mut Sim,
    label: &'static str,
    mat: u8,
    y: f64,
    clamp: f64,
    speed: f64,
) -> (usize, usize, Vec<u32>) {
    // A tiny angle keeps the shapes off the global lattice, so rows can be placed exactly.
    let tiny = 1e-9;
    let (x0, sheet, thick, length, height) = (3.2, 5.4, 0.05, 0.4, 0.1);
    let top_of = |sim: &Sim, l: &[u32]| {
        l.iter()
            .map(|&i| sim.particles[i as usize].y)
            .fold(f64::MIN, f64::max)
    };
    let floor = sim.spawn_rect(STEEL, (x0, y), (sheet, thick), tiny, (0.0, 0.0));
    sim.anchor(&floor);
    let half_rows = (0.5 * height / ROW).floor();
    let block_y = top_of(sim, &floor) + ROW * (1.0 + half_rows);
    let block_x = 0.9;
    let block = sim.spawn_rect(mat, (block_x, block_y), (length, height), tiny, (0.0, 0.0));
    let plate_rows = (0.5 * thick / ROW).floor();
    let plate_y = top_of(sim, &block) + ROW * (1.0 + plate_rows);
    let plate = sim.spawn_rect(STEEL, (x0, plate_y), (sheet, thick), tiny, (0.0, 0.0));
    let clamp_motor = sim.add_motor(plate, (0.0, 0.0), 0.0);
    sim.motors[clamp_motor].clamp_force = Some(-clamp);
    let ram = sim.spawn_rect(
        BEDROCK,
        (block_x - 0.5 * length - 0.05 - H, block_y),
        (0.1, height * 0.5),
        tiny,
        (0.0, 0.0),
    );
    let ram_motor = sim.add_motor(ram, (speed, 0.0), 0.0);
    sim.motors[ram_motor].tribometer = Some((label.to_string(), clamp_motor));
    (ram_motor, clamp_motor, block)
}

fn friction_slide(sim: &mut Sim) {
    for (i, (label, mat, clamp)) in [
        ("Steel on steel", STEEL, 60e3),
        ("Rubber on steel", RUBBER, 8e3),
        ("Ice on steel", ICE, 6e3),
    ]
    .into_iter()
    .enumerate()
    {
        let (ram, clamp_motor, _) = friction_lane(sim, label, mat, 0.2 + i as f64 * 0.7, clamp, 3.0);
        for m in [ram, clamp_motor] {
            sim.motors[m].stop_at = Some(1.3);
        }
    }
}

/// Two columns and a roof cast as one piece. Returns the roof.
pub fn frame(sim: &mut Sim, mat: u8) -> Vec<u32> {
    let left = sim.spawn_rect(mat, (3.0, 0.5), (0.2, 1.0), 0.0, (0.0, 0.0));
    sim.spawn_rect(mat, (4.6, 0.5), (0.2, 1.0), 0.0, (0.0, 0.0));
    let top = left
        .iter()
        .map(|&i| sim.particles[i as usize].y)
        .fold(f64::MIN, f64::max);
    let height = 0.2;
    // Overlapping the column tops: taken spots stay as they are, and merging bonds the rest.
    sim.spawn_shape(
        mat,
        (3.8, top + 0.5 * height - ROW),
        (0.95, 0.5 * height),
        0.0,
        (0.0, 0.0),
        0,
        true,
        &|_, _| true,
    )
}

fn bunker(sim: &mut Sim) {
    frame(sim, CONCRETE);
    sim.spawn_rect(PLYWOOD, (3.8, 0.2), (0.4, 0.4), 0.0, (0.0, 0.0));
    sim.spawn_rect(TNT, (2.78, 0.11), (0.14, 0.2), 0.0, (0.0, 0.0));
    sim.trigger_at(0.15, 2.78, 0.2, 0.03);
}

fn fuel_depot(sim: &mut Sim) {
    for x in [2.8, 3.5, 4.2] {
        let wall = 0.03;
        let (w, h) = (0.5, 0.7);
        sim.spawn_rect(STEEL, (x - w / 2.0, h / 2.0), (wall, h), 0.0, (0.0, 0.0));
        sim.spawn_rect(STEEL, (x + w / 2.0, h / 2.0), (wall, h), 0.0, (0.0, 0.0));
        sim.spawn_rect(STEEL, (x, 0.02), (w, wall), 0.0, (0.0, 0.0));
        sim.spawn_rect(FUEL, (x, 0.3), (w - 2.5 * wall, 0.5), 0.0, (0.0, 0.0));
    }
    for i in 0..5 {
        sim.spawn_rect(
            PLYWOOD,
            (5.2, 0.15 + i as f64 * 0.31),
            (0.5, 0.3),
            0.0,
            (0.0, 0.0),
        );
    }
    let slug = sim.spawn_shape(
        STEEL,
        (1.0, 0.45),
        (0.05, 0.02),
        0.0,
        (600.0, 0.0),
        0,
        false,
        &|_, _| true,
    );
    for s in slug {
        sim.particles[s as usize].temp = 1100.0;
    }
}

fn thermite(sim: &mut Sim) {
    sim.spawn_rect(STEEL, (3.2, 0.3), (1.0, 0.6), 0.0, (0.0, 0.0));
    let charge = sim.spawn_rect(THERMITE, (3.2, 0.72), (0.5, 0.2), 0.0, (0.0, 0.0));
    for &c in charge.iter().take(30) {
        sim.particles[c as usize].temp = 1000.0;
    }
}

pub fn half_disc(sim: &mut Sim, mat: u8, center: (f64, f64), radius: f64, left: bool) -> Vec<u32> {
    let sign = if left { -1.0 } else { 1.0 };
    sim.spawn_shape(
        mat,
        center,
        (radius, radius),
        0.0,
        (0.0, 0.0),
        0,
        false,
        &move |x, y| x * sign >= 0.0 && x * x + y * y <= radius * radius,
    )
}

fn demon_core(sim: &mut Sim) {
    let radius = DEMON_RADIUS;
    let y = 0.45;
    let gap = 0.25;
    let close_speed = 0.25;
    let left = half_disc(sim, URANIUM, (2.9, y), radius, true);
    sim.anchor(&left);
    let right = half_disc(sim, URANIUM, (2.9 + gap, y), radius, false);
    let screw = sim.add_motor(right, (-close_speed, 0.0), 0.0);
    // The screw stops when the faces meet; it does not drive one through the other.
    sim.motors[screw].stop_at = Some((gap - 1.2 * H) / close_speed);
    let stand = sim.spawn_rect(BEDROCK, (2.8, 0.13), (0.4, 0.2), 0.0, (0.0, 0.0));
    sim.anchor(&stand);
}

fn gun_device(sim: &mut Sim) {
    gun_assembly(sim, GUN_TARGET_RADIUS, GUN_PLUG, false);
}

/// Target with a wide slot inside a beryllium tamper, plus the slug that fills the slot.
/// `assembled` puts the slug in its final place, for measuring k.
pub fn gun_assembly(sim: &mut Sim, r_out: f64, plug: f64, assembled: bool) {
    let y = 0.8;
    let (cx, cy) = (4.2, y);
    let tamper = r_out + 0.09;
    let target = sim.spawn_shape(
        URANIUM,
        (cx, cy),
        (r_out, r_out),
        0.0,
        (0.0, 0.0),
        0,
        false,
        &move |x, y| x * x + y * y <= r_out * r_out && !(x < 0.03 && y.abs() < plug),
    );
    sim.anchor(&target);
    let shell = sim.spawn_shape(
        BERYLLIUM,
        (cx, cy),
        (tamper, tamper),
        0.0,
        (0.0, 0.0),
        0,
        false,
        &move |x, y| {
            let r2 = x * x + y * y;
            r2 <= tamper * tamper
                && r2 > (r_out + 0.015) * (r_out + 0.015)
                && !(x < 0.0 && y.abs() < plug + 0.02)
        },
    );
    sim.anchor(&shell);
    for dy in [plug + 0.04, -(plug + 0.04)] {
        let rail = sim.spawn_rect(STEEL, (cx - r_out - 1.1, y + dy), (2.0, 0.03), 0.0, (0.0, 0.0));
        sim.anchor(&rail);
    }
    let slug = (r_out + 0.03, 2.0 * plug - 0.02);
    if assembled {
        sim.spawn_rect(URANIUM, (cx - 0.5 * r_out + 0.015, y), slug, 0.0, (0.0, 0.0));
    } else {
        sim.spawn_rect(URANIUM, (2.2, y), slug, 0.0, (350.0, 0.0));
    }
}

/// A plutonium core too small to go critical uncompressed, inside a ring of explosive, set off
/// from `points` places at once.
pub fn implosion_assembly(sim: &mut Sim, at: (f64, f64), fire_at: f64, points: u32, neutrons_at: Option<f64>) {
    let (x, y) = at;
    let ring = |inner: f64, outer: f64| {
        move |px: f64, py: f64| {
            let d = px.hypot(py);
            d <= outer && d > inner
        }
    };
    sim.spawn_disc(PLUTONIUM, at, IMPLOSION_CORE, (0.0, 0.0), false);
    let tamper = ring(IMPLOSION_CORE + 0.012, IMPLOSION_CORE + 0.04);
    sim.spawn_shape(BERYLLIUM, at, (0.2, 0.2), 0.0, (0.0, 0.0), 0, false, &tamper);
    let outer = IMPLOSION_CORE + 0.2;
    let charge = ring(IMPLOSION_CORE + 0.05, outer);
    sim.spawn_shape(TNT, at, (outer, outer), 0.0, (0.0, 0.0), 0, false, &charge);
    let stand = sim.spawn_rect(BEDROCK, (x, 0.5 * (y - outer)), (0.5, y - outer), 0.0, (0.0, 0.0));
    sim.anchor(&stand);
    for n in 0..points {
        let a = n as f64 / points as f64 * std::f64::consts::TAU;
        let (px, py) = (x + (outer - 0.02) * a.cos(), y + (outer - 0.02) * a.sin());
        sim.add_timer(TimerKind::Detonator, px, py, 0.03, fire_at);
    }
    if let Some(t) = neutrons_at {
        sim.add_timer(TimerKind::Initiator, x, y, 0.05, t);
    }
}

/// Two stages in one case: an implosion primary at `at`, and to its right a secondary of lithium
/// deuteride inside a U-238 tamper, behind an interstage shield, with polystyrene foam filling the
/// rest of the case. A schematic for the game's own rules, sized to its 1 cm world. `case` is the
/// case's material, or None to leave the case (and the foam it holds) out.
pub fn staged_assembly(sim: &mut Sim, at: (f64, f64), fire_at: f64, case: Option<u8>, shield: bool, foam: bool) {
    let (x, y) = at;
    let ring = |inner: f64, outer: f64| {
        move |px: f64, py: f64| {
            let d = px.hypot(py);
            d <= outer && d > inner
        }
    };
    // The primary, as in the implosion device.
    sim.spawn_disc(PLUTONIUM, at, IMPLOSION_CORE, (0.0, 0.0), false);
    sim.spawn_shape(BERYLLIUM, at, (0.2, 0.2), 0.0, (0.0, 0.0), 0, false, &ring(IMPLOSION_CORE + 0.012, IMPLOSION_CORE + 0.04));
    let outer = IMPLOSION_CORE + 0.2;
    sim.spawn_shape(TNT, at, (outer, outer), 0.0, (0.0, 0.0), 0, false, &ring(IMPLOSION_CORE + 0.05, outer));
    for n in 0..16 {
        let a = n as f64 / 16.0 * std::f64::consts::TAU;
        sim.add_timer(TimerKind::Detonator, x + (outer - 0.02) * a.cos(), y + (outer - 0.02) * a.sin(), 0.03, fire_at);
    }
    sim.add_timer(TimerKind::Initiator, x, y, 0.05, fire_at + IMPLOSION_NEUTRONS_AFTER);

    // The secondary.
    let (sx, sr) = (x + STAGED_SPACING, STAGED_FUEL);
    sim.spawn_disc(LITHIUM_DEUTERIDE, (sx, y), sr, (0.0, 0.0), false);
    sim.spawn_shape(URANIUM_238, (sx, y), (0.3, 0.3), 0.0, (0.0, 0.0), 0, false, &ring(sr + 0.012, sr + 0.06));
    if shield {
        sim.spawn_rect(INTERSTAGE, (x + 0.42, y), (0.05, 0.24), 0.0, (0.0, 0.0));
    }

    // The case, with room for the primary's charge and a channel above and below the secondary.
    // Room around the primary's charge. Its gas comes back off whatever is this far away about when
    // the core is squeezed tightest if the room is small, and the smallest asymmetry then decides
    // whether it fizzles; at 30 cm the echo arrives after the burst.
    let room = STAGED_ROOM;
    let (left, right) = (x - outer - room, sx + sr + 0.17);
    let (half_w, half_h) = (0.5 * (right - left), outer + room);
    let wall = 0.03;
    let mid = 0.5 * (left + right);
    let walls = move |px: f64, py: f64| px.abs() > half_w - wall || py.abs() > half_h - wall;
    if let Some(case) = case {
        sim.spawn_shape(case, (mid, y), (half_w, half_h), 0.0, (0.0, 0.0), 0, false, &walls);
    }
    if foam && case.is_some() {
        // The primary keeps a round cavity of its own, as far out as the case walls on its other
        // sides. Foam right outside its charge throws the charge's gas back at it from close by,
        // and a squeeze that sensitive fizzled on the smallest change around it.
        let from = left + wall;
        let to = right - wall;
        let centre = 0.5 * (from + to);
        let cavity = outer + room - wall;
        let off = x - centre;
        let fill = move |px: f64, py: f64| (px - off).hypot(py) > cavity;
        sim.spawn_shape(FOAM, (centre, y), (0.5 * (to - from), half_h - wall), 0.0, (0.0, 0.0), 0, false, &fill);
    }
    let stand = sim.spawn_rect(BEDROCK, (mid, 0.5 * (y - half_h)), (2.0 * half_w, y - half_h - 0.005), 0.0, (0.0, 0.0));
    sim.anchor(&stand);
}

fn staged(sim: &mut Sim) {
    staged_assembly(sim, STAGED_AT, 0.02, Some(GOLD), true, true);
}

fn implosion(sim: &mut Sim) {
    implosion_assembly(sim, (3.2, 0.5), 0.02, 16, Some(0.02 + IMPLOSION_NEUTRONS_AFTER));
}

fn sandbox(sim: &mut Sim) {
    for i in 0..6 {
        let mat = [STEEL, PLYWOOD, CONCRETE, ALUMINIUM, GLASS, LEAD][i];
        sim.spawn_rect(mat, (1.2, 0.11 + i as f64 * 0.21), (0.4, 0.2), 0.0, (0.0, 0.0));
    }
    // Sand poured from above.
    sim.spawn_disc(SAND, (3.3, 0.7), 0.42, (0.0, 0.0), false);
    // Water in a glass-walled pool.
    sim.spawn_rect(GLASS, (4.5, 0.25), (0.05, 0.5), 0.0, (0.0, 0.0));
    sim.spawn_rect(GLASS, (5.9, 0.25), (0.05, 0.5), 0.0, (0.0, 0.0));
    sim.spawn_rect(WATER, (5.2, 0.2), (1.25, 0.34), 0.0, (0.0, 0.0));
    sim.spawn_rect(ICE, (5.2, 0.6), (0.3, 0.2), 0.0, (0.0, 0.0));
}

fn ballistic_gelatine(sim: &mut Sim) {
    sim.spawn_rect(GELATINE, (3.9, 0.36), (1.6, 0.7), 0.0, (0.0, 0.0));
    fire(sim, Projectile::SteelSlug, (2.4, 0.36), (1.0, 0.0), 400.0);
}

fn limb_test(sim: &mut Sim) {
    // Bone first: the muscle fills in around it, touching but not bonded, as a tendon would not be.
    let bone = sim.spawn_rect(BONE, (3.6, 0.62), (0.08, 1.2), 0.0, (0.0, 0.0));
    let muscle = sim.spawn_rect(MUSCLE, (3.6, 0.62), (0.4, 1.22), 0.0, (0.0, 0.0));
    let pinned: Vec<u32> = bone
        .iter()
        .chain(&muscle)
        .copied()
        .filter(|&p| sim.particles[p as usize].y < 0.06)
        .collect();
    sim.anchor(&pinned);
    fire(sim, Projectile::SteelSlug, (2.6, 0.7), (1.0, 0.0), 350.0);
}

fn soft_press(sim: &mut Sim) {
    let head = sim.spawn_rect(BEDROCK, (3.2, 0.52), (3.0, 0.06), 0.0, (0.0, 0.0));
    let motor = sim.add_motor(head, (0.0, -2.0), 0.0);
    sim.motors[motor].stop_at = Some(0.11);
    sim.spawn_rect(GELATINE, (2.2, 0.25), (0.3, 0.42), 0.0, (0.0, 0.0));
    sim.spawn_rect(MUSCLE, (3.2, 0.25), (0.3, 0.42), 0.0, (0.0, 0.0));
    sim.spawn_rect(BONE, (4.2, 0.25), (0.3, 0.42), 0.0, (0.0, 0.0));
}

fn jelly_drop(sim: &mut Sim) {
    sim.spawn_rect(GELATINE, (3.2, 0.16), (1.0, 0.3), 0.0, (0.0, 0.0));
    sim.spawn_disc(STEEL, (3.2, 1.0), 0.1, (0.0, 0.0), false);
    sim.spawn_rect(GELATINE, (1.6, 0.9), (0.3, 0.3), 0.0, (0.0, 0.0));
    sim.spawn_rect(RUBBER, (4.8, 0.9), (0.3, 0.3), 0.0, (0.0, 0.0));
}

fn wrecking_ball(sim: &mut Sim) {
    let (w, h) = (0.38, 0.18);
    for row in 0..7 {
        let offset = if row % 2 == 0 { 0.0 } else { 0.5 * w };
        for column in 0..3 {
            let x = 3.6 + offset + column as f64 * (w + 0.012);
            let y = 0.1 + row as f64 * (h + 0.012);
            sim.spawn_rect(CONCRETE, (x, y), (w, h), 0.0, (0.0, 0.0));
        }
    }
    sim.spawn_disc(STEEL, (2.9, 0.6), 0.25, (20.0, 0.0), false);
}

fn domino_run(sim: &mut Sim) {
    for i in 0..12 {
        sim.spawn_rect(PLYWOOD, (1.6 + i as f64 * 0.32, 0.26), (0.05, 0.5), 0.0, (0.0, 0.0));
    }
    sim.spawn_disc(STEEL, (1.2, 0.4), 0.05, (3.5, 0.0), false);
}
