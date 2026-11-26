# Friction

A 2D physics sandbox in Rust: push things into one another, shoot them, crush them, blow them up.

    cargo run --release

Controls: pick an experiment or tool in the left panel. Space pauses, `.` steps, `R` resets,
Ctrl+Z rewinds to just before your last action (paused), Ctrl+Y redoes, the mouse wheel zooms,
right-drag pans. Canvases are saved in `saves/`.

## What is simulated

- **Solids**: a lattice of 1 cm particles joined by bonds that have real stiffness and strength,
  yield, and tear. All plastic work becomes heat.
- **Friction**: stateful Coulomb contacts (static and sliding). Slip work becomes heat.
- **Heat**: conduction, radiation, softening, melting, boiling, burning.
- **Air**: compressible gas grid, so blast waves, fireballs and smoke are real flow.
- **Explosives**: detonation fronts travel at the material's detonation velocity.
- **Fission and fusion**: Monte Carlo neutron transport, so criticality follows from geometry and
  compression. X-rays from a burst reflect, ablate and burn foam to plasma, and a secondary lights
  only if they squeeze it before the primary's debris arrives. See `nuclear_sim.md`.

Time slows down by itself when something fast or heavily loaded is happening, because the
solver has to take smaller steps. The rate is shown in the top right corner.

Runs are reproducible: the solver picks every step from the state of the world and the time-rate
setting, and frame times only decide how many steps happen before the next picture. A stalled
frame or a slower machine with the same GPU and driver give the same world, step for step. In slow
motion steps get shorter so that something moves every frame, so a run watched at a different
time rate comes out slightly differently. What you do with the mouse lands between frames, so it
varies from run to run too.

## Where it runs

The physics runs on the GPU through compute shaders, so a Vulkan-capable GPU is required. Scenes
containing uranium run on the CPU instead, because Monte Carlo neutrons do not suit a GPU. The
panel shows which one is active.

## How realistic is it?

    scripts/check.sh                           # everything below; run it after physics changes
    cargo test --release                       # behaviour checks, CPU and GPU solver
    cargo run --release --example validate     # simulated vs reference values, on both solvers
    cargo run --release --example energy       # where the energy of each scene and impact goes
    cargo run --release --example gpu_bench    # speed, and GPU time for each kind of pass
    cargo run --release --example sleep_bench  # what particle sleeping saves, and that it changes nothing

The Rigidity slider trades stiffness of quiet material for speed: 250 runs quiet scenes about three
times faster, but hard things bounce more and particles stop going to sleep.

Known limits: the world is 2D and 1 cm thick at 1 cm resolution, so a sheet thinner than about
3 cm is coarse. Blast effects are stronger than in open 3D air. Thermal processes and burn rates
are sped up on purpose. Neutron cross sections are tuned so that critical masses fit the map.

Performance note: `.cargo/config.toml` builds for this machine's exact CPU, so a binary built
here may not run on an older one. Delete that file to build a portable binary.
