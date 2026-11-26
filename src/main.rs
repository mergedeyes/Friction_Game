use eframe::egui;
use friction_game::materials::{BEDROCK, MATERIALS, PLYWOOD};
use eframe::wgpu;
use friction_game::gpu::GpuSim;
use friction_game::gpu_draw::{GpuDraw, TARGET_FORMAT};
use friction_game::pace;
use friction_game::render::{Camera, Flash, ViewMode, render};
use friction_game::save;
use friction_game::scenes::{Projectile, SCENES, fire};
use friction_game::shapes::{Shape, ShapeKind};
use friction_game::sim::{C_MAX, H, Sim, Snapshot, TimerKind, WORLD_H, WORLD_W};
use std::path::PathBuf;
use std::time::{Duration, Instant};

const JOULES_PER_KG_TNT: f64 = 4.184e6;
/// Undo history is trimmed to this much memory.
const UNDO_BYTES: usize = 1 << 30;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tool {
    Brush,
    Rectangle,
    Erase,
    Grab,
    Cannon,
    Heat,
    Cool,
    Ignite,
    Timer,
    Pin,
}

/// What Reset goes back to.
#[derive(Clone, PartialEq)]
enum Origin {
    Blank,
    Scene(usize),
    Saved(String),
}

impl Tool {
    const ALL: [(Tool, &'static str, &'static str); 10] = [
        (Tool::Grab, "Push / grab", "Drag a whole body with the mouse and shove it into things"),
        (Tool::Cannon, "Cannon", "Press where the muzzle goes, drag to aim, release to fire"),
        (Tool::Brush, "Brush", "Paint the selected material"),
        (Tool::Rectangle, "Rectangle", "Drag out a solid block of the selected material"),
        (Tool::Ignite, "Detonator", "Set off explosives and ignite anything flammable"),
        (Tool::Timer, "Timed device", "Place timed detonators or neutron initiators; their clock runs with world time"),
        (Tool::Heat, "Torch", "Heat what is under the cursor"),
        (Tool::Cool, "Cryo", "Cool what is under the cursor"),
        (Tool::Erase, "Erase", "Remove matter"),
        (Tool::Pin, "Pin", "Click a body to make it static (it stops falling), click again to release"),
    ];
}

/// The window's picture: the GPU draws into this, or the CPU renderer uploads into it.
struct Target {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    id: egui::TextureId,
    size: (usize, usize),
}

struct App {
    sim: Sim,
    gpu: GpuSim,
    draw: GpuDraw,
    render_state: eframe::egui_wgpu::RenderState,
    target: Option<Target>,
    /// The CPU's `sim` has changes the GPU has not seen.
    gpu_stale: bool,
    /// Fission runs on the CPU: Monte Carlo neutrons do not suit the GPU, and those scenes are small.
    on_cpu: bool,
    gpu_step_ms: f64,
    frames: u64,
    origin: Origin,
    place_static: bool,
    undo: Vec<Snapshot>,
    redo: Vec<Snapshot>,
    stroke_active: bool,
    save_name: String,
    save_list: Vec<String>,
    save_status: String,
    tool: Tool,
    material: u8,
    brush_radius: f64,
    shape: Shape,
    /// Where the brush last stamped, so that holding still does not stamp again.
    last_stamp: Option<(f64, f64)>,
    timer_kind: TimerKind,
    timer_delay_ms: f64,
    timer_count: u32,
    timer_ring: f64,
    projectile: Projectile,
    muzzle_speed: f64,
    grab_strength: f64,
    time_speed: f64,
    fission_slowmo: bool,
    paused: bool,
    single_step: bool,
    view: ViewMode,
    camera: Option<Camera>,
    zoom: f64,
    pan: (f64, f64),
    drag_start: Option<(f64, f64)>,
    pixels: Vec<[u8; 4]>,
    size: (usize, usize),
    last_frame: Instant,
    /// World time the last step ran ahead of the clock; see `pace::left_over`.
    owed: f64,
    frame_ms: f64,
    step_ms: f64,
    steps_per_sec: f64,
    time_scale: f64,
    pointer_world: Option<(f64, f64)>,
    flash: Flash,
    last_paint: Instant,
}

impl App {
    fn new(render_state: eframe::egui_wgpu::RenderState) -> Self {
        let gpu = GpuSim::new(render_state.device.clone(), render_state.queue.clone());
        let draw = GpuDraw::new(&render_state.device, &render_state.queue);
        let mut app = App {
            sim: Sim::new(),
            gpu,
            draw,
            render_state,
            target: None,
            gpu_stale: true,
            on_cpu: false,
            gpu_step_ms: 0.05,
            frames: 0,
            origin: Origin::Scene(0),
            place_static: false,
            undo: Vec::new(),
            redo: Vec::new(),
            stroke_active: false,
            save_name: String::new(),
            save_list: list_saves(),
            save_status: String::new(),
            tool: Tool::Grab,
            material: PLYWOOD,
            brush_radius: 0.04,
            shape: Shape::default(),
            last_stamp: None,
            timer_kind: TimerKind::Detonator,
            timer_delay_ms: 200.0,
            timer_count: 1,
            timer_ring: 0.2,
            projectile: Projectile::SteelSlug,
            muzzle_speed: Projectile::SteelSlug.default_speed(),
            grab_strength: 1.0,
            time_speed: 1.0,
            fission_slowmo: true,
            paused: false,
            single_step: false,
            view: ViewMode::Material,
            camera: None,
            // The experiments all fit in the near corner of the world.
            zoom: 2.0,
            pan: (0.0, 0.0),
            drag_start: None,
            pixels: Vec::new(),
            size: (0, 0),
            last_frame: Instant::now(),
            owed: 0.0,
            frame_ms: 16.0,
            step_ms: 0.0,
            steps_per_sec: 0.0,
            time_scale: 0.0,
            pointer_world: None,
            flash: Flash::default(),
            last_paint: Instant::now(),
        };
        app.load_scene(0);
        app
    }

    /// Bring the CPU's copy up to date, ahead of an edit or a save.
    fn pull(&mut self) {
        if !self.on_cpu && !self.gpu_stale {
            self.gpu.store(&mut self.sim);
        }
    }

    /// About to change the world from the CPU side.
    fn touch(&mut self) {
        self.pull();
        self.gpu_stale = true;
    }

    /// Remember the world just before an action changes it.
    fn remember(&mut self) {
        self.pull();
        self.undo.push(self.sim.snapshot());
        self.redo.clear();
        let mut total: usize = self.undo.iter().map(Snapshot::bytes).sum();
        while total > UNDO_BYTES && self.undo.len() > 1 {
            total -= self.undo.remove(0).bytes();
        }
    }

    /// Back to just before the last action, paused, ready to try it differently.
    fn rewind(&mut self) {
        if let Some(snap) = self.undo.pop() {
            self.touch();
            self.redo.push(self.sim.snapshot());
            self.sim.restore(&snap);
            self.paused = true;
            self.drag_start = None;
        }
    }

    fn forward(&mut self) {
        if let Some(snap) = self.redo.pop() {
            self.touch();
            self.undo.push(self.sim.snapshot());
            self.sim.restore(&snap);
            self.paused = true;
            self.drag_start = None;
        }
    }

    fn load_scene(&mut self, index: usize) {
        self.remember();
        self.gpu_stale = true;
        self.origin = Origin::Scene(index);
        self.sim.clear();
        (SCENES[index].build)(&mut self.sim);
    }

    fn blank(&mut self) {
        self.remember();
        self.gpu_stale = true;
        self.origin = Origin::Blank;
        self.sim.clear();
    }

    fn reset(&mut self) {
        match self.origin.clone() {
            Origin::Blank => self.blank(),
            Origin::Scene(i) => self.load_scene(i),
            Origin::Saved(name) => self.load_canvas(&name),
        }
    }

    fn load_canvas(&mut self, name: &str) {
        match save::load(&save_path(name)) {
            Ok(sim) => {
                self.remember();
                self.gpu_stale = true;
                let floor = self.sim.c_floor;
                self.sim = sim;
                self.sim.c_floor = floor;
                self.origin = Origin::Saved(name.to_string());
                self.save_status = format!("Loaded {name}");
            }
            Err(e) => self.save_status = format!("Could not load {name}: {e}"),
        }
    }

    fn save_canvas(&mut self) {
        self.pull();
        let name = clean_name(&self.save_name);
        if name.is_empty() {
            self.save_status = "Type a name first".into();
            return;
        }
        match save::save(&self.sim, &save_path(&name)) {
            Ok(()) => {
                self.save_status = format!("Saved {name}");
                self.save_list = list_saves();
                self.origin = Origin::Saved(name);
            }
            Err(e) => self.save_status = format!("Could not save: {e}"),
        }
    }

    fn advance_physics(&mut self) {
        let now = Instant::now();
        let wall = now.duration_since(self.last_frame).as_secs_f64().min(0.1);
        self.last_frame = now;
        self.frame_ms += (wall * 1e3 - self.frame_ms) * 0.08;

        if self.paused && !self.single_step {
            self.steps_per_sec *= 0.9;
            self.time_scale = 0.0;
            return;
        }
        // The batch before this one stopped here for them.
        if self.sim.handover_due() {
            self.touch();
            self.sim.fire_handover_timers();
        }
        if self.gpu_stale {
            self.on_cpu = self.sim.runs_on_cpu();
            if !self.on_cpu {
                self.gpu.load(&mut self.sim);
            }
            self.gpu_stale = false;
        }
        let mut rate = self.time_speed;
        if self.fission_slowmo && (self.sim.neutrons.burst() || self.sim.neutrons.fusion_burning) {
            rate = rate.min(pace::BURST_RATE);
        }
        self.sim.time_rate = self.time_speed;
        self.sim.slow_bursts = self.fission_slowmo;
        let single = std::mem::take(&mut self.single_step);
        let started = Instant::now();
        let (t0, steps) = if self.on_cpu {
            let (t0, s0) = (self.sim.time, self.sim.steps);
            if single {
                self.sim.step();
            } else {
                let budget = Duration::from_secs_f64((wall * 0.75).clamp(0.004, 0.02));
                let goal = self.owed + pace::frame_goal(wall, rate, self.sim.max_speed);
                self.sim.advance_limited(goal, budget, pace::frame_travel(wall));
                self.owed = pace::left_over(goal, self.sim.time - t0);
            }
            (t0, (self.sim.steps - s0) as f64)
        } else {
            self.gpu.set_controls(self.sim.gravity, self.sim.c_floor);
            // The GPU runs no neutrons, so only the setting shortens its steps.
            self.gpu.set_step_cap(pace::step_cap(self.time_speed));
            if self.sim.grab.is_some() {
                self.gpu.store_light(&mut self.sim);
                self.sim.update_grab();
                if let Some(g) = &self.sim.grab {
                    self.gpu.set_grab(g.ax, g.ay);
                }
            }
            let t0 = self.gpu.stats.time;
            let s0 = self.gpu.stats.steps;
            if single {
                self.gpu.run(1, f64::MAX);
            } else {
                let st = self.gpu.stats;
                let step = st.free_dt.min(pace::step_cap(self.time_speed));
                let plan = pace::plan_frame(wall, rate, st.max_speed, step, self.gpu_step_ms, self.owed);
                let until = self.sim.next_handover(st.time + plan.goal);
                self.gpu.run_limited(plan.steps, until, plan.max_travel);
                self.owed = pace::left_over(plan.goal, self.gpu.stats.time - t0);
            }
            // Readouts and the hover probe do not need this every frame.
            self.frames += 1;
            if self.frames % 8 == 0 {
                self.gpu.store_light(&mut self.sim);
            }
            let st = self.gpu.stats;
            self.sim.time = st.time;
            self.sim.dt = st.dt;
            self.sim.c_eff = st.c_eff;
            self.sim.max_temp = st.tmax;
            self.sim.kinetic = st.kinetic;
            self.sim.max_speed = st.max_speed;
            self.sim.gas.awake = true;
            self.sim.gas.max_temp = st.gas_temp;
            (t0, (st.steps - s0) as f64)
        };
        let elapsed = started.elapsed().as_secs_f64();
        if steps > 0.0 {
            self.step_ms = pace::step_cost(self.step_ms, elapsed * 1e3 / steps);
            self.gpu_step_ms = self.step_ms.max(1e-3);
        }
        self.steps_per_sec += (steps / wall.max(1e-4) - self.steps_per_sec) * 0.1;
        let scale = (self.sim.time - t0) / wall.max(1e-4);
        self.time_scale += (scale - self.time_scale) * 0.2;
    }

    fn side_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("Friction");
        ui.small(if self.on_cpu { "Physics: CPU (fission scene)" } else { "Physics: GPU" });
        ui.horizontal(|ui| {
            if ui.button(if self.paused { "Run" } else { "Pause" }).clicked() {
                self.paused = !self.paused;
            }
            if ui.button("Step").clicked() {
                self.paused = true;
                self.single_step = true;
            }
            if ui.button("Reset").clicked() {
                self.reset();
            }
        });
        ui.horizontal(|ui| {
            let back = ui
                .add_enabled(!self.undo.is_empty(), egui::Button::new("Rewind"))
                .on_hover_text("Ctrl+Z. Back to just before your last action, paused");
            if back.clicked() {
                self.rewind();
            }
            let fwd = ui
                .add_enabled(!self.redo.is_empty(), egui::Button::new("Redo"))
                .on_hover_text("Ctrl+Y");
            if fwd.clicked() {
                self.forward();
            }
        });

        ui.separator();
        ui.label("Experiments");
        if ui
            .selectable_label(self.origin == Origin::Blank, "Blank canvas")
            .clicked()
        {
            self.blank();
        }
        let mut load = None;
        egui::Grid::new("experiments").num_columns(2).show(ui, |ui| {
            for (i, scene) in SCENES.iter().enumerate() {
                if ui
                    .selectable_label(self.origin == Origin::Scene(i), scene.name)
                    .on_hover_text(scene.blurb)
                    .clicked()
                {
                    load = Some(i);
                }
                if i % 2 == 1 {
                    ui.end_row();
                }
            }
        });
        if let Some(i) = load {
            self.load_scene(i);
        }
        if let Origin::Scene(i) = self.origin {
            ui.small(SCENES[i].blurb);
        }

        ui.separator();
        ui.label("Canvases");
        ui.horizontal(|ui| {
            ui.add(egui::TextEdit::singleline(&mut self.save_name).desired_width(150.0).hint_text("name"));
            if ui.button("Save").clicked() {
                self.save_canvas();
            }
        });
        let mut open = None;
        for name in &self.save_list {
            let current = self.origin == Origin::Saved(name.clone());
            if ui.selectable_label(current, name.as_str()).clicked() {
                open = Some(name.clone());
            }
        }
        if let Some(name) = open {
            self.load_canvas(&name);
        }
        if !self.save_status.is_empty() {
            ui.small(self.save_status.as_str());
        }

        ui.separator();
        ui.label("Tool");
        egui::Grid::new("tools").num_columns(2).show(ui, |ui| {
            for (n, (tool, name, tip)) in Tool::ALL.iter().enumerate() {
                if ui
                    .selectable_label(self.tool == *tool, *name)
                    .on_hover_text(*tip)
                    .clicked()
                {
                    self.tool = *tool;
                }
                if n % 2 == 1 {
                    ui.end_row();
                }
            }
        });

        match self.tool {
            Tool::Brush | Tool::Rectangle => {
                ui.checkbox(&mut self.place_static, "Static (does not fall)");
                ui.label("Material");
                egui::Grid::new("materials").num_columns(2).show(ui, |ui| {
                    for (i, m) in MATERIALS.iter().enumerate() {
                        if !m.drawable {
                            continue;
                        }
                        let text = egui::RichText::new(m.name).color(
                            egui::Color32::from_rgb(
                                m.color[0].saturating_add(30),
                                m.color[1].saturating_add(30),
                                m.color[2].saturating_add(30),
                            ),
                        );
                        if ui
                            .selectable_label(self.material == i as u8, text)
                            .clicked()
                        {
                            self.material = i as u8;
                        }
                        if i % 2 == 1 {
                            ui.end_row();
                        }
                    }
                });
            }
            Tool::Cannon => {
                for p in Projectile::ALL {
                    if ui.radio_value(&mut self.projectile, p, p.name()).on_hover_text(p.blurb()).changed() {
                        self.muzzle_speed = p.default_speed();
                    }
                }
                ui.add(
                    egui::Slider::new(&mut self.muzzle_speed, 10.0..=20000.0)
                        .logarithmic(true)
                        .suffix(" m/s")
                        .text("Speed"),
                );
            }
            Tool::Timer => {
                ui.radio_value(&mut self.timer_kind, TimerKind::Detonator, "Detonator")
                    .on_hover_text("Sets off explosives and lights anything flammable within its reach");
                ui.radio_value(&mut self.timer_kind, TimerKind::Initiator, "Neutron initiator")
                    .on_hover_text("A burst of neutrons into the fissile fuel within its reach");
                ui.add(
                    egui::Slider::new(&mut self.timer_delay_ms, 0.01..=5000.0)
                        .logarithmic(true)
                        .suffix(" ms")
                        .text("Delay"),
                );
                ui.add(egui::Slider::new(&mut self.timer_count, 1..=64).text("Count"))
                    .on_hover_text("More than one: evenly around a ring, all at the same moment");
                if self.timer_count > 1 {
                    ui.add(
                        egui::Slider::new(&mut self.timer_ring, 0.02..=2.0)
                            .logarithmic(true)
                            .suffix(" m")
                            .text("Ring radius"),
                    );
                }
            }
            Tool::Grab => {
                ui.add(
                    egui::Slider::new(&mut self.grab_strength, 0.1..=20.0)
                        .logarithmic(true)
                        .text("Force"),
                );
            }
            _ => {}
        }
        if matches!(
            self.tool,
            Tool::Brush | Tool::Erase | Tool::Heat | Tool::Cool | Tool::Ignite | Tool::Timer
        ) {
            ui.add(
                egui::Slider::new(&mut self.brush_radius, 0.01..=3.0)
                    .logarithmic(true)
                    .suffix(" m")
                    .text(if self.tool == Tool::Timer { "Reach" } else { "Radius" }),
            );
        }
        if matches!(self.tool, Tool::Brush | Tool::Erase) {
            ui.horizontal_wrapped(|ui| {
                for (kind, name) in ShapeKind::ALL {
                    ui.selectable_value(&mut self.shape.kind, kind, name);
                }
            });
            match self.shape.kind {
                ShapeKind::Polygon => {
                    ui.add(egui::Slider::new(&mut self.shape.points, 3..=24).text("Corners"));
                }
                ShapeKind::Star => {
                    ui.add(egui::Slider::new(&mut self.shape.points, 3..=24).text("Points"));
                    ui.add(egui::Slider::new(&mut self.shape.inner, 0.1..=0.95).text("Inner size"));
                }
                _ => {}
            }
            if self.shape.kind != ShapeKind::Circle {
                let mut degrees = self.shape.angle.to_degrees();
                if ui.add(egui::Slider::new(&mut degrees, 0.0..=360.0).suffix("°").text("Turn")).changed() {
                    self.shape.angle = degrees.to_radians();
                }
            }
            ui.add(egui::Slider::new(&mut self.shape.hollow, 0.0..=0.95).text("Hollow"))
                .on_hover_text("The size of the hole in the middle");
        }

        ui.separator();
        ui.label("View");
        ui.horizontal_wrapped(|ui| {
            for v in ViewMode::ALL {
                ui.selectable_value(&mut self.view, v, v.name());
            }
        });
        ui.label(format!("Time: 1 s = {}", format_duration(self.time_speed)));
        ui.add(
            egui::Slider::new(&mut self.time_speed, 1e-9..=1.0)
                .logarithmic(true)
                .show_value(false),
        )
        .on_hover_text("How much world time passes per real second. Heavy scenes may not reach it.");
        ui.horizontal_wrapped(|ui| {
            for (name, rate) in [
                ("1 s", 1.0),
                ("1 ms", 1e-3),
                ("100 µs", 1e-4),
                ("10 µs", 1e-5),
                ("1 µs", 1e-6),
                ("100 ns", 1e-7),
                ("1 ns", 1e-9),
            ] {
                if ui.small_button(name).clicked() {
                    self.time_speed = rate;
                }
            }
        });
        ui.checkbox(&mut self.fission_slowmo, "Slow to 1 s = 20 µs during a fission burst")
            .on_hover_text("A chain reaction is over in a blink otherwise");
        ui.add(
            egui::Slider::new(&mut self.sim.c_floor, 100.0..=C_MAX)
                .logarithmic(true)
                .suffix(" m/s")
                .text("Rigidity"),
        )
        .on_hover_text(
            "Stiffness of quiet material. Higher looks more solid and runs slower; \
             impacts always use full stiffness.",
        );
        ui.add(egui::Slider::new(&mut self.sim.gravity, 0.0..=100.0).text("Gravity m/s²"));
        if !self.sim.motors.is_empty() {
            let on = self.sim.motors.iter().all(|m| m.enabled);
            if ui.button(if on { "Stop machines" } else { "Start machines" }).clicked() {
                self.touch();
                for m in self.sim.motors.iter_mut() {
                    m.enabled = !on;
                }
            }
        }
    }

    fn readouts(&self, ui: &mut egui::Ui) {
        let s = &self.sim;
        egui::Grid::new("stats").num_columns(2).show(ui, |ui| {
            let mut row = |name: &str, value: String| {
                ui.label(name);
                ui.monospace(value);
                ui.end_row();
            };
            row("Time rate", time_rate(self.time_scale));
            row("World time", format_duration(s.time));
            row("Step", format_duration(s.dt));
            row("Stiffness", format!("{:.0} m/s", s.c_eff));
            row("Particles", format!("{}", s.alive_count()));
            row("Steps/s", format!("{:.0}", self.steps_per_sec));
            row("Step cost", format!("{:.2} ms", self.step_ms));
            row("Frame", format!("{:.1} ms", self.frame_ms));
            row("Top speed", format!("{:.0} m/s", s.max_speed));
            row("Hottest solid", format!("{:.0} K", s.max_temp));
            if s.gas.awake {
                row("Hottest gas", format!("{:.0} K", s.gas.max_temp));
            }
            row("Kinetic", format_energy(s.kinetic));
            if s.chem_energy > 0.0 {
                row("Chemical", format_energy(s.chem_energy));
            }
            for (i, m) in s.motors.iter().enumerate() {
                if let Some((label, clamp)) = &m.tribometer {
                    // The block rubs on two faces: friction force = mu * 2 * clamp load.
                    let normal = s.motors[*clamp].reaction_avg.1.abs().max(1.0);
                    let mu = m.reaction_avg.0.abs() / (2.0 * normal);
                    row(label, format!("mu {mu:.2}, {:.1} kN", m.reaction_avg.0.abs() * 1e-3));
                } else if m.clamp_force.is_none() {
                    let f = m.reaction_avg.0.hypot(m.reaction_avg.1);
                    row(&format!("Machine {} load", i + 1), format!("{:.0} kN", f * 1e-3));
                }
            }
            // The chain reaction itself only while there is fuel left for it; the yield and what
            // came of it stay up after the last of the fuel has gone.
            if !s.neutrons.fissile.is_empty() {
                row("k-effective", format!("{:.3}", s.neutrons.k_eff));
                row("Neutrons", format!("{:.2e}", s.neutrons.population));
                row("Fission power", format!("{:.2e} W", s.neutrons.power));
            }
            if !s.neutrons.fissile.is_empty() || s.neutrons.total_energy > 0.0 {
                if s.neutrons.peak_power > 0.0 {
                    row("Peak fission power", format!("{:.2e} W", s.neutrons.peak_power));
                }
                let yield_kg = s.neutrons.total_energy / JOULES_PER_KG_TNT;
                row("Total yield", format!("{yield_kg:.3} kg TNT"));
                let part = |e: f64| format!("{:.3} kg TNT", e / JOULES_PER_KG_TNT);
                if s.neutrons.plutonium_energy > 0.0 {
                    row("  of it Pu-239", part(s.neutrons.plutonium_energy));
                }
                if s.neutrons.uranium_energy > 0.0 {
                    row("  of it U-235", part(s.neutrons.uranium_energy));
                }
                if s.neutrons.fusion_energy > 0.0 {
                    row("  of it fusion", part(s.neutrons.fusion_energy));
                }
                if s.neutrons.fast_fission_energy > 0.0 {
                    row("  of it U-238", part(s.neutrons.fast_fission_energy));
                }
                if s.xrays.emitted > 0.0 {
                    row("X-ray power", format!("{:.2e} W", s.xrays.power));
                    row("X-rays into foam", part(s.xrays.to_foam));
                    row("X-rays into ablators", part(s.xrays.to_ablators));
                    if s.xrays.ablated > 0 {
                        row("Ablated particles", format!("{}", s.xrays.ablated));
                    }
                }
                // The timing check for a secondary: X-rays have to get it ready before the
                // primary's debris arrives, or it is torn up unburnt.
                let sec = s.neutrons.secondary;
                if sec.ready_at.is_some() || sec.debris_at.is_some() || sec.preheat_at.is_some() {
                    let us = |t: f64| (t - s.neutrons.first_burst.unwrap_or(0.0)) * 1e6;
                    if let Some(t) = sec.ready_at {
                        row("Secondary ready at", format!("{:+.1} us", us(t)));
                    }
                    if let Some(t) = sec.lit_at {
                        row("Secondary lit at", format!("{:+.1} us", us(t)));
                    }
                    if let Some(t) = sec.debris_at {
                        row("Debris arrived at", format!("{:+.1} us", us(t)));
                    }
                    if sec.preheated > 0 {
                        row("Fuel spoiled (preheat)", format!("{}", sec.preheated));
                    }
                    if sec.torn > 0 {
                        row("Fuel torn by debris", format!("{}", sec.torn));
                    }
                }
            }
        });
        if !s.neutrons.fissile.is_empty() {
            let k = s.neutrons.k_eff;
            let (text, color) = if k < 0.95 {
                ("SUBCRITICAL", egui::Color32::from_rgb(120, 200, 120))
            } else if k < 1.0 {
                ("NEAR CRITICAL", egui::Color32::from_rgb(230, 200, 80))
            } else {
                ("SUPERCRITICAL", egui::Color32::from_rgb(255, 80, 60))
            };
            ui.colored_label(color, egui::RichText::new(text).strong());
        }
        yield_graph(ui, &s.neutrons.history);
        if let Some((x, y)) = self.pointer_world {
            if let Some(i) = s.nearest(x, y, 2.0 * H) {
                let p = &s.particles[i];
                ui.separator();
                ui.label(MATERIALS[p.mat as usize].name);
                ui.monospace(format!(
                    "{:.0} K  {:.1} MPa\n{:.1} m/s  {} bonds{}",
                    p.temp,
                    p.stress as f64 * 1e-6,
                    p.vx.hypot(p.vy),
                    p.nbonds,
                    if p.burning { "  burning" } else { "" },
                ));
            }
        }
    }

    fn canvas(&mut self, ui: &mut egui::Ui) {
        let avail = ui.available_size();
        let aspect = (WORLD_W / WORLD_H) as f32;
        let (dw, dh) = if avail.x / avail.y > aspect {
            (avail.y * aspect, avail.y)
        } else {
            (avail.x, avail.x / aspect)
        };
        let (rect, response) =
            ui.allocate_exact_size(egui::vec2(dw, dh), egui::Sense::click_and_drag());

        // Render at most 1600 px wide: the picture is pixel art anyway.
        let w = (dw as usize).clamp(320, 1600);
        let h = (w as f64 * WORLD_H / WORLD_W) as usize;
        self.ensure_target(w, h);

        let fit = Camera::fit(w, h);
        let mut cam = Camera {
            x0: self.pan.0,
            y0: self.pan.1,
            scale: fit.scale * self.zoom,
        };

        let screen_to_px = w as f64 / rect.width() as f64;
        let to_world = |pos: egui::Pos2, cam: &Camera| {
            let sx = (pos.x - rect.left()) as f64 * screen_to_px;
            let sy = (pos.y - rect.top()) as f64 * screen_to_px;
            cam.to_world(sx, sy, h)
        };

        // Zoom about the pointer, pan with the right button.
        let hover = response.hover_pos();
        if let Some(pos) = hover {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y) as f64;
            if scroll != 0.0 {
                let before = to_world(pos, &cam);
                self.zoom = (self.zoom * (scroll * 0.003).exp()).clamp(1.0, 12.0);
                cam.scale = fit.scale * self.zoom;
                let after = to_world(pos, &cam);
                self.pan.0 += before.0 - after.0;
                self.pan.1 += before.1 - after.1;
            }
        }
        if response.dragged_by(egui::PointerButton::Secondary) {
            let d = response.drag_delta();
            self.pan.0 -= d.x as f64 * screen_to_px / cam.scale;
            self.pan.1 += d.y as f64 * screen_to_px / cam.scale;
        }
        let visible = (WORLD_W * (1.0 - 1.0 / self.zoom), WORLD_H * (1.0 - 1.0 / self.zoom));
        self.pan.0 = self.pan.0.clamp(0.0, visible.0);
        self.pan.1 = self.pan.1.clamp(0.0, visible.1);
        cam.x0 = self.pan.0;
        cam.y0 = self.pan.1;
        self.camera = Some(cam);

        self.pointer_world = hover.map(|p| to_world(p, &cam));
        self.apply_tool(&response, &cam, &to_world);

        self.paint_world(&cam, w, h);
        let painter = ui.painter_at(rect);
        if let Some(t) = &self.target {
            painter.image(
                t.id,
                rect,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                egui::Color32::WHITE,
            );
        }

        // Tool previews.
        let to_screen = |(x, y): (f64, f64)| {
            let (sx, sy) = cam.to_screen(x, y, h);
            rect.left_top() + egui::vec2((sx / screen_to_px) as f32, (sy / screen_to_px) as f32)
        };
        let stroke = egui::Stroke::new(1.5, egui::Color32::from_rgb(255, 225, 120));
        if let (Some(start), Some(now)) = (self.drag_start, self.pointer_world) {
            match self.tool {
                Tool::Cannon => {
                    painter.arrow(
                        to_screen(start),
                        to_screen(now) - to_screen(start),
                        stroke,
                    );
                }
                Tool::Rectangle => {
                    painter.rect_stroke(
                        egui::Rect::from_two_pos(to_screen(start), to_screen(now)),
                        0.0,
                        stroke,
                        egui::StrokeKind::Middle,
                    );
                }
                _ => {}
            }
        }
        if let Some(world) = self.pointer_world {
            let white = egui::Stroke::new(1.0, egui::Color32::WHITE);
            if matches!(self.tool, Tool::Brush | Tool::Erase) {
                let line = self.shape.outline(self.brush_radius);
                let points = |scale: f64| {
                    line.iter()
                        .map(|&(x, y)| to_screen((world.0 + x * scale, world.1 + y * scale)))
                        .collect::<Vec<_>>()
                };
                painter.add(egui::Shape::line(points(1.0), white));
                if self.shape.hollow > 0.0 {
                    painter.add(egui::Shape::line(points(self.shape.hollow), white));
                }
            } else if matches!(self.tool, Tool::Heat | Tool::Cool | Tool::Ignite) {
                let r = (self.brush_radius * cam.scale / screen_to_px) as f32;
                painter.circle_stroke(to_screen(world), r, white);
            } else if self.tool == Tool::Timer {
                let r = (self.brush_radius * cam.scale / screen_to_px) as f32;
                for (x, y) in self.timer_places(world) {
                    painter.circle_stroke(to_screen((x, y)), r, white);
                }
            }
        }

        // Timed devices and their clocks.
        for t in self.sim.timers.iter().filter(|t| !t.fired) {
            let color = match t.kind {
                TimerKind::Detonator => egui::Color32::from_rgb(255, 120, 70),
                TimerKind::Initiator => egui::Color32::from_rgb(120, 230, 255),
            };
            let at = to_screen((t.x, t.y));
            let r = (t.radius * cam.scale / screen_to_px) as f32;
            painter.circle_stroke(at, r, egui::Stroke::new(1.0, color));
            painter.circle_filled(at, 2.5, color);
            painter.text(
                at + egui::vec2(0.0, -r - 2.0),
                egui::Align2::CENTER_BOTTOM,
                format_duration((t.at - self.sim.time).max(0.0)),
                egui::FontId::monospace(11.0),
                color,
            );
        }

        if self.view == ViewMode::Temperature {
            painter.text(
                rect.center_top() + egui::vec2(0.0, 10.0),
                egui::Align2::CENTER_TOP,
                "Temperature: 250 K dark blue, 1500 K orange, 50 000 K white",
                egui::FontId::proportional(13.0),
                egui::Color32::WHITE,
            );
        }

        // Metre scale and time rate, always legible on the picture.
        let metre = (cam.scale / screen_to_px) as f32;
        let base = rect.left_bottom() + egui::vec2(14.0, -16.0);
        painter.line_segment(
            [base, base + egui::vec2(metre, 0.0)],
            egui::Stroke::new(2.0, egui::Color32::WHITE),
        );
        painter.text(
            base + egui::vec2(metre * 0.5, -4.0),
            egui::Align2::CENTER_BOTTOM,
            "1 m",
            egui::FontId::proportional(13.0),
            egui::Color32::WHITE,
        );
        painter.text(
            rect.right_top() + egui::vec2(-14.0, 10.0),
            egui::Align2::RIGHT_TOP,
            time_rate(self.time_scale),
            egui::FontId::monospace(20.0),
            egui::Color32::from_rgb(255, 225, 120),
        );

        // Readouts sit over the picture and let the pointer through to it.
        egui::Area::new(egui::Id::new("readouts"))
            .fixed_pos(rect.left_top() + egui::vec2(8.0, 8.0))
            .interactable(false)
            .show(ui.ctx(), |ui| {
                egui::Frame::NONE
                    .fill(egui::Color32::from_black_alpha(170))
                    .corner_radius(4.0)
                    .inner_margin(8.0)
                    .show(ui, |ui| self.readouts(ui));
            });
    }

    fn ensure_target(&mut self, w: usize, h: usize) {
        if self.target.as_ref().is_some_and(|t| t.size == (w, h)) {
            return;
        }
        let device = &self.render_state.device;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("world"),
            size: wgpu::Extent3d { width: w as u32, height: h as u32, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: TARGET_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let mut renderer = self.render_state.renderer.write();
        let id = match self.target.as_ref() {
            Some(old) => {
                renderer.update_egui_texture_from_wgpu_texture(device, &view, wgpu::FilterMode::Nearest, old.id);
                old.id
            }
            None => renderer.register_native_texture(device, &view, wgpu::FilterMode::Nearest),
        };
        drop(renderer);
        self.target = Some(Target { texture, view, id, size: (w, h) });
        self.pixels = vec![[0, 0, 0, 255]; w * h];
        self.size = (w, h);
    }

    fn paint_world(&mut self, cam: &Camera, w: usize, h: usize) {
        let now = Instant::now();
        let wall = now.duration_since(self.last_paint).as_secs_f64().min(0.1);
        self.last_paint = now;
        let flash = self.flash.update(self.sim.gas.max_temp, wall);
        let Some(target) = &self.target else { return };
        if self.on_cpu || self.gpu_stale {
            render(&self.sim, cam, self.view, &mut self.pixels, w, h, flash);
            self.render_state.queue.write_texture(
                target.texture.as_image_copy(),
                bytemuck::cast_slice(&self.pixels),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w as u32 * 4),
                    rows_per_image: None,
                },
                wgpu::Extent3d { width: w as u32, height: h as u32, depth_or_array_layers: 1 },
            );
        } else {
            self.draw.draw(&self.gpu, cam, self.view, &target.view, w as u32, h as u32, flash);
        }
    }

    /// Where the timed devices would go for the pointer at `center`.
    fn timer_places(&self, center: (f64, f64)) -> Vec<(f64, f64)> {
        if self.timer_count <= 1 {
            return vec![center];
        }
        (0..self.timer_count)
            .map(|n| {
                let a = n as f64 / self.timer_count as f64 * std::f64::consts::TAU;
                (center.0 + self.timer_ring * a.cos(), center.1 + self.timer_ring * a.sin())
            })
            .collect()
    }

    fn apply_tool(
        &mut self,
        response: &egui::Response,
        cam: &Camera,
        to_world: &dyn Fn(egui::Pos2, &Camera) -> (f64, f64),
    ) {
        let world = response.interact_pointer_pos().map(|p| to_world(p, cam));
        let primary_down = response.is_pointer_button_down_on()
            && response.ctx.input(|i| i.pointer.primary_down());
        let released = response.drag_stopped_by(egui::PointerButton::Primary);
        let r = self.brush_radius;

        if primary_down && world.is_some() && !matches!(self.tool, Tool::Cannon | Tool::Rectangle | Tool::Timer) {
            // Grabbing only needs a full sync when it starts; everything else edits every frame.
            if self.tool != Tool::Grab || !self.stroke_active {
                self.touch();
            }
        }
        if primary_down && world.is_some() && !self.stroke_active {
            self.stroke_active = true;
            // Cannon and rectangle change the world only when the button comes up.
            if !matches!(self.tool, Tool::Cannon | Tool::Rectangle | Tool::Timer) {
                self.remember();
            }
        }
        if !response.ctx.input(|i| i.pointer.primary_down()) {
            self.stroke_active = false;
            self.last_stamp = None;
        }

        if let (Some((x, y)), true) = (world, primary_down) {
            match self.tool {
                Tool::Brush => {
                    let moved = self.last_stamp.is_none_or(|(a, b)| (x - a).hypot(y - b) >= H);
                    if moved {
                        self.last_stamp = Some((x, y));
                        let shape = self.shape;
                        let inside = move |dx: f64, dy: f64| shape.contains(dx, dy, r);
                        let list = self.sim.spawn_shape(self.material, (x, y), (r, r), 0.0, (0.0, 0.0), 0, true, &inside);
                        if self.material == BEDROCK || self.place_static {
                            self.sim.anchor(&list);
                        }
                    }
                }
                Tool::Pin => {
                    if self.drag_start.is_none() {
                        self.drag_start = Some((x, y));
                        self.sim.toggle_static(x, y);
                    }
                }
                Tool::Erase => {
                    let shape = self.shape;
                    self.sim.erase_shape(x, y, r, &shape);
                }
                Tool::Heat => self.sim.add_heat(x, y, r, 40.0),
                Tool::Cool => self.sim.add_heat(x, y, r, -40.0),
                Tool::Ignite => self.sim.trigger(x, y, r),
                Tool::Grab => {
                    if self.sim.grab.is_none() && self.drag_start.is_none() {
                        self.drag_start = Some((x, y));
                        self.sim.begin_grab(x, y, self.grab_strength);
                    }
                    if let Some(g) = self.sim.grab.as_mut() {
                        g.target = (x, y);
                        g.strength = self.grab_strength;
                    }
                }
                Tool::Cannon | Tool::Rectangle | Tool::Timer => {
                    if self.drag_start.is_none() {
                        self.drag_start = Some((x, y));
                    }
                }
            }
        }

        let up = !response.ctx.input(|i| i.pointer.primary_down());
        if released || (up && self.drag_start.is_some()) {
            if let Some(start) = self.drag_start.take() {
                let end = self.pointer_world.unwrap_or(start);
                match self.tool {
                    Tool::Cannon => {
                        let dir = (end.0 - start.0, end.1 - start.1);
                        if dir.0.hypot(dir.1) > 0.01 {
                            self.touch();
                            self.remember();
                            fire(&mut self.sim, self.projectile, start, dir, self.muzzle_speed);
                        }
                    }
                    Tool::Timer => {
                        self.touch();
                        self.remember();
                        for (x, y) in self.timer_places(start) {
                            self.sim.add_timer(self.timer_kind, x, y, r, self.timer_delay_ms * 1e-3);
                        }
                    }
                    Tool::Rectangle => {
                        let center = ((start.0 + end.0) * 0.5, (start.1 + end.1) * 0.5);
                        let size = ((end.0 - start.0).abs(), (end.1 - start.1).abs());
                        if size.0 > H && size.1 > H {
                            self.touch();
                            self.remember();
                            let list =
                                self.sim
                                    .spawn_rect(self.material, center, size, 0.0, (0.0, 0.0));
                            if self.material == BEDROCK || self.place_static {
                                self.sim.anchor(&list);
                            }
                        }
                    }
                    Tool::Grab => {
                        self.touch();
                        self.sim.end_grab();
                    }
                    _ => {}
                }
            }
        }
    }

    fn keyboard(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        let (undo, redo) = ctx.input(|i| {
            let z = i.modifiers.command && i.key_pressed(egui::Key::Z);
            let y = i.modifiers.command && i.key_pressed(egui::Key::Y);
            (z && !i.modifiers.shift, y || (z && i.modifiers.shift))
        });
        if undo {
            self.rewind();
        }
        if redo {
            self.forward();
        }
        ctx.input(|i| {
            if i.key_pressed(egui::Key::Space) {
                self.paused = !self.paused;
            }
            if i.key_pressed(egui::Key::Period) {
                self.paused = true;
                self.single_step = true;
            }
        });
        // Typing a canvas name must not trigger shortcuts.
        if !ctx.egui_wants_keyboard_input() && ctx.input(|i| i.key_pressed(egui::Key::R)) {
            self.reset();
        }
    }
}

fn save_path(name: &str) -> PathBuf {
    PathBuf::from("saves").join(format!("{name}.canvas"))
}

/// Only characters that are safe in a file name, so a name can never leave the saves folder.
fn clean_name(name: &str) -> String {
    name.chars()
        .filter(|c| c.is_alphanumeric() || matches!(c, ' ' | '-' | '_'))
        .collect::<String>()
        .trim()
        .to_string()
}

fn list_saves() -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir("saves")
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let path = e.path();
            if path.extension()? != "canvas" {
                return None;
            }
            Some(path.file_stem()?.to_str()?.to_string())
        })
        .collect();
    names.sort();
    names
}

fn time_rate(scale: f64) -> String {
    if scale <= 0.0 {
        "idle".into()
    } else {
        format!("1 s = {}", format_duration(scale))
    }
}

/// A duration in whichever unit reads best.
fn format_duration(seconds: f64) -> String {
    let (value, unit) = if seconds >= 1.0 {
        (seconds, "s")
    } else if seconds >= 1e-3 {
        (seconds * 1e3, "ms")
    } else if seconds >= 1e-6 {
        (seconds * 1e6, "µs")
    } else {
        (seconds * 1e9, "ns")
    };
    if value >= 100.0 {
        format!("{value:.0} {unit}")
    } else if value >= 10.0 {
        format!("{value:.1} {unit}")
    } else {
        format!("{value:.2} {unit}")
    }
}

/// Total yield over the burst, with the fusion part under it. Only the burst itself is shown: the
/// slow trickle from stray neutrons before it, and the long quiet after it, are cut off.
fn yield_graph(ui: &mut egui::Ui, history: &[(f64, f32, f32)]) {
    let Some(&(_, last, _)) = history.last() else { return };
    if last <= 0.0 || history.len() < 2 {
        return;
    }
    // From where the yield reached a thousandth of its total to where it stopped growing.
    let start = history.iter().position(|p| p.1 >= last * 1e-3).unwrap_or(0);
    let shown = &history[start..];
    let (t0, t1) = (shown[0].0, shown[shown.len() - 1].0);
    let span = (t1 - t0).max(1e-9);
    let t_max = t1 + 0.15 * span;
    let fused = shown.iter().any(|p| p.2 > 0.0);

    ui.add_space(4.0);
    let total_kg = last as f64 / JOULES_PER_KG_TNT;
    ui.label(egui::RichText::new(format!("Yield over {}: {total_kg:.3} kg TNT", format_duration(span))).small());
    let (rect, _) = ui.allocate_exact_size(egui::vec2(250.0, 70.0), egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 2.0, egui::Color32::from_black_alpha(120));
    let to_screen = |t: f64, e: f32| {
        egui::pos2(
            rect.left() + ((t - t0) / (t_max - t0)) as f32 * rect.width(),
            rect.bottom() - (e / last) * (rect.height() - 4.0) - 2.0,
        )
    };
    let mut total: Vec<egui::Pos2> = shown.iter().map(|p| to_screen(p.0, p.1)).collect();
    total.push(to_screen(t_max, last));
    painter.add(egui::Shape::line(total, egui::Stroke::new(1.5, egui::Color32::from_rgb(255, 200, 90))));
    if fused {
        let last_fused = shown[shown.len() - 1].2;
        let mut fusion: Vec<egui::Pos2> = shown.iter().map(|p| to_screen(p.0, p.2)).collect();
        fusion.push(to_screen(t_max, last_fused));
        painter.add(egui::Shape::line(fusion, egui::Stroke::new(1.5, egui::Color32::from_rgb(110, 170, 255))));
        painter.text(
            rect.left_top() + egui::vec2(4.0, 2.0),
            egui::Align2::LEFT_TOP,
            "total",
            egui::FontId::monospace(10.0),
            egui::Color32::from_rgb(255, 200, 90),
        );
        painter.text(
            rect.left_top() + egui::vec2(44.0, 2.0),
            egui::Align2::LEFT_TOP,
            "fusion",
            egui::FontId::monospace(10.0),
            egui::Color32::from_rgb(110, 170, 255),
        );
    }
}

fn format_energy(j: f64) -> String {
    if j >= 1e6 {
        format!("{:.1} MJ", j * 1e-6)
    } else if j >= 1e3 {
        format!("{:.1} kJ", j * 1e-3)
    } else {
        format!("{j:.0} J")
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.keyboard(&ctx);
        self.advance_physics();
        egui::Panel::left("controls")
            .exact_size(250.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| self.side_panel(ui));
            });
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(egui::Color32::from_rgb(10, 11, 14)))
            .show(ui, |ui| self.canvas(ui));
        ctx.request_repaint();
    }
}

fn main() -> eframe::Result {
    // Fission scenes still run on the CPU. Keep a couple of cores for the compositor and driver.
    let threads = std::thread::available_parallelism()
        .map(|n| n.get().saturating_sub(2).max(1))
        .unwrap_or(4);
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .ok();

    let mut setup = eframe::egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    // The dispatch sizes come from our own shader, which is what this check would re-verify.
    setup
        .instance_descriptor
        .flags
        .remove(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL);
    setup.power_preference = wgpu::PowerPreference::HighPerformance;
    setup.device_descriptor = std::sync::Arc::new(|adapter: &wgpu::Adapter| wgpu::DeviceDescriptor {
        label: Some("friction"),
        required_limits: friction_game::gpu::required_limits(adapter),
        ..Default::default()
    });
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Friction")
            .with_inner_size([1500.0, 860.0]),
        renderer: eframe::Renderer::Wgpu,
        wgpu_options: eframe::egui_wgpu::WgpuConfiguration {
            wgpu_setup: eframe::egui_wgpu::WgpuSetup::CreateNew(setup),
            ..Default::default()
        },
        ..Default::default()
    };
    eframe::run_native(
        "Friction",
        options,
        Box::new(|cc| {
            let state = cc
                .wgpu_render_state
                .clone()
                .ok_or("Friction needs a GPU with Vulkan support")?;
            Ok(Box::new(App::new(state)))
        }),
    )
}
