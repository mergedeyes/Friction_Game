// The physics, on the GPU. Same model as src/sim.rs and src/gas.rs; tests compare the two.
//
// Every particle computes its own forces from the state of the previous step, so nothing has to
// be summed across threads. A bond or contact therefore exists twice, once per end, and both ends
// work out the same values. All state lives in one buffer per kind with two sides, `side` picks
// which one is being read, so no bind groups change between steps and a whole batch of steps can
// run without the CPU, including the adaptive time step.
//
// Positions are 32-bit fixed point: an f32 metre would put about 85 MPa of noise into steel.

struct Core {
    ix: i32, iy: i32, cx: f32, cy: f32,
    vx: f32, vy: f32, temp: f32, latent: f32,
    nx: f32, ny: f32, stress: f32, fuel: f32,
    size: f32, floor_fn: f32, floor_tx: f32, flags: u32,
}

struct BondSlot {
    other: u32, rest: f32, strength: f32, stiffness: f32,
    f: f32, f_mean: f32, l_prev: f32, eps: f32,
}

struct ContactSlot {
    other: u32, fnorm: f32, r_prev: f32, tx: f32,
    ty: f32, flat: f32,
}

struct Cell { rho: f32, mx: f32, my: f32, e: f32, smoke: f32, count: f32, wx: f32, wy: f32 }

struct Mat {
    density: f32, young: f32, k: f32, mass: f32,
    cap_t: f32, cap_c: f32, frac: f32, mu: f32,
    melt: f32, boil: f32, latent: f32, ignite: f32,
    burn_energy: f32, burn_rate: f32, burn_self: f32, residue: f32,
    cp: f32, cond: f32, cohesion: f32, damping: f32,
    contact_damping: f32, strain_limit: f32, vapor_mass: f32, det_energy: f32,
    det_velocity: f32, det_shock: f32, c_mat: f32, heat_cap: f32,
    // Set by `control` each step:
    k_eff: f32, damp: f32, relax: f32, hysteresis: f32,
    contact_zeta: f32, shock_q: f32, cond_reacted: f32, flash: f32,
}

struct Motor {
    cix: i32, ciy: i32, ccx: f32, ccy: f32,
    vx: f32, vy: f32, angle: f32, omega: f32,
    enabled: f32, stop_in: f32, clamp: f32, mass: f32,
    rx: f32, ry: f32, avg_x: f32, avg_y: f32,
    radius: f32, pad0: f32, pad1: f32, pad2: f32,
}

struct Globals {
    n: u32, side: u32, contact_side: u32, gas_side: u32,
    steps: u32, time_ms: u32, time_frac: f32, dt: f32,
    c_eff: f32, c_floor: f32, gravity: f32, stop_frac: f32,
    moved: f32, gas_acc: f32, gas_dt: f32, max_wave: f32,
    wall_speed: f32, gas_speed: f32, gas_temp: f32, tmax: f32,
    v_touching: f32, v_any: f32, v_motor: f32, overload: f32,
    grab_ax: f32, grab_ay: f32, kinetic: f32, soft_dirty: u32,
    since_rebuild: u32, force_rebuild: u32, n_motors: u32, rebuilds: u32,
    fastest: f32, flying2: f32, full_search: u32, ncell: u32,
    gas_limit: f32, overflows: atomic<u32>, travel_left: f32, free_dt: f32,
    can_sleep: u32, wake_until: u32, check_every: u32, mats_stale: u32,
    used_mats: u32, stop_ms: u32, halted: u32,
    rechoose: u32, wanted_every: u32, max_dt: f32,
}

struct Stats {
    v_touching: atomic<i32>, v_any: atomic<i32>, overload: atomic<i32>, tmax: atomic<i32>,
    breaks: atomic<i32>, kinetic: atomic<i32>, wall_speed: atomic<i32>, max_wave: atomic<i32>,
    gas_speed: atomic<i32>, gas_temp: atomic<i32>, kinetic_kj: atomic<i32>, reacting: atomic<i32>,
    reaction: array<atomic<i32>, 32>,
}

struct Indirect { x: u32, y: u32, z: u32 }

@group(0) @binding(0) var<storage, read_write> g: Globals;
@group(0) @binding(1) var<storage, read_write> mats: array<Mat>;
@group(0) @binding(2) var<storage, read_write> core: array<Core>;
@group(0) @binding(3) var<storage, read_write> bonds: array<BondSlot>;
@group(0) @binding(4) var<storage, read_write> contacts: array<ContactSlot>;
@group(0) @binding(5) var<storage, read_write> head: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> next: array<u32>;
@group(0) @binding(7) var<storage, read_write> gas: array<Cell>;
@group(0) @binding(8) var<storage, read_write> air: array<atomic<i32>>;
@group(0) @binding(9) var<storage, read_write> motors: array<Motor>;
@group(0) @binding(10) var<storage, read_write> stats: Stats;
@group(0) @binding(11) var<storage, read_write> indirect: array<Indirect>;
@group(0) @binding(12) var<storage, read_write> locals: array<vec2<i32>>;

const NONE: u32 = 0xffffffffu;
const F_MAT: u32 = 0xffu;
const F_BONDS_SHIFT: u32 = 8u;
const F_ALIVE: u32 = 1u << 12u;
const F_BURNING: u32 = 1u << 13u;
const F_PENDING: u32 = 1u << 14u;
const F_EXPLODED: u32 = 1u << 15u;
const F_GRABBED: u32 = 1u << 16u;
const F_ASLEEP: u32 = 1u << 31u;
const F_GROUP_SHIFT: u32 = 18u;
const STATIC_GROUP: u32 = 0x1fffu;
const WALL_COUNT: f32 = 3.0;
const AIR_MASS: f32 = 1e9; const AIR_ENERGY: f32 = 100.0; const AIR_SMOKE: f32 = 1e9;
// Per cell: mass, energy, smoke, momentum x and y, occupants, wall velocity x and y, then the high
// parts of energy (8) and momentum (9, 10).
const AIR_CH: u32 = 12u; const AIR_HIGH: f32 = 65536.0;
// Channel 11 is not handed over and not cleared: the last step anything happened here.
const AIR_STIRRED: u32 = 11u;
const AIR_MOM: f32 = 1e6; const AIR_VEL: f32 = 100.0;

fn group_of(f: u32) -> u32 { return (f & ~F_ASLEEP) >> F_GROUP_SHIFT; }
fn mat_of(f: u32) -> u32 { return f & F_MAT; }
fn nbonds_of(f: u32) -> u32 { return (f >> F_BONDS_SHIFT) & 15u; }
fn alive(f: u32) -> bool { return (f & F_ALIVE) != 0u; }
fn cell_index(ix: i32, iy: i32) -> i32 {
    let x = f32(ix) * Q; let y = f32(iy) * Q;
    let cx = i32(floor(x / GAS_DX)); let cy = i32(floor(y / GAS_DX));
    if (cx < 0 || cy < 0 || cx >= GAS_W || cy >= GAS_H) { return -1; }
    return cy * GAS_W + cx;
}
fn grid_coord(ix: i32, iy: i32) -> vec2<i32> {
    let x = f32(ix) * Q; let y = f32(iy) * Q;
    return vec2<i32>(
        clamp(i32((x - GRID_X0) / GRID_CELL), 0, GRID_W - 1),
        clamp(i32((y - GRID_Y0) / GRID_CELL), 0, GRID_H - 1));
}
// Air up to PRODUCTS_RHO_LOW, detonation products by PRODUCTS_RHO_HIGH; see gas.rs.
fn products_s(rho: f32) -> f32 {
    return clamp((rho - PRODUCTS_RHO_LOW) / (PRODUCTS_RHO_HIGH - PRODUCTS_RHO_LOW), 0.0, 1.0);
}
fn gruneisen(rho: f32) -> f32 {
    let s = products_s(rho);
    return GAMMA - 1.0 + PRODUCTS_EXTRA * s * s * (3.0 - 2.0 * s);
}
fn sound_speed(rho: f32, p: f32) -> f32 {
    let g = gruneisen(rho);
    let s = products_s(rho);
    let slope = PRODUCTS_EXTRA * 6.0 * s * (1.0 - s) / (PRODUCTS_RHO_HIGH - PRODUCTS_RHO_LOW);
    return sqrt(p / rho * (g + 1.0 + rho * slope / g));
}
fn pressure(c: Cell) -> f32 {
    return max(gruneisen(c.rho) * (c.e - 0.5 * (c.mx * c.mx + c.my * c.my) / c.rho), P_FLOOR);
}
fn temperature(c: Cell) -> f32 {
    return pressure(c) * (GAMMA - 1.0) / gruneisen(c.rho) / (c.rho * R_AIR);
}
// A cell's count is occupants, plus exposed occupants / OCCUPANT.
fn exposed_of(count: f32) -> f32 { return fract(count) * OCCUPANT; }

fn densify(r: f32, rest: f32) -> f32 {
    let squeeze = 1.0 - r / rest;
    if (squeeze < 0.03) { return 1.0; }
    return 1.0 + (squeeze - 0.03) * 25.0;
}
// An f32 near room temperature resolves 3e-5 K, and a slowly sliding particle warms by 2e-7 K a
// step: added plainly, friction heat never arrives at all. So count in whole units of what the
// number can show, and pay the fraction as one more unit that often: right on average.
fn warm(temp: f32, delta: f32, i: u32) -> f32 {
    let unit = ldexp(1.0, frexp(temp).exp - 24);
    let units = delta / unit;
    var whole = floor(units);
    var h = (i * 2654435761u) ^ (g.steps * 2246822519u);
    h = (h ^ (h >> 15u)) * 2246822507u;
    h = h ^ (h >> 13u);
    if (f32(h >> 8u) * 5.9604645e-8 < units - whole) { whole += 1.0; }
    return temp + whole * unit;
}
fn conductance(cold: f32, reacted: f32, fuel: f32) -> f32 {
    return select(cold, max(cold, reacted), fuel < 1.0);
}
fn thermal_softening(t: f32, melt: f32) -> f32 {
    if (t < 400.0 || melt > 1e29) { return 1.0; }
    return clamp((melt - t) / (melt - T_ROOM), 0.02, 1.0);
}

// ------------------------------------------------------------------ one step's control logic

@compute @workgroup_size(1)
fn control() {
    let n = g.n;
    // This batch has gone as far as it may, or the CPU has to plan more looks at contacts and air:
    // the remaining steps do nothing at all, so where a batch ends never shows in the world.
    // Limiting the step instead would make every run different.
    g.halted = select(0u, 1u, g.travel_left <= 0.0 || g.time_ms > g.stop_ms
        || (g.time_ms == g.stop_ms && g.time_frac >= g.stop_frac) || g.rechoose != 0u);
    if (g.halted != 0u) { return; }
    // Last step's writes become this step's reads.
    if (g.steps > 0u) { g.side = 1u - g.side; }
    let v_t = f32(atomicExchange(&stats.v_touching, 0)) * 0.001;
    let v_a = f32(atomicExchange(&stats.v_any, 0)) * 0.001;
    let over = f32(atomicExchange(&stats.overload, 0)) * 0.001;
    let tm = atomicExchange(&stats.tmax, 0);
    let broke = atomicExchange(&stats.breaks, 0);
    let ke = atomicExchange(&stats.kinetic, 0);
    let ke_kj = atomicExchange(&stats.kinetic_kj, 0);
    if (g.steps > 0u) {
        g.v_touching = v_t; g.v_any = max(v_a, 0.0); g.overload = over;
        g.tmax = f32(tm); g.kinetic = f32(ke_kj) * 1000.0 + f32(ke) * 0.1;
    }
    if (broke != 0) { g.soft_dirty = 1u; }
    g.moved += max(max(g.v_touching, g.v_any), g.v_motor) * g.dt;

    // Machines.
    var v_motor = 0.0;
    for (var m = 0u; m < g.n_motors; m++) {
        var mo = motors[m];
        let rx = f32(atomicExchange(&stats.reaction[m * 2u], 0));
        let ry = f32(atomicExchange(&stats.reaction[m * 2u + 1u], 0));
        if (mo.stop_in < 1e9) {
            mo.stop_in -= g.dt;
            if (mo.stop_in <= 0.0) { mo.enabled = 0.0; }
        }
        if (mo.enabled > 0.5) {
            if (mo.clamp != 0.0) {
                mo.vy += (mo.ry + mo.clamp) / mo.mass * g.dt;
                mo.vy *= 1.0 - min(g.dt * 400.0, 0.5);
            }
            let dx = mo.vx * g.dt / Q + mo.ccx;
            let dy = mo.vy * g.dt / Q + mo.ccy;
            let rdx = round(dx); let rdy = round(dy);
            mo.cix += i32(rdx); mo.ciy += i32(rdy);
            mo.ccx = dx - rdx; mo.ccy = dy - rdy;
            mo.angle = (mo.angle + mo.omega * g.dt) % 6.283185307;
            v_motor = max(v_motor, length(vec2<f32>(mo.vx, mo.vy)) + abs(mo.omega) * mo.radius);
        }
        mo.rx = rx; mo.ry = ry;
        let blend = min(g.dt * 300.0, 1.0);
        mo.avg_x += (rx - mo.avg_x) * blend;
        mo.avg_y += (ry - mo.avg_y) * blend;
        motors[m] = mo;
    }
    g.v_motor = v_motor;

    // Wave speed: follow the fastest thing, and the heaviest load.
    let fastest = max(max(g.v_touching, g.v_any), g.v_motor);
    var target_c = max(max(C_PER_SPEED * g.v_touching, 2.0 * g.v_any), g.c_floor);
    target_c = max(target_c, 1.5 * g.gas_speed);
    target_c = max(target_c, C_PER_SPEED * g.v_motor);
    if (g.overload > 1.0) {
        target_c = max(target_c, g.c_eff * min(sqrt(g.overload), 1.05));
    } else if (g.overload > 0.5) {
        target_c = max(target_c, g.c_eff);
    }
    target_c = min(target_c, C_MAX);
    let progress = clamp(g.dt * g.c_eff / (CFL * H), 0.0, 1.0);
    let c_before = g.c_eff;
    g.c_eff = max(target_c, g.c_eff * (1.0 - 0.002 * progress));
    // Stored forces follow stiffness step by step, and whatever sleeps would miss that.
    if (abs(g.c_eff - c_before) > 1e-4 * c_before || atomicExchange(&stats.reacting, 0) != 0) {
        g.wake_until = g.steps + SLEEP_AFTER;
    }
    var dt = CFL * H / g.c_eff;
    // Include what was charged since the air last looked: it is about to be this fast.
    let charged = f32(atomicLoad(&stats.max_wave));
    let gas_limit = 0.4 * GAS_DX / max(max(g.max_wave, charged), 340.0 + g.wall_speed);
    // The air only moves on every so many steps, all of them at once, and must stay within its
    // limit doing it. An explosion can start partway through a batch that was planned as quiet.
    dt = min(dt, gas_limit / f32(max(g.check_every, 1u)));
    if (fastest > 0.0) { dt = min(dt, 0.2 * H / fastest); }
    g.free_dt = dt;
    // Slow motion: shorter steps, so the world moves on a little every frame.
    dt = min(dt, g.max_dt);
    if (fastest > 0.0) { g.travel_left -= fastest * dt; }
    g.dt = dt;

    // Material stiffness for this step. Only when it changes, and once more to settle `relax`.
    if (g.steps == 0u || g.c_eff != c_before) { g.mats_stale = 2u; }
    let mats_count = select(0u, N_MAT, g.mats_stale > 0u);
    if (g.mats_stale > 0u) { g.mats_stale -= 1u; }
    for (var i = 0u; i < mats_count; i++) {
        // While the wave speed settles this runs every step, and most materials are not in the world.
        if ((g.used_mats >> i) & 1u) == 0u { continue; }
        var m = mats[i];
        let scale = min(pow(g.c_eff / m.c_mat, 2.0), 1.0);
        let root = sqrt(scale);
        let k_eff = m.k * scale;
        m.relax = select(1.0, min(sqrt(k_eff / m.k_eff), 1.0), m.k_eff > 0.0);
        m.k_eff = k_eff;
        // More than this and a step's correction overshoots: rounding noise grows until bonds fail.
        let longest_dt = CFL * H / g.c_eff;
        m.damp = min(2.0 * (m.damping + 0.7 * (1.0 - root)) * sqrt(k_eff * m.mass * 0.5), DAMP_LIMIT * m.mass / longest_dt);
        m.contact_zeta = min(m.contact_damping + 0.5 * (1.0 - root), 1.0);
        m.hysteresis = 2.5 * (1.0 - root);
        m.shock_q = 2.0 * m.density * H * DEPTH;
        mats[i] = m;
    }

    g.since_rebuild += 1u;
    g.fastest = fastest;
    g.gas_limit = gas_limit;
    // How often contacts and air need a look. Fewer steps between looks than planned ends the batch.
    let room = u32(floor(gas_limit / (CFL * H / max(g.c_eff, 1.0))));
    g.wanted_every = max(min(select(8u, 2u, max(g.v_touching, g.v_any) > 50.0), room), 1u);
    if (g.wanted_every < g.check_every) { g.rechoose = 1u; }
    g.gas_acc += dt;
    g.steps += 1u;
    g.time_frac += dt;
    if (g.time_frac >= 0.001) { g.time_frac -= 0.001; g.time_ms += 1u; }
}

// Runs every few steps: decides whether the contact list and the air get a turn this time.
@compute @workgroup_size(1)
fn control_check() {
    let n = g.n;
    if (g.halted != 0u) {
        for (var i = 0u; i < 4u; i++) { indirect[i] = Indirect(0u, 1u, 1u); }
        return;
    }
    let fastest = g.fastest;
    let rebuild = g.force_rebuild != 0u || g.moved >= 0.45 * SKIN
        || (g.soft_dirty != 0u && g.since_rebuild >= BREAK_REBUILD_STEPS);
    let flying = max(FULL_SEARCH_SPEED, 0.2 * fastest);
    g.flying2 = flying * flying;
    g.full_search = select(0u, 1u, fastest > FULL_SEARCH_SPEED);
    if (rebuild) {
        g.contact_side = 1u - g.contact_side;
        g.moved = 0.0; g.soft_dirty = 0u; g.since_rebuild = 0u; g.force_rebuild = 0u;
        g.rebuilds += 1u;
    }
    let groups_n = (n + 63u) / 64u;
    let grid_groups = u32((GRID_W * GRID_H + 255) / 256);
    indirect[0] = Indirect(select(0u, grid_groups, rebuild), 1u, 1u);
    indirect[1] = Indirect(select(0u, groups_n, rebuild), 1u, 1u);

    let run_gas = g.gas_acc >= 0.5 * g.gas_limit;
    let cell_groups = (g.ncell + 63u) / 64u;
    indirect[2] = Indirect(select(0u, cell_groups, run_gas), 1u, 1u);
    indirect[3] = Indirect(select(0u, groups_n, run_gas), 1u, 1u);
    if (run_gas) { g.gas_dt = g.gas_acc; g.gas_acc = 0.0; }
}

// ------------------------------------------------------------------ contact search

@compute @workgroup_size(256)
fn grid_clear(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < u32(GRID_W * GRID_H)) { atomicStore(&head[id.x], NONE); }
}

@compute @workgroup_size(64)
fn grid_insert(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= g.n) { return; }
    let p = core[i + g.side * g.n];
    if (!alive(p.flags)) { return; }
    if (g.full_search == 0u && nbonds_of(p.flags) >= 6u) { return; }
    let c = grid_coord(p.ix, p.iy);
    next[i] = atomicExchange(&head[u32(c.y * GRID_W + c.x)], i);
}

fn is_query(p: Core) -> bool {
    return nbonds_of(p.flags) < 6u || p.vx * p.vx + p.vy * p.vy > g.flying2;
}

@compute @workgroup_size(64)
fn contact_search(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= g.n) { return; }
    let n = g.n;
    let write_base = (i + g.contact_side * n) * MAX_CONTACTS;
    let read_base = (i + (1u - g.contact_side) * n) * MAX_CONTACTS;
    let p = core[i + g.side * n];
    var count = 0u;
    if (alive(p.flags) && (g.full_search != 0u || nbonds_of(p.flags) < 6u)) {
        let me_query = is_query(p);
        let c = grid_coord(p.ix, p.iy);
        let cohesive_mat = mats[mat_of(p.flags)].cohesion > 0.0;
        for (var gy = max(c.y - 1, 0); gy <= min(c.y + 1, GRID_H - 1); gy++) {
            for (var gx = max(c.x - 1, 0); gx <= min(c.x + 1, GRID_W - 1); gx++) {
                var j = atomicLoad(&head[u32(gy * GRID_W + gx)]);
                loop {
                    if (j == NONE) { break; }
                    if (j != i) {
                        let q = core[j + g.side * n];
                        if (me_query || is_query(q)) {
                            let dx = f32(q.ix - p.ix) * Q; let dy = f32(q.iy - p.iy) * Q;
                            let cohesive = cohesive_mat && mat_of(q.flags) == mat_of(p.flags);
                            let cut = select(1.35, 1.4, cohesive) * H + SKIN;
                            if (dx * dx + dy * dy < cut * cut) {
                                var bonded = false;
                                for (var b = 0u; b < MAX_BONDS; b++) {
                                    if (bonds[i * MAX_BONDS + b].other == j) { bonded = true; }
                                }
                                if (!bonded) {
                                    var slot = ContactSlot(j, 0.0, 2.0 * H, 0.0, 0.0, 0.0);
                                    for (var o = 0u; o < MAX_CONTACTS; o++) {
                                        if (contacts[read_base + o].other == j) {
                                            slot = contacts[read_base + o];
                                            break;
                                        }
                                    }
                                    if (count < MAX_CONTACTS) {
                                        contacts[write_base + count] = slot;
                                        count += 1u;
                                    } else {
                                        // Full: keep the nearest. Most candidates are not touching
                                        // yet, and dropping one of those harms nothing, but a touching
                                        // pair kept by only one side pushes one way: energy from
                                        // nothing, which ran away in anything soft that got compressed.
                                        // Equally near goes by index: the search visits in no fixed order.
                                        atomicAdd(&g.overflows, 1u);
                                        var far = 0u; var far_d2 = -1.0; var far_id = 0u;
                                        for (var o = 0u; o < MAX_CONTACTS; o++) {
                                            let id_o = contacts[write_base + o].other;
                                            let other = core[id_o + g.side * n];
                                            let ox = f32(other.ix - p.ix) * Q; let oy = f32(other.iy - p.iy) * Q;
                                            let d2 = ox * ox + oy * oy;
                                            if (d2 > far_d2 || (d2 == far_d2 && id_o > far_id)) { far_d2 = d2; far = o; far_id = id_o; }
                                        }
                                        let d2 = dx * dx + dy * dy;
                                        if (d2 < far_d2 || (d2 == far_d2 && j < far_id)) { contacts[write_base + far] = slot; }
                                    }
                                }
                            }
                        }
                    }
                    j = next[j];
                }
            }
        }
    }
    // The grid lists come out in whatever order the threads ran, and forces add up in slot order:
    // without this, rounding makes every run different from the first impact on.
    for (var a = 1u; a < count; a++) {
        let slot = contacts[write_base + a];
        var b = a;
        while (b > 0u && contacts[write_base + b - 1u].other > slot.other) {
            contacts[write_base + b] = contacts[write_base + b - 1u];
            b -= 1u;
        }
        contacts[write_base + b] = slot;
    }
    for (var s = count; s < MAX_CONTACTS; s++) { contacts[write_base + s].other = NONE; }
}

// ------------------------------------------------------------------ one particle, one step

// Mark this cell and those around it as having something going on just now. Sleeping particles
// look only at their own cell, so a mover wakes everything it could reach.
fn stir(cell: i32) {
    if (cell < 0 || g.can_sleep == 0u) { return; }
    let cx = cell % GAS_W; let cy = cell / GAS_W;
    for (var y = max(cy - 1, 0); y <= min(cy + 1, GAS_H - 1); y++) {
        for (var x = max(cx - 1, 0); x <= min(cx + 1, GAS_W - 1); x++) {
            let at = u32(y * GAS_W + x) * AIR_CH + AIR_STIRRED;
            if (atomicLoad(&air[at]) < i32(g.steps)) { atomicMax(&air[at], i32(g.steps)); }
        }
    }
}
fn air_read(i: u32, low: u32, high: u32) -> f32 {
    return f32(atomicLoad(&air[i * AIR_CH + high])) * AIR_HIGH + f32(atomicLoad(&air[i * AIR_CH + low]));
}
fn air_add(c: i32, ch: i32, v: f32) {
    if (c < 0) { return; }
    let at = u32(c) * AIR_CH;
    // Energy and momentum come in whole and part: seven particles of a 20 km/s shot dying in one
    // cell hold more than 32 bits can count at this resolution, and the sum would wrap around.
    if (ch == 1 || ch == 3 || ch == 4) {
        let high = trunc(v / AIR_HIGH);
        atomicAdd(&air[at + select(u32(ch) + 6u, 8u, ch == 1)], i32(high));
        atomicAdd(&air[at + u32(ch)], i32(dither(v - high * AIR_HIGH, v, at)));
    } else if (ch == 0) {
        // A burning particle hands over a couple of units of mass a step; cut off, that loses a fifth.
        atomicAdd(&air[at], i32(dither(v, v, at)));
    } else {
        atomicAdd(&air[at + u32(ch)], i32(v));
    }
}
// A step's heat exchange is often far below one unit. Cut off, the particle gets the heat and the air
// pays nothing: round at random instead, which comes out right on average.
fn dither(low: f32, v: f32, at: u32) -> f32 {
    var whole = floor(low);
    var h = (bitcast<u32>(v) * 2654435761u) ^ (g.steps * 2246822519u) ^ (at * 3266489917u);
    h = (h ^ (h >> 15u)) * 2246822507u;
    h = h ^ (h >> 13u);
    if (f32(h >> 8u) * 5.9604645e-8 < low - whole) { whole += 1.0; }
    return whole;
}

fn stat_max(which: i32, v: f32) {
    let iv = i32(min(v, 2e9));
    // Reading first: nearly every particle finds the record already higher, and only a write makes
    // all the others wait.
    switch which {
        case 0: { if (iv > atomicLoad(&stats.v_touching)) { atomicMax(&stats.v_touching, iv); } }
        case 1: { if (iv > atomicLoad(&stats.v_any)) { atomicMax(&stats.v_any, iv); } }
        case 2: { if (iv > atomicLoad(&stats.overload)) { atomicMax(&stats.overload, iv); } }
        default: { if (iv > atomicLoad(&stats.tmax)) { atomicMax(&stats.tmax, iv); } }
    }
}

@compute @workgroup_size(64)
fn step_particle(@builtin(global_invocation_id) id: vec3<u32>) {
    if (g.halted != 0u) { return; }
    let i = id.x;
    let n = g.n;
    if (i >= n) { return; }
    let dt = g.dt;
    let in_index = i + g.side * n;
    let out_index = i + (1u - g.side) * n;
    // Most of what a settled world costs is moving particles between the two buffers, so what is
    // dead or asleep is written only until both of them agree, and then only its flags are read.
    let flags = core[in_index].flags;
    if (!alive(flags)) {
        let done = flags & ~F_EXPLODED;
        if (core[out_index].flags != done) {
            var dead_p = core[in_index];
            dead_p.flags = done;
            core[out_index] = dead_p;
        }
        return;
    }
    // Nothing has happened around here for a while: stay exactly as things are.
    if (g.can_sleep != 0u && g.steps > g.wake_until) {
        let here_cell = cell_index(core[in_index].ix, core[in_index].iy);
        if (here_cell >= 0 && g.steps > u32(atomicLoad(&air[u32(here_cell) * AIR_CH + AIR_STIRRED])) + SLEEP_AFTER) {
            if (core[out_index].flags != (flags | F_ASLEEP)) {
                var sleeper = core[in_index];
                sleeper.flags = flags | F_ASLEEP;
                core[out_index] = sleeper;
            }
            return;
        }
    }
    var p = core[in_index];
    // Neighbours may have crept a little meanwhile. Taken as this step's motion, that would all come
    // back at once as force, so it counts as where things are now.
    let waking = (p.flags & F_ASLEEP) != 0u;
    p.flags &= ~F_ASLEEP;
    let mid = mat_of(p.flags);
    let m = &mats[mid];
    let group = group_of(p.flags);
    var fx = 0.0; var fy = 0.0; var heat = 0.0;
    var nx = 0.0; var ny = 0.0; var count = 0u;
    var bond_load = 0.0; var contact_load = 0.0; var touching_contacts = 0.0;
    var detonate_now = false;
    var pending = (p.flags & F_PENDING) != 0u;
    var touched = false;

    // Bonds.
    for (var s = 0u; s < MAX_BONDS; s++) {
        let bi = i * MAX_BONDS + s;
        var b = bonds[bi];
        if (b.other == NONE) { continue; }
        let eps_before = b.eps;
        let q = &core[b.other + g.side * n];
        if (!alive(q.flags)) {
            if ((q.flags & F_EXPLODED) != 0u && m.det_energy > 0.0 && !pending) {
                pending = true;
                p.latent = H / m.det_velocity;
            }
            bonds[bi].other = NONE;
            atomicStore(&stats.breaks, 1);
            continue;
        }
        let dx = f32(q.ix - p.ix) * Q; let dy = f32(q.iy - p.iy) * Q;
        let r = max(sqrt(dx * dx + dy * dy), 1e-9);
        let ux = dx / r; let uy = dy / r;
        if (group != 0u && group_of(q.flags) != 0u) {
            heat += m.cond * (q.temp - p.temp) * dt;
            nx -= ux; ny -= uy; count += 1u;
            continue;
        }
        let t_avg = 0.5 * (p.temp + q.temp);
        if (t_avg > m.melt) {
            bonds[bi].other = NONE;
            atomicStore(&stats.breaks, 1);
            continue;
        }
        let soft = thermal_softening(t_avg, m.melt) * max(min(p.fuel, q.fuel), 0.05);
        let k = m.k_eff * b.stiffness;
        let stretch = select(r - b.l_prev, 0.0, waking);
        b.l_prev = r;
        var f = b.f * m.relax;
        var h = 0.0;
        // Below this it is rounding noise being damped, not motion. Slower real vibration holds
        // next to no energy, so no heat is missed by leaving it out.
        let trembling = abs(stretch) < BOND_NOISE_SPEED * dt;
        if (m.hysteresis > 0.0) {
            let wobble = f - b.f_mean;
            if (wobble * stretch < 0.0) {
                let extra = k * m.hysteresis * stretch;
                let limited = select(extra, -wobble, abs(extra) > abs(wobble));
                if (!trembling) { h += abs(wobble * limited / k); }
                f += limited;
            }
        }
        f += k * stretch;
        let cap_t = m.cap_t * b.strength * soft;
        let cap_c = m.cap_c * b.strength * soft;
        let dens = densify(r, b.rest);
        if (f > cap_t) {
            let plastic = (f - cap_t) / k;
            f = cap_t;
            h += cap_t * plastic;
            b.eps += plastic / b.rest;
        } else if (f < -cap_c * dens) {
            let cap = cap_c * dens;
            let plastic = (-cap - f) / k;
            f = -cap;
            h += cap * plastic;
            b.eps += 0.1 * plastic / b.rest;
        }
        let dvn = (q.vx - p.vx) * ux + (q.vy - p.vy) * uy;
        var damp = m.damp * dvn;
        if (dvn < 0.0) {
            let limit = 0.5 * m.mass / dt;
            damp -= min(m.shock_q * dvn * dvn, limit * (-dvn));
        }
        if (!trembling) { h += damp * dvn * dt; }
        if (b.eps > m.frac || (m.frac == 0.0 && h > 0.0 && abs(f) >= min(cap_t, cap_c))) {
            bonds[bi].other = NONE;
            atomicStore(&stats.breaks, 1);
            heat += 0.5 * (h + 0.5 * f * f / k);
            continue;
        }
        // Only what changed: the bonds' writes are a good part of what limits the speed.
        bonds[bi].f = f;
        bonds[bi].f_mean = b.f_mean + (f - b.f_mean) * min(dt / MEAN_LOAD_TIME, 1.0);
        bonds[bi].l_prev = r;
        if (b.eps != eps_before) { bonds[bi].eps = b.eps; }
        let total = f + damp;
        fx += total * ux; fy += total * uy;
        heat += 0.5 * h + max(conductance(m.cond, m.cond_reacted, p.fuel), conductance(m.cond, m.cond_reacted, q.fuel)) * (q.temp - p.temp) * dt;
        nx -= ux; ny -= uy; count += 1u;
        bond_load += abs(f);
    }

    // Contacts.
    let cbase = (i + g.contact_side * n) * MAX_CONTACTS;
    // The furthest anything acts: grains' cohesion, or else a flat face's corner.
    let contact_reach2 = select(2.02, 2.64, m.cohesion > 0.0) * H * H;
    for (var s = 0u; s < MAX_CONTACTS; s++) {
        var c = contacts[cbase + s];
        if (c.other == NONE) { break; }
        let q = &core[c.other + g.side * n];
        if (!alive(q.flags)) {
            if ((q.flags & F_EXPLODED) != 0u && m.det_energy > 0.0 && !pending) {
                pending = true;
                p.latent = H / m.det_velocity;
            }
            continue;
        }
        let dx = f32(q.ix - p.ix) * Q; let dy = f32(q.iy - p.iy) * Q;
        // Most of the list is candidates out of reach for now, with nothing to reset either.
        let idle = c.fnorm == 0.0 && c.tx == 0.0 && c.ty == 0.0 && c.r_prev >= 2.0 * H;
        if (idle && dx * dx + dy * dy > contact_reach2) { continue; }
        let qm = &mats[mat_of(q.flags)];
        let k = min(m.k_eff, qm.k_eff);
        let sx = p.nx - q.nx; let sy = p.ny - q.ny;
        let s2 = sx * sx + sy * sy;
        let ndot = p.nx * q.nx + p.ny * q.ny;
        var is_flat = false;
        var ux = 0.0; var uy = 0.0; var gap = 0.0; var weight = 1.0; var rest = 0.0; var core_r = 0.0;
        if (s2 > 0.5 && ndot < -0.1 && nbonds_of(p.flags) >= 2u && nbonds_of(q.flags) >= 2u) {
            var ax = sx; var ay = sy;
            let pf = nbonds_of(p.flags) == 4u; let qf = nbonds_of(q.flags) == 4u;
            if (pf && !qf) { ax = p.nx; ay = p.ny; } else if (qf && !pf) { ax = -q.nx; ay = -q.ny; }
            let l = max(sqrt(ax * ax + ay * ay), 1e-6);
            let fx_n = ax / l; let fy_n = ay / l;
            let fg = dx * fx_n + dy * fy_n;
            let tang = abs(dx * fy_n - dy * fx_n);
            if (fg > 0.75 * H && fg > 0.4 * sqrt(fg * fg + tang * tang)) {
                is_flat = true; ux = fx_n; uy = fy_n; gap = fg;
                weight = max(1.0 - tang / H, 0.0); rest = ROW; core_r = 0.5 * H;
            }
        }
        // A machine's surface is smooth at any depth, with no gaps to lock into or slip through.
        let q_group = group_of(q.flags);
        let p_machine = group != 0u && group != STATIC_GROUP;
        let q_machine = q_group != 0u && q_group != STATIC_GROUP;
        if (p_machine != q_machine) {
            let ax = select(-q.nx, p.nx, p_machine); let ay = select(-q.ny, p.ny, p_machine);
            let l = sqrt(ax * ax + ay * ay);
            if (l > 1e-3) {
                ux = ax / l; uy = ay / l;
                gap = dx * ux + dy * uy;
                weight = max(1.0 - abs(dx * uy - dy * ux) / H, 0.0);
                is_flat = true; rest = ROW; core_r = 0.5 * H;
            }
        }
        if (!is_flat) {
            let r = max(sqrt(dx * dx + dy * dy), 1e-9);
            let touch = H * 0.5 * (p.size + q.size);
            ux = dx / r; uy = dy / r; gap = r; rest = touch; core_r = 0.6 * touch;
        }
        let flat_now = select(0.0, 1.0, is_flat);
        if (c.flat != flat_now) {
            c.flat = flat_now;
            if (c.r_prev < 2.0 * H) { c.r_prev = gap; }
        }
        let relax = min(m.relax, qm.relax);
        c.fnorm *= relax; c.tx *= relax; c.ty *= relax;
        let same_liquid = mat_of(q.flags) == mid && m.cohesion > 0.0;
        if (gap >= rest || weight <= 0.0) {
            if (same_liquid && !is_flat && gap < 1.4 * rest) {
                let f = m.cohesion * sin((gap - rest) / (0.4 * rest) * 3.14159265);
                fx += f * ux; fy += f * uy;
            }
            if (!idle) {
                c.fnorm = 0.0; c.tx = 0.0; c.ty = 0.0; c.r_prev = 2.0 * H;
                contacts[cbase + s] = c;
            }
            continue;
        }
        if (c.r_prev >= 2.0 * H) {
            c.fnorm = 0.0;
        } else {
            let stiff = select(k, 6.0 * k, gap < core_r);
            // A flat gap is measured along a normal that shakes with the lattice, so its changes
            // are not all motion. Loading from them is energy from nothing; the closing speed is.
            let closed = select(gap - c.r_prev, ((q.vx - p.vx) * ux + (q.vy - p.vy) * uy) * dt, is_flat);
            c.fnorm = max(c.fnorm - stiff * select(closed, 0.0, waking), 0.0);
        }
        c.r_prev = gap;
        let vx = q.vx - p.vx; let vy = q.vy - p.vy;
        let vn = vx * ux + vy * uy;
        let meff = m.mass * qm.mass / (m.mass + qm.mass);
        let zeta = max(m.contact_zeta, qm.contact_zeta);
        let damp = 2.0 * zeta * sqrt(k * meff);
        // A machine cannot give way, so it must not let anything into itself: contacts as soft as
        // gelatine, or starting out unloaded under sliding steel, let a press head pass through.
        // Depends on the distance alone and only for machines: a pair inside ordinary material can
        // find itself in here with nothing having paid for it.
        let hard = select(0.0, 5.0 * max(k, min(m.mass, qm.mass) * g.c_floor * g.c_floor / (H * H)), p_machine || q_machine);
        let pushed = c.fnorm + hard * max(MACHINE_CORE * rest - gap, 0.0);
        let loaded = max(pushed - damp * vn, 0.0);
        let fn_total = weight * loaded;
        var h = abs(weight * (loaded - pushed) * vn * dt);
        let tvx = vx - vn * ux; let tvy = vy - vn * uy;
        // Stored as the force on this particle, so the shear points along the other's motion.
        let old_n = c.tx * ux + c.ty * uy;
        var tx = c.tx - old_n * ux + 0.5 * k * tvx * dt;
        var ty = c.ty - old_n * uy + 0.5 * k * tvy * dt;
        let mu_p = select(m.mu, m.mu * 0.15, p.temp > m.melt);
        let mu_q = select(qm.mu, qm.mu * 0.15, q.temp > qm.melt);
        let cap = sqrt(mu_p * mu_q) * fn_total;
        let mag = sqrt(tx * tx + ty * ty);
        if (mag > cap) {
            let sc = select(0.0, cap / mag, mag > 0.0);
            h += cap * (mag - cap) / (0.5 * k);
            tx *= sc; ty *= sc;
        }
        c.tx = tx; c.ty = ty;
        contacts[cbase + s] = c;
        fx += -fn_total * ux + tx;
        fy += -fn_total * uy + ty;
        let gp = conductance(m.cond, m.cond_reacted, p.fuel); let gq = conductance(qm.cond, qm.cond_reacted, q.fuel);
        var gc = select(min(gp, gq), max(gp, gq), mat_of(p.flags) == mat_of(q.flags));
        if (mat_of(p.flags) != mat_of(q.flags) && ((m.cond_reacted > 0.0 && p.fuel < 1.0) || (qm.cond_reacted > 0.0 && q.fuel < 1.0))) {
            gc = MOLTEN_STIRRING * max(gp, gq);
        }
        heat += 0.5 * h + 0.5 * gc * (q.temp - p.temp) * dt;
        contact_load += fn_total;
        touching_contacts += 1.0;
        touched = true;
    }

    let total_load = bond_load + contact_load;
    p.stress = total_load / (H * DEPTH) * 0.5;
    var load = bond_load; var links = f32(count);
    if (count == 0u) { load = total_load; links = max(touching_contacts, 1.0); }
    // Stiffening the world can only help a material that is softened for speed.
    if (m.k_eff < m.k) { stat_max(2, min(load / (links * m.k_eff * H * m.strain_limit), 1e6) * 1000.0); }
    if (count > 0u && count < 6u) {
        p.nx = nx / f32(count); p.ny = ny / f32(count);
    } else {
        p.nx = 0.0; p.ny = 0.0;
    }
    if (count > 0u) { touched = true; }
    let y_m = f32(p.iy) * Q + p.cy * Q;

    // Ground.
    if (group == 0u) {
        let overlap = 0.5 * H - y_m;
        if (overlap > 0.0) {
            touched = true;
            let k = m.k_eff;
            if (p.floor_fn <= 0.0) {
                p.floor_fn = k * overlap;
            } else {
                p.floor_fn = max(p.floor_fn * m.relax - k * p.vy * dt, 0.0);
            }
            p.floor_fn = max(p.floor_fn, k * (overlap - 0.4 * H));
            let damp = 2.0 * m.contact_zeta * sqrt(k * m.mass);
            let fnorm = max(p.floor_fn - damp * p.vy, 0.0);
            var tx = p.floor_tx * m.relax - 0.5 * k * p.vx * dt;
            let cap = sqrt(m.mu * 0.7) * fnorm;
            if (abs(tx) > cap) {
                heat += cap * (abs(tx) - cap) / (0.5 * k);
                tx = sign(tx) * cap;
            }
            heat += abs((fnorm - p.floor_fn) * p.vy * dt);
            p.floor_tx = tx;
            fx += tx; fy += fnorm;
        } else {
            p.floor_fn = 0.0; p.floor_tx = 0.0;
        }
    }

    // Air.
    let cell = cell_index(p.ix, p.iy);
    var air_hot = false;
    if (cell >= 0 && count < 6u) {
        let gbase = g.gas_side * g.ncell;
        let here = gas[u32(cell) + gbase];
        let t_gas = temperature(here);
        air_hot = t_gas > m.ignite;
        if (group == 0u) {
            let cx = cell % GAS_W; let cy = cell / GAS_W;
            let pa = pressure(here) - P_AMBIENT;
            let gl = gauge(cx - 1, cy, gbase); let gr = gauge(cx + 1, cy, gbase);
            let gb = gauge(cx, cy - 1, gbase); let gt = gauge(cx, cy + 1, gbase);
            if (here.count >= WALL_COUNT) {
                let share = GAS_DX * DEPTH / max(exposed_of(here.count), 1.0);
                // The air at a wall already pays for the wall's mean speed. Exposed particles can
                // move much faster than that, and it pays the difference too.
                if (gl.y > 0.5) { let f = face_gauge(cell - 1, gbase, 1.0, here.wx, true) * share; fx += f; air_add(cell - 1, 1, -wall_pay(f, p.vx, here.wx, dt, m.mass)); }
                if (gr.y > 0.5) { let f = -face_gauge(cell + 1, gbase, -1.0, here.wx, true) * share; fx += f; air_add(cell + 1, 1, -wall_pay(f, p.vx, here.wx, dt, m.mass)); }
                if (gb.y > 0.5) { let f = face_gauge(cell - GAS_W, gbase, 1.0, here.wy, false) * share; fy += f; air_add(cell - GAS_W, 1, -wall_pay(f, p.vy, here.wy, dt, m.mass)); }
                if (gt.y > 0.5) { let f = -face_gauge(cell + GAS_W, gbase, -1.0, here.wy, false) * share; fy += f; air_add(cell + GAS_W, 1, -wall_pay(f, p.vy, here.wy, dt, m.mass)); }
            } else {
                let vol = ROW * H * DEPTH;
                let a = select(pa, gl.x, gl.y > 0.5); let b = select(pa, gr.x, gr.y > 0.5);
                let c = select(pa, gb.x, gb.y > 0.5); let d = select(pa, gt.x, gt.y > 0.5);
                let px = -(b - a) / (2.0 * GAS_DX) * vol;
                let py = -(d - c) / (2.0 * GAS_DX) * vol;
                fx += px; fy += py;
                // The air pays for what it pushes, or dense hot gas makes energy from nothing.
                air_add(cell, 3, -px * dt * AIR_MOM);
                air_add(cell, 4, -py * dt * AIR_MOM);
                air_add(cell, 1, -wall_pay(px, p.vx, 0.0, dt, m.mass) - wall_pay(py, p.vy, 0.0, dt, m.mass));
                let ux = here.mx / here.rho - p.vx; let uy = here.my / here.rho - p.vy;
                let rel = sqrt(ux * ux + uy * uy);
                if (rel > 0.5) {
                    let coef = min(0.5 * here.rho * rel * H * DEPTH * dt / m.mass, 0.5);
                    let vx0 = p.vx; let vy0 = p.vy;
                    p.vx += ux * coef; p.vy += uy * coef;
                    air_add(cell, 3, -ux * coef * m.mass * AIR_MOM);
                    air_add(cell, 4, -uy * coef * m.mass * AIR_MOM);
                    // What the particle gains the air pays for; its other losses become its heat.
                    air_add(cell, 1, -(ux * vx0 + uy * vy0) * coef * m.mass * AIR_ENERGY);
                }
            }
        }
        if (abs(t_gas - p.temp) > 5.0) {
            var gg = 0.0;
            if (t_gas > p.temp) {
                let rad = select(0.0, STEFAN * 0.5 * t_gas * t_gas * t_gas, t_gas > 1000.0);
                gg = (HTC + rad) * H * DEPTH * THERMAL_ACCEL * dt;
            } else {
                gg = HOT_SOLID_HTC * H * DEPTH * dt;
            }
            let cg = here.rho * GAS_DX * GAS_DX * DEPTH * R_AIR / (GAMMA - 1.0);
            var q = (t_gas - p.temp) * gg / (1.0 + gg / m.heat_cap + gg / cg);
            // Everyone in the cell draws before the air next updates: no more than it holds.
            if (q > 0.0) {
                let holds = max(pressure(here) - P_AMBIENT, 0.0) / gruneisen(here.rho) * GAS_DX * GAS_DX * DEPTH;
                q = min(q, holds / (8.0 * (exposed_of(here.count) + 1.0)));
            }
            heat += q;
            air_add(cell, 1, -q * AIR_ENERGY);
        }
    }

    // Held particles.
    if (group != 0u) {
        p.temp = warm(p.temp, heat / m.heat_cap, i);
        stat_max(3, p.temp);
        let release = min(m.melt, m.boil);
        let knocked = group == STATIC_GROUP && contact_load > 2.0 * m.cap_c;
        if (p.temp > release || knocked) {
            p.flags &= (1u << F_GROUP_SHIFT) - 1u;
            atomicStore(&stats.breaks, 1);
        } else if (group != STATIC_GROUP) {
            let mo = motors[group - 1u];
            atomicAdd(&stats.reaction[(group - 1u) * 2u], i32(fx));
            atomicAdd(&stats.reaction[(group - 1u) * 2u + 1u], i32(fy));
            var lx = locals[i].x; var ly = locals[i].y;
            if (mo.angle != 0.0) {
                let sn = sin(mo.angle); let cs = cos(mo.angle);
                let fx0 = f32(lx); let fy0 = f32(ly);
                lx = i32(round(fx0 * cs - fy0 * sn));
                ly = i32(round(fx0 * sn + fy0 * cs));
            }
            p.ix = mo.cix + lx; p.iy = mo.ciy + ly;
            if (mo.enabled > 0.5) {
                let rx = f32(lx) * Q; let ry = f32(ly) * Q;
                p.vx = mo.vx - mo.omega * ry;
                p.vy = mo.vy + mo.omega * rx;
            } else {
                p.vx = 0.0; p.vy = 0.0;
            }
        }
        p.flags = (p.flags & ~(15u << F_BONDS_SHIFT)) | (count << F_BONDS_SHIFT);
        core[out_index] = p;
        return;
    }

    // Move. Whole quanta go to the integer position, the rest stays for next step.
    let inv = 1.0 / m.mass;
    var ax = fx * inv; var ay = fy * inv - g.gravity;
    if ((p.flags & F_GRABBED) != 0u) { ax += g.grab_ax; ay += g.grab_ay; }
    p.vx += ax * dt; p.vy += ay * dt;
    let qx = p.vx * dt / Q + p.cx; let qy = p.vy * dt / Q + p.cy;
    let rx = round(qx); let ry = round(qy);
    p.ix += i32(rx); p.iy += i32(ry);
    p.cx = qx - rx; p.cy = qy - ry;

    let speed2 = p.vx * p.vx + p.vy * p.vy;
    let speed = sqrt(speed2);
    if (touched) { stat_max(0, speed * 1000.0); } else { stat_max(1, speed * 1000.0); }
    // Whole kJ and the rest apart: one fast shot holds more than 32 bits of 0.1 J can count.
    let ke_joules = 0.5 * m.mass * speed2;
    let whole_kj = floor(ke_joules * 0.001);
    if (whole_kj != 0.0) { atomicAdd(&stats.kinetic_kj, i32(whole_kj)); }
    atomicAdd(&stats.kinetic, i32((ke_joules - whole_kj * 1000.0) * 10.0));

    // Heat.
    var temp = warm(p.temp, heat / m.heat_cap, i);
    if (temp > 900.0 && count < 6u) {
        let t2 = temp * temp;
        let q = STEFAN * 0.8 * H * DEPTH * t2 * t2 * dt * THERMAL_ACCEL;
        temp -= min(q / m.heat_cap, 0.2 * (temp - 300.0));
    }
    p.temp = temp;
    stat_max(3, temp);

    // Fate.
    var dead = false; var exploded = false;
    let x_m = f32(p.ix) * Q; let y2 = f32(p.iy) * Q;
    if (x_m < -1.0 || x_m > WORLD_W + 1.0 || y2 > WORLD_H + 2.5 || y2 < -0.45) { dead = true; }
    if (!dead && m.det_energy > 0.0) {
        if (pending) {
            p.latent -= dt;
            if (p.latent <= 0.0) { detonate_now = true; }
        } else if (temp > m.ignite || p.stress > m.det_shock) {
            detonate_now = true;
        }
        if (detonate_now) {
            air_add(cell, 0, m.mass * AIR_MASS);
            // The blast has already been pushing the charge ahead of its front; that goes along too.
            air_add(cell, 1, (m.mass * m.det_energy + 0.5 * m.mass * speed2) * AIR_ENERGY);
            air_add(cell, 3, m.mass * p.vx * AIR_MOM);
            air_add(cell, 4, m.mass * p.vy * AIR_MOM);
            atomicMax(&stats.max_wave, i32(min(sqrt(3.0 * m.det_energy), WAVE_LIMIT)));
            air_add(cell, 2, m.mass * 0.15 * AIR_SMOKE);
            dead = true; exploded = true;
        }
    }
    if (!dead && temp > m.boil && !(m.det_energy > 0.0 && pending)) {
        p.latent += (temp - m.boil) * m.heat_cap;
        p.temp = m.boil;
        let latent_j = m.latent * m.mass;
        if (p.latent >= latent_j) {
            let excess = max(p.latent - 1.25 * latent_j, 0.0);
            let fume = m.mass * m.vapor_mass;
            // Boiling off inside an impact is not boiling: no heat may be shed here.
            // A torch takes seconds to boil a particle, a shock microseconds. Moving fast counts
            // too: it is about to meet something or has just left it.
            let by_speed = (speed - SHOCK_SPEED_LOW) / (SHOCK_SPEED_HIGH - SHOCK_SPEED_LOW);
            // Only what forces delivered this step: a torch adds its heat in frame-sized lumps.
            let by_rate = heat / dt / (latent_j / SHOCK_BOIL_TIME) - 1.0;
            let shocked = clamp(max(by_speed, by_rate), 0.0, 1.0);
            let burning = (p.flags & F_BURNING) != 0u && m.residue <= 0.5;
            // A burning liquid at its boiling point is evaporating into its own flame, and burns
            // away at its burn rate. Boiling off whole, fuel heated by its own flame left with four
            // fifths of its energy unburnt, and no fire lasted.
            if (burning && shocked == 0.0) {
                p.latent = latent_j;
            } else {
                dead = true;
                flame(cell, latent_j * (1.0 - shocked), m.boil, fume * 0.3);
                // A burning drop flung apart burns as vapour: the fuel it had left goes into the air.
                if (burning && p.fuel > 0.0) {
                    burn_to_air(cell, m.mass * p.fuel, m.mass * m.burn_energy * p.fuel, p.vx, p.vy, speed);
                }
                let violent = max(excess / (excess + latent_j), shocked);
                if (violent > 0.0) {
                    // Flung apart, all of it goes into the air, moving as it was.
                    let gone = m.mass * violent;
                    air_add(cell, 0, gone * AIR_MASS);
                    air_add(cell, 1, (excess + latent_j * shocked + 0.5 * m.mass * speed2) * AIR_ENERGY);
                    air_add(cell, 3, gone * p.vx * AIR_MOM);
                    air_add(cell, 4, gone * p.vy * AIR_MOM);
                    let given = excess + latent_j * shocked + 0.5 * m.mass * speed2;
                    atomicMax(&stats.max_wave, i32(min(speed + sqrt(given / max(gone, 1e-9)), WAVE_LIMIT)));
                }
            }
        }
    }
    if (!dead) {
        if ((p.flags & F_BURNING) != 0u) {
            let burned = m.burn_rate * dt;
            p.fuel -= burned;
            let energy = m.mass * m.burn_energy * burned;
            p.temp += energy * m.burn_self / m.heat_cap;
            let to_air = energy * (1.0 - m.burn_self);
            burn_to_air(cell, select(m.mass * burned, 0.0, m.residue > 0.5), to_air, p.vx, p.vy, speed);
            if (p.fuel <= 0.0) {
                if (m.residue > 0.5) {
                    p.flags &= ~F_BURNING;
                    p.fuel = 0.05;
                } else {
                    dead = true;
                }
            }
        } else if ((temp > m.ignite || (temp > m.flash && air_hot)) && p.fuel > 0.5 && m.det_energy == 0.0) {
            p.flags |= F_BURNING;
        }
    }

    p.flags = (p.flags & ~(15u << F_BONDS_SHIFT)) | (count << F_BONDS_SHIFT);
    if (pending) { p.flags |= F_PENDING; }
    // Chemistry changes things too quickly to leave anything out, however far away it seems.
    if (pending || (p.flags & F_BURNING) != 0u) { atomicStore(&stats.reacting, 1); }
    // Whatever is going on keeps its neighbourhood awake. Hot things are still cooling down.
    if (dead || pending || speed2 > SLEEP_SPEED * SLEEP_SPEED || p.temp > SLEEP_HOT
        || (p.flags & (F_BURNING | F_GRABBED)) != 0u) {
        stir(cell);
    }
    if (dead) {
        p.flags &= ~(F_ALIVE | F_GRABBED);
        if (exploded) { p.flags |= F_EXPLODED; }
        atomicStore(&stats.breaks, 1);
    }
    core[out_index] = p;
}

fn gauge(x: i32, y: i32, gbase: u32) -> vec2<f32> {
    if (x < 0 || y < 0 || x >= GAS_W || y >= GAS_H) { return vec2<f32>(0.0, 0.0); }
    let c = gas[u32(y * GAS_W + x) + gbase];
    if (c.count >= WALL_COUNT) { return vec2<f32>(0.0, 0.0); }
    return vec2<f32>(pressure(c) - P_AMBIENT, 1.0);
}

// Pressure on a wall: what a mirror image of the air behind it would give. `closing` is how fast
// air and wall approach each other.
fn wall_pressure(rho: f32, p: f32, closing: f32) -> f32 {
    let s = sound_speed(rho, p) + abs(closing);
    return max(p + rho * closing * (closing + s), 0.0);
}
// As `wall_flux` sees it, for an open cell next to a wall. Pushing a solid with the cell's mean
// pressure instead pays out more than the air gives up when the wall recedes.
fn face_gauge(cell: i32, gbase: u32, toward: f32, w: f32, along_x: bool) -> f32 {
    let c = gas[u32(cell) + gbase];
    let closing = toward * (select(c.my, c.mx, along_x) / c.rho - w);
    return wall_pressure(c.rho, pressure(c), closing) - P_AMBIENT;
}

// What the air pays for a push, beyond the speed `w` it pays for by itself, in hand-over units. At
// the particle's mean speed over the step: it speeds up as it is pushed, and what that adds grows
// with the square of the step.
fn wall_pay(f: f32, v: f32, w: f32, dt: f32, mass: f32) -> f32 {
    return f * (v + 0.5 * f * dt / mass - w) * dt * AIR_ENERGY;
}

// Burning heats air up to the flame temperature; the rest escapes the thin slab of air.
fn flame(cell: i32, energy: f32, flame_t: f32, smoke: f32) {
    if (cell < 0) { return; }
    let c = gas[u32(cell) + g.gas_side * g.ncell];
    let v = GAS_DX * GAS_DX * DEPTH;
    let room = max((flame_t - temperature(c)) * c.rho * R_AIR / (GAMMA - 1.0), 0.0) * v;
    air_add(cell, 1, min(energy, room) * AIR_ENERGY);
    air_add(cell, 2, smoke * AIR_SMOKE);
}

// What burns becomes hot gas: the burnt mass joins the air at the flame temperature, moving as the
// particle did, and the rest of the energy heats the air around it up to that temperature. Without
// the mass, fuel burning in a chamber only warmed the air already there, and pushed nothing.
fn burn_to_air(cell: i32, mass: f32, energy: f32, vx: f32, vy: f32, speed: f32) {
    if (cell < 0) { return; }
    let warm = min(mass * R_AIR / (GAMMA - 1.0) * FLAME_TEMP, energy);
    if (mass > 0.0) {
        air_add(cell, 0, mass * AIR_MASS);
        air_add(cell, 1, (warm + 0.5 * mass * speed * speed) * AIR_ENERGY);
        air_add(cell, 3, mass * vx * AIR_MOM);
        air_add(cell, 4, mass * vy * AIR_MOM);
        // A freshly charged cell must shorten the next step straight away, as on the CPU.
        let wave = i32(min(speed + sqrt(GAMMA * R_AIR * FLAME_TEMP), WAVE_LIMIT));
        if (wave > atomicLoad(&stats.max_wave)) { atomicMax(&stats.max_wave, wave); }
    }
    flame(cell, energy - warm, FLAME_TEMP, energy * 2e-8);
}

// ------------------------------------------------------------------ air

@compute @workgroup_size(64)
fn gas_occupancy(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= g.n) { return; }
    let p = core[i + (1u - g.side) * g.n];
    if (!alive(p.flags)) { return; }
    let c = cell_index(p.ix, p.iy);
    if (c < 0) { return; }
    // Loose grains feel the air like any exposed particle, but do not wall a cell off.
    if (nbonds_of(p.flags) == 0u) { air_add(c, 5, 1.0); return; }
    air_add(c, 5, OCCUPANT + select(0.0, 1.0, nbonds_of(p.flags) < 6u));
    air_add(c, 6, p.vx * AIR_VEL);
    air_add(c, 7, p.vy * AIR_VEL);
}

struct Flux { a: f32, b: f32, c: f32, d: f32, e: f32 }

fn hll(l: Cell, r: Cell) -> Flux {
    let pl = pressure(l); let pr = pressure(r);
    let ul = l.mx / l.rho; let ur = r.mx / r.rho;
    let cl = sound_speed(l.rho, pl); let cr = sound_speed(r.rho, pr);
    let sl = min(ul - cl, ur - cr); let sr = max(ul + cl, ur + cr);
    let fl = Flux(l.mx, l.mx * ul + pl, l.my * ul, (l.e + pl) * ul, l.smoke * ul);
    if (sl >= 0.0) { return fl; }
    let fr = Flux(r.mx, r.mx * ur + pr, r.my * ur, (r.e + pr) * ur, r.smoke * ur);
    if (sr <= 0.0) { return fr; }
    let inv = 1.0 / (sr - sl);
    return Flux(
        (sr * fl.a - sl * fr.a + sl * sr * (r.rho - l.rho)) * inv,
        (sr * fl.b - sl * fr.b + sl * sr * (r.mx - l.mx)) * inv,
        (sr * fl.c - sl * fr.c + sl * sr * (r.my - l.my)) * inv,
        (sr * fl.d - sl * fr.d + sl * sr * (r.e - l.e)) * inv,
        (sr * fl.e - sl * fr.e + sl * sr * (r.smoke - l.smoke)) * inv);
}
fn swap_axes(c: Cell) -> Cell { var o = c; o.mx = c.my; o.my = c.mx; return o; }
fn mirror(c: Cell, un: f32) -> Cell { var o = c; o.mx = c.rho * (2.0 * un - c.mx / c.rho); return o; }
fn wall_at(i: u32) -> vec3<f32> {
    let n = floor(f32(atomicLoad(&air[i * AIR_CH + 5u])) / OCCUPANT);
    if (n < WALL_COUNT) { return vec3<f32>(0.0); }
    return vec3<f32>(1.0, f32(atomicLoad(&air[i * AIR_CH + 6u])) / (n * AIR_VEL), f32(atomicLoad(&air[i * AIR_CH + 7u])) / (n * AIR_VEL));
}

// Nothing passes through a wall. A plain mirror image lets mass through at the wall's speed, and
// dense hot gas then gains or loses billions of joules per cubic metre that way.
fn wall_flux(c: Cell, toward: f32, w: f32) -> Flux {
    let p = wall_pressure(c.rho, pressure(c), toward * (c.mx / c.rho - w));
    return Flux(0.0, p, 0.0, p * w, 0.0);
}
fn face_x(a: Cell, b: Cell, wa: vec3<f32>, wb: vec3<f32>) -> Flux {
    if (wa.x > 0.5 && wb.x > 0.5) { return Flux(0.0, 0.0, 0.0, 0.0, 0.0); }
    if (wb.x > 0.5) { return wall_flux(a, 1.0, wb.y); }
    if (wa.x > 0.5) { return wall_flux(b, -1.0, wa.y); }
    return hll(a, b);
}
fn face_y(a: Cell, b: Cell, wa: vec3<f32>, wb: vec3<f32>) -> Flux {
    if (wa.x > 0.5 && wb.x > 0.5) { return Flux(0.0, 0.0, 0.0, 0.0, 0.0); }
    let sa = swap_axes(a); let sb = swap_axes(b);
    if (wb.x > 0.5) { return wall_flux(sa, 1.0, wb.z); }
    if (wa.x > 0.5) { return wall_flux(sb, -1.0, wa.z); }
    return hll(sa, sb);
}

// What particles handed over since the last air step. This goes in before any flux is worked out:
// both sides of a face must see the same cell, or energy vanishes at the face.
@compute @workgroup_size(64)
fn gas_absorb(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= g.ncell) { return; }
    let dm = f32(atomicLoad(&air[i * AIR_CH])) / AIR_MASS;
    let de = air_read(i, 1u, 8u) / AIR_ENERGY;
    let ds = f32(atomicLoad(&air[i * AIR_CH + 2u])) / AIR_SMOKE;
    let dmx = air_read(i, 3u, 9u) / AIR_MOM;
    let dmy = air_read(i, 4u, 10u) / AIR_MOM;
    if (dm != 0.0 || de != 0.0 || ds != 0.0 || dmx != 0.0 || dmy != 0.0) {
        let v = GAS_DX * GAS_DX * DEPTH;
        let at = i + g.gas_side * g.ncell;
        var c = gas[at];
        // New mass brings no momentum beyond what was handed over: giving it the cell's speed
        // would create momentum and energy from nothing.
        c.rho += dm / v;
        c.mx += dmx / v; c.my += dmy / v;
        c.e += de / v;
        c.smoke += ds / v;
        gas[at] = c;
    }
}

@compute @workgroup_size(64)
fn gas_update(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= g.ncell) { return; }
    let base = g.gas_side * g.ncell;
    let out = i + (1u - g.gas_side) * g.ncell;
    let x = i32(i) % GAS_W; let y = i32(i) / GAS_W;
    let c = gas[i + base];
    let w = wall_at(i);
    var out_c = c;
    out_c.count = f32(atomicLoad(&air[i * AIR_CH + 5u])) / OCCUPANT;
    out_c.wx = w.y; out_c.wy = w.z;
    if (w.x < 0.5) {
        let dt = g.gas_dt;
        let lam = dt / GAS_DX;
        var fl: Flux; var fr: Flux; var fb: Flux; var ft: Flux;
        if (x > 0) { let o = i - 1u; fl = face_x(gas[o + base], c, wall_at(o), w); } else { fl = hll(c, c); }
        if (x < GAS_W - 1) { let o = i + 1u; fr = face_x(c, gas[o + base], w, wall_at(o)); } else { fr = hll(c, c); }
        if (y > 0) {
            let o = i - u32(GAS_W); fb = face_y(gas[o + base], c, wall_at(o), w);
        } else {
            let sc = swap_axes(c); fb = hll(mirror(sc, 0.0), sc);
        }
        if (y < GAS_H - 1) {
            let o = i + u32(GAS_W); ft = face_y(c, gas[o + base], w, wall_at(o));
        } else {
            let sc = swap_axes(c); ft = hll(sc, sc);
        }
        out_c.rho += lam * (fl.a - fr.a + fb.a - ft.a);
        out_c.mx += lam * (fl.b - fr.b + fb.c - ft.c);
        out_c.my += lam * (fl.c - fr.c + fb.b - ft.b);
        out_c.e += lam * (fl.d - fr.d + fb.d - ft.d);
        out_c.smoke += lam * (fl.e - fr.e + fb.e - ft.e);

        let buoy = (RHO_AMBIENT - out_c.rho) * g.gravity * dt;
        out_c.my += buoy;
        out_c.e += buoy * out_c.my / max(out_c.rho, RHO_FLOOR);
        out_c.rho = max(out_c.rho, RHO_FLOOR);
        out_c.smoke = max(out_c.smoke * (1.0 - 0.15 * dt), 0.0);
        let kin = 0.5 * (out_c.mx * out_c.mx + out_c.my * out_c.my) / out_c.rho;
        var internal = out_c.e - kin;
        let t_now = internal * (GAMMA - 1.0) / (out_c.rho * R_AIR);
        if (t_now > 450.0) {
            let tgt = out_c.rho * R_AIR * T_AMBIENT / (GAMMA - 1.0);
            internal = tgt + (internal - tgt) * (1.0 - min(1.5 * dt, 0.5));
        }
        internal = max(internal, P_FLOOR / gruneisen(out_c.rho));
        out_c.e = internal + kin;
        var speed = sqrt(out_c.mx * out_c.mx + out_c.my * out_c.my) / out_c.rho;
        // Moving or pressed air reaches what sleeps here.
        if (speed > SLEEP_AIR_SPEED || abs(pressure(out_c) - P_AMBIENT) > SLEEP_AIR_PRESSURE) { stir(i32(i)); }
        var wave = speed + sound_speed(out_c.rho, pressure(out_c));
        if (wave > WAVE_LIMIT) {
            let sc = WAVE_LIMIT / wave;
            out_c.mx *= sc; out_c.my *= sc;
            out_c.e = internal * sc * sc + 0.5 * (out_c.mx * out_c.mx + out_c.my * out_c.my) / out_c.rho;
            wave = WAVE_LIMIT; speed *= sc;
        }
        atomicMax(&stats.max_wave, i32(wave));
        atomicMax(&stats.gas_speed, i32(speed));
        atomicMax(&stats.gas_temp, i32(temperature(out_c)));
    } else {
        atomicMax(&stats.wall_speed, i32(length(w.yz)));
    }
    gas[out] = out_c;
}

@compute @workgroup_size(64)
fn gas_finish(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= g.ncell) { return; }
    for (var ch = 0u; ch < AIR_STIRRED; ch++) { atomicStore(&air[i * AIR_CH + ch], 0); }
    if (i == 0u) {
        g.gas_side = 1u - g.gas_side;
        g.max_wave = max(f32(atomicExchange(&stats.max_wave, 0)), 340.0);
        g.gas_speed = f32(atomicExchange(&stats.gas_speed, 0));
        g.gas_temp = f32(atomicExchange(&stats.gas_temp, 0));
        g.wall_speed = f32(atomicExchange(&stats.wall_speed, 0));
    }
}
