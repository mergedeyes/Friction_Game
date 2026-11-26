// Draws the world straight from the solver's buffers. Colours mirror src/render.rs.

struct View {
    x0: f32, y0: f32, scale: f32, w: f32,
    h: f32, mode: u32, n: u32, side: u32,
    gas_side: u32, ncell: u32, gas_w: i32, gas_h: i32,
    dx: f32, flash: f32, pad1: f32, pad2: f32,
}
struct Core {
    ix: i32, iy: i32, cx: f32, cy: f32,
    vx: f32, vy: f32, temp: f32, latent: f32,
    nx: f32, ny: f32, stress: f32, fuel: f32,
    size: f32, floor_fn: f32, floor_tx: f32, flags: u32,
}
struct Cell { rho: f32, mx: f32, my: f32, e: f32, smoke: f32, count: f32, wx: f32, wy: f32 }

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> core: array<Core>;
@group(0) @binding(2) var<storage, read> gas: array<Cell>;
@group(0) @binding(3) var<storage, read> colors: array<vec4<f32>>;

const Q: f32 = 7.450580596923828e-9;
const H: f32 = 0.01;
const GAMMA: f32 = 1.4; const R_AIR: f32 = 287.0; const P_AMBIENT: f32 = 101325.0;
const F_ALIVE: u32 = 4096u;
const F_BURNING: u32 = 8192u;
const F_STRIPE: u32 = 131072u;

fn mix3(a: vec3<f32>, b: vec3<f32>, t: f32) -> vec3<f32> { return mix(a, b, clamp(t, 0.0, 1.0)); }
fn glow_color(t: f32) -> vec3<f32> {
    if (t < 1100.0) { return mix3(vec3<f32>(120.0, 15.0, 0.0), vec3<f32>(255.0, 70.0, 10.0), (t - 750.0) / 350.0); }
    if (t < 1800.0) { return mix3(vec3<f32>(255.0, 70.0, 10.0), vec3<f32>(255.0, 190.0, 60.0), (t - 1100.0) / 700.0); }
    return mix3(vec3<f32>(255.0, 190.0, 60.0), vec3<f32>(255.0, 250.0, 235.0), (t - 1800.0) / 1500.0);
}
fn heat_map(v: f32) -> vec3<f32> {
    var stops = array<vec3<f32>, 6>(
        vec3<f32>(32.0, 30.0, 70.0), vec3<f32>(40.0, 110.0, 190.0), vec3<f32>(40.0, 190.0, 150.0),
        vec3<f32>(220.0, 210.0, 60.0), vec3<f32>(240.0, 100.0, 40.0), vec3<f32>(255.0, 245.0, 240.0));
    let t = clamp(v, 0.0, 1.0) * 5.0;
    let i = min(u32(t), 4u);
    return mix3(stops[i], stops[i + 1u], t - f32(i));
}
fn temperature_scale(t: f32) -> f32 {
    if (t < 1500.0) { return max(0.7 * (t - 250.0) / 1250.0, 0.0); }
    return min(0.7 + 0.3 * log(t / 1500.0) / log(50000.0 / 1500.0), 1.0);
}

// ------------------------------------------------------------------ air and background

struct BgOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> }

@vertex
fn bg_vs(@builtin(vertex_index) i: u32) -> BgOut {
    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    var o: BgOut;
    o.pos = vec4<f32>(p[i], 0.0, 1.0);
    o.uv = p[i] * 0.5 + 0.5;
    return o;
}

fn pressure(c: Cell) -> f32 {
    return max((GAMMA - 1.0) * (c.e - 0.5 * (c.mx * c.mx + c.my * c.my) / c.rho), 10.0);
}
fn cell_at(x: i32, y: i32) -> Cell {
    let cx = clamp(x, 0, view.gas_w - 1); let cy = clamp(y, 0, view.gas_h - 1);
    return gas[u32(cy * view.gas_w + cx) + view.gas_side * view.ncell];
}
fn shade(x: i32, y: i32) -> vec4<f32> {
    let c = cell_at(x, y);
    let p = pressure(c);
    let t = p / (c.rho * R_AIR);
    if (view.mode == 1u) {
        let a = clamp((t - 330.0) / 300.0, 0.0, 1.0);
        return vec4<f32>(heat_map(temperature_scale(t)) * a, 0.0);
    }
    var rgb = vec3<f32>(0.0);
    if (t > 500.0) {
        rgb = glow_color(min(t, 4000.0) * 0.8 + 500.0) * clamp((t - 500.0) / 1500.0, 0.0, 1.0);
    }
    let pr = pressure(cell_at(x + 1, y)); let pu = pressure(cell_at(x, y + 1));
    let grad = (abs(pr - p) + abs(pu - p)) / P_AMBIENT;
    let shock = min(grad * 0.35, 1.0) * 110.0;
    rgb += vec3<f32>(shock * 0.75, shock * 0.85, shock);
    return vec4<f32>(rgb, clamp(c.smoke * 8.0, 0.0, 0.85));
}

@fragment
fn bg_fs(i: BgOut) -> @location(0) vec4<f32> {
    let wx = i.uv.x * view.w / view.scale + view.x0;
    let wy = i.uv.y * view.h / view.scale + view.y0;
    if (wy < 0.0) { return vec4<f32>(vec3<f32>(46.0, 42.0, 40.0) / 255.0, 1.0); }
    let fx = wx / view.dx - 0.5; let fy = wy / view.dx - 0.5;
    let ix = i32(floor(fx)); let iy = i32(floor(fy));
    let tx = fx - f32(ix); let ty = fy - f32(iy);
    let s = mix(mix(shade(ix, iy), shade(ix + 1, iy), tx), mix(shade(ix, iy + 1), shade(ix + 1, iy + 1), tx), ty);
    var c = mix(vec3<f32>(17.0, 20.0, 27.0), vec3<f32>(120.0, 118.0, 116.0), s.a) + s.rgb;
    // Thermal flash: a big, hot fireball washes the whole view white for a moment. Strongest on
    // the fireball itself, with a fainter veil everywhere, so a large explosion blooms the screen.
    if (view.flash > 0.0) {
        let local = cell_at(ix, iy);
        let hot = clamp((local.e * (GAMMA - 1.0) / (local.rho * R_AIR) - 2000.0) / 8000.0, 0.0, 1.0);
        let bloom = view.flash * (0.12 + 0.88 * hot);
        c = mix(c, vec3<f32>(255.0, 252.0, 245.0), min(bloom, 1.0));
    }
    return vec4<f32>(min(c, vec3<f32>(255.0)) / 255.0, 1.0);
}

// ------------------------------------------------------------------ particles

struct POut { @builtin(position) pos: vec4<f32>, @location(0) color: vec3<f32> }

@vertex
fn p_vs(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> POut {
    var o: POut;
    let p = core[i + view.side * view.n];
    if ((p.flags & F_ALIVE) == 0u) {
        o.pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
        o.color = vec3<f32>(0.0);
        return o;
    }
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0));
    let wx = f32(p.ix) * Q; let wy = f32(p.iy) * Q;
    let half_px = 0.6 * H * view.scale;
    let px = (wx - view.x0) * view.scale + corners[v].x * half_px;
    let py = (wy - view.y0) * view.scale + corners[v].y * half_px;
    o.pos = vec4<f32>(px / view.w * 2.0 - 1.0, py / view.h * 2.0 - 1.0, 0.0, 1.0);

    let mat = p.flags & 255u;
    let base = colors[mat].rgb;
    let nbonds = (p.flags >> 8u) & 15u;
    var c = base;
    switch view.mode {
        case 1u: { c = heat_map(temperature_scale(p.temp)); }
        case 2u: { c = heat_map((log(max(p.stress, 1e5)) / 2.302585 - 5.0) / 5.0); }
        case 3u: { c = heat_map((log(max(length(vec2<f32>(p.vx, p.vy)), 0.01)) / 2.302585 + 1.0) / 4.5); }
        case 4u: {
            let full = select(1.0, 6.0, colors[mat].a > 0.5);
            c = heat_map(1.0 - min(f32(nbonds) / full, 1.0));
        }
        default: {
            let hash = (i * 2654435761u) >> 28u;
            c = base * (1.0 + (f32(hash) - 8.0) * 0.012);
            if ((p.flags & F_STRIPE) != 0u) { c *= vec3<f32>(0.8, 0.76, 0.68); }
            if ((p.flags & F_BURNING) != 0u) { c = mix3(c, vec3<f32>(40.0, 25.0, 15.0), 1.0 - p.fuel); }
            if (p.temp > 750.0) { c = mix3(c, glow_color(p.temp), (p.temp - 750.0) / 500.0); }
        }
    }
    o.color = c / 255.0;
    return o;
}

@fragment
fn p_fs(i: POut) -> @location(0) vec4<f32> { return vec4<f32>(i.color, 1.0); }
