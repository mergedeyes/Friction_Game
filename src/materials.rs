//! Material database. Values are real-world SI numbers where a real value exists;
//! the game-only ones (burn rate, cross sections) are noted.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NeutronRole {
    None,
    Fissile,
    Reflector,
    Absorber,
    /// Burns in a fission burst's neutrons; useless by itself.
    Fusion,
    /// Only the fast neutrons from fusion split it.
    FastFissile,
}

/// What X-rays from fission and fusion do on meeting a material. Game rules, not opacities.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Xray {
    /// Takes them at its surface as heat. Most things.
    Opaque,
    /// Light elements let them through.
    Clear,
    /// Throws them back like a mirror and keeps a little as heat: lead and gold.
    Mirror,
    /// Soaks up part of each ray per layer and turns into plasma: polystyrene foam.
    Foam,
    /// Its surface boils off outwards, and that drives what is behind it inwards: U-238, tungsten.
    Ablator,
}

#[derive(Clone, Copy, Debug)]
pub struct Detonation {
    /// Specific chemical energy, J/kg.
    pub energy: f64,
    /// Detonation velocity, m/s.
    pub velocity: f64,
    /// Local stress that sets it off, Pa.
    pub shock_stress: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Material {
    pub name: &'static str,
    pub color: [u8; 3],
    /// kg/m^3
    pub density: f64,
    /// Young's modulus, Pa
    pub young: f64,
    /// Tensile strength, Pa
    pub yield_t: f64,
    /// Compressive strength, Pa
    pub yield_c: f64,
    /// Plastic strain to failure. 0 = perfectly brittle.
    pub frac_strain: f64,
    /// Coulomb friction coefficient.
    pub mu: f64,
    /// Attractive force between touching liquid particles, Pa.
    pub cohesion: f64,
    /// Damping ratio of bonds.
    pub damping: f64,
    /// Damping ratio of contacts; sets restitution.
    pub contact_damping: f64,
    /// J/(kg K)
    pub cp: f64,
    /// W/(m K) once burning has begun, for a charge whose product is molten metal. 0 = no change.
    pub reacted_conductivity: f64,
    /// W/(m K)
    pub conductivity: f64,
    /// K. Bonds let go above this. f64::MAX = never melts (burns instead).
    pub melt: f64,
    /// K. Particle turns into gas above this.
    pub boil: f64,
    /// Latent heat of vaporisation, J/kg. A particle stays at `boil` until this is paid.
    pub latent: f64,
    /// Fraction of particle mass that enters the gas grid on vaporising.
    pub vapor_mass: f64,
    /// K. Burning starts above this. f64::MAX = does not burn.
    pub ignite: f64,
    /// K, the flash point. Above it a liquid gives off enough vapour to burn, and that vapour
    /// catches in air hotter than `ignite` without the liquid itself getting that hot. This is
    /// how a flame runs across spilt petrol. f64::MAX = only by heating to `ignite`.
    pub flash: f64,
    /// J/kg released by burning.
    pub burn_energy: f64,
    /// Fuel fraction consumed per simulated second (game-tuned).
    pub burn_rate: f64,
    /// Fraction of burn heat kept in the particle (the rest heats the air).
    pub burn_self: f64,
    /// Burnt-out particles stay as hot slag instead of vanishing.
    pub burn_leaves_residue: bool,
    pub detonation: Option<Detonation>,
    /// Spread of bond strength. Real solids are disordered; a uniform lattice cracks along
    /// perfectly straight planes instead. 0.5 means strengths vary by +-50%.
    pub disorder: f64,
    /// Forms a bonded solid when spawned.
    pub bonded: bool,
    pub neutron: NeutronRole,
    pub xray: Xray,
    /// Show in the drawing palette.
    pub drawable: bool,
}

const BASE: Material = Material {
    name: "",
    color: [255, 0, 255],
    density: 1000.0,
    young: 1e9,
    yield_t: 1e7,
    yield_c: 1e7,
    frac_strain: 0.1,
    mu: 0.5,
    cohesion: 0.0,
    damping: 0.04,
    contact_damping: 0.35,
    cp: 1000.0,
    conductivity: 1.0,
    reacted_conductivity: 0.0,
    melt: f64::MAX,
    boil: 5000.0,
    latent: 2e6,
    vapor_mass: 0.1,
    ignite: f64::MAX,
    flash: f64::MAX,
    burn_energy: 0.0,
    burn_rate: 0.0,
    burn_self: 0.3,
    burn_leaves_residue: false,
    detonation: None,
    disorder: 0.1,
    bonded: true,
    neutron: NeutronRole::None,
    xray: Xray::Opaque,
    drawable: true,
};

pub const STEEL: u8 = 0;
pub const ARMOR: u8 = 1;
pub const TUNGSTEN: u8 = 2;
pub const ALUMINIUM: u8 = 3;
pub const LEAD: u8 = 4;
pub const PLYWOOD: u8 = 5;
pub const CONCRETE: u8 = 6;
pub const GLASS: u8 = 7;
pub const RUBBER: u8 = 8;
pub const ICE: u8 = 9;
pub const SAND: u8 = 10;
pub const WATER: u8 = 11;
pub const FUEL: u8 = 12;
pub const TNT: u8 = 13;
pub const THERMITE: u8 = 14;
pub const URANIUM: u8 = 15;
pub const BERYLLIUM: u8 = 16;
pub const BORON: u8 = 17;
pub const BEDROCK: u8 = 18;

pub const TIN: u8 = 19;
pub const PLASTIC: u8 = 20;
pub const GELATINE: u8 = 21;
pub const MUSCLE: u8 = 22;
pub const BONE: u8 = 23;
pub const PLUTONIUM: u8 = 24;
pub const DEUTERIUM_ICE: u8 = 25;
pub const DEUTERIUM: u8 = 26;
pub const LITHIUM_DEUTERIDE: u8 = 27;
pub const URANIUM_238: u8 = 28;
pub const GOLD: u8 = 29;
pub const FOAM: u8 = 30;
pub const INTERSTAGE: u8 = 31;

// The GPU keeps a 32-bit mask of the materials in use: there is room for no more than 32.
pub static MATERIALS: [Material; 32] = [
    Material {
        name: "Steel",
        contact_damping: 0.6,
        latent: 6.300000e6,
        color: [150, 158, 170],
        density: 7850.0,
        young: 200e9,
        yield_t: 400e6,
        yield_c: 400e6,
        frac_strain: 0.30,
        mu: 0.5,
        cp: 490.0,
        conductivity: 50.0,
        melt: 1700.0,
        boil: 3100.0,
        ..BASE
    },
    Material {
        name: "Armor steel",
        contact_damping: 0.6,
        latent: 6.300000e6,
        color: [92, 110, 92],
        density: 7850.0,
        young: 210e9,
        yield_t: 1100e6,
        yield_c: 1100e6,
        frac_strain: 0.14,
        mu: 0.5,
        cp: 480.0,
        conductivity: 40.0,
        melt: 1750.0,
        boil: 3100.0,
        ..BASE
    },
    Material {
        name: "Tungsten",
        contact_damping: 0.6,
        latent: 4.500000e6,
        color: [70, 70, 84],
        density: 19000.0,
        young: 400e9,
        yield_t: 1600e6,
        yield_c: 2500e6,
        frac_strain: 0.08,
        mu: 0.4,
        cp: 134.0,
        conductivity: 170.0,
        melt: 3680.0,
        boil: 5900.0,
        xray: Xray::Ablator,
        ..BASE
    },
    Material {
        name: "Aluminium",
        contact_damping: 0.65,
        latent: 1.090000e7,
        color: [205, 208, 214],
        density: 2700.0,
        young: 70e9,
        yield_t: 270e6,
        yield_c: 270e6,
        frac_strain: 0.15,
        mu: 0.6,
        cp: 900.0,
        conductivity: 200.0,
        melt: 930.0,
        boil: 2740.0,
        ..BASE
    },
    Material {
        name: "Lead",
        damping: 0.7,
        latent: 8.700000e5,
        color: [98, 102, 122],
        density: 11340.0,
        young: 16e9,
        yield_t: 18e6,
        yield_c: 18e6,
        frac_strain: 0.6,
        mu: 0.7,
        contact_damping: 0.7,
        cp: 130.0,
        conductivity: 35.0,
        melt: 600.0,
        boil: 2020.0,
        xray: Xray::Mirror,
        ..BASE
    },
    Material {
        name: "Plywood",
        damping: 0.2,
        disorder: 0.25,
        contact_damping: 0.7,
        latent: 2.000000e6,
        color: [191, 148, 92],
        density: 600.0,
        young: 9e9,
        yield_t: 40e6,
        yield_c: 30e6,
        frac_strain: 0.02,
        mu: 0.45,
        cp: 1700.0,
        conductivity: 0.15,
        boil: 1500.0,
        ignite: 570.0,
        burn_energy: 15e6,
        burn_rate: 0.5,
        ..BASE
    },
    Material {
        name: "Concrete",
        damping: 0.25,
        disorder: 0.5,
        contact_damping: 0.8,
        latent: 5.000000e6,
        color: [146, 146, 138],
        density: 2400.0,
        young: 30e9,
        yield_t: 3.5e6,
        yield_c: 35e6,
        frac_strain: 0.002,
        mu: 0.65,
        cp: 900.0,
        conductivity: 1.5,
        melt: 1800.0,
        boil: 3000.0,
        ..BASE
    },
    Material {
        name: "Glass",
        disorder: 0.3,
        contact_damping: 0.5,
        latent: 5.000000e6,
        color: [150, 210, 225],
        density: 2500.0,
        young: 70e9,
        yield_t: 45e6,
        yield_c: 500e6,
        frac_strain: 0.0,
        mu: 0.3,
        damping: 0.02,
        cp: 840.0,
        conductivity: 1.0,
        melt: 1400.0,
        boil: 2500.0,
        ..BASE
    },
    Material {
        name: "Rubber",
        latent: 2.000000e6,
        color: [48, 44, 50],
        density: 1100.0,
        young: 0.1e9,
        yield_t: 15e6,
        yield_c: 60e6,
        frac_strain: 3.0,
        mu: 1.0,
        damping: 0.05,
        contact_damping: 0.08,
        cp: 1400.0,
        conductivity: 0.15,
        boil: 1200.0,
        ignite: 600.0,
        burn_energy: 30e6,
        burn_rate: 0.25,
        ..BASE
    },
    Material {
        name: "Ice",
        disorder: 0.4,
        contact_damping: 0.6,
        latent: 2.260000e6,
        color: [205, 235, 248],
        density: 917.0,
        young: 9e9,
        yield_t: 1.5e6,
        yield_c: 10e6,
        frac_strain: 0.0,
        mu: 0.03,
        cp: 2100.0,
        conductivity: 2.2,
        melt: 273.0,
        boil: 373.0,
        vapor_mass: 0.02,
        ..BASE
    },
    Material {
        name: "Sand",
        latent: 9.000000e6,
        color: [216, 190, 130],
        density: 1600.0,
        young: 1e9,
        mu: 0.7,
        contact_damping: 0.7,
        cp: 800.0,
        conductivity: 0.3,
        melt: 1900.0,
        boil: 3000.0,
        bonded: false,
        ..BASE
    },
    Material {
        name: "Water",
        latent: 2.260000e6,
        color: [50, 120, 220],
        density: 1000.0,
        young: 2.2e9,
        mu: 0.01,
        cohesion: 0.002e6,
        contact_damping: 0.5,
        cp: 4180.0,
        conductivity: 0.6,
        boil: 373.0,
        vapor_mass: 0.02,
        bonded: false,
        ..BASE
    },
    Material {
        name: "Fuel",
        latent: 3.500000e5,
        color: [150, 120, 40],
        density: 750.0,
        young: 1.3e9,
        mu: 0.01,
        cohesion: 0.001e6,
        contact_damping: 0.5,
        cp: 2000.0,
        conductivity: 0.15,
        boil: 800.0,
        vapor_mass: 0.05,
        ignite: 500.0,
        // Petrol, -43 °C.
        flash: 230.0,
        burn_energy: 44e6,
        burn_rate: 1.5,
        burn_self: 0.1,
        bonded: false,
        ..BASE
    },
    Material {
        name: "TNT",
        disorder: 0.4,
        contact_damping: 0.7,
        latent: 5.000000e5,
        color: [205, 90, 60],
        density: 1650.0,
        young: 12e9,
        yield_t: 5e6,
        yield_c: 15e6,
        frac_strain: 0.005,
        mu: 0.5,
        cp: 1400.0,
        conductivity: 0.25,
        boil: 800.0,
        detonation: Some(Detonation {
            energy: 4.2e6,
            velocity: 6900.0,
            shock_stress: 700e6,
        }),
        ignite: 570.0,
        ..BASE
    },
    Material {
        name: "Thermite",
        disorder: 0.4,
        contact_damping: 0.7,
        latent: 6.000000e6,
        color: [130, 60, 50],
        density: 2800.0,
        young: 2e9,
        yield_t: 2e6,
        yield_c: 8e6,
        frac_strain: 0.002,
        mu: 0.6,
        cp: 800.0,
        conductivity: 0.5,
        reacted_conductivity: 150.0,
        melt: 3200.0,
        boil: 4000.0,
        ignite: 900.0,
        burn_energy: 4e6,
        burn_rate: 3.0,
        burn_self: 1.0,
        burn_leaves_residue: true,
        ..BASE
    },
    Material {
        name: "Uranium-235",
        contact_damping: 0.7,
        latent: 1.900000e6,
        color: [90, 170, 90],
        density: 19000.0,
        young: 170e9,
        yield_t: 400e6,
        yield_c: 400e6,
        frac_strain: 0.3,
        mu: 0.5,
        cp: 120.0,
        conductivity: 27.0,
        melt: 1400.0,
        boil: 4400.0,
        vapor_mass: 0.2,
        neutron: NeutronRole::Fissile,
        ..BASE
    },
    Material {
        name: "Beryllium",
        disorder: 0.25,
        contact_damping: 0.55,
        latent: 2.400000e7,
        color: [200, 215, 200],
        density: 1850.0,
        young: 290e9,
        yield_t: 350e6,
        yield_c: 500e6,
        frac_strain: 0.03,
        mu: 0.4,
        cp: 1820.0,
        conductivity: 200.0,
        melt: 1560.0,
        boil: 2740.0,
        neutron: NeutronRole::Reflector,
        xray: Xray::Clear,
        ..BASE
    },
    Material {
        name: "Boron carbide",
        disorder: 0.25,
        contact_damping: 0.5,
        latent: 1.000000e7,
        color: [40, 40, 44],
        density: 2520.0,
        young: 450e9,
        yield_t: 300e6,
        yield_c: 3000e6,
        frac_strain: 0.0,
        mu: 0.4,
        cp: 950.0,
        conductivity: 30.0,
        melt: 2700.0,
        boil: 3800.0,
        neutron: NeutronRole::Absorber,
        ..BASE
    },
    Material {
        name: "Bedrock",
        disorder: 0.0,
        contact_damping: 0.7,
        latent: 1.000000e12,
        color: [58, 54, 62],
        density: 3000.0,
        young: 100e9,
        yield_t: 1e12,
        yield_c: 1e12,
        frac_strain: 1e9,
        mu: 0.7,
        cp: 900.0,
        conductivity: 2.0,
        boil: 1e9,
        ..BASE
    },
    Material {
        name: "Tin",
        damping: 0.5,
        contact_damping: 0.8,
        latent: 2.500000e6,
        color: [176, 180, 186],
        density: 7300.0,
        young: 50e9,
        yield_t: 14e6,
        yield_c: 14e6,
        frac_strain: 0.45,
        mu: 0.6,
        cp: 227.0,
        conductivity: 66.0,
        melt: 505.0,
        boil: 2875.0,
        ..BASE
    },
    Material {
        name: "Plastic (HDPE)",
        contact_damping: 0.5,
        latent: 1.000000e6,
        color: [226, 226, 214],
        density: 950.0,
        young: 1.0e9,
        yield_t: 26e6,
        yield_c: 26e6,
        frac_strain: 0.6,
        mu: 0.25,
        cp: 1900.0,
        conductivity: 0.45,
        melt: 400.0,
        boil: 800.0,
        ignite: 620.0,
        burn_energy: 43e6,
        burn_rate: 0.4,
        ..BASE
    },
    // Ballistic gelatine, 10%. Moduli at impact rates, well above the slow-test values.
    Material {
        name: "Gelatine",
        contact_damping: 0.5,
        damping: 0.2,
        color: [226, 190, 120],
        density: 1060.0,
        young: 3e6,
        yield_t: 0.5e6,
        yield_c: 2e6,
        frac_strain: 0.5,
        mu: 0.3,
        cp: 3900.0,
        conductivity: 0.5,
        melt: 309.0,
        boil: 373.0,
        latent: 2.2e6,
        vapor_mass: 0.05,
        disorder: 0.15,
        ..BASE
    },
    Material {
        name: "Muscle",
        contact_damping: 0.6,
        damping: 0.3,
        color: [150, 50, 55],
        density: 1060.0,
        young: 5e6,
        yield_t: 1e6,
        yield_c: 3e6,
        frac_strain: 0.6,
        mu: 0.4,
        cp: 3500.0,
        conductivity: 0.5,
        boil: 373.0,
        latent: 2.2e6,
        vapor_mass: 0.05,
        ignite: 650.0,
        burn_energy: 6e6,
        burn_rate: 0.3,
        burn_leaves_residue: true,
        disorder: 0.2,
        ..BASE
    },
    // Cortical bone: stiff, and brittle once past a percent or two.
    Material {
        name: "Bone",
        contact_damping: 0.5,
        color: [232, 226, 200],
        density: 1900.0,
        young: 17e9,
        yield_t: 130e6,
        yield_c: 190e6,
        frac_strain: 0.012,
        mu: 0.45,
        cp: 1300.0,
        conductivity: 0.5,
        melt: 1800.0,
        boil: 3000.0,
        latent: 3e6,
        disorder: 0.3,
        ..BASE
    },
    Material {
        name: "Plutonium-239",
        contact_damping: 0.7,
        latent: 1.300000e6,
        color: [176, 120, 196],
        density: 19800.0,
        young: 96e9,
        yield_t: 300e6,
        yield_c: 300e6,
        frac_strain: 0.2,
        mu: 0.5,
        cp: 130.0,
        conductivity: 7.0,
        melt: 912.0,
        boil: 3500.0,
        vapor_mass: 0.2,
        neutron: NeutronRole::Fissile,
        ..BASE
    },
    // Keeps cold by itself for a little while: it conducts heat poorly and holds a lot per kelvin.
    Material {
        name: "Deuterium ice",
        disorder: 0.4,
        contact_damping: 0.6,
        latent: 3.000000e5,
        color: [190, 225, 255],
        density: 195.0,
        young: 0.3e9,
        yield_t: 0.5e6,
        yield_c: 2e6,
        frac_strain: 0.0,
        mu: 0.05,
        cp: 3000.0,
        conductivity: 0.3,
        melt: 18.7,
        boil: 23.7,
        vapor_mass: 0.05,
        neutron: NeutronRole::Fusion,
        xray: Xray::Clear,
        ..BASE
    },
    Material {
        name: "Liquid deuterium",
        latent: 3.000000e5,
        color: [150, 200, 255],
        density: 162.0,
        young: 0.1e9,
        mu: 0.01,
        cohesion: 0.001e6,
        contact_damping: 0.5,
        cp: 6000.0,
        conductivity: 0.12,
        boil: 23.7,
        vapor_mass: 0.05,
        bonded: false,
        neutron: NeutronRole::Fusion,
        xray: Xray::Clear,
        ..BASE
    },
    Material {
        name: "Lithium deuteride",
        disorder: 0.25,
        contact_damping: 0.5,
        latent: 4.000000e6,
        color: [226, 226, 214],
        density: 820.0,
        young: 60e9,
        yield_t: 40e6,
        yield_c: 200e6,
        frac_strain: 0.0,
        mu: 0.4,
        cp: 3500.0,
        conductivity: 7.0,
        melt: 965.0,
        boil: 1500.0,
        vapor_mass: 0.2,
        neutron: NeutronRole::Fusion,
        ..BASE
    },
    Material {
        name: "Uranium-238",
        contact_damping: 0.7,
        latent: 1.900000e6,
        color: [84, 110, 84],
        density: 19000.0,
        young: 170e9,
        yield_t: 400e6,
        yield_c: 400e6,
        frac_strain: 0.3,
        mu: 0.5,
        cp: 120.0,
        conductivity: 27.0,
        melt: 1400.0,
        boil: 4400.0,
        vapor_mass: 0.2,
        neutron: NeutronRole::FastFissile,
        xray: Xray::Ablator,
        ..BASE
    },
    Material {
        name: "Gold",
        contact_damping: 0.7,
        latent: 1.740000e6,
        color: [228, 186, 64],
        density: 19300.0,
        young: 79e9,
        yield_t: 120e6,
        yield_c: 120e6,
        frac_strain: 0.5,
        mu: 0.5,
        cp: 129.0,
        conductivity: 318.0,
        melt: 1337.0,
        boil: 3129.0,
        vapor_mass: 0.2,
        xray: Xray::Mirror,
        ..BASE
    },
    // Extruded polystyrene. Light enough that X-rays get a few layers in before it is all gone.
    Material {
        name: "Polystyrene foam",
        disorder: 0.3,
        damping: 0.3,
        contact_damping: 0.8,
        latent: 1.000000e6,
        color: [214, 230, 242],
        density: 40.0,
        young: 12e6,
        yield_t: 0.45e6,
        yield_c: 0.3e6,
        frac_strain: 0.05,
        mu: 0.5,
        cp: 1300.0,
        conductivity: 0.035,
        melt: 450.0,
        boil: 700.0,
        vapor_mass: 1.0,
        ignite: 700.0,
        burn_energy: 40e6,
        burn_rate: 1.0,
        xray: Xray::Foam,
        ..BASE
    },
    // A game material for between the stages: it blocks the line of sight from primary to
    // secondary and throws X-rays back into the case, and it is tough and slow to boil, so it stays
    // in place through the flash and holds back the primary's debris for a while.
    Material {
        name: "Interstage shield",
        disorder: 0.2,
        contact_damping: 0.7,
        latent: 2.000000e7,
        color: [120, 92, 70],
        density: 6000.0,
        young: 120e9,
        yield_t: 300e6,
        yield_c: 900e6,
        frac_strain: 0.05,
        mu: 0.5,
        cp: 900.0,
        conductivity: 2.0,
        melt: 3600.0,
        boil: 6500.0,
        xray: Xray::Mirror,
        ..BASE
    },
];
