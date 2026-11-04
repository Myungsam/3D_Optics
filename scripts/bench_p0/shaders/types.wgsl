// Types shared by every FastRays prototype shader (plan 172, lane sheet p0-wgsl). proto/fast_gpu.py concatenates
// types + sag + intersect + the entry-point file into one module, and its numpy dtypes mirror these structs.
//
// The f64 lane swaps the one word in the next line: "real" is the only way a floating type appears below, apart from
// the f32 line-buffer words and the f32 ray power, which stay f32 in both precisions.
alias real = f32;
alias vec2r = vec2<real>;
alias vec3r = vec3<real>;
alias vec4r = vec4<real>;

const KIND_PLANE: u32 = 0u;
const KIND_STANDARD: u32 = 1u;
const KIND_EVENASPH: u32 = 2u;
const KIND_ODDASPHE: u32 = 3u;
const KIND_TOROIDAL: u32 = 4u;

const INT_REFRACT: u32 = 0u;
const INT_MIRROR: u32 = 1u;
const INT_SPLIT: u32 = 2u;
const INT_PARAXIAL: u32 = 3u;
const INT_ABSORB: u32 = 4u;

const EXT_CIRC: u32 = 0u;
const EXT_RECT: u32 = 1u;

const AP_NONE: u32 = 0u;
const AP_CIRC: u32 = 1u;
const AP_RECT: u32 = 2u;
const AP_ELLIP: u32 = 3u;

const NO_SURFACE: u32 = 0xFFFFu;

// Event codes: (surface << 2) | variant. Same in the CPU reference (fast_gpu.cpu_trace).
const V_THROUGH: u32 = 0u;  // refraction, paraxial lens, the transmitted child of a splitter
const V_REFLECT: u32 = 1u;  // mirror, the reflected child of a splitter, total internal reflection
const V_ABSORB: u32 = 2u;   // detector, explicit aperture
const V_STOPPED: u32 = 3u;  // rim_absorbed or medium_mismatch on this surface
const CODE_ESCAPE: u32 = 0xFFFFFFFCu;   // left the scene in air
const CODE_RIM_NONE: u32 = 0xFFFFFFFFu; // left a glass section through no surface

const SIG_INIT: u32 = 2166136261u;
const SIG_PRIME: u32 = 16777619u;

// One row of the surface table, 14 vec4r + 2 vec4<u32>. See fast_gpu.surface_dtype.
struct Surface {
    rot0: vec4r,       // rows of the global -> local rotation (columns of local -> global); w = origin, rounded
    rot1: vec4r,
    rot2: vec4r,
    origin_lo: vec4r,  // xyz = origin minus its rounding, in the local frame; see to_local
    bound: vec4r,      // bounding sphere of this surface, global: centre, radius
    part_bound: vec4r, // bounding sphere of its part: a rim-absorbed ray stops on it
    shape: vec4r,      // c, (1 + k) c^2, toroid rotation radius R, round-off allowance at the conic rim
    quad: vec4r,       // base quadric cx, cy, cz of cx x^2 + cy y^2 + cz z^2 - 2z = 0; w = 1 if it is the whole surface
    coef0: vec4r,      // polynomial terms 1..4 (EVENASPH PARM 1-4, ODDASPHE PARM 1-4, TOROIDAL PARM 2-5)
    coef1: vec4r,      // polynomial terms 5..8 (TOROIDAL PARM 6-8, then 0)
    extent: vec4r,     // a, b, centre x, centre y: outside it the surface does not exist
    aperture: vec4r,   // a, b, dx, dy: inside the extent, outside this the light is blocked
    aperture2: vec4r,  // r_min, unused x 3
    optics: vec4r,     // n on local -z, n on local +z, splitter R, 1/f of a paraxial lens
    ids0: vec4<u32>,   // kind, interaction, section on local -z, section on local +z (0 = ambient air)
    ids1: vec4<u32>,   // extent kind, aperture kind, 1 = obscuration, part index
}

struct Ray {
    pos_opl: vec4r,    // global position, optical path
    dir_n: vec4r,      // global unit direction, index of the current medium
    tag: vec4<u32>,    // root id, path signature, last | section << 16 | depth << 24, power as f32 bits
}

struct Event {
    pos_opl: vec4r,    // where it happened; the optical path there
    dir_power: vec4r,  // direction after it (before it for a terminal event); power
    tag: vec4<u32>,    // root id, signature after it, code, depth
}

struct Params {
    u0: vec4<u32>,     // number of surfaces, number of root rays, number of displayed roots, ray capacity
    u1: vec4<u32>,     // segment capacity, vertices per segment, event capacity, depth limit
    u2: vec4<u32>,     // Newton iteration limit, probe surface, probe mode, number of probe points
    r0: vec4r,         // T_EPS, Newton step tolerance, round-off floor factor (ulps * eps), escape length
    r1: vec4r,         // minimum power, probe t_min, unused x 2
}

// The order is fast_gpu.COUNTER_NAMES.
struct Counters {
    out_count: atomic<u32>,      // rays appended for the next generation (reset by prepare)
    seg_count: atomic<u32>,      // line segments claimed (may pass the capacity)
    event_count: atomic<u32>,    // events claimed (may pass the capacity)
    total_rays: atomic<u32>,     // rays traced, all generations
    max_generation: atomic<u32>, // largest generation
    escaped: atomic<u32>,
    absorbed: atomic<u32>,
    vignetted: atomic<u32>,
    rim_absorbed: atomic<u32>,
    medium_mismatch: atomic<u32>,
    depth_limited: atomic<u32>,
    low_power: atomic<u32>,
    tir: atomic<u32>,
    ray_overflow: atomic<u32>,
    newton_failed: atomic<u32>,  // candidate roots given up at the iteration limit or the domain edge
    max_newton: atomic<u32>,     // most sag evaluations of any accepted root
}

struct Args {
    x: u32,        // workgroups of the next trace dispatch
    y: u32,
    z: u32,
    n_rays: u32,   // rays in the current generation
}
