// E5 probes: evaluate the WGSL sag and the WGSL intersection on given points and rays, for comparison with CPU f64.
// Not used by the tracer. Needs types + sag + intersect.

const PROBE_LOCAL: u32 = 0u;   // points are local (x, y)
const PROBE_GLOBAL: u32 = 1u;  // points are global (x, y, z), carried to the local frame here

struct ProbeRay {
    pos: vec4r,
    dir: vec4r,
}

struct SagSample {
    a: vec4r,  // z, dz/dx, dz/dy, local z of the point minus the sag
    b: vec4r,  // unit normal, 1 = inside the sag domain, 2 = inside and w = 0 (no finite gradient), 0 = outside
}

struct HitSample {
    a: vec4r,  // local hit x, y, z, t
    b: vec4r,  // unit normal, hit flag
    c: vec4r,  // sag evaluations spent, evaluations of the root taken, unused x 2
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> surfaces: array<Surface>;
@group(0) @binding(2) var<storage, read> points: array<vec4r>;
@group(0) @binding(3) var<storage, read_write> sag_out: array<SagSample>;
@group(0) @binding(4) var<storage, read> rays: array<ProbeRay>;
@group(0) @binding(5) var<storage, read_write> hit_out: array<HitSample>;

fn unit_normal(ax: real, ay: real, w: real) -> vec3r {
    let big = max(max(abs(ax), abs(ay)), abs(w));
    if (big == 0.0) {
        return vec3r(0.0, 0.0, 1.0);
    }
    return normalize(vec3r(-ax / big, -ay / big, w / big));
}

@compute @workgroup_size(256)
fn probe_sag(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.u2.w) {
        return;
    }
    let s = surfaces[P.u2.y];
    let point = points[id.x];
    var local: vec3r = point.xyz;
    if (P.u2.z == PROBE_GLOBAL) {
        local = to_local(s, point.xyz);
    }
    let v = sag_eval(s.ids0.x, s.shape, s.coef0, s.coef1, local.x, local.y);
    var flag: real = 0.0;
    var gx: real = 0.0;
    var gy: real = 0.0;
    var normal: vec3r = vec3r(0.0, 0.0, 1.0);
    if (v.ok) {
        flag = 1.0;
        normal = unit_normal(v.ax, v.ay, v.w);
        if (v.w > 0.0) {
            gx = v.ax / v.w;
            gy = v.ay / v.w;
        } else {
            flag = 2.0;
        }
    }
    sag_out[id.x] = SagSample(vec4r(v.z, gx, gy, local.z - v.z), vec4r(normal, flag));
}

@compute @workgroup_size(256)
fn probe_hit(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.u2.w) {
        return;
    }
    let s = surfaces[P.u2.y];
    let ray = rays[id.x];
    let h = first_forward(s, to_local(s, ray.pos.xyz), dir_to_local(s, ray.dir.xyz), P.r1.y, false,
                          P.u2.x, P.r0.y, P.r0.z);
    var flag: real = 0.0;
    var normal: vec3r = vec3r(0.0, 0.0, 1.0);
    if (h.ok) {
        flag = 1.0;
        normal = unit_normal(h.ax, h.ay, h.w);
    }
    hit_out[id.x] = HitSample(vec4r(h.pos, h.t), vec4r(normal, flag), vec4r(real(h.iters), real(h.best), 0.0, 0.0));
}
