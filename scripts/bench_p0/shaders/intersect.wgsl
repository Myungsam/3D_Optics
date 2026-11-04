// Ray-surface intersection, local frame: base-quadric seeds, then Newton on the full sag (plan 168, tracer.py:128).
// fast_gpu.cpu_first_forward is the same algorithm in f64 numpy; a change here must go there too.
//
// Differences from the f64 forward_roots of plan 168, on purpose: no bracket search. A chord that crosses an asphere
// twice from a single seed finds one root only (the rays that do it are display-only and rare; E5 counts them through
// the signature). Needs from sag.wgsl: sag_eval. Needs from types.wgsl: Surface.

const SEED_BRANCH_SLACK: real = 1e-6;  // the on-branch test c (1 + k) z <= 1 at a hemisphere rim, with round-off

struct Seeds {
    t1: real,
    t2: real,
    n: u32,
}

// Roots of the base quadric along q + t d. Ordered by t + t0 (path from the true start). citardauq, as tracer.py:116.
fn quadric_seeds(quad: vec4r, q: vec3r, d: vec3r, t0: real) -> Seeds {
    let a = quad.x * d.x * d.x + quad.y * d.y * d.y + quad.z * d.z * d.z;
    let b = quad.x * q.x * d.x + quad.y * q.y * d.y + quad.z * q.z * d.z - d.z;
    let c = quad.x * q.x * q.x + quad.y * q.y * q.y + quad.z * q.z * q.z - 2.0 * q.z;
    let disc = b * b - a * c;
    if (disc < 0.0) {
        return Seeds(0.0, 0.0, 0u);
    }
    let root = sqrt(disc);
    var h: real = -(b - root);
    if (b >= 0.0) {
        h = -(b + root);
    }
    if (h == 0.0) {
        if (a == 0.0) {
            return Seeds(0.0, 0.0, 0u);  // parallel to a plane
        }
        return Seeds(0.0, 0.0, 1u);      // double root at the rebased start
    }
    let ta = c / h;
    if (abs(a) * 1e20 <= abs(h)) {
        return Seeds(ta, 0.0, 1u);       // a = 0: one root
    }
    let tb = h / a;
    if (abs(tb + t0) < abs(ta + t0)) {
        return Seeds(tb, ta, 2u);        // nearer the start first
    }
    return Seeds(ta, tb, 2u);
}

struct NewtonOut {
    t: real,
    sag: SagOut,
    iters: u32,
    ok: bool,
}

// Newton on z - sag(x, y) along q + t d, from the seed. Stops when the step is below the tolerance or the round-off
// floor of the step (tracer.py:134): near a steep rim the sag carries the slope times the round-off of x and y.
// Counts sag evaluations; the last converged step needs no further one. A step that leaves the sag domain is halved
// back, as tracer.py does, and each halving costs an evaluation against the same limit.
fn newton(kind: u32, shape: vec4r, a0: vec4r, a1: vec4r, q: vec3r, d: vec3r, seed: real,
          limit: u32, tol: real, ulps_eps: real) -> NewtonOut {
    var t: real = seed;
    var last: real = 0.0;
    var out: SagOut = sag_outside();
    var iters: u32 = 0u;
    loop {
        if (iters >= limit) {
            break;
        }
        iters += 1u;
        let x = q.x + t * d.x;
        let y = q.y + t * d.y;
        let z = q.z + t * d.z;
        let s = sag_eval(kind, shape, a0, a1, x, y);
        if (!s.ok) {
            if (last == 0.0) {
                break;
            }
            last = 0.5 * last;
            t = t - last;
            continue;
        }
        out = s;
        let g = z - s.z;
        if (g == 0.0) {
            return NewtonOut(t, out, iters, true);  // exactly on the surface, also a tangent ray
        }
        let den = s.w * d.z - s.ax * d.x - s.ay * d.y;  // (dz - gx dx - gy dy) w
        if (den == 0.0) {
            break;  // tangent, off the surface
        }
        let dt = -g * s.w / den;
        let noise = ulps_eps * (abs(s.z) * s.w + abs(s.ax * x) + abs(s.ay * y)) / abs(den);
        t = t + dt;
        if (abs(dt) <= max(tol, noise)) {
            return NewtonOut(t, out, iters, true);
        }
        last = dt;
    }
    return NewtonOut(t, out, iters, false);
}

fn inside_extent(extent: vec4r, kind: u32, x: real, y: real) -> bool {
    let dx = x - extent.z;
    let dy = y - extent.w;
    if (kind == 1u) {  // EXT_RECT
        return abs(dx) <= extent.x && abs(dy) <= extent.y;
    }
    return dx * dx + dy * dy <= extent.x * extent.x;
}

struct Hit {
    t: real,      // signed path from the ray start
    pos: vec3r,   // local hit point
    ax: real,     // normal toward local +z = (-ax, -ay, w) / |.|
    ay: real,
    w: real,
    iters: u32,   // sag evaluations spent on this surface, converged or not
    best: u32,    // sag evaluations of the root taken
    failed: u32,  // candidate roots given up at the iteration limit or the domain edge
    ok: bool,
}

fn hit_none(iters: u32, failed: u32) -> Hit {
    return Hit(0.0, vec3r(0.0), 0.0, 0.0, 1.0, iters, 0u, failed, false);
}

// The first root along the ray with t > t_min and inside the extent. p and d are local. On the surface the ray just
// left (is_last), the seed nearest the start is the root it left: it is dropped, so a grazing exit cannot self-hit at
// any t_min; a plane or other exact single-root surface has nothing left.
fn first_forward(s: Surface, p: vec3r, d: vec3r, t_min: real, is_last: bool,
                 limit: u32, tol: real, ulps_eps: real) -> Hit {
    let t0 = -dot(p, d);
    let q = p + t0 * d;  // the point nearest the vertex: a far start does not limit the residual
    let exact = s.quad.w > 0.5;
    let seeds = quadric_seeds(s.quad, q, d, t0);
    var t1: real = seeds.t1;
    var t2: real = seeds.t2;
    var n: u32 = seeds.n;
    if (n == 0u) {
        if (exact || d.z == 0.0) {
            return hit_none(0u, 0u);
        }
        t1 = -q.z / d.z;  // no real quadric root: Newton on the full sag starts from the vertex plane
        n = 1u;
    }
    if (is_last) {
        if (n == 2u) {
            if (abs(t1 + t0) <= abs(t2 + t0)) {
                t1 = t2;
            }
            n = 1u;
        } else if (exact) {
            return hit_none(0u, 0u);
        }
    }
    let ext_kind = s.ids1.x;
    let reach = 2.0 * max(s.extent.x, s.extent.y) + 1.0;
    var iters: u32 = 0u;
    var failed: u32 = 0u;
    for (var k: u32 = 0u; k < n; k++) {
        var seed: real = t1;
        if (k == 1u) {
            seed = t2;
        }
        // not on the sag branch: not a root of this surface
        if (s.quad.z * (q.z + seed * d.z) > 1.0 + SEED_BRANCH_SLACK) {
            continue;
        }
        // far outside the surface, as a chord's second root usually is: Newton would only wander
        let ox = q.x + seed * d.x - s.extent.z;
        let oy = q.y + seed * d.y - s.extent.w;
        if (ox * ox + oy * oy > reach * reach) {
            continue;
        }
        let nw = newton(s.ids0.x, s.shape, s.coef0, s.coef1, q, d, seed, limit, tol, ulps_eps);
        iters += nw.iters;
        if (!nw.ok) {
            failed += 1u;
            continue;
        }
        let t_abs = nw.t + t0;
        if (t_abs <= t_min) {
            continue;
        }
        let hit = q + nw.t * d;
        if (!inside_extent(s.extent, ext_kind, hit.x, hit.y)) {
            continue;
        }
        return Hit(t_abs, hit, nw.sag.ax, nw.sag.ay, nw.sag.w, iters, nw.iters, failed, true);
    }
    return hit_none(iters, failed);
}

// The origin is hi (rounded, in rot*.w) + lo, with lo kept in the local frame and applied after the rotation. p - hi is
// exact near the part (Sterbenz), so a part 500 mm out keeps its origin to far below one ulp of its coordinate.
// Do not write this as (p - hi) - lo: the Intel Vulkan driver reassociates that to p - (hi + lo), which rounds lo away
// (found by E5: GPU local coordinates matched the f32 replica of the reassociated form to one ulp, 1e-5 mm off the
// other). Across the products of the rotation there is nothing to reassociate. Control "origin_lo" in e5_sag.py.
fn to_local(s: Surface, p: vec3r) -> vec3r {
    let rel = p - vec3r(s.rot0.w, s.rot1.w, s.rot2.w);
    return vec3r(dot(s.rot0.xyz, rel), dot(s.rot1.xyz, rel), dot(s.rot2.xyz, rel)) - s.origin_lo.xyz;
}

fn dir_to_local(s: Surface, d: vec3r) -> vec3r {
    return vec3r(dot(s.rot0.xyz, d), dot(s.rot1.xyz, d), dot(s.rot2.xyz, d));
}

fn dir_to_global(s: Surface, v: vec3r) -> vec3r {
    return s.rot0.xyz * v.x + s.rot1.xyz * v.y + s.rot2.xyz * v.z;
}

fn to_global(s: Surface, v: vec3r) -> vec3r {
    return vec3r(s.rot0.w, s.rot1.w, s.rot2.w) + dir_to_global(s, v + s.origin_lo.xyz);
}
