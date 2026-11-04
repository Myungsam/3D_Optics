// One bounce of the branching FastRays tracer (plan 172). Dispatched indirectly once per generation: reads rays_in,
// finds each ray's nearest surface by brute force behind bounding spheres, appends its children to rays_out with an
// atomic counter, and writes display segments and (when asked) events. No readback is ever needed to run it.
// fast_gpu.cpu_trace is the same algorithm in f64 numpy; a change here must go there too. Needs types, sag, intersect.

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> surfaces: array<Surface>;
@group(0) @binding(2) var<storage, read> rays_in: array<Ray>;
@group(0) @binding(3) var<storage, read_write> rays_out: array<Ray>;
@group(0) @binding(4) var<storage, read_write> C: Counters;
@group(0) @binding(5) var<storage, read_write> segments: array<u32>;
@group(0) @binding(6) var<storage, read_write> events: array<Event>;
@group(0) @binding(7) var<storage, read> args: Args;

const FAR: real = 1e30;

fn emit_segment(root: u32, a: vec3r, b: vec3r) {
    if (root >= P.u0.z) {
        return;
    }
    let i = atomicAdd(&C.seg_count, 1u);
    if (i >= P.u1.x) {
        return;
    }
    let w = i * P.u1.y * 3u;
    segments[w] = bitcast<u32>(f32(a.x));
    segments[w + 1u] = bitcast<u32>(f32(a.y));
    segments[w + 2u] = bitcast<u32>(f32(a.z));
    segments[w + 3u] = bitcast<u32>(f32(b.x));
    segments[w + 4u] = bitcast<u32>(f32(b.y));
    segments[w + 5u] = bitcast<u32>(f32(b.z));
}

fn emit_event(pos: vec3r, opl: real, dir: vec3r, power: f32, root: u32, sig: u32, code: u32, depth: u32) {
    if (P.u1.z == 0u) {
        return;
    }
    let i = atomicAdd(&C.event_count, 1u);
    if (i >= P.u1.z) {
        return;
    }
    events[i] = Event(vec4r(pos, opl), vec4r(dir, real(power)), vec4<u32>(root, sig, code, depth));
}

fn next_sig(sig: u32, code: u32) -> u32 {
    return (sig ^ code) * SIG_PRIME;
}

fn surface_code(index: u32, variant: u32) -> u32 {
    return (index << 2u) | variant;
}

// Writes a child ray. `depth` is the child's. Stops it instead when it is too weak or too deep.
fn spawn(pos: vec3r, opl: real, dir: vec3r, n: real, root: u32, sig: u32, last: u32, section: u32, depth: u32,
         power: f32) {
    if (real(power) < P.r1.x) {
        atomicAdd(&C.low_power, 1u);
        return;
    }
    if (depth >= P.u1.w) {
        atomicAdd(&C.depth_limited, 1u);
        return;
    }
    let i = atomicAdd(&C.out_count, 1u);
    if (i >= P.u0.w) {
        atomicAdd(&C.ray_overflow, 1u);
        return;
    }
    let packed = (last & 0xFFFFu) | (section << 16u) | (depth << 24u);
    rays_out[i] = Ray(vec4r(pos, opl), vec4r(dir, n), vec4<u32>(root, sig, packed, bitcast<u32>(power)));
}

fn aperture_pass(s: Surface, x: real, y: real) -> bool {
    let kind = s.ids1.y;
    if (kind == AP_NONE) {
        return true;
    }
    let dx = x - s.aperture.z;
    let dy = y - s.aperture.w;
    var inside: bool;
    if (kind == AP_RECT) {
        inside = abs(dx) <= s.aperture.x && abs(dy) <= s.aperture.y;
    } else if (kind == AP_ELLIP) {
        let u = dx / s.aperture.x;
        let v = dy / s.aperture.y;
        inside = u * u + v * v <= 1.0;
    } else {
        let r2 = dx * dx + dy * dy;
        inside = r2 <= s.aperture.x * s.aperture.x && r2 >= s.aperture2.x * s.aperture2.x;
    }
    if (s.ids1.z != 0u) {
        return !inside;
    }
    return inside;
}

// Path from p along d to the far side of a sphere, 0 if the ray is not inside or crossing it.
fn sphere_exit(p: vec3r, d: vec3r, sphere: vec4r) -> real {
    let v = p - sphere.xyz;
    let b = dot(v, d);
    let disc = b * b - (dot(v, v) - sphere.w * sphere.w);
    if (disc <= 0.0) {
        return 0.0;
    }
    return max(-b + sqrt(disc), 0.0);
}

fn reflect_unit(d: vec3r, n: vec3r) -> vec3r {
    return normalize(d - 2.0 * dot(d, n) * n);
}

@compute @workgroup_size(256)
fn trace_bounce(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= args.n_rays) {
        return;
    }
    let ray = rays_in[id.x];
    let p = ray.pos_opl.xyz;
    let opl = ray.pos_opl.w;
    let d = ray.dir_n.xyz;
    let n = ray.dir_n.w;
    let root = ray.tag.x;
    let sig = ray.tag.y;
    let last = ray.tag.z & 0xFFFFu;
    let section = (ray.tag.z >> 16u) & 0xFFu;
    let depth = ray.tag.z >> 24u;
    let power = bitcast<f32>(ray.tag.w);
    let t_eps = P.r0.x;

    var best_t: real = FAR;
    var best_index: u32 = NO_SURFACE;
    var best: Hit = hit_none(0u, 0u);
    for (var i: u32 = 0u; i < P.u0.x; i++) {
        let is_last = i == last;
        let bound = surfaces[i].bound;
        let v = bound.xyz - p;
        let along = dot(v, d);
        if (along + bound.w < -t_eps || along - bound.w > best_t) {
            continue;
        }
        let side = v - along * d;
        if (dot(side, side) > bound.w * bound.w) {
            continue;
        }
        let s = surfaces[i];
        var t_min: real = -t_eps;
        if (is_last) {
            t_min = t_eps;
        }
        let h = first_forward(s, to_local(s, p), dir_to_local(s, d), t_min, is_last, P.u2.x, P.r0.y, P.r0.z);
        if (h.failed != 0u) {
            atomicAdd(&C.newton_failed, h.failed);
        }
        if (h.ok && h.t < best_t) {
            best_t = h.t;
            best_index = i;
            best = h;
        }
    }

    if (best_index == NO_SURFACE) {
        if (section != 0u) {
            // in glass with no surface ahead: rim_absorbed, the segment ends on the part's bounding sphere
            var t_end: real = 0.0;
            if (last != NO_SURFACE) {
                t_end = sphere_exit(p, d, surfaces[last].part_bound);
            }
            let end = p + t_end * d;
            emit_segment(root, p, end);
            emit_event(end, opl + n * t_end, d, power, root, next_sig(sig, CODE_RIM_NONE), CODE_RIM_NONE, depth);
            atomicAdd(&C.rim_absorbed, 1u);
            return;
        }
        let end = p + P.r0.w * d;
        emit_segment(root, p, end);
        emit_event(end, opl + n * P.r0.w, d, power, root, next_sig(sig, CODE_ESCAPE), CODE_ESCAPE, depth);
        atomicAdd(&C.escaped, 1u);
        return;
    }

    atomicMax(&C.max_newton, best.best);
    let s = surfaces[best_index];
    let hit = to_global(s, best.pos);
    let t = best.t;
    let opl_hit = opl + n * t;
    let normal_local = normalize(vec3r(-best.ax, -best.ay, best.w));
    let normal = normalize(dir_to_global(s, normal_local));
    let along_normal = dot(d, normal);

    // the side the ray arrives from
    var sec_arrive: u32 = s.ids0.z;
    var sec_leave: u32 = s.ids0.w;
    var n1: real = s.optics.x;
    var n2: real = s.optics.y;
    if (along_normal < 0.0) {
        sec_arrive = s.ids0.w;
        sec_leave = s.ids0.z;
        n1 = s.optics.y;
        n2 = s.optics.x;
    }

    if (sec_arrive != section) {
        let code = surface_code(best_index, V_STOPPED);
        if (section != 0u) {
            // the next valid crossing is not of this glass section: rim_absorbed, ends on the part's bounding sphere
            var t_end: real = t;
            if (last != NO_SURFACE) {
                t_end = sphere_exit(p, d, surfaces[last].part_bound);
            }
            let end = p + t_end * d;
            emit_segment(root, p, end);
            emit_event(end, opl + n * t_end, d, power, root, next_sig(sig, code), code, depth);
            atomicAdd(&C.rim_absorbed, 1u);
            return;
        }
        emit_segment(root, p, hit);
        emit_event(hit, opl_hit, d, power, root, next_sig(sig, code), code, depth);
        atomicAdd(&C.medium_mismatch, 1u);
        return;
    }

    emit_segment(root, p, hit);

    if (!aperture_pass(s, best.pos.x, best.pos.y)) {
        let code = surface_code(best_index, V_ABSORB);
        emit_event(hit, opl_hit, d, power, root, next_sig(sig, code), code, depth);
        atomicAdd(&C.vignetted, 1u);
        return;
    }

    let child_depth = depth + 1u;
    switch s.ids0.y {
        case 4u: {  // INT_ABSORB
            let code = surface_code(best_index, V_ABSORB);
            emit_event(hit, opl_hit, d, power, root, next_sig(sig, code), code, depth);
            atomicAdd(&C.absorbed, 1u);
        }
        case 1u: {  // INT_MIRROR
            let out = reflect_unit(d, normal);
            let code = surface_code(best_index, V_REFLECT);
            let child = next_sig(sig, code);
            emit_event(hit, opl_hit, out, power, root, child, code, depth);
            spawn(hit, opl_hit, out, n, root, child, best_index, section, child_depth, power);
        }
        case 2u: {  // INT_SPLIT: same medium on both sides; both children start on this surface
            let split = f32(s.optics.z);
            let code_t = surface_code(best_index, V_THROUGH);
            let sig_t = next_sig(sig, code_t);
            let power_t = power * (1.0 - split);
            emit_event(hit, opl_hit, d, power_t, root, sig_t, code_t, depth);
            spawn(hit, opl_hit, d, n, root, sig_t, best_index, section, child_depth, power_t);
            let out = reflect_unit(d, normal);
            let code_r = surface_code(best_index, V_REFLECT);
            let sig_r = next_sig(sig, code_r);
            let power_r = power * split;
            emit_event(hit, opl_hit, out, power_r, root, sig_r, code_r, depth);
            spawn(hit, opl_hit, out, n, root, sig_r, best_index, section, child_depth, power_r);
        }
        case 3u: {  // INT_PARAXIAL: n t' = n t - h / f along the propagation, element OPL -r^2 / (2 f), paraxial_element.py
            let local = dir_to_local(s, d);
            let inv_f = s.optics.w;
            let lens_opl = -0.5 * inv_f * (best.pos.x * best.pos.x + best.pos.y * best.pos.y);
            var way: real = 1.0;
            if (local.z < 0.0) {
                way = -1.0;
            }
            if (local.z == 0.0) {
                // parallel to the lens plane: no slope. first_forward cannot return such a hit; kept for safety
                let code = surface_code(best_index, V_STOPPED);
                emit_event(hit, opl_hit, d, power, root, next_sig(sig, code), code, depth);
                atomicAdd(&C.medium_mismatch, 1u);
                return;
            }
            let slope = local.xy / local.z - best.pos.xy * (way * inv_f / n);
            let out_local = way * normalize(vec3r(slope, 1.0));
            let out = normalize(dir_to_global(s, out_local));
            let code = surface_code(best_index, V_THROUGH);
            let child = next_sig(sig, code);
            let opl_out = opl_hit + lens_opl;
            emit_event(hit, opl_out, out, power, root, child, code, depth);
            spawn(hit, opl_out, out, n, root, child, best_index, sec_leave, child_depth, power);
        }
        default: {  // INT_REFRACT
            if (n1 == n2) {
                let code = surface_code(best_index, V_THROUGH);
                let child = next_sig(sig, code);
                emit_event(hit, opl_hit, d, power, root, child, code, depth);
                spawn(hit, opl_hit, d, n, root, child, best_index, sec_leave, child_depth, power);
                return;
            }
            var oriented: vec3r = normal;
            var cos_i: real = along_normal;
            if (cos_i < 0.0) {
                oriented = -normal;
                cos_i = -cos_i;
            }
            let mu = n1 / n2;
            let k = 1.0 - mu * mu * (1.0 - cos_i * cos_i);
            if (k < 0.0) {
                // total internal reflection stays in this section
                let out = reflect_unit(d, normal);
                let code = surface_code(best_index, V_REFLECT);
                let child = next_sig(sig, code);
                emit_event(hit, opl_hit, out, power, root, child, code, depth);
                atomicAdd(&C.tir, 1u);
                spawn(hit, opl_hit, out, n, root, child, best_index, section, child_depth, power);
                return;
            }
            let out = normalize(mu * d + (sqrt(k) - mu * cos_i) * oriented);
            let code = surface_code(best_index, V_THROUGH);
            let child = next_sig(sig, code);
            emit_event(hit, opl_hit, out, power, root, child, code, depth);
            spawn(hit, opl_hit, out, n2, root, child, best_index, sec_leave, child_depth, power);
        }
    }
}
