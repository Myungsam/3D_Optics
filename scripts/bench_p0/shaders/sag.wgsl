// Sag of the four ZMX kinds and the plane, local frame (vertex at the origin, +z axis). Mirrors src/optray/geometry/sag.
//
// A sag returns z and the gradient in a scaled form: the unit normal toward +z is (-ax, -ay, w) / |.|, and
// dz/dx = ax / w, dz/dy = ay / w. w carries the conic root q, so the normal and the Newton step stay finite at a
// hemisphere rim (q = 0), where dz/dx diverges. Nothing here relies on NaN or infinity: WGSL lets a compiler assume
// neither exists, and sqrt of a negative number is indeterminate, so every domain check is an explicit comparison.

struct SagOut {
    z: real,
    ax: real,
    ay: real,
    w: real,
    ok: bool,  // false outside the sag domain
}

fn sag_outside() -> SagOut {
    return SagOut(0.0, 0.0, 0.0, 0.0, false);
}

// q = sqrt(1 - (1 + k) c^2 s), or -1 outside the domain. shape.w is the round-off of 1 - (1 + k) c^2 s: a point on the
// rim of a hemisphere must not fall outside because c^2 rounded up.
fn conic_root(shape: vec4r, s: real) -> real {
    let q2 = 1.0 - shape.y * s;
    if (q2 < -shape.w) {
        return -1.0;
    }
    return sqrt(max(q2, 0.0));
}

// Sum of a_i s^i, i = 1..8, by Horner (a_i = coef0.xyzw, coef1.xyzw).
fn poly_s(a0: vec4r, a1: vec4r, s: real) -> real {
    return (a0.x + (a0.y + (a0.z + (a0.w + (a1.x + (a1.y + (a1.z + a1.w * s) * s) * s) * s) * s) * s) * s) * s;
}

// Sum of i a_i s^(i - 1), i = 1..8.
fn dpoly_s(a0: vec4r, a1: vec4r, s: real) -> real {
    return a0.x + (2.0 * a0.y + (3.0 * a0.z + (4.0 * a0.w + (5.0 * a1.x + (6.0 * a1.y + (7.0 * a1.z + 8.0 * a1.w * s)
        * s) * s) * s) * s) * s) * s;
}

// STANDARD: z = c r^2 / (1 + q), q = sqrt(1 - (1 + k) c^2 r^2); dz/dx = x c / q.
fn sag_standard(shape: vec4r, x: real, y: real) -> SagOut {
    let s = x * x + y * y;
    let q = conic_root(shape, s);
    if (q < 0.0) {
        return sag_outside();
    }
    return SagOut(shape.x * s / (1.0 + q), shape.x * x, shape.x * y, q, true);
}

// EVENASPH: STANDARD + sum alpha_i r^(2i); dz/dx = x (c / q + 2 alpha'), alpha' = d(sum)/d(r^2).
fn sag_evenasph(shape: vec4r, a0: vec4r, a1: vec4r, x: real, y: real) -> SagOut {
    let s = x * x + y * y;
    let q = conic_root(shape, s);
    if (q < 0.0) {
        return sag_outside();
    }
    let f = shape.x + 2.0 * q * dpoly_s(a0, a1, s);
    return SagOut(shape.x * s / (1.0 + q) + poly_s(a0, a1, s), x * f, y * f, q, true);
}

// ODDASPHE: STANDARD + sum beta_i r^i; (dz/dx)/x = c / q + sum i beta_i r^(i - 2). The r^1 term is a cone: its gradient
// has no limit at r = 0 and is defined as 0 there, as in geometry/sag/oddasphe.py.
fn sag_oddasphe(shape: vec4r, b0: vec4r, b1: vec4r, x: real, y: real) -> SagOut {
    let s = x * x + y * y;
    let q = conic_root(shape, s);
    if (q < 0.0) {
        return sag_outside();
    }
    let r = sqrt(s);
    var cone: real = 0.0;
    if (r > 0.0) {
        cone = b0.x / r;
    }
    let poly = (b0.x + (b0.y + (b0.z + (b0.w + (b1.x + (b1.y + (b1.z + b1.w * r) * r) * r) * r) * r) * r) * r) * r;
    let g = cone + 2.0 * b0.y + (3.0 * b0.z + (4.0 * b0.w + (5.0 * b1.x + (6.0 * b1.y + (7.0 * b1.z + 8.0 * b1.w * r)
        * r) * r) * r) * r) * r;
    let f = shape.x + q * g;
    return SagOut(shape.x * s / (1.0 + q) + poly, x * f, y * f, q, true);
}

// TOROIDAL: the y curve zy(y) rotated about an axis parallel to y at distance R; R = 0 is a cylinder, z = zy(y).
fn sag_toroidal(shape: vec4r, a0: vec4r, a1: vec4r, x: real, y: real) -> SagOut {
    let s = y * y;
    let q = conic_root(shape, s);
    if (q < 0.0) {
        return sag_outside();
    }
    let zy = shape.x * s / (1.0 + q) + poly_s(a0, a1, s);
    let f = shape.x + 2.0 * q * dpoly_s(a0, a1, s);  // (dzy/dy) q / y
    let big_r = shape.z;
    if (big_r == 0.0) {
        return SagOut(zy, 0.0, y * f, q, true);
    }
    let u = big_r - zy;
    let root2 = u * u - x * x;
    if (root2 < 0.0) {
        return sag_outside();
    }
    let root = sqrt(root2);
    let sg = sign(u);  // the sheet follows R - zy if the y curve crosses the axis
    return SagOut(big_r - sg * root, sg * x * q, abs(u) * y * f, root * q, true);
}

fn sag_eval(kind: u32, shape: vec4r, a0: vec4r, a1: vec4r, x: real, y: real) -> SagOut {
    switch kind {
        case 1u: {  // KIND_STANDARD
            return sag_standard(shape, x, y);
        }
        case 2u: {  // KIND_EVENASPH
            return sag_evenasph(shape, a0, a1, x, y);
        }
        case 3u: {  // KIND_ODDASPHE
            return sag_oddasphe(shape, a0, a1, x, y);
        }
        case 4u: {  // KIND_TOROIDAL
            return sag_toroidal(shape, a0, a1, x, y);
        }
        default: {  // KIND_PLANE
            return SagOut(0.0, 0.0, 0.0, 1.0, true);
        }
    }
}
