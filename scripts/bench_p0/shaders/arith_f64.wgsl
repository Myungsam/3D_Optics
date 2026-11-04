// E9 arithmetic probe: what the shader compiler and the GPU really do with add, multiply and friends. Needs types, whose
// alias real decides the width: "f64" is what the file is for, f32 is the comparison. Every input comes from a storage
// buffer, so nothing can be folded at compile time. e9_f64.py evaluates the same expressions in strict IEEE (numpy) and
// compares bits. Each family is its own entry point, so an expression cannot be simplified because a sibling exists.

@group(0) @binding(0) var<storage, read> inputs: array<vec4r>;
@group(0) @binding(1) var<storage, read_write> outputs: array<vec4r>;

// 4 results per input: a + b, a - b, a * b, a / b.
@compute @workgroup_size(256)
fn basic(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&inputs)) {
        return;
    }
    let v = inputs[id.x];
    outputs[id.x] = vec4r(v.x + v.y, v.x - v.y, v.x * v.y, v.x / v.y);
}

// sqrt(|a|), and the three library functions the tracer uses on vectors.
@compute @workgroup_size(256)
fn functions(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&inputs)) {
        return;
    }
    let v = inputs[id.x];
    let p = vec3r(v.x, v.y, v.z);
    outputs[id.x] = vec4r(sqrt(abs(v.x)), dot(p, vec3r(v.w, v.x, v.y)), length(p), normalize(p).x);
}

// The E5 finding: (a - b) - c, which a reassociating compiler turns into a - (b + c).
@compute @workgroup_size(256)
fn reassociate(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&inputs)) {
        return;
    }
    let v = inputs[id.x];
    let d = v.x - v.y;
    outputs[id.x] = vec4r(d - v.z, 0.0, 0.0, 0.0);
}

// The written-out other form, on its own, to prove the two forms differ on these inputs.
@compute @workgroup_size(256)
fn reassociated(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&inputs)) {
        return;
    }
    let v = inputs[id.x];
    let e = v.y + v.z;
    outputs[id.x] = vec4r(v.x - e, 0.0, 0.0, 0.0);
}

// TwoSum (Knuth) and Fast2Sum (Dekker): the rounding error of a + b, exact in strict IEEE.
@compute @workgroup_size(256)
fn two_sum(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&inputs)) {
        return;
    }
    let v = inputs[id.x];
    let s = v.x + v.y;
    let bb = s - v.x;
    let err = (v.x - (s - bb)) + (v.y - bb);
    let fast = v.y - (s - v.x);
    outputs[id.x] = vec4r(s, err, fast, 0.0);
}

// a * b - c with c = round(a * b): 0 when the product is rounded first, its exact rounding error when contracted to FMA.
@compute @workgroup_size(256)
fn contraction(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&inputs)) {
        return;
    }
    let v = inputs[id.x];
    outputs[id.x] = vec4r(v.x * v.y - v.z, 0.0, 0.0, 0.0);
}
