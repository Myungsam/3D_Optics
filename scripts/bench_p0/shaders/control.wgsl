// Frame control of the bounce tracer: empty the line buffer, then between bounces turn the append count into the next
// indirect dispatch. Needs types.

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> C: Counters;
@group(0) @binding(2) var<storage, read_write> args: Args;
@group(0) @binding(3) var<storage, read_write> words: array<u32>;

const QUIET_NAN: u32 = 0x7FC00000u;

// A NaN written as bits: it never passes through a floating register, and the shader compiler cannot assume it away.
@compute @workgroup_size(256)
fn clear_segments(@builtin(global_invocation_id) id: vec3<u32>) {
    let total = P.u1.x * P.u1.y * 3u;
    if (id.x < total) {
        words[id.x] = QUIET_NAN;
    }
}

@compute @workgroup_size(1)
fn prepare() {
    let n = min(atomicLoad(&C.out_count), P.u0.w);
    atomicStore(&C.out_count, 0u);
    atomicMax(&C.max_generation, n);
    atomicAdd(&C.total_rays, n);
    args.x = (n + 255u) / 256u;
    args.y = 1u;
    args.z = 1u;
    args.n_rays = n;
}
