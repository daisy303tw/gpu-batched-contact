"""2026-11-15, strideexp: copy of the particle positions moved up by dz (so that every soft pair is rejected at once)."""

import warp as wp


@wp.kernel
def pp_shift(q: wp.array[wp.vec3], dz: float, out: wp.array[wp.vec3]):
    tid = wp.tid()
    out[tid] = q[tid] + wp.vec3(0.0, 0.0, dz)
