"""
01 – Vector Math
================
Warp has first-class support for small fixed-size vectors and the common
math operations on them.  All of these run entirely inside GPU kernels.

Concepts covered:
  - wp.vec2, wp.vec3, wp.vec4 – construction, arithmetic
  - Dot product (wp.dot), cross product (wp.cross)
  - Normalisation (wp.normalize), length (wp.length)
  - Quaternion basics: wp.quat, wp.quat_rotate
  - Per-element math: wp.sin, wp.cos, wp.sqrt, wp.abs, …
"""

import numpy as np
import warp as wp

wp.init()


# ---------------------------------------------------------------------------
# Kernel 1 – basic vec3 arithmetic
# ---------------------------------------------------------------------------
@wp.kernel
def vec3_arithmetic(
    a: wp.array(dtype=wp.vec3),
    b: wp.array(dtype=wp.vec3),
    add_out:  wp.array(dtype=wp.vec3),
    dot_out:  wp.array(dtype=float),
    cross_out: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    add_out[i]   = a[i] + b[i]
    dot_out[i]   = wp.dot(a[i], b[i])
    cross_out[i] = wp.cross(a[i], b[i])


# ---------------------------------------------------------------------------
# Kernel 2 – normalisation and projection
# ---------------------------------------------------------------------------
@wp.kernel
def normalise_and_project(
    vecs:    wp.array(dtype=wp.vec3),
    normals: wp.array(dtype=wp.vec3),
    lengths: wp.array(dtype=float),
):
    i = wp.tid()
    v = vecs[i]
    lengths[i]  = wp.length(v)
    # Avoid division by zero for the zero vector
    if lengths[i] > 0.0:
        normals[i] = wp.normalize(v)
    else:
        normals[i] = wp.vec3(0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# Kernel 3 – rotate a point with a quaternion
# ---------------------------------------------------------------------------
@wp.kernel
def rotate_points(
    points: wp.array(dtype=wp.vec3),
    q:      wp.quat,
    out:    wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    out[i] = wp.quat_rotate(q, points[i])


# ---------------------------------------------------------------------------
# Kernel 4 – element-wise trigonometry
# ---------------------------------------------------------------------------
@wp.kernel
def trig_ops(
    angles: wp.array(dtype=float),
    sin_out: wp.array(dtype=float),
    cos_out: wp.array(dtype=float),
):
    i = wp.tid()
    sin_out[i] = wp.sin(angles[i])
    cos_out[i] = wp.cos(angles[i])


def main():
    device = "cuda" if wp.is_cuda_available() else "cpu"
    print(f"Running on device: {device}\n")

    # --- Kernel 1: vec3 arithmetic ---
    a_data = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.float32)
    b_data = np.array([[0, 1, 0], [0, 0, 1], [0, 1, 1]], dtype=np.float32)
    n = len(a_data)

    a        = wp.array(a_data, dtype=wp.vec3, device=device)
    b        = wp.array(b_data, dtype=wp.vec3, device=device)
    add_out  = wp.zeros(n, dtype=wp.vec3, device=device)
    dot_out  = wp.zeros(n, dtype=float,   device=device)
    cross_out = wp.zeros(n, dtype=wp.vec3, device=device)

    wp.launch(vec3_arithmetic, dim=n,
              inputs=[a, b, add_out, dot_out, cross_out], device=device)

    print("a + b:")
    for v in add_out.numpy():
        print(" ", v)
    print("a · b:", dot_out.numpy())
    print("a × b:")
    for v in cross_out.numpy():
        print(" ", v)

    # Verify dot product: a[0]=(1,0,0), b[0]=(0,1,0) → dot=0
    assert dot_out.numpy()[0] == 0.0

    # --- Kernel 2: normalisation ---
    vecs_data = np.array([[3, 4, 0], [0, 0, 5], [1, 2, 2]], dtype=np.float32)
    m = len(vecs_data)
    vecs    = wp.array(vecs_data, dtype=wp.vec3, device=device)
    normals = wp.zeros(m, dtype=wp.vec3, device=device)
    lengths = wp.zeros(m, dtype=float,   device=device)

    wp.launch(normalise_and_project, dim=m,
              inputs=[vecs, normals, lengths], device=device)

    print("\nLengths:", np.round(lengths.numpy(), 4))
    print("Unit vectors:")
    for v in normals.numpy():
        print(" ", np.round(v, 4))

    assert np.allclose(lengths.numpy(), [5.0, 5.0, 3.0], atol=1e-5)

    # --- Kernel 3: quaternion rotation ---
    # 90-degree rotation around Z axis: (1,0,0) → (0,1,0)
    angle = np.pi / 2.0
    half  = angle * 0.5
    q = wp.quat(0.0, 0.0, float(np.sin(half)), float(np.cos(half)))

    pts_data = np.array([[1, 0, 0]], dtype=np.float32)
    pts = wp.array(pts_data, dtype=wp.vec3, device=device)
    rot = wp.zeros(1, dtype=wp.vec3, device=device)

    wp.launch(rotate_points, dim=1, inputs=[pts, q, rot], device=device)
    rotated = rot.numpy()[0]
    print(f"\n90° Z-rotation of (1,0,0) → {np.round(rotated, 4)}")
    assert np.allclose(rotated, [0.0, 1.0, 0.0], atol=1e-5)

    # --- Kernel 4: trig ---
    angles_np = np.array([0.0, np.pi / 6, np.pi / 4, np.pi / 3, np.pi / 2],
                         dtype=np.float32)
    k = len(angles_np)
    angles  = wp.array(angles_np, dtype=float, device=device)
    sin_out = wp.zeros(k, dtype=float, device=device)
    cos_out = wp.zeros(k, dtype=float, device=device)

    wp.launch(trig_ops, dim=k, inputs=[angles, sin_out, cos_out], device=device)

    print("\nAngle (rad) | sin      | cos")
    for ang, s, c in zip(angles_np, sin_out.numpy(), cos_out.numpy()):
        print(f"  {ang:.4f}   | {s:.4f}   | {c:.4f}")

    assert np.allclose(sin_out.numpy(), np.sin(angles_np), atol=1e-5)
    assert np.allclose(cos_out.numpy(), np.cos(angles_np), atol=1e-5)

    print("\n✓ All checks passed.")


if __name__ == "__main__":
    main()
