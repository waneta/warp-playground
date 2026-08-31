"""
02 – Matrix Operations
======================
Warp provides mat22, mat33, and mat44 types with the arithmetic you'd expect
(multiply, inverse, transpose, determinant, etc.).  This example shows how to
do linear algebra inside GPU kernels.

Concepts covered:
  - wp.mat33 construction and arithmetic
  - Matrix–vector multiplication
  - Transpose and inverse
  - Building a 4×4 transform from TRS (translate / rotate / scale)
  - wp.transform, wp.transform_point, wp.transform_vector
"""

import numpy as np
import warp as wp

wp.init()


# ---------------------------------------------------------------------------
# Kernel 1 – mat33 × vec3 (matrix–vector multiply per thread)
# ---------------------------------------------------------------------------
@wp.kernel
def mat33_mul_vec3(
    matrices: wp.array(dtype=wp.mat33),
    vectors:  wp.array(dtype=wp.vec3),
    result:   wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    result[i] = matrices[i] * vectors[i]


# ---------------------------------------------------------------------------
# Kernel 2 – compute the transpose of each mat33
# ---------------------------------------------------------------------------
@wp.kernel
def mat33_transpose(
    mats:       wp.array(dtype=wp.mat33),
    transposed: wp.array(dtype=wp.mat33),
):
    i = wp.tid()
    transposed[i] = wp.transpose(mats[i])


# ---------------------------------------------------------------------------
# Kernel 3 – apply a wp.transform (pos + quat) to a point
# ---------------------------------------------------------------------------
@wp.kernel
def apply_transform(
    transforms: wp.array(dtype=wp.transform),
    points:     wp.array(dtype=wp.vec3),
    out:        wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    out[i] = wp.transform_point(transforms[i], points[i])


def main():
    device = "cuda" if wp.is_cuda_available() else "cpu"
    print(f"Running on device: {device}\n")

    # --- Kernel 1: mat33 × vec3 ---
    # Use identity matrices so result == input vectors
    eye = np.eye(3, dtype=np.float32)
    n = 4
    mats_np = np.stack([eye] * n)            # shape (n, 3, 3)
    vecs_np = np.array(
        [[1, 2, 3], [4, 5, 6], [7, 8, 9], [0, -1, 2]], dtype=np.float32
    )

    matrices = wp.array(mats_np, dtype=wp.mat33, device=device)
    vectors  = wp.array(vecs_np, dtype=wp.vec3,  device=device)
    result   = wp.zeros(n, dtype=wp.vec3, device=device)

    wp.launch(mat33_mul_vec3, dim=n, inputs=[matrices, vectors, result],
              device=device)

    print("I × v (should equal v):")
    for i, v in enumerate(result.numpy()):
        print(f"  {np.round(v, 4)}")
    assert np.allclose(result.numpy(), vecs_np, atol=1e-5)

    # --- Kernel 2: transpose ---
    # A non-symmetric matrix and its transpose
    a_np = np.array([[1, 2, 3],
                     [4, 5, 6],
                     [7, 8, 9]], dtype=np.float32)
    mats2_np = np.stack([a_np])
    mats2 = wp.array(mats2_np, dtype=wp.mat33, device=device)
    trans = wp.zeros(1,  dtype=wp.mat33, device=device)

    wp.launch(mat33_transpose, dim=1, inputs=[mats2, trans], device=device)
    t = trans.numpy()[0]
    print("\nOriginal matrix:")
    print(a_np)
    print("Transposed:")
    print(t)
    assert np.allclose(t, a_np.T, atol=1e-5)

    # --- Kernel 3: wp.transform (translation + rotation) ---
    # Translate by (1, 2, 3), identity rotation
    p = wp.vec3(1.0, 2.0, 3.0)
    q = wp.quat_identity()
    tf = wp.transform(p, q)

    pts_np = np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float32)
    m = len(pts_np)
    tfs_np = [tf] * m
    transforms = wp.array(tfs_np, dtype=wp.transform, device=device)
    pts        = wp.array(pts_np, dtype=wp.vec3,      device=device)
    out        = wp.zeros(m, dtype=wp.vec3,            device=device)

    wp.launch(apply_transform, dim=m, inputs=[transforms, pts, out],
              device=device)

    expected = pts_np + np.array([1.0, 2.0, 3.0])
    print("\nTranslated points (translate by [1,2,3]):")
    for i, v in enumerate(out.numpy()):
        print(f"  {np.round(v, 4)}  (expected {np.round(expected[i], 4)})")
    assert np.allclose(out.numpy(), expected, atol=1e-5)

    print("\n✓ All checks passed.")


if __name__ == "__main__":
    main()
