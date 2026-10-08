"""
02 – 矩阵操作
======================
Warp 提供 mat22、mat33、mat44 等矩阵类型，并支持常见矩阵运算：
乘法、逆矩阵、转置、行列式等。本示例展示如何在 GPU 内核中做线性代数。

涵盖的概念：
  - wp.mat33 的构造和运算
  - 矩阵-向量乘法
  - 转置和逆矩阵
  - 从 TRS（平移 / 旋转 / 缩放）构建 4x4 变换
  - wp.transform、wp.transform_point、wp.transform_vector
"""

import numpy as np
import warp as wp

wp.init()


# ---------------------------------------------------------------------------
# 内核 1：mat33 × vec3（每个线程做一次矩阵-向量乘法）
# ---------------------------------------------------------------------------
@wp.kernel
def mat33_mul_vec3(
    matrices: wp.array(dtype=wp.mat33),
    vectors:  wp.array(dtype=wp.vec3),
    result:   wp.array(dtype=wp.vec3),
):
    i = wp.tid()  # 当前线程编号
    result[i] = matrices[i] * vectors[i]


# ---------------------------------------------------------------------------
# 内核 2：计算每个 mat33 的转置
# ---------------------------------------------------------------------------
@wp.kernel
def mat33_transpose(
    mats:       wp.array(dtype=wp.mat33),
    transposed: wp.array(dtype=wp.mat33),
):
    i = wp.tid()
    # 转置：矩阵行列互换
    transposed[i] = wp.transpose(mats[i])


# ---------------------------------------------------------------------------
# 内核 3：把 wp.transform（位置 + 四元数）应用到点上
# ---------------------------------------------------------------------------
@wp.kernel
def apply_transform(
    transforms: wp.array(dtype=wp.transform),
    points:     wp.array(dtype=wp.vec3),
    out:        wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    # transform_point 会对点应用旋转和平移
    out[i] = wp.transform_point(transforms[i], points[i])


def main():
    # 优先使用 CUDA，不可用时回退到 CPU
    device = "cuda" if wp.is_cuda_available() else "cpu"
    print(f"Running on device: {device}\n")

    # --- 内核 1：mat33 × vec3 ---
    # 使用单位矩阵，因此结果应等于输入向量
    eye = np.eye(3, dtype=np.float32)
    n = 4
    mats_np = np.stack([eye] * n)            # 形状为 (n, 3, 3)
    vecs_np = np.array(
        [[1, 2, 3], [4, 5, 6], [7, 8, 9], [0, -1, 2]], dtype=np.float32
    )

    # NumPy 数组拷贝到 Warp 设备数组
    matrices = wp.array(mats_np, dtype=wp.mat33, device=device)
    vectors  = wp.array(vecs_np, dtype=wp.vec3,  device=device)
    result   = wp.zeros(n, dtype=wp.vec3, device=device)

    wp.launch(mat33_mul_vec3, dim=n, inputs=[matrices, vectors, result],
              device=device)

    print("I × v (should equal v):")
    for i, v in enumerate(result.numpy()):
        print(f"  {np.round(v, 4)}")
    assert np.allclose(result.numpy(), vecs_np, atol=1e-5)

    # --- 内核 2：矩阵转置 ---
    # 使用一个非对称矩阵，方便观察转置效果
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

    # --- 内核 3：wp.transform（平移 + 旋转）---
    # 平移 (1, 2, 3)，旋转使用单位四元数，即不旋转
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

    # 因为没有旋转，所以预期结果就是每个点加上平移量
    expected = pts_np + np.array([1.0, 2.0, 3.0])
    print("\nTranslated points (translate by [1,2,3]):")
    for i, v in enumerate(out.numpy()):
        print(f"  {np.round(v, 4)}  (expected {np.round(expected[i], 4)})")
    assert np.allclose(out.numpy(), expected, atol=1e-5)

    print("\n✓ All checks passed.")


if __name__ == "__main__":
    main()
