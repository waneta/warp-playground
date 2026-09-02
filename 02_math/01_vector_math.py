"""
01 – 向量数学
================
Warp 原生支持小型固定长度向量，以及常见的向量数学运算。
这些运算都可以直接在 GPU 内核中执行。

涵盖的概念：
  - wp.vec2, wp.vec3, wp.vec4：构造和四则运算
  - 点乘 wp.dot，叉乘 wp.cross
  - 归一化 wp.normalize，长度 wp.length
  - 四元数基础：wp.quat、wp.quat_rotate
  - 逐元素数学函数：wp.sin、wp.cos、wp.sqrt、wp.abs 等
"""

import numpy as np
import warp as wp

wp.init()


# ---------------------------------------------------------------------------
# 内核 1：基础 vec3 向量运算
# ---------------------------------------------------------------------------
@wp.kernel
def vec3_arithmetic(
    a: wp.array(dtype=wp.vec3),
    b: wp.array(dtype=wp.vec3),
    add_out:  wp.array(dtype=wp.vec3),
    dot_out:  wp.array(dtype=float),
    cross_out: wp.array(dtype=wp.vec3),
):
    i = wp.tid()                      # 当前线程编号，每个线程处理一对向量
    add_out[i]   = a[i] + b[i]        # 向量加法
    dot_out[i]   = wp.dot(a[i], b[i]) # 点乘，结果是标量
    cross_out[i] = wp.cross(a[i], b[i]) # 叉乘，结果仍是 vec3


# ---------------------------------------------------------------------------
# 内核 2：计算长度并归一化
# ---------------------------------------------------------------------------
@wp.kernel
def normalise_and_project(
    vecs:    wp.array(dtype=wp.vec3),
    normals: wp.array(dtype=wp.vec3),
    lengths: wp.array(dtype=float),
):
    i = wp.tid()
    v = vecs[i]
    lengths[i]  = wp.length(v)  # 向量长度，即 sqrt(x*x + y*y + z*z)
    # 零向量不能归一化，避免除以 0
    if lengths[i] > 0.0:
        normals[i] = wp.normalize(v)  # 转成长度为 1 的单位向量
    else:
        normals[i] = wp.vec3(0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# 内核 3：用四元数旋转点
# ---------------------------------------------------------------------------
@wp.kernel
def rotate_points(
    points: wp.array(dtype=wp.vec3),
    q:      wp.quat,
    out:    wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    # 用四元数 q 旋转 points[i]
    out[i] = wp.quat_rotate(q, points[i])


# ---------------------------------------------------------------------------
# 内核 4：逐元素三角函数
# ---------------------------------------------------------------------------
@wp.kernel
def trig_ops(
    angles: wp.array(dtype=float),
    sin_out: wp.array(dtype=float),
    cos_out: wp.array(dtype=float),
):
    i = wp.tid()
    # 对每个角度分别计算 sin 和 cos
    sin_out[i] = wp.sin(angles[i])
    cos_out[i] = wp.cos(angles[i])


def main():
    # 优先使用 CUDA，不可用时回退到 CPU
    device = "cuda" if wp.is_cuda_available() else "cpu"
    print(f"Running on device: {device}\n")

    # --- 内核 1：vec3 运算 ---
    a_data = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.float32)
    b_data = np.array([[0, 1, 0], [0, 0, 1], [0, 1, 1]], dtype=np.float32)
    n = len(a_data)

    # 将 NumPy 的二维数组按 vec3 数组拷贝到目标设备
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

    # 验证点乘：a[0]=(1,0,0)，b[0]=(0,1,0)，二者垂直，所以 dot=0
    assert dot_out.numpy()[0] == 0.0

    # --- 内核 2：归一化 ---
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

    # --- 内核 3：四元数旋转 ---
    # 绕 Z 轴旋转 90 度：(1,0,0) -> (0,1,0)
    angle = np.pi / 2.0
    half  = angle * 0.5
    # Warp 四元数顺序为 (x, y, z, w)
    q = wp.quat(0.0, 0.0, float(np.sin(half)), float(np.cos(half)))

    pts_data = np.array([[1, 0, 0]], dtype=np.float32)
    pts = wp.array(pts_data, dtype=wp.vec3, device=device)
    rot = wp.zeros(1, dtype=wp.vec3, device=device)

    wp.launch(rotate_points, dim=1, inputs=[pts, q, rot], device=device)
    rotated = rot.numpy()[0]
    print(f"\n90° Z-rotation of (1,0,0) → {np.round(rotated, 4)}")
    assert np.allclose(rotated, [0.0, 1.0, 0.0], atol=1e-5)

    # --- 内核 4：三角函数 ---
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
