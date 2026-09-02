"""
02 – 数组与类型
===============
Warp 有一套自己的强类型数组和标量系统，可直接映射到 CUDA/C++ 类型。
本示例将展示最常见的类型，以及如何创建、填充和转换数组。

涵盖的概念：
  - 标量类型：float, int, bool, half, double, …
  - 向量 / 矩阵类型：vec2, vec3, vec4, mat22, mat33, mat44
  - wp.array：从 NumPy 创建、zeros、ones、empty
  - 在内核中对数组切片和索引
  - CPU 与 GPU 之间的数据传输
"""

import numpy as np
import warp as wp

wp.init()


# ---------------------------------------------------------------------------
# 内核 1 – 用一个常量值填充数组
# ---------------------------------------------------------------------------
@wp.kernel
def fill_float(arr: wp.array(dtype=float), value: float):
    i = wp.tid()
    arr[i] = value


# ---------------------------------------------------------------------------
# 内核 2 – 对两个 int 数组做逐元素加法
# ---------------------------------------------------------------------------
@wp.kernel
def add_int(a: wp.array(dtype=int), b: wp.array(dtype=int), c: wp.array(dtype=int)):
    i = wp.tid()
    c[i] = a[i] + b[i]


# ---------------------------------------------------------------------------
# 内核 3 – 每个线程生成一个 vec3 向量并写入输出
# ---------------------------------------------------------------------------
@wp.kernel
def make_vectors(out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    fi = float(i)  # 先把线程索引转为浮点数
    out[i] = wp.vec3(fi, fi * 2.0, fi * 3.0)


# ---------------------------------------------------------------------------
# 内核 4 – 计算每个 vec3 的长度
# ---------------------------------------------------------------------------
@wp.kernel
def vector_lengths(vecs: wp.array(dtype=wp.vec3), lengths: wp.array(dtype=float)):
    i = wp.tid()
    lengths[i] = wp.length(vecs[i])


def main():
    # 优先使用 GPU（CUDA），不可用时回退到 CPU
    device = "cuda" if wp.is_cuda_available() else "cpu"
    print(f"Running on device: {device}\n")

    n = 6

    # --- 用常量填充的 float 数组 ---
    # wp.zeros 在目标设备上分配全零数组
    floats = wp.zeros(n, dtype=float, device=device)
    # 这里 value=3.14 是内核的标量参数（不是数组），直接在 inputs 列表里传入
    wp.launch(fill_float, dim=n, inputs=[floats, 3.14], device=device)
    print("Constant float array:", floats.numpy())

    # --- 整数数组的逐元素加法 ---
    a_np = np.array([1, 2, 3, 4, 5, 6], dtype=np.int32)
    b_np = np.array([10, 20, 30, 40, 50, 60], dtype=np.int32)
    # wp.array 把 NumPy 数组拷贝到目标设备，dtype=int 对应 Warp 的 32 位 int
    a = wp.array(a_np, dtype=int, device=device)
    b = wp.array(b_np, dtype=int, device=device)
    # wp.zeros_like 根据已有数组的形状和类型分配一个新的零数组
    c = wp.zeros_like(a)
    wp.launch(add_int, dim=n, inputs=[a, b, c], device=device)
    print("Integer addition:    ", c.numpy())

    # --- vec3 向量数组 ---
    vecs = wp.zeros(n, dtype=wp.vec3, device=device)
    wp.launch(make_vectors, dim=n, inputs=[vecs], device=device)
    print("\nvec3 array (first 3 elements):")
    for v in vecs.numpy()[:3]:
        print(f"  {v}")

    # --- 计算每个向量的长度 ---
    lengths = wp.zeros(n, dtype=float, device=device)
    wp.launch(vector_lengths, dim=n, inputs=[vecs, lengths], device=device)
    # numpy() 拷回 CPU，round(..., 4) 保留 4 位小数
    print("\n||vec3|| lengths:", np.round(lengths.numpy(), 4))

    # --- 从 NumPy 创建数组并做往返验证 ---
    # linspace 在 [0, 1] 上均匀生成 n 个点
    data = np.linspace(0.0, 1.0, n, dtype=np.float32)
    wp_array = wp.array(data, dtype=float, device=device)
    back = wp_array.numpy()  # 拷贝回 CPU
    assert np.allclose(data, back), "Round-trip failed!"
    print("\nNumPy round-trip ✓:", back)


if __name__ == "__main__":
    main()
