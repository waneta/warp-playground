"""
03 – 内核
============
深入了解 Warp 内核特性：控制流、辅助函数、原子操作，以及在内核中打印调试信息。

涵盖的概念：
  - wp.func  – 可在内核中调用的设备函数
  - 内核中的 if / else / for / while
  - wp.atomic_add：线程安全的累加
  - wp.printf：从 GPU 内核中打印调试信息
  - 单次 launch 写入多个输出数组
"""

import numpy as np
import warp as wp

wp.init()


# ---------------------------------------------------------------------------
# 设备函数：只能在内核中使用，不能直接从 Python 调用
# ---------------------------------------------------------------------------
@wp.func
def clamp_to_unit(x: float) -> float:
    """把 x 限制到 [0, 1] 范围内。"""
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


# ---------------------------------------------------------------------------
# 内核 1：分支判断，并调用设备函数
# ---------------------------------------------------------------------------
@wp.kernel
def classify(
    values: wp.array(dtype=float),
    clamped: wp.array(dtype=float),
    category: wp.array(dtype=int),
):
    """
    对每个输入值：
      - 将限制到 [0,1] 后的值写入 clamped。
      - 将分类写入 category：0 表示负数，1 表示 [0,1]，2 表示 >1。
    """
    i = wp.tid()  # 当前线程编号
    v = values[i]
    clamped[i] = clamp_to_unit(v)

    if v < 0.0:
        category[i] = 0
    elif v <= 1.0:
        category[i] = 1
    else:
        category[i] = 2


# ---------------------------------------------------------------------------
# 内核 2：在内核中使用循环（演示小规模前缀和）
# ---------------------------------------------------------------------------
@wp.kernel
def running_sum(values: wp.array(dtype=float), prefix: wp.array(dtype=float)):
    """线程 i 计算 values[0..i] 的和（每线程 O(n)，仅用于演示）。"""
    i = wp.tid()
    total = float(0.0)
    for j in range(i + 1):
        total = total + values[j]
    prefix[i] = total


# ---------------------------------------------------------------------------
# 内核 3：用原子加法统计每个分类的数量
# ---------------------------------------------------------------------------
@wp.kernel
def count_categories(
    category: wp.array(dtype=int),
    counts: wp.array(dtype=int),   # 长度为 3：counts[0..2]
):
    i = wp.tid()
    cat = category[i]
    # 多个线程可能同时更新同一项，atomic_add 可避免并发写冲突
    wp.atomic_add(counts, cat, 1)


def main():
    # 优先使用 CUDA，不可用时回退到 CPU
    device = "cuda" if wp.is_cuda_available() else "cpu"
    print(f"Running on device: {device}\n")

    # --- 内核 1：分类并限制到 [0,1] ---
    raw = np.array([-0.5, 0.0, 0.25, 0.75, 1.0, 1.5, 2.0, -1.0], dtype=np.float32)
    n = len(raw)
    values   = wp.array(raw, dtype=float, device=device)
    clamped  = wp.zeros(n, dtype=float, device=device)
    category = wp.zeros(n, dtype=int,   device=device)

    wp.launch(classify, dim=n, inputs=[values, clamped, category], device=device)

    print("Values:    ", raw)
    print("Clamped:   ", clamped.numpy())
    cat_names = ["negative", "in [0,1]", ">1"]
    print("Category:  ", [cat_names[c] for c in category.numpy()])

    # --- 内核 2：在内核中使用循环 ---
    small = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    m = len(small)
    vals   = wp.array(small, dtype=float, device=device)
    prefix = wp.zeros(m, dtype=float, device=device)

    wp.launch(running_sum, dim=m, inputs=[vals, prefix], device=device)
    print("\nValues:       ", small)
    print("Prefix sums:  ", prefix.numpy())
    assert np.allclose(prefix.numpy(), np.cumsum(small)), "Prefix sum mismatch!"

    # --- 内核 3：原子累加统计分类数量 ---
    counts = wp.zeros(3, dtype=int, device=device)
    wp.launch(count_categories, dim=n, inputs=[category, counts], device=device)
    counts_np = counts.numpy()
    print("\nCategory counts:")
    for idx, name in enumerate(cat_names):
        print(f"  {name}: {counts_np[idx]}")

    # 三类计数加起来应等于输入元素总数
    total = int(np.sum(counts_np))
    assert total == n, f"Counts should sum to {n}, got {total}"
    print("\n✓ All checks passed.")


if __name__ == "__main__":
    main()
