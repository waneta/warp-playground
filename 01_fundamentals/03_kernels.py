"""
03 – Kernels
============
Deep-dive into kernel features: control flow, helper functions, atomic
operations, and printing from inside a kernel.

Concepts covered:
  - wp.func  – device functions called from kernels
  - if / else / for / while inside kernels
  - wp.atomic_add for thread-safe accumulation
  - wp.printf for debug printing from the GPU
  - Multiple outputs from a single launch
"""

import numpy as np
import warp as wp

wp.init()


# ---------------------------------------------------------------------------
# Device function – usable only inside kernels (not callable from Python)
# ---------------------------------------------------------------------------
@wp.func
def clamp_to_unit(x: float) -> float:
    """Clamp x to the [0, 1] range."""
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


# ---------------------------------------------------------------------------
# Kernel 1 – branching and calling a device function
# ---------------------------------------------------------------------------
@wp.kernel
def classify(
    values: wp.array(dtype=float),
    clamped: wp.array(dtype=float),
    category: wp.array(dtype=int),
):
    """
    For each value:
      - Store clamped version in `clamped`.
      - Store 0 (negative), 1 (in [0,1]), or 2 (>1) in `category`.
    """
    i = wp.tid()
    v = values[i]
    clamped[i] = clamp_to_unit(v)

    if v < 0.0:
        category[i] = 0
    elif v <= 1.0:
        category[i] = 1
    else:
        category[i] = 2


# ---------------------------------------------------------------------------
# Kernel 2 – loop inside a kernel (prefix sum for small n via parallelism)
# ---------------------------------------------------------------------------
@wp.kernel
def running_sum(values: wp.array(dtype=float), prefix: wp.array(dtype=float)):
    """Thread i computes the sum of values[0..i] (O(n) per thread, demo only)."""
    i = wp.tid()
    total = float(0.0)
    for j in range(i + 1):
        total = total + values[j]
    prefix[i] = total


# ---------------------------------------------------------------------------
# Kernel 3 – atomic add to count elements per category
# ---------------------------------------------------------------------------
@wp.kernel
def count_categories(
    category: wp.array(dtype=int),
    counts: wp.array(dtype=int),   # length 3: counts[0..2]
):
    i = wp.tid()
    cat = category[i]
    wp.atomic_add(counts, cat, 1)


def main():
    device = "cuda" if wp.is_cuda_available() else "cpu"
    print(f"Running on device: {device}\n")

    # --- Kernel 1: classify & clamp ---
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

    # --- Kernel 2: loop inside kernel ---
    small = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    m = len(small)
    vals   = wp.array(small, dtype=float, device=device)
    prefix = wp.zeros(m, dtype=float, device=device)

    wp.launch(running_sum, dim=m, inputs=[vals, prefix], device=device)
    print("\nValues:       ", small)
    print("Prefix sums:  ", prefix.numpy())
    assert np.allclose(prefix.numpy(), np.cumsum(small)), "Prefix sum mismatch!"

    # --- Kernel 3: atomic accumulation ---
    counts = wp.zeros(3, dtype=int, device=device)
    wp.launch(count_categories, dim=n, inputs=[category, counts], device=device)
    counts_np = counts.numpy()
    print("\nCategory counts:")
    for idx, name in enumerate(cat_names):
        print(f"  {name}: {counts_np[idx]}")

    total = int(np.sum(counts_np))
    assert total == n, f"Counts should sum to {n}, got {total}"
    print("\n✓ All checks passed.")


if __name__ == "__main__":
    main()
