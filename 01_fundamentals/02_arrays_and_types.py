"""
02 – Arrays and Types
=====================
Warp has its own strongly-typed array and scalar system that maps directly to
CUDA/C++ types.  This example walks through the most common types and shows
how to create, fill, and convert arrays.

Concepts covered:
  - Scalar types: float, int, bool, half, double, …
  - Vector / matrix types: vec2, vec3, vec4, mat22, mat33, mat44
  - wp.array: creation from NumPy, zeros, ones, empty
  - Slicing and indexing arrays in kernels
  - Transferring data between CPU and GPU
"""

import numpy as np
import warp as wp

wp.init()


# ---------------------------------------------------------------------------
# Kernel 1 – fill an array with a constant value
# ---------------------------------------------------------------------------
@wp.kernel
def fill_float(arr: wp.array(dtype=float), value: float):
    i = wp.tid()
    arr[i] = value


# ---------------------------------------------------------------------------
# Kernel 2 – element-wise addition of two int arrays
# ---------------------------------------------------------------------------
@wp.kernel
def add_int(a: wp.array(dtype=int), b: wp.array(dtype=int), c: wp.array(dtype=int)):
    i = wp.tid()
    c[i] = a[i] + b[i]


# ---------------------------------------------------------------------------
# Kernel 3 – store a vec3 per thread
# ---------------------------------------------------------------------------
@wp.kernel
def make_vectors(out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    fi = float(i)
    out[i] = wp.vec3(fi, fi * 2.0, fi * 3.0)


# ---------------------------------------------------------------------------
# Kernel 4 – compute the length of each vec3
# ---------------------------------------------------------------------------
@wp.kernel
def vector_lengths(vecs: wp.array(dtype=wp.vec3), lengths: wp.array(dtype=float)):
    i = wp.tid()
    lengths[i] = wp.length(vecs[i])


def main():
    device = "cuda" if wp.is_cuda_available() else "cpu"
    print(f"Running on device: {device}\n")

    n = 6

    # --- float array filled with a constant ---
    floats = wp.zeros(n, dtype=float, device=device)
    wp.launch(fill_float, dim=n, inputs=[floats, 3.14], device=device)
    print("Constant float array:", floats.numpy())

    # --- integer arrays ---
    a_np = np.array([1, 2, 3, 4, 5, 6], dtype=np.int32)
    b_np = np.array([10, 20, 30, 40, 50, 60], dtype=np.int32)
    a = wp.array(a_np, dtype=int, device=device)
    b = wp.array(b_np, dtype=int, device=device)
    c = wp.zeros_like(a)
    wp.launch(add_int, dim=n, inputs=[a, b, c], device=device)
    print("Integer addition:    ", c.numpy())

    # --- vec3 array ---
    vecs = wp.zeros(n, dtype=wp.vec3, device=device)
    wp.launch(make_vectors, dim=n, inputs=[vecs], device=device)
    print("\nvec3 array (first 3 elements):")
    for v in vecs.numpy()[:3]:
        print(f"  {v}")

    # --- vector lengths ---
    lengths = wp.zeros(n, dtype=float, device=device)
    wp.launch(vector_lengths, dim=n, inputs=[vecs, lengths], device=device)
    print("\n||vec3|| lengths:", np.round(lengths.numpy(), 4))

    # --- creating arrays from NumPy ---
    data = np.linspace(0.0, 1.0, n, dtype=np.float32)
    wp_array = wp.array(data, dtype=float, device=device)
    back = wp_array.numpy()
    assert np.allclose(data, back), "Round-trip failed!"
    print("\nNumPy round-trip ✓:", back)


if __name__ == "__main__":
    main()
