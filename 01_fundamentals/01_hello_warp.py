"""
01 – Hello Warp
===============
The simplest possible Warp program: a kernel that squares every element of an
array. Run on the GPU when CUDA is available, otherwise falls back to CPU.

Concepts covered:
  - Importing Warp and initialising it
  - Declaring a @wp.kernel
  - Allocating wp.array on a device
  - Launching a kernel with wp.launch
  - Copying results back to NumPy for inspection
"""

import numpy as np
import warp as wp

# Warp must be initialised once before use.  Calling wp.init() is optional
# in recent versions – the first kernel launch does it automatically – but
# being explicit makes the startup messages appear here rather than later.
wp.init()


@wp.kernel
def square(input: wp.array(dtype=float), output: wp.array(dtype=float)):
    """Write output[i] = input[i]^2 for every thread index i."""
    i = wp.tid()           # thread index — one thread per array element
    output[i] = input[i] * input[i]


def main():
    device = "cuda" if wp.is_cuda_available() else "cpu"
    print(f"Running on device: {device}\n")

    n = 8
    host_data = np.arange(n, dtype=np.float32)

    # Move host data to the target device.
    input_array = wp.array(host_data, dtype=float, device=device)
    output_array = wp.zeros(n, dtype=float, device=device)

    wp.launch(
        kernel=square,
        dim=n,                              # one thread per element
        inputs=[input_array, output_array],
        device=device,
    )

    # numpy() copies the array back to the CPU so we can print it.
    result = output_array.numpy()

    print("Input: ", host_data)
    print("Output (x²):", result)

    expected = host_data ** 2
    assert np.allclose(result, expected), "Result mismatch!"
    print("\n✓ Results match expected values.")


if __name__ == "__main__":
    main()
