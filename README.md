# warp-playground

Learning [NVIDIA Warp](https://github.com/NVIDIA/warp) through hands-on examples, from GPU programming fundamentals to physics simulation.

## What is NVIDIA Warp?

NVIDIA Warp is a Python framework for writing high-performance simulation and graphics code. It lets you write GPU kernels directly in Python using a subset of the language that is JIT-compiled to CUDA under the hood. No C++ or CUDA experience required.

Key features:
- Python-first API for GPU programming
- Automatic differentiation for machine learning workflows
- Built-in math primitives (vectors, matrices, quaternions)
- Physics simulation utilities (collision detection, cloth, rigid bodies)
- Works on both CPU and GPU

## Prerequisites

- Python 3.8+
- [NVIDIA GPU with CUDA support](https://developer.nvidia.com/cuda-gpus) (examples also run on CPU)
- CUDA Toolkit 11.5+ (for GPU execution)

## Installation

```bash
pip install -r requirements.txt
```

## Example Structure

```
warp-playground/
├── 01_fundamentals/          # Core Warp concepts
│   ├── 01_hello_warp.py      # Your first Warp kernel
│   ├── 02_arrays_and_types.py # Working with Warp arrays and types
│   └── 03_kernels.py         # Writing and launching kernels
├── 02_math/                  # Math operations on the GPU
│   ├── 01_vector_math.py     # Vectors, dot products, cross products
│   └── 02_matrix_ops.py      # Matrix multiplication and transforms
├── 03_simulation/            # Particle and soft-body simulation
│   ├── 01_particles.py       # Simple particle system with gravity
│   ├── 02_gravity.py         # N-body gravitational simulation
│   └── 03_cloth.py           # Mass-spring cloth simulation
└── 04_physics/               # Rigid body and collision physics
    ├── 01_collision.py       # Sphere–sphere collision detection
    └── 02_rigid_body.py      # Simple rigid body dynamics
```

## Running the Examples

Each example is a standalone Python script. Run any of them with:

```bash
python 01_fundamentals/01_hello_warp.py
```

All examples print results to the console. GPU examples automatically fall back to CPU if no CUDA device is available.

## Learning Path

1. **Start with 01_fundamentals** — understand how to write kernels, allocate arrays, and launch work on the GPU.
2. **Move to 02_math** — practice with Warp's built-in vector and matrix types.
3. **Explore 03_simulation** — build a particle system and a cloth simulation from scratch.
4. **Finish with 04_physics** — implement collision detection and rigid body dynamics.

## Resources

- [NVIDIA Warp Documentation](https://nvidia.github.io/warp/)
- [Warp GitHub Repository](https://github.com/NVIDIA/warp)
- [Warp Kernel Writing Guide](https://nvidia.github.io/warp/modules/kernels.html)