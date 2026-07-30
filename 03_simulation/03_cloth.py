"""
03 – Mass-Spring Cloth Simulation
===================================
A flat rectangular grid of particles connected by structural, shear, and
bending springs.  Each particle updates independently on the GPU.

Grid layout (structural springs shown):
  o-o-o-o
  |·|·|·|   — structural (horiz / vert)
  o-o-o-o
  ·\·/·\·   — shear (diagonal)
  o-o-o-o

Concepts covered:
  - Encoding topology as index arrays on the GPU
  - Spring-force accumulation with wp.atomic_add on vec3
  - Fixed particle constraints (corner pinning)
  - Multiple kernel passes per time step
"""

import numpy as np
import warp as wp

wp.init()


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------

@wp.kernel
def apply_spring_forces(
    pos:        wp.array(dtype=wp.vec3),
    vel:        wp.array(dtype=wp.vec3),
    spring_i:   wp.array(dtype=int),    # index of particle A
    spring_j:   wp.array(dtype=int),    # index of particle B
    rest_len:   wp.array(dtype=float),  # rest length of each spring
    stiffness:  float,
    damping:    float,
    forces:     wp.array(dtype=wp.vec3),
):
    s = wp.tid()
    i = spring_i[s]
    j = spring_j[s]

    pi = pos[i]
    pj = pos[j]
    vi = vel[i]
    vj = vel[j]

    delta = pj - pi
    length = wp.length(delta)

    if length < 1e-6:
        return

    dir_ = delta / length
    stretch = length - rest_len[s]

    # Relative velocity along the spring
    rel_vel = wp.dot(vj - vi, dir_)

    force_magnitude = stiffness * stretch + damping * rel_vel
    force = dir_ * force_magnitude

    wp.atomic_add(forces, i,  force)
    wp.atomic_add(forces, j, -force)


@wp.kernel
def integrate_cloth(
    pos:     wp.array(dtype=wp.vec3),
    vel:     wp.array(dtype=wp.vec3),
    forces:  wp.array(dtype=wp.vec3),
    pinned:  wp.array(dtype=int),   # 1 = fixed, 0 = free
    gravity: wp.vec3,
    mass:    float,
    dt:      float,
):
    i = wp.tid()

    if pinned[i] == 1:
        return

    # Gravity + spring forces
    total_force = forces[i] + gravity * mass

    vel[i] = vel[i] + (total_force / mass) * dt
    pos[i] = pos[i] + vel[i] * dt


@wp.kernel
def clear_forces(forces: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    forces[i] = wp.vec3(0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# Grid and spring builder helpers (CPU side)
# ---------------------------------------------------------------------------

def build_grid(rows: int, cols: int, spacing: float):
    """Return positions and spring topology for a flat cloth grid."""
    n = rows * cols
    pos = np.zeros((n, 3), dtype=np.float32)
    for r in range(rows):
        for c in range(cols):
            idx = r * cols + c
            pos[idx] = [c * spacing, 0.0, r * spacing]

    spring_i, spring_j, rest = [], [], []

    def add_spring(a: int, b: int):
        spring_i.append(a)
        spring_j.append(b)
        d = np.linalg.norm(pos[a] - pos[b])
        rest.append(float(d))

    for r in range(rows):
        for c in range(cols):
            idx = r * cols + c
            if c + 1 < cols:                  # horizontal structural
                add_spring(idx, idx + 1)
            if r + 1 < rows:                  # vertical structural
                add_spring(idx, idx + cols)
            if c + 1 < cols and r + 1 < rows:  # diagonal shear
                add_spring(idx, idx + cols + 1)
            if c > 0 and r + 1 < rows:         # other diagonal shear
                add_spring(idx, idx + cols - 1)
            if c + 2 < cols:                  # horizontal bending
                add_spring(idx, idx + 2)
            if r + 2 < rows:                  # vertical bending
                add_spring(idx, idx + 2 * cols)

    return (pos,
            np.array(spring_i, dtype=np.int32),
            np.array(spring_j, dtype=np.int32),
            np.array(rest,     dtype=np.float32))


def main():
    device = "cuda" if wp.is_cuda_available() else "cpu"
    print(f"Running on device: {device}\n")

    ROWS, COLS = 10, 10
    SPACING   = 0.1
    MASS      = 0.1
    STIFFNESS = 200.0
    DAMPING   = 2.0
    DT        = 1.0 / 300.0
    GRAVITY   = wp.vec3(0.0, -9.81, 0.0)
    N_STEPS   = 600   # ~2 seconds

    pos_np, si, sj, rest_np = build_grid(ROWS, COLS, SPACING)
    n_particles = len(pos_np)
    n_springs   = len(si)

    # Pin the top-left and top-right corners
    pinned_np = np.zeros(n_particles, dtype=np.int32)
    pinned_np[0]         = 1   # top-left
    pinned_np[COLS - 1]  = 1   # top-right

    pos    = wp.array(pos_np,   dtype=wp.vec3, device=device)
    vel    = wp.zeros(n_particles, dtype=wp.vec3, device=device)
    forces = wp.zeros(n_particles, dtype=wp.vec3, device=device)
    pinned = wp.array(pinned_np, dtype=int, device=device)

    spring_i  = wp.array(si,       dtype=int,   device=device)
    spring_j  = wp.array(sj,       dtype=int,   device=device)
    rest_len  = wp.array(rest_np,  dtype=float, device=device)

    print(f"Cloth: {ROWS}×{COLS} particles, {n_springs} springs")
    print(f"Simulating for {N_STEPS} steps …")

    for _ in range(N_STEPS):
        wp.launch(clear_forces, dim=n_particles, inputs=[forces], device=device)

        wp.launch(
            apply_spring_forces,
            dim=n_springs,
            inputs=[pos, vel, spring_i, spring_j, rest_len,
                    STIFFNESS, DAMPING, forces],
            device=device,
        )

        wp.launch(
            integrate_cloth,
            dim=n_particles,
            inputs=[pos, vel, forces, pinned, GRAVITY, MASS, DT],
            device=device,
        )

    final_pos = pos.numpy()

    # Pinned corners should not have moved
    assert np.allclose(final_pos[0],        pos_np[0],        atol=1e-4)
    assert np.allclose(final_pos[COLS - 1], pos_np[COLS - 1], atol=1e-4)

    # Centre of cloth should have dropped due to gravity
    centre = (ROWS // 2) * COLS + (COLS // 2)
    drop = pos_np[centre][1] - final_pos[centre][1]
    print(f"Centre particle drop: {drop:.4f} m  (initial y=0, final y={final_pos[centre][1]:.4f})")
    assert drop > 0.01, "Cloth did not sag under gravity"

    print("\n✓ Simulation complete.")


if __name__ == "__main__":
    main()
