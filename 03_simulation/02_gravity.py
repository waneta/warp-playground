"""
02 – N-Body Gravitational Simulation
=====================================
Every particle attracts every other particle according to Newton's law of
universal gravitation.  This O(n²) algorithm is a classic showcase for GPU
parallelism because each thread independently reads all n positions while
writing only one acceleration.

Concepts covered:
  - O(n²) all-pairs computation on the GPU
  - Softened gravity to avoid singularities
  - Leapfrog (kick-drift-kick) symplectic integrator
  - Checking energy conservation as a sanity test
"""

import numpy as np
import warp as wp

wp.init()

G = 0.5          # gravitational constant (simulation units)
SOFTENING = 1.5  # generous softening prevents close-encounter divergence
DT = 0.002


@wp.kernel
def compute_accelerations(
    pos:   wp.array(dtype=wp.vec3),
    mass:  wp.array(dtype=float),
    accel: wp.array(dtype=wp.vec3),
    G: float,
    eps2: float,          # softening² = SOFTENING²
    n: int,
):
    i = wp.tid()
    a = wp.vec3(0.0, 0.0, 0.0)
    pi = pos[i]

    for j in range(n):
        if j != i:
            r = pos[j] - pi
            dist2 = wp.dot(r, r) + eps2
            dist3 = wp.pow(dist2, 1.5)
            a = a + r * (G * mass[j] / dist3)

    accel[i] = a


@wp.kernel
def half_kick(
    vel:   wp.array(dtype=wp.vec3),
    accel: wp.array(dtype=wp.vec3),
    dt:    float,
):
    i = wp.tid()
    vel[i] = vel[i] + accel[i] * (dt * 0.5)


@wp.kernel
def drift(
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    dt:  float,
):
    i = wp.tid()
    pos[i] = pos[i] + vel[i] * dt


def kinetic_energy(vel_np: np.ndarray, mass_np: np.ndarray) -> float:
    speeds2 = np.sum(vel_np ** 2, axis=1)
    return 0.5 * float(np.dot(mass_np, speeds2))


def potential_energy(pos_np: np.ndarray, mass_np: np.ndarray,
                     G: float, eps: float) -> float:
    n = len(pos_np)
    pe = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            r = pos_np[j] - pos_np[i]
            dist = float(np.sqrt(np.dot(r, r) + eps ** 2))
            pe -= G * mass_np[i] * mass_np[j] / dist
    return pe


def main():
    device = "cuda" if wp.is_cuda_available() else "cpu"
    print(f"Running on device: {device}\n")

    rng = np.random.default_rng(7)
    n = 64   # small enough to run quickly; increase for more interesting orbits

    mass_np = rng.uniform(0.5, 2.0, n).astype(np.float32)
    pos_np  = rng.uniform(-5.0, 5.0, (n, 3)).astype(np.float32)
    vel_np  = rng.uniform(-0.5, 0.5, (n, 3)).astype(np.float32)

    # Zero the centre-of-mass velocity so the system stays in view
    vcm = np.average(vel_np, axis=0, weights=mass_np)
    vel_np -= vcm

    pos   = wp.array(pos_np,  dtype=wp.vec3, device=device)
    vel   = wp.array(vel_np,  dtype=wp.vec3, device=device)
    mass  = wp.array(mass_np, dtype=float,   device=device)
    accel = wp.zeros(n, dtype=wp.vec3, device=device)

    eps2 = SOFTENING ** 2
    n_steps = 200

    initial_pos = pos.numpy()
    initial_energy = kinetic_energy(initial_pos, mass_np) + \
                     potential_energy(initial_pos, mass_np, G, SOFTENING)
    print(f"Initial total energy: {initial_energy:.4f}")
    print(f"Simulating {n} bodies for {n_steps} steps …")

    # Seed initial accelerations before the first half-kick
    wp.launch(compute_accelerations, dim=n,
              inputs=[pos, mass, accel, G, eps2, n],
              device=device)

    for _ in range(n_steps):
        # Leapfrog "kick-drift-kick":
        # 1. Half-kick velocity with current acceleration
        wp.launch(half_kick, dim=n, inputs=[vel, accel, DT], device=device)
        # 2. Full drift of positions
        wp.launch(drift, dim=n, inputs=[pos, vel, DT], device=device)
        # 3. Recompute accelerations at new positions
        wp.launch(compute_accelerations, dim=n,
                  inputs=[pos, mass, accel, G, eps2, n],
                  device=device)
        # 4. Second half-kick with updated acceleration
        wp.launch(half_kick, dim=n, inputs=[vel, accel, DT], device=device)

    final_pos = pos.numpy()
    final_energy = kinetic_energy(final_pos, mass_np) + \
                   potential_energy(final_pos, mass_np, G, SOFTENING)
    print(f"Final total energy:   {final_energy:.4f}")

    rel_err = abs(final_energy - initial_energy) / (abs(initial_energy) + 1e-12)
    print(f"Relative energy drift: {rel_err:.2%}")
    # Leapfrog is symplectic; drift should stay small
    assert rel_err < 0.10, f"Energy drift too large: {rel_err:.2%}"
    print("\n✓ Simulation complete.")


if __name__ == "__main__":
    main()
