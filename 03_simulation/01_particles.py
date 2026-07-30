"""
01 – Particle System with Gravity
==================================
A straightforward particle simulation: particles are given random initial
positions and velocities and are integrated forward in time under a constant
gravitational acceleration using a simple Euler step.

Concepts covered:
  - Storing simulation state in wp.arrays (position + velocity)
  - Time-stepping loop calling wp.launch each frame
  - Basic symplectic Euler integration in a kernel
  - Ground-plane bounce (restitution)
"""

import numpy as np
import warp as wp

wp.init()

GRAVITY = wp.vec3(0.0, -9.81, 0.0)
DT = 1.0 / 60.0          # 60 Hz time step
RESTITUTION = 0.6         # bounce coefficient
GROUND_Y = 0.0


@wp.kernel
def step_particles(
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    gravity: wp.vec3,
    dt: float,
    restitution: float,
    ground_y: float,
):
    i = wp.tid()

    # Euler velocity update
    vel[i] = vel[i] + gravity * dt

    # Position update
    pos[i] = pos[i] + vel[i] * dt

    # Ground-plane collision: reflect y-velocity with damping
    if pos[i][1] < ground_y:
        pos[i] = wp.vec3(pos[i][0], ground_y, pos[i][2])
        vel[i] = wp.vec3(vel[i][0], -vel[i][1] * restitution, vel[i][2])


def main():
    device = "cuda" if wp.is_cuda_available() else "cpu"
    print(f"Running on device: {device}\n")

    rng = np.random.default_rng(42)
    n = 1000

    # Spawn particles in a 10×10 area, 1–5 m above the ground
    pos_np = np.zeros((n, 3), dtype=np.float32)
    pos_np[:, 0] = rng.uniform(-5.0, 5.0, n)   # x
    pos_np[:, 1] = rng.uniform(1.0,  5.0, n)   # y (height)
    pos_np[:, 2] = rng.uniform(-5.0, 5.0, n)   # z

    vel_np = np.zeros((n, 3), dtype=np.float32)
    vel_np[:, 0] = rng.uniform(-2.0, 2.0, n)
    vel_np[:, 1] = rng.uniform( 0.0, 4.0, n)
    vel_np[:, 2] = rng.uniform(-2.0, 2.0, n)

    pos = wp.array(pos_np, dtype=wp.vec3, device=device)
    vel = wp.array(vel_np, dtype=wp.vec3, device=device)

    n_steps = 300  # ~5 seconds at 60 Hz

    print(f"Simulating {n} particles for {n_steps} steps …")
    for _ in range(n_steps):
        wp.launch(
            step_particles,
            dim=n,
            inputs=[pos, vel, GRAVITY, DT, RESTITUTION, GROUND_Y],
            device=device,
        )

    # Bring results back to CPU for analysis
    final_pos = pos.numpy()
    final_vel = vel.numpy()

    # All particles should be at or above the ground
    below_ground = np.sum(final_pos[:, 1] < -1e-4)
    print(f"Particles below ground: {below_ground}  (expected 0)")
    assert below_ground == 0, "Some particles fell through the floor!"

    avg_height = np.mean(final_pos[:, 1])
    print(f"Average final height:   {avg_height:.3f} m")
    print(f"Max speed:              {np.max(np.linalg.norm(final_vel, axis=1)):.2f} m/s")
    print("\n✓ Simulation complete.")


if __name__ == "__main__":
    main()
