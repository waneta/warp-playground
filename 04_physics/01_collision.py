"""
01 – Sphere–Sphere Collision Detection
========================================
Detect and respond to overlapping pairs of spheres using a broad-phase
all-pairs check followed by impulse-based collision response.

Concepts covered:
  - All-pairs collision check (O(n²) broad + narrow phase in one kernel)
  - Impulse-based velocity update (wp.atomic_add on vec3)
  - Resolving penetration by positional correction
  - wp.atomic_add for thread-safe position correction
"""

import numpy as np
import warp as wp

wp.init()

GRAVITY = wp.vec3(0.0, -9.81, 0.0)
DT = 1.0 / 120.0
RESTITUTION = 0.7   # coefficient of restitution for sphere-sphere contacts
GROUND_RESTITUTION = 0.6


@wp.kernel
def apply_gravity_and_ground(
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    radius: wp.array(dtype=float),
    gravity: wp.vec3,
    dt: float,
    restitution: float,
):
    i = wp.tid()
    vel[i] = vel[i] + gravity * dt
    pos[i] = pos[i] + vel[i] * dt

    # Ground-plane bounce
    floor_y = radius[i]
    if pos[i][1] < floor_y:
        pos[i] = wp.vec3(pos[i][0], floor_y, pos[i][2])
        if vel[i][1] < 0.0:
            vel[i] = wp.vec3(vel[i][0], -vel[i][1] * restitution, vel[i][2])


@wp.kernel
def resolve_sphere_collisions(
    pos:        wp.array(dtype=wp.vec3),
    vel:        wp.array(dtype=wp.vec3),
    radius:     wp.array(dtype=float),
    mass:       wp.array(dtype=float),
    delta_pos:  wp.array(dtype=wp.vec3),   # per-particle positional correction
    delta_vel:  wp.array(dtype=wp.vec3),   # per-particle velocity correction
    restitution: float,
    n: int,
):
    """
    Thread i scans all other particles j and accumulates the total correction
    to particle i's position and velocity.  Because each thread writes only to
    index i, no atomic operations are needed.
    """
    i = wp.tid()
    pi = pos[i]
    vi = vel[i]
    ri = radius[i]
    mi = mass[i]

    dp = wp.vec3(0.0, 0.0, 0.0)
    dv = wp.vec3(0.0, 0.0, 0.0)

    for j in range(n):
        if j == i:
            continue

        pj = pos[j]
        rj = radius[j]
        mj = mass[j]

        diff = pi - pj
        dist = wp.length(diff)
        min_dist = ri + rj

        if dist < min_dist and dist > 1e-6:
            normal = diff / dist
            overlap = min_dist - dist

            # Positional correction for i (push away from j, weighted by mj)
            dp = dp + normal * (overlap * mj / (mi + mj))

            # Velocity impulse: use relative velocity along the normal
            rel_vel = wp.dot(vi - vel[j], normal)
            if rel_vel < 0.0:   # approaching
                j_imp = -(1.0 + restitution) * rel_vel / (1.0 / mi + 1.0 / mj)
                dv = dv + normal * (j_imp / mi)

    delta_pos[i] = dp
    delta_vel[i] = dv


@wp.kernel
def apply_corrections(
    pos:       wp.array(dtype=wp.vec3),
    vel:       wp.array(dtype=wp.vec3),
    delta_pos: wp.array(dtype=wp.vec3),
    delta_vel: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    pos[i] = pos[i] + delta_pos[i]
    vel[i] = vel[i] + delta_vel[i]
    delta_pos[i] = wp.vec3(0.0, 0.0, 0.0)
    delta_vel[i] = wp.vec3(0.0, 0.0, 0.0)


def main():
    device = "cuda" if wp.is_cuda_available() else "cpu"
    print(f"Running on device: {device}\n")

    rng = np.random.default_rng(99)

    n = 20
    radii_np  = rng.uniform(0.15, 0.35, n).astype(np.float32)
    mass_np   = (radii_np ** 3 * np.pi * 4.0 / 3.0).astype(np.float32)

    # Scatter spheres in a box well above the ground
    pos_np = np.zeros((n, 3), dtype=np.float32)
    pos_np[:, 0] = rng.uniform(-2.0, 2.0, n)
    pos_np[:, 1] = rng.uniform(1.0,  5.0, n)
    pos_np[:, 2] = rng.uniform(-2.0, 2.0, n)

    vel_np = np.zeros((n, 3), dtype=np.float32)
    vel_np[:, 1] = rng.uniform(-1.0, 0.5, n)

    pos       = wp.array(pos_np,   dtype=wp.vec3, device=device)
    vel       = wp.array(vel_np,   dtype=wp.vec3, device=device)
    radii     = wp.array(radii_np, dtype=float,   device=device)
    masses    = wp.array(mass_np,  dtype=float,   device=device)
    delta_pos = wp.zeros(n, dtype=wp.vec3, device=device)
    delta_vel = wp.zeros(n, dtype=wp.vec3, device=device)

    n_steps = 300
    print(f"Simulating {n} spheres for {n_steps} steps …")

    for _ in range(n_steps):
        wp.launch(
            apply_gravity_and_ground, dim=n,
            inputs=[pos, vel, radii, GRAVITY, DT, GROUND_RESTITUTION],
            device=device,
        )
        # Each thread i scans all j and computes corrections for i only
        wp.launch(
            resolve_sphere_collisions, dim=n,
            inputs=[pos, vel, radii, masses,
                    delta_pos, delta_vel, RESTITUTION, n],
            device=device,
        )
        wp.launch(
            apply_corrections, dim=n,
            inputs=[pos, vel, delta_pos, delta_vel],
            device=device,
        )

    final_pos = pos.numpy()
    final_rad = radii_np

    # All spheres must be above ground
    for idx in range(n):
        assert final_pos[idx, 1] >= final_rad[idx] - 1e-3, \
            f"Sphere {idx} below ground: y={final_pos[idx,1]:.4f}, r={final_rad[idx]:.4f}"

    print("All spheres are above ground ✓")

    # Check no two spheres deeply overlap
    overlaps = 0
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(final_pos[i] - final_pos[j])
            if d < (final_rad[i] + final_rad[j]) * 0.8:
                overlaps += 1
    print(f"Severe overlaps remaining: {overlaps}  (expected 0 or very few)")
    print("\n✓ Simulation complete.")


if __name__ == "__main__":
    main()
