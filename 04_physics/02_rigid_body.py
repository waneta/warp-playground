"""
02 – Simple Rigid Body Dynamics
=================================
Simulates a collection of boxes falling under gravity and bouncing off an
infinite ground plane, using decoupled linear and angular integration.

Each box is represented by:
  - position  (centre of mass, vec3)
  - orientation (unit quaternion, quat)
  - linear velocity  (vec3)
  - angular velocity (vec3, in world frame)

External forces/torques are applied once per step; we use Euler integration
for simplicity.  Restitution is applied at the ground contact normal.

Concepts covered:
  - wp.quat_from_axis_angle, wp.quat_mul, wp.normalize
  - Euler integration for orientation via the quaternion derivative
  - Impulse-based ground contact for a single contact point
  - Printing a table of simulation results
"""

import numpy as np
import warp as wp

wp.init()

GRAVITY = wp.vec3(0.0, -9.81, 0.0)
DT = 1.0 / 120.0
RESTITUTION = 0.5
HALF_EXTENTS = 0.25   # boxes are cubes: side length = 2 * HALF_EXTENTS


# ---------------------------------------------------------------------------
# Linear + angular integration
# ---------------------------------------------------------------------------
@wp.kernel
def integrate_rigid_bodies(
    pos:         wp.array(dtype=wp.vec3),
    ori:         wp.array(dtype=wp.quat),
    lin_vel:     wp.array(dtype=wp.vec3),
    ang_vel:     wp.array(dtype=wp.vec3),
    gravity:     wp.vec3,
    dt:          float,
    restitution: float,
    half_ext:    float,
):
    i = wp.tid()

    # --- linear step ---
    lin_vel[i] = lin_vel[i] + gravity * dt
    pos[i]     = pos[i] + lin_vel[i] * dt

    # --- ground contact (bottom face of the box at y = pos.y - half_ext) ---
    bottom = pos[i][1] - half_ext
    if bottom < 0.0:
        pos[i] = wp.vec3(pos[i][0], half_ext, pos[i][2])
        if lin_vel[i][1] < 0.0:
            lin_vel[i] = wp.vec3(
                lin_vel[i][0],
                -lin_vel[i][1] * restitution,
                lin_vel[i][2],
            )
        # Apply angular damping on bounce to simulate friction
        ang_vel[i] = ang_vel[i] * 0.85

    # --- angular step ---
    # Quaternion derivative: dq/dt = 0.5 * omega_quat * q
    # where omega_quat = (0, wx, wy, wz)
    w = ang_vel[i]
    # Represent angular velocity as a quaternion with zero scalar
    # q_dot = 0.5 * (w_x*i + w_y*j + w_z*k) * q
    # Expand quaternion multiplication
    qw = ori[i][3]
    qx = ori[i][0]
    qy = ori[i][1]
    qz = ori[i][2]
    wx = w[0]
    wy = w[1]
    wz = w[2]

    dqw = 0.5 * (-wx * qx - wy * qy - wz * qz)
    dqx = 0.5 * ( wx * qw + wz * qy - wy * qz)
    dqy = 0.5 * ( wy * qw - wz * qx + wx * qz)
    dqz = 0.5 * ( wz * qw + wy * qx - wx * qy)

    new_q = wp.quat(
        qx + dqx * dt,
        qy + dqy * dt,
        qz + dqz * dt,
        qw + dqw * dt,
    )
    ori[i] = wp.normalize(new_q)


def main():
    device = "cuda" if wp.is_cuda_available() else "cpu"
    print(f"Running on device: {device}\n")

    rng = np.random.default_rng(17)
    n = 16

    # Positions: scatter in XZ, start above ground
    pos_np = np.zeros((n, 3), dtype=np.float32)
    pos_np[:, 0] = rng.uniform(-3.0, 3.0, n)
    pos_np[:, 1] = rng.uniform(1.0,  6.0, n)
    pos_np[:, 2] = rng.uniform(-3.0, 3.0, n)

    # Identity orientations
    ori_np = np.zeros((n, 4), dtype=np.float32)
    ori_np[:, 3] = 1.0   # w=1 → identity quaternion

    # Random small linear velocities
    lin_vel_np = rng.uniform(-1.0, 1.0, (n, 3)).astype(np.float32)
    lin_vel_np[:, 1] = 0.0  # start with zero vertical velocity

    # Random angular velocities (rad/s)
    ang_vel_np = rng.uniform(-3.0, 3.0, (n, 3)).astype(np.float32)

    pos     = wp.array(pos_np,     dtype=wp.vec3, device=device)
    ori     = wp.array(ori_np,     dtype=wp.quat, device=device)
    lin_vel = wp.array(lin_vel_np, dtype=wp.vec3, device=device)
    ang_vel = wp.array(ang_vel_np, dtype=wp.vec3, device=device)

    n_steps = 500
    print(f"Simulating {n} rigid boxes for {n_steps} steps ({n_steps*DT:.1f} s) …")

    for _ in range(n_steps):
        wp.launch(
            integrate_rigid_bodies,
            dim=n,
            inputs=[pos, ori, lin_vel, ang_vel,
                    GRAVITY, DT, RESTITUTION, HALF_EXTENTS],
            device=device,
        )

    final_pos = pos.numpy()
    final_ori = ori.numpy()
    final_lv  = lin_vel.numpy()

    # Verify all boxes are at or above the ground
    print("\nFinal state of first 5 boxes:")
    print(f"{'Box':>4}  {'pos_y':>8}  {'|lin_vel|':>10}  {'|quat|':>8}")
    for idx in range(min(5, n)):
        py   = final_pos[idx, 1]
        spd  = float(np.linalg.norm(final_lv[idx]))
        qlen = float(np.linalg.norm(final_ori[idx]))
        print(f"{idx:>4}  {py:>8.4f}  {spd:>10.4f}  {qlen:>8.5f}")

    for idx in range(n):
        assert final_pos[idx, 1] >= HALF_EXTENTS - 1e-3, \
            f"Box {idx} below ground: y={final_pos[idx,1]:.4f}"
        qnorm = np.linalg.norm(final_ori[idx])
        assert abs(qnorm - 1.0) < 1e-2, \
            f"Box {idx} quaternion not normalised: |q|={qnorm:.5f}"

    print("\n✓ All boxes above ground, orientations normalised.")


if __name__ == "__main__":
    main()
