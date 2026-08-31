"""
MVP: Air nozzle blowing rigid bottle caps.

This script implements the core dataflow:
Nozzle -> Air velocity field -> Force/Torque (Warp) -> Rigid integration.
"""

from dataclasses import dataclass

import numpy as np
import warp as wp

from air.nozzle import NozzleParams, normalized_direction, vec3_from_tuple
from kernels.compute_force import compute_aero_force
from kernels.compute_torque import compute_aero_torque
from kernels.sample_air import sample_air_velocity
from physics.rigid_solver import integrate_caps

wp.init()


@dataclass
class SimConfig:
    n_caps: int = 1
    steps: int = 600
    dt: float = 1.0 / 120.0
    gravity: tuple[float, float, float] = (0.0, -9.81, 0.0)
    mass: float = 0.018
    inertia_diag: tuple[float, float, float] = (8.0e-6, 8.0e-6, 1.2e-5)
    drag_coeff: float = 1.1
    air_density: float = 1.225
    area_front: float = 3.2e-4
    area_side_ratio: float = 0.3
    pressure_center_local: tuple[float, float, float] = (0.01, 0.0, 0.0)
    cap_axis_local: tuple[float, float, float] = (0.0, 1.0, 0.0)
    restitution: float = 0.2
    linear_damping: float = 0.998
    angular_damping: float = 0.995
    ground_y: float = 0.0
    cap_half_height: float = 0.008
    nozzle_tube_length: float = 0.05
    disturbance_amp: float = 0.2
    disturbance_freq: float = 18.0


def build_initial_state(n_caps: int, rng_seed: int = 7):
    rng = np.random.default_rng(rng_seed)

    pos = np.zeros((n_caps, 3), dtype=np.float32)
    pos[:, 0] = rng.uniform(-0.05, 0.05, n_caps)
    pos[:, 1] = rng.uniform(0.015, 0.03, n_caps)
    pos[:, 2] = rng.uniform(-0.03, 0.03, n_caps)

    ori = np.zeros((n_caps, 4), dtype=np.float32)
    ori[:, 3] = 1.0

    lin_vel = np.zeros((n_caps, 3), dtype=np.float32)
    ang_vel = rng.uniform(-1.5, 1.5, (n_caps, 3)).astype(np.float32)
    return pos, ori, lin_vel, ang_vel


def run_sim(config: SimConfig, nozzle: NozzleParams):
    device = "cuda" if wp.is_cuda_available() else "cpu"
    print(f"Running device: {device}")

    pos_np, ori_np, lin_vel_np, ang_vel_np = build_initial_state(config.n_caps)

    pos = wp.array(pos_np, dtype=wp.vec3, device=device)
    ori = wp.array(ori_np, dtype=wp.quat, device=device)
    lin_vel = wp.array(lin_vel_np, dtype=wp.vec3, device=device)
    ang_vel = wp.array(ang_vel_np, dtype=wp.vec3, device=device)

    air_vel = wp.zeros(config.n_caps, dtype=wp.vec3, device=device)
    force = wp.zeros(config.n_caps, dtype=wp.vec3, device=device)
    torque = wp.zeros(config.n_caps, dtype=wp.vec3, device=device)

    nozzle_pos = vec3_from_tuple(nozzle.position)
    nozzle_dir = normalized_direction(nozzle.direction)
    gravity = vec3_from_tuple(config.gravity)
    inertia = vec3_from_tuple(config.inertia_diag)
    pressure_center = vec3_from_tuple(config.pressure_center_local)
    cap_axis = vec3_from_tuple(config.cap_axis_local)

    print(f"Caps: {config.n_caps}, Steps: {config.steps}, dt: {config.dt:.6f}")
    for step in range(config.steps):
        wp.launch(
            sample_air_velocity,
            dim=config.n_caps,
            inputs=[
                pos,
                nozzle_pos,
                nozzle_dir,
                config.nozzle_tube_length,
                nozzle.exit_speed,
                nozzle.radius,
                nozzle.axial_decay,
                nozzle.radial_sigma,
                config.disturbance_amp,
                config.disturbance_freq,
                step * config.dt,
                air_vel,
            ],
            device=device,
        )

        wp.launch(
            compute_aero_force,
            dim=config.n_caps,
            inputs=[
                air_vel,
                lin_vel,
                ori,
                cap_axis,
                config.air_density,
                config.drag_coeff,
                config.area_front,
                config.area_side_ratio,
                force,
            ],
            device=device,
        )

        wp.launch(
            compute_aero_torque,
            dim=config.n_caps,
            inputs=[ori, force, pressure_center, torque],
            device=device,
        )

        wp.launch(
            integrate_caps,
            dim=config.n_caps,
            inputs=[
                pos,
                ori,
                lin_vel,
                ang_vel,
                force,
                torque,
                config.mass,
                inertia,
                gravity,
                config.dt,
                config.restitution,
                config.linear_damping,
                config.angular_damping,
                config.ground_y,
                config.cap_half_height,
            ],
            device=device,
        )

        if step in (0, config.steps // 2, config.steps - 1):
            p = pos.numpy()
            v = lin_vel.numpy()
            f = force.numpy()
            print(
                f"step={step:4d} "
                f"avg_pos=({p[:,0].mean():+.4f}, {p[:,1].mean():+.4f}, {p[:,2].mean():+.4f}) "
                f"avg_speed={np.linalg.norm(v, axis=1).mean():.4f} "
                f"avg_force={np.linalg.norm(f, axis=1).mean():.6f}"
            )

    final_pos = pos.numpy()
    final_ori = ori.numpy()
    final_vel = lin_vel.numpy()

    print("\nFinal sample (first cap):")
    print(f"pos={final_pos[0]}")
    print(f"vel={final_vel[0]}")
    print(f"ori={final_ori[0]}")


def main():
    config = SimConfig(
        n_caps=8,
        steps=720,
    )
    nozzle = NozzleParams(
        position=(-0.2, 0.05, 0.0),
        direction=(1.0, 0.0, 0.0),
        exit_speed=20.0,
        radius=0.02,
        axial_decay=1.8,
        radial_sigma=0.025,
    )

    run_sim(config, nozzle)


if __name__ == "__main__":
    main()