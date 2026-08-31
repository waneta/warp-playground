"""
Isaac Sim bridge for the Warp air-blowing MVP.

Run with Isaac Sim's python interpreter, for example:
    /path/to/isaac-sim/python.sh 05_air_blowing/isaac/run_air_blowing_isaac.py

This script:
1. Creates a simple scene (ground + rigid cylinders as bottle-cap placeholders)
2. Reads rigid body state from PhysX each frame
3. Runs Warp kernels to compute aerodynamic force/torque
4. Applies per-body force/torque back to PhysX
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
import sys
import time
import traceback
from typing import Any, List

import numpy as np
import warp as wp

# Make sure imports work when launched from repository root.
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from air.nozzle import NozzleParams, normalized_direction, vec3_from_tuple
from kernels.compute_force import compute_aero_force
from kernels.compute_torque import compute_aero_torque
from kernels.sample_air import sample_air_velocity


@dataclass
class IsaacBridgeConfig:
    initial_caps: int = 8
    max_caps: int = 256
    spawn_every_steps: int = 30
    # Spawn in a strip aligned with jet direction, then drop through airflow.
    spawn_drop_height: float = 0.20
    spawn_axial_min: float = 0.05
    spawn_axial_max: float = 0.35
    spawn_radial_jitter: float = 0.006

    physics_dt: float = 1.0 / 120.0
    max_steps: int = 12000
    realtime: bool = True
    keep_window_open: bool = True
    hold_frames_after_sim: int = 600
    gravity: tuple[float, float, float] = (0.0, -9.81, 0.0)

    # cap proxy geometry (cylinder)
    cap_radius: float = 0.015
    cap_height: float = 0.008
    cap_mass: float = 0.018

    # aerodynamic model
    drag_coeff: float = 1.3
    air_density: float = 1.225
    area_front: float = 1.2e-3
    area_side_ratio: float = 0.3
    pressure_center_local: tuple[float, float, float] = (0.01, 0.0, 0.0)
    cap_axis_local: tuple[float, float, float] = (0.0, 1.0, 0.0)

    # Some Isaac Sim APIs return orientation as (w, x, y, z).
    # Set to False if your version already returns (x, y, z, w).
    isaac_quat_is_wxyz: bool = True

    # Airflow visualization
    visualize_airflow: bool = True
    vis_grid_x: int = 8
    vis_grid_z: int = 6
    vis_spacing_x: float = 0.05
    vis_spacing_z: float = 0.05
    vis_plane_y: float = 0.06
    vis_vector_scale: float = 0.015
    vis_color: tuple[float, float, float, float] = (0.1, 0.9, 1.0, 1.0)
    vis_line_width: float = 2.0
    vis_speed_min: float = 0.0
    vis_speed_max: float = 20.0

    # Aerodynamic force vector visualization
    visualize_force_vectors: bool = True
    force_vis_scale: float = 40.0
    force_vis_line_width: float = 3.0
    force_vis_min: float = 0.0
    force_vis_max: float = 0.15
    force_vis_alpha: float = 1.0

    # Visible nozzle tube mesh
    visualize_nozzle_mesh: bool = True
    nozzle_mesh_color: tuple[float, float, float] = (0.8, 0.8, 0.85)

    # Particle visualization fallback (always visible in viewport)
    visualize_air_particles: bool = True
    air_particle_count: int = 120
    air_particle_radius: float = 0.004
    air_particle_lateral_scale: float = 0.05
    air_particle_advect_scale: float = 2.2

    # Turbulence model parameters
    disturbance_amp: float = 0.2
    disturbance_freq: float = 18.0


NOZZLE = NozzleParams(
    position=(-0.2, 0.05, 0.0),
    direction=(1.0, 0.0, 0.0),
    exit_speed=45.0,
    radius=0.02,
    axial_decay=1.8,
    radial_sigma=0.025,
)

NOZZLE_TUBE_LENGTH = 0.05


def jet_basis(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = direction.astype(np.float32)
    d = d / max(np.linalg.norm(d), 1.0e-8)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(d, up))) > 0.95:
        up = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    t1 = np.cross(d, up)
    t1 = t1 / max(np.linalg.norm(t1), 1.0e-8)
    t2 = np.cross(d, t1)
    return d, t1, t2


def quat_wxyz_to_xyzw(q: np.ndarray) -> np.ndarray:
    if q.shape[-1] != 4:
        raise ValueError("Quaternion must have 4 components")
    return np.array([q[1], q[2], q[3], q[0]], dtype=np.float32)


def resolve_debug_draw_interface() -> Any | None:
    """
    Return a debug-draw interface if available; otherwise None.
    """
    candidates = [
        ("isaacsim.util.debug_draw", "_debug_draw"),
        ("omni.isaac.debug_draw", "_debug_draw"),
    ]
    for module_name, attr in candidates:
        try:
            mod = __import__(module_name, fromlist=[attr])
            api = getattr(mod, attr)
            return api.acquire_debug_draw_interface()
        except Exception:
            continue
    return None


def speed_to_rgb(speed: float, vmin: float, vmax: float) -> tuple[float, float, float]:
    # Piecewise gradient: blue -> cyan -> yellow -> red
    if vmax <= vmin:
        t = 0.0
    else:
        t = (speed - vmin) / (vmax - vmin)
    t = max(0.0, min(1.0, t))

    c0 = np.array([0.08, 0.20, 1.00], dtype=np.float32)  # blue
    c1 = np.array([0.00, 0.95, 1.00], dtype=np.float32)  # cyan
    c2 = np.array([1.00, 0.95, 0.00], dtype=np.float32)  # yellow
    c3 = np.array([1.00, 0.20, 0.00], dtype=np.float32)  # red

    if t < 1.0 / 3.0:
        u = t * 3.0
        c = c0 * (1.0 - u) + c1 * u
    elif t < 2.0 / 3.0:
        u = (t - 1.0 / 3.0) * 3.0
        c = c1 * (1.0 - u) + c2 * u
    else:
        u = (t - 2.0 / 3.0) * 3.0
        c = c2 * (1.0 - u) + c3 * u

    return float(c[0]), float(c[1]), float(c[2])


def create_nozzle_mesh(cfg: IsaacBridgeConfig):
    """
    Create a visible cylinder tube for the nozzle (radius=2cm, length=5cm).
    This is a visual USD primitive and does not affect physics.
    """
    try:
        from pxr import Gf, UsdGeom
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        path = "/World/NozzleTube"
        tube = UsdGeom.Cylinder.Define(stage, path)
        tube.CreateRadiusAttr(float(NOZZLE.radius))
        tube.CreateHeightAttr(float(NOZZLE_TUBE_LENGTH))
        tube.CreateAxisAttr("X")
        tube.CreateDisplayColorAttr([Gf.Vec3f(*cfg.nozzle_mesh_color)])

        pos = np.asarray(NOZZLE.position, dtype=np.float32)
        direction = np.asarray(NOZZLE.direction, dtype=np.float32)
        direction = direction / max(float(np.linalg.norm(direction)), 1.0e-8)
        center = pos + direction * (NOZZLE_TUBE_LENGTH * 0.5)

        xform = UsdGeom.Xformable(tube.GetPrim())
        xform.ClearXformOpOrder()
        xform.AddTranslateOp().Set(Gf.Vec3d(float(center[0]), float(center[1]), float(center[2])))
    except Exception as exc:
        print(f"[Bridge] Nozzle mesh creation skipped: {exc}")


def sample_air_velocity_numpy(
    points: np.ndarray,
    nozzle: NozzleParams,
    tube_length: float,
    disturbance_amp: float = 0.0,
    disturbance_freq: float = 0.0,
    time_sec: float = 0.0,
    lateral_scale: float = 0.05,
) -> np.ndarray:
    """
    CPU helper for airflow visualization only.
    Mirrors the kernel model: axial exponential + radial Gaussian decay.
    """
    n = points.shape[0]
    out = np.zeros((n, 3), dtype=np.float32)

    pos0 = np.asarray(nozzle.position, dtype=np.float32)
    d = np.asarray(nozzle.direction, dtype=np.float32)
    d_norm = np.linalg.norm(d)
    if d_norm < 1.0e-8:
        return out
    d = d / d_norm

    emit_pos = pos0 + d * float(tube_length)

    sigma = max(float(nozzle.radial_sigma), 1.0e-4)
    for i in range(n):
        rel = points[i] - emit_pos
        axial = float(np.dot(rel, d))
        if axial <= 0.0:
            continue
        radial_vec = rel - d * axial
        radial = float(np.linalg.norm(radial_vec))
        if radial > float(nozzle.radius) * 5.0:
            continue

        gaussian = float(np.exp(-(radial * radial) / (2.0 * sigma * sigma)))
        decay = float(np.exp(-float(nozzle.axial_decay) * axial))
        speed = float(nozzle.exit_speed) * gaussian * decay

        phase_1 = float(disturbance_freq) * (time_sec + 0.2 * axial) + 40.0 * radial
        phase_2 = float(disturbance_freq) * 1.7 * (time_sec - 0.1 * radial) + 30.0 * axial
        turb = float(disturbance_amp) * speed * (0.6 * np.sin(phase_1) + 0.4 * np.sin(phase_2))

        speed_axial = max(speed + turb, 0.0)
        if radial > 1.0e-6:
            radial_dir = radial_vec / radial
        else:
            radial_dir = np.zeros(3, dtype=np.float32)
        swirl_dir = np.cross(d, radial_dir)

        out[i] = d * speed_axial + radial_dir * (lateral_scale * turb) + swirl_dir * (0.75 * lateral_scale * turb)

    return out


def build_airflow_vis_points(cfg: IsaacBridgeConfig, nozzle: NozzleParams) -> np.ndarray:
    xs = np.arange(cfg.vis_grid_x, dtype=np.float32)
    zs = np.arange(cfg.vis_grid_z, dtype=np.float32)
    cx = (cfg.vis_grid_x - 1) * 0.5
    cz = (cfg.vis_grid_z - 1) * 0.5

    pts = []
    for ix in xs:
        for iz in zs:
            x = nozzle.position[0] + (float(ix) - cx) * cfg.vis_spacing_x
            y = cfg.vis_plane_y
            z = nozzle.position[2] + (float(iz) - cz) * cfg.vis_spacing_z
            pts.append((x, y, z))
    return np.asarray(pts, dtype=np.float32)


def draw_airflow(debug_draw: Any, points: np.ndarray, velocities: np.ndarray, cfg: IsaacBridgeConfig):
    if debug_draw is None:
        return

    n = points.shape[0]
    starts = points.tolist()
    ends = (points + velocities * cfg.vis_vector_scale).tolist()
    speeds = np.linalg.norm(velocities, axis=1)
    colors = [
        (*speed_to_rgb(float(s), cfg.vis_speed_min, cfg.vis_speed_max), float(cfg.vis_color[3]))
        for s in speeds
    ]
    widths = [cfg.vis_line_width for _ in range(n)]

    try:
        debug_draw.clear_lines()
        debug_draw.draw_lines(starts, ends, colors, widths)
    except Exception:
        # Non-fatal: visualization API differs by Isaac version.
        pass


def draw_force_vectors(
    debug_draw: Any,
    cap_positions: np.ndarray,
    force_vectors: np.ndarray,
    cfg: IsaacBridgeConfig,
):
    if debug_draw is None:
        return
    if cap_positions.size == 0 or force_vectors.size == 0:
        return

    n = int(min(cap_positions.shape[0], force_vectors.shape[0]))
    starts = cap_positions[:n].tolist()
    ends = (cap_positions[:n] + force_vectors[:n] * float(cfg.force_vis_scale)).tolist()
    mags = np.linalg.norm(force_vectors[:n], axis=1)
    colors = [
        (*speed_to_rgb(float(m), cfg.force_vis_min, cfg.force_vis_max), float(cfg.force_vis_alpha))
        for m in mags
    ]
    widths = [cfg.force_vis_line_width for _ in range(n)]

    try:
        debug_draw.draw_lines(starts, ends, colors, widths)
    except Exception:
        pass


def create_scene(cfg: IsaacBridgeConfig):
    # Isaac Sim 6.x uses the `isaacsim.core.api` namespace.
    # Older releases use `omni.isaac.core`.
    try:
        from isaacsim.core.api import World
        from isaacsim.core.api.objects import DynamicCylinder
    except ModuleNotFoundError:
        from omni.isaac.core import World
        from omni.isaac.core.objects import DynamicCylinder

    world = World(stage_units_in_meters=1.0, physics_dt=cfg.physics_dt, rendering_dt=cfg.physics_dt)
    world.scene.add_default_ground_plane()

    caps: List[DynamicCylinder] = []
    air_particles = []
    rng = np.random.default_rng(7)

    nozzle_pos_np = np.asarray(NOZZLE.position, dtype=np.float32)
    nozzle_dir_np, nozzle_t1, nozzle_t2 = jet_basis(np.asarray(NOZZLE.direction, dtype=np.float32))
    emit_pos = nozzle_pos_np + nozzle_dir_np * NOZZLE_TUBE_LENGTH

    def spawn_cap(i: int):
        axial = float(rng.uniform(cfg.spawn_axial_min, cfg.spawn_axial_max))
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        rr = float(rng.uniform(0.0, cfg.spawn_radial_jitter))
        radial = nozzle_t1 * (rr * np.cos(theta)) + nozzle_t2 * (rr * np.sin(theta))
        p = emit_pos + nozzle_dir_np * axial + np.array([0.0, cfg.spawn_drop_height, 0.0], dtype=np.float32) + radial

        cap = DynamicCylinder(
            prim_path=f"/World/Caps/cap_{i}",
            name=f"cap_{i}",
            position=np.array([float(p[0]), float(p[1]), float(p[2])], dtype=np.float32),
            radius=cfg.cap_radius,
            height=cfg.cap_height,
            mass=cfg.cap_mass,
            color=np.array([0.2, 0.6, 0.9], dtype=np.float32),
        )
        world.scene.add(cap)
        return cap

    initial_count = min(cfg.initial_caps, cfg.max_caps)
    for i in range(initial_count):
        caps.append(spawn_cap(i))

    if cfg.visualize_air_particles:
        # Create small spheres as visible airflow tracers.
        # Prefer visual-only spheres (no rigid-body collision response).
        try:
            from isaacsim.core.api.objects import VisualSphere
            sphere_cls = VisualSphere
        except ModuleNotFoundError:
            try:
                from omni.isaac.core.objects import VisualSphere
                sphere_cls = VisualSphere
            except ModuleNotFoundError:
                try:
                    from isaacsim.core.api.objects import DynamicSphere
                    sphere_cls = DynamicSphere
                except ModuleNotFoundError:
                    from omni.isaac.core.objects import DynamicSphere
                    sphere_cls = DynamicSphere

        emit_pos = np.asarray(NOZZLE.position, dtype=np.float32) + np.asarray(NOZZLE.direction, dtype=np.float32) * NOZZLE_TUBE_LENGTH
        for i in range(cfg.air_particle_count):
            pos_i = spawn_air_particle_position(rng)
            kwargs = {
                "prim_path": f"/World/AirParticles/p_{i}",
                "name": f"air_p_{i}",
                "position": pos_i,
                "radius": cfg.air_particle_radius,
                "color": np.array([0.1, 0.9, 1.0], dtype=np.float32),
            }
            # DynamicSphere needs mass; VisualSphere does not.
            if sphere_cls.__name__ == "DynamicSphere":
                kwargs["mass"] = 0.0001

            p = sphere_cls(
                prim_path=f"/World/AirParticles/p_{i}",
                name=f"air_p_{i}",
                position=kwargs["position"],
                radius=kwargs["radius"],
                color=kwargs["color"],
                **({"mass": kwargs["mass"]} if "mass" in kwargs else {}),
            )
            world.scene.add(p)

            # For fallback DynamicSphere, disable accumulated rigid-body drift.
            if hasattr(p, "set_linear_velocity"):
                try:
                    p.set_linear_velocity(np.zeros(3, dtype=np.float32))
                except Exception:
                    pass
            if hasattr(p, "set_angular_velocity"):
                try:
                    p.set_angular_velocity(np.zeros(3, dtype=np.float32))
                except Exception:
                    pass
            air_particles.append(p)

    return world, caps, spawn_cap, air_particles


def spawn_air_particle_position(rng: np.random.Generator) -> np.ndarray:
    emit_pos = np.asarray(NOZZLE.position, dtype=np.float32) + np.asarray(NOZZLE.direction, dtype=np.float32) * NOZZLE_TUBE_LENGTH
    # Random point on nozzle disk
    u = rng.random()
    v = rng.random()
    r = NOZZLE.radius * np.sqrt(u)
    theta = 2.0 * np.pi * v

    # Build orthonormal basis around nozzle_dir
    d = np.asarray(NOZZLE.direction, dtype=np.float32)
    d = d / max(np.linalg.norm(d), 1.0e-8)
    ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(d, ref))) > 0.95:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    t1 = np.cross(d, ref)
    t1 = t1 / max(np.linalg.norm(t1), 1.0e-8)
    t2 = np.cross(d, t1)

    offset = t1 * (r * np.cos(theta)) + t2 * (r * np.sin(theta))
    # Move slightly downstream so axial > 0 and particles immediately get velocity.
    return (emit_pos + offset + d * 0.006).astype(np.float32)


def update_air_particles(
    air_particles,
    cfg: IsaacBridgeConfig,
    dt: float,
    current_time: float,
    rng: np.random.Generator,
):
    if not air_particles:
        return

    points = np.zeros((len(air_particles), 3), dtype=np.float32)
    for i, p in enumerate(air_particles):
        pos, _q = p.get_world_pose()
        points[i] = np.asarray(pos, dtype=np.float32)

    v = sample_air_velocity_numpy(
        points,
        NOZZLE,
        NOZZLE_TUBE_LENGTH,
        disturbance_amp=cfg.disturbance_amp,
        disturbance_freq=cfg.disturbance_freq,
        time_sec=current_time,
        lateral_scale=cfg.air_particle_lateral_scale,
    )
    amp = cfg.disturbance_amp
    freq = cfg.disturbance_freq
    turb_phase = freq * current_time

    for i, p in enumerate(air_particles):
        vel = v[i]
        noise = amp * (0.5 * np.sin(turb_phase + i * 0.17) + 0.5 * np.sin(1.3 * turb_phase + i * 0.07))
        vel = vel * (1.0 + noise)

        new_pos = points[i] + vel.astype(np.float32) * dt * float(cfg.air_particle_advect_scale)

        # Respawn if too far from nozzle stream core or below ground.
        emit_pos = np.asarray(NOZZLE.position, dtype=np.float32) + np.asarray(NOZZLE.direction, dtype=np.float32) * NOZZLE_TUBE_LENGTH
        rel = new_pos - emit_pos
        d = np.asarray(NOZZLE.direction, dtype=np.float32)
        d = d / max(np.linalg.norm(d), 1.0e-8)
        axial = float(np.dot(rel, d))
        radial = float(np.linalg.norm(rel - d * axial))

        if axial < -0.01 or axial > 1.2 or radial > NOZZLE.radius * 5.0 or new_pos[1] < 0.0:
            new_pos = spawn_air_particle_position(rng)

        p.set_world_pose(position=new_pos)

        # If fallback uses DynamicSphere, cancel rigid-body drift.
        if hasattr(p, "set_linear_velocity"):
            try:
                p.set_linear_velocity(np.zeros(3, dtype=np.float32))
            except Exception:
                pass
        if hasattr(p, "set_angular_velocity"):
            try:
                p.set_angular_velocity(np.zeros(3, dtype=np.float32))
            except Exception:
                pass

        # Optional per-particle speed color mapping (if API exists).
        if hasattr(p, "set_color"):
            speed = float(np.linalg.norm(vel))
            rgb = speed_to_rgb(speed, cfg.vis_speed_min, cfg.vis_speed_max)
            try:
                p.set_color(np.array(rgb, dtype=np.float32))
            except Exception:
                pass


def get_rigid_state(caps, isaac_quat_is_wxyz: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      pos: (N,3)
      ori_xyzw: (N,4)
      lin_vel: (N,3)
      ang_vel: (N,3)
    """
    n = len(caps)
    pos = np.zeros((n, 3), dtype=np.float32)
    ori_xyzw = np.zeros((n, 4), dtype=np.float32)
    lin_vel = np.zeros((n, 3), dtype=np.float32)
    ang_vel = np.zeros((n, 3), dtype=np.float32)

    for i, cap in enumerate(caps):
        p, q = cap.get_world_pose()
        lv = cap.get_linear_velocity()
        av = cap.get_angular_velocity()

        pos[i] = np.asarray(p, dtype=np.float32)
        q_arr = np.asarray(q, dtype=np.float32)
        ori_xyzw[i] = quat_wxyz_to_xyzw(q_arr) if isaac_quat_is_wxyz else q_arr
        lin_vel[i] = np.asarray(lv, dtype=np.float32)
        ang_vel[i] = np.asarray(av, dtype=np.float32)

    return pos, ori_xyzw, lin_vel, ang_vel


def cylinder_inertia_diag(mass: float, radius: float, height: float) -> np.ndarray:
    # Solid cylinder with axis aligned to local Y.
    ixx = (1.0 / 12.0) * mass * (3.0 * radius * radius + height * height)
    iyy = 0.5 * mass * radius * radius
    izz = ixx
    return np.array([ixx, iyy, izz], dtype=np.float32)


def apply_wrenches(
    caps,
    force_np: np.ndarray,
    torque_np: np.ndarray,
    dt: float,
    mass: float,
    inertia_diag: np.ndarray,
):
    inv_mass = 1.0 / max(float(mass), 1.0e-8)
    inv_inertia = 1.0 / np.maximum(inertia_diag.astype(np.float32), 1.0e-8)

    for i, cap in enumerate(caps):
        f = np.asarray(force_np[i], dtype=np.float32)
        t = np.asarray(torque_np[i], dtype=np.float32)

        # API compatibility across Isaac Sim versions.
        if hasattr(cap, "apply_forces_and_torques_at_pos"):
            cap.apply_forces_and_torques_at_pos(
                forces=np.asarray([f], dtype=np.float32),
                torques=np.asarray([t], dtype=np.float32),
                positions=None,
                is_global=True,
            )
            continue

        if hasattr(cap, "apply_forces_and_torques"):
            cap.apply_forces_and_torques(
                forces=np.asarray([f], dtype=np.float32),
                torques=np.asarray([t], dtype=np.float32),
                is_global=True,
            )
            continue

        if hasattr(cap, "set_external_force_and_torque"):
            cap.set_external_force_and_torque(
                force=np.asarray(f, dtype=np.float32),
                torque=np.asarray(t, dtype=np.float32),
                is_global=True,
            )
            continue

        # Fallback: inject velocity increments from force/torque.
        # This keeps the demo functional when no direct force API exists.
        lv = np.asarray(cap.get_linear_velocity(), dtype=np.float32)
        av = np.asarray(cap.get_angular_velocity(), dtype=np.float32)

        lv = lv + f * (inv_mass * float(dt))
        av = av + t * (inv_inertia * float(dt))

        if hasattr(cap, "set_linear_velocity"):
            cap.set_linear_velocity(lv)
        if hasattr(cap, "set_angular_velocity"):
            cap.set_angular_velocity(av)


def run_bridge(cfg: IsaacBridgeConfig):
    from isaacsim import SimulationApp

    simulation_app = SimulationApp({"headless": False})
    kit_app = None
    try:
        import omni.kit.app

        kit_app = omni.kit.app.get_app()
    except Exception:
        kit_app = None

    try:
        wp.init()
        device = "cuda" if wp.is_cuda_available() else "cpu"
        print(f"[Bridge] Warp device: {device}")

        world, caps, spawn_cap, air_particles = create_scene(cfg)
        if cfg.visualize_nozzle_mesh:
            create_nozzle_mesh(cfg)
        world.reset()
        if hasattr(world, "play"):
            world.play()
        print(f"[Bridge] Simulation steps: {cfg.max_steps}")
        print(
            "[Bridge] Air params: "
            f"exit_speed={NOZZLE.exit_speed:.2f}, radius={NOZZLE.radius:.3f}, tube={NOZZLE_TUBE_LENGTH:.3f}, "
            f"drag={cfg.drag_coeff:.2f}, area_front={cfg.area_front:.6f}, disturb_amp={cfg.disturbance_amp:.2f}"
        )
        print(
            "[Bridge] Spawn params: "
            f"drop_height={cfg.spawn_drop_height:.3f}, axial_range=[{cfg.spawn_axial_min:.3f}, {cfg.spawn_axial_max:.3f}], "
            f"radial_jitter={cfg.spawn_radial_jitter:.4f}, nozzle_height={NOZZLE.position[1]:.3f}"
        )

        debug_draw = resolve_debug_draw_interface() if cfg.visualize_airflow else None
        vis_points = build_airflow_vis_points(cfg, NOZZLE) if cfg.visualize_airflow else None
        if cfg.visualize_airflow and debug_draw is None:
            print("[Bridge] Airflow visualization unavailable (debug_draw API not found).")
        elif cfg.visualize_airflow and vis_points is not None:
            print(f"[Bridge] Airflow vectors: {vis_points.shape[0]}")
        if cfg.visualize_force_vectors:
            print(
                "[Bridge] Force vectors: "
                f"enabled, scale={cfg.force_vis_scale:.2f}, color_max={cfg.force_vis_max:.3f}"
            )

        nozzle_pos = vec3_from_tuple(NOZZLE.position)
        nozzle_dir = normalized_direction(NOZZLE.direction)
        cap_axis = vec3_from_tuple(cfg.cap_axis_local)
        pressure_center = vec3_from_tuple(cfg.pressure_center_local)
        rng_particles = np.random.default_rng(42)

        active_caps = len(caps)
        next_cap_id = active_caps
        inertia_diag = cylinder_inertia_diag(cfg.cap_mass, cfg.cap_radius, cfg.cap_height)

        step = 0
        print("[Bridge] Entering main loop...")
        while True:
            if step >= cfg.max_steps and not cfg.keep_window_open:
                break

            try:
                # Continuous spawn above the nozzle
                if (
                    step > 0
                    and step % max(cfg.spawn_every_steps, 1) == 0
                    and next_cap_id < cfg.max_caps
                ):
                    caps.append(spawn_cap(next_cap_id))
                    next_cap_id += 1
                    active_caps = len(caps)
                    if next_cap_id % 10 == 0:
                        print(f"[Bridge] Spawned caps: {active_caps}")

                active_caps = len(caps)
                if active_caps == 0:
                    world.step(render=True)
                    step += 1
                    continue

                n = active_caps
                air_vel = wp.zeros(n, dtype=wp.vec3, device=device)
                force = wp.zeros(n, dtype=wp.vec3, device=device)
                torque = wp.zeros(n, dtype=wp.vec3, device=device)

                # Read rigid state from PhysX
                pos_np, ori_np, lin_vel_np, _ang_vel_np = get_rigid_state(caps, cfg.isaac_quat_is_wxyz)

                pos = wp.array(pos_np, dtype=wp.vec3, device=device)
                ori = wp.array(ori_np, dtype=wp.quat, device=device)
                lin_vel = wp.array(lin_vel_np, dtype=wp.vec3, device=device)

                wp.launch(
                    sample_air_velocity,
                    dim=n,
                    inputs=[
                        pos,
                        nozzle_pos,
                        nozzle_dir,
                        NOZZLE_TUBE_LENGTH,
                        NOZZLE.exit_speed,
                        NOZZLE.radius,
                        NOZZLE.axial_decay,
                        NOZZLE.radial_sigma,
                        cfg.disturbance_amp,
                        cfg.disturbance_freq,
                        step * cfg.physics_dt,
                        air_vel,
                    ],
                    device=device,
                )

                wp.launch(
                    compute_aero_force,
                    dim=n,
                    inputs=[
                        air_vel,
                        lin_vel,
                        ori,
                        cap_axis,
                        cfg.air_density,
                        cfg.drag_coeff,
                        cfg.area_front,
                        cfg.area_side_ratio,
                        force,
                    ],
                    device=device,
                )

                wp.launch(
                    compute_aero_torque,
                    dim=n,
                    inputs=[ori, force, pressure_center, torque],
                    device=device,
                )

                force_np = force.numpy()
                torque_np = torque.numpy()
                apply_wrenches(caps, force_np, torque_np, cfg.physics_dt, cfg.cap_mass, inertia_diag)

                if cfg.visualize_airflow and vis_points is not None:
                    vis_vel = sample_air_velocity_numpy(
                        vis_points,
                        NOZZLE,
                        NOZZLE_TUBE_LENGTH,
                        disturbance_amp=cfg.disturbance_amp,
                        disturbance_freq=cfg.disturbance_freq,
                        time_sec=step * cfg.physics_dt,
                    )
                    draw_airflow(debug_draw, vis_points, vis_vel, cfg)

                if cfg.visualize_force_vectors:
                    draw_force_vectors(debug_draw, pos_np, force_np, cfg)

                if cfg.visualize_air_particles:
                    update_air_particles(
                        air_particles,
                        cfg,
                        cfg.physics_dt,
                        step * cfg.physics_dt,
                        rng_particles,
                    )

                world.step(render=True)

                if step in (0, max(cfg.max_steps // 2, 1), max(cfg.max_steps - 1, 1)):
                    avg_speed = float(np.linalg.norm(lin_vel_np, axis=1).mean())
                    avg_force = float(np.linalg.norm(force_np, axis=1).mean())
                    avg_pos = pos_np.mean(axis=0)
                    print(
                        f"[Bridge] step={step:4d} "
                        f"avg_pos=({avg_pos[0]:+.4f}, {avg_pos[1]:+.4f}, {avg_pos[2]:+.4f}) "
                        f"avg_speed={avg_speed:.4f} avg_force={avg_force:.6f}"
                    )
                elif step % 1000 == 0:
                    print(f"[Bridge] step={step}, caps={active_caps}")

                step += 1

                # Run near real-time so motion is observable in the viewport.
                if cfg.realtime:
                    time.sleep(cfg.physics_dt)

                # Pump Kit event loop explicitly for Isaac Sim 6.x standalone stability.
                if kit_app is not None:
                    try:
                        kit_app.update()
                    except Exception:
                        pass
            except Exception as exc:
                print(f"[Bridge] Runtime error at step={step}: {exc}")
                traceback.print_exc()
                raise

        print(f"[Bridge] Simulation finished at step={step}.")

        # Keep rendering for a short time so results are visible before exit.
        if cfg.hold_frames_after_sim > 0:
            print(f"[Bridge] Holding window for {cfg.hold_frames_after_sim} frames...")
            for _ in range(cfg.hold_frames_after_sim):
                world.step(render=True)
                if kit_app is not None:
                    try:
                        kit_app.update()
                    except Exception:
                        pass

        if hasattr(world, "stop"):
            world.stop()
    finally:
        simulation_app.close()


def main():
    parser = argparse.ArgumentParser(description="Run Isaac Sim air-blowing bridge")
    parser.add_argument("--steps", type=int, default=None, help="Override max simulation steps")
    parser.add_argument(
        "--hold-frames",
        type=int,
        default=None,
        help="Render extra frames after simulation before auto-close",
    )
    parser.add_argument(
        "--no-keep-open",
        action="store_true",
        help="Close app after max steps (default behavior is to keep window open)",
    )
    parser.add_argument("--spawn-every", type=int, default=None, help="Spawn one cap every N steps")
    parser.add_argument("--max-caps", type=int, default=None, help="Maximum total spawned caps")
    parser.add_argument("--spawn-drop-height", type=float, default=None, help="Vertical drop height above jet core")
    parser.add_argument("--spawn-axial-min", type=float, default=None, help="Spawn min distance along jet direction")
    parser.add_argument("--spawn-axial-max", type=float, default=None, help="Spawn max distance along jet direction")
    parser.add_argument("--spawn-radial-jitter", type=float, default=None, help="Spawn radial jitter around jet axis")
    parser.add_argument("--nozzle-height", type=float, default=None, help="Nozzle Y height in meters")
    parser.add_argument("--no-vis", action="store_true", help="Disable airflow debug visualization")
    parser.add_argument("--no-force-vis", action="store_true", help="Disable per-cap force vector visualization")
    parser.add_argument("--force-vis-scale", type=float, default=None, help="Scale for force vector line length")
    parser.add_argument("--force-vis-max", type=float, default=None, help="Color-map max force magnitude for force vectors")
    parser.add_argument("--no-air-particles", action="store_true", help="Disable airflow particle tracers")
    parser.add_argument("--disturbance-amp", type=float, default=None, help="Turbulence amplitude ratio")
    parser.add_argument("--disturbance-freq", type=float, default=None, help="Turbulence frequency")
    parser.add_argument("--particle-advect-scale", type=float, default=None, help="Air tracer speed multiplier")
    parser.add_argument("--fast", action="store_true", help="Disable real-time sleep and run as fast as possible")
    parser.add_argument(
        "--infinite",
        action="store_true",
        help="Run until window is closed manually (ignores max step auto-close)",
    )
    parser.add_argument(
        "--close-when-done",
        action="store_true",
        help="Close automatically after max steps (equivalent to --no-keep-open)",
    )
    args = parser.parse_args()

    cfg = IsaacBridgeConfig()
    if args.steps is not None and args.steps > 0:
        cfg.max_steps = args.steps
    if args.hold_frames is not None and args.hold_frames >= 0:
        cfg.hold_frames_after_sim = args.hold_frames
    if args.no_keep_open:
        cfg.keep_window_open = False
    if args.close_when_done:
        cfg.keep_window_open = False
    if args.spawn_every is not None and args.spawn_every > 0:
        cfg.spawn_every_steps = args.spawn_every
    if args.max_caps is not None and args.max_caps > 0:
        cfg.max_caps = args.max_caps
    if args.spawn_drop_height is not None and args.spawn_drop_height >= 0.0:
        cfg.spawn_drop_height = float(args.spawn_drop_height)
    if args.spawn_axial_min is not None and args.spawn_axial_min >= 0.0:
        cfg.spawn_axial_min = float(args.spawn_axial_min)
    if args.spawn_axial_max is not None and args.spawn_axial_max >= 0.0:
        cfg.spawn_axial_max = float(args.spawn_axial_max)
    if args.spawn_radial_jitter is not None and args.spawn_radial_jitter >= 0.0:
        cfg.spawn_radial_jitter = float(args.spawn_radial_jitter)
    if args.nozzle_height is not None:
        NOZZLE.position = (NOZZLE.position[0], float(args.nozzle_height), NOZZLE.position[2])
    if args.no_vis:
        cfg.visualize_airflow = False
    if args.no_force_vis:
        cfg.visualize_force_vectors = False
    if args.force_vis_scale is not None and args.force_vis_scale > 0.0:
        cfg.force_vis_scale = float(args.force_vis_scale)
    if args.force_vis_max is not None and args.force_vis_max > 0.0:
        cfg.force_vis_max = float(args.force_vis_max)
    if args.no_air_particles:
        cfg.visualize_air_particles = False
    if args.disturbance_amp is not None and args.disturbance_amp >= 0.0:
        cfg.disturbance_amp = float(args.disturbance_amp)
    if args.disturbance_freq is not None and args.disturbance_freq >= 0.0:
        cfg.disturbance_freq = float(args.disturbance_freq)
    if args.particle_advect_scale is not None and args.particle_advect_scale > 0.0:
        cfg.air_particle_advect_scale = float(args.particle_advect_scale)
    if args.fast:
        cfg.realtime = False
    if args.infinite:
        cfg.keep_window_open = True
        cfg.max_steps = 10**9
    run_bridge(cfg)


if __name__ == "__main__":
    main()
