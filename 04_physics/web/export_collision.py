"""
导出球-球碰撞仿真帧数据为 JSON 供 HTML 渲染器使用
用法: python 04_physics/export_collision.py
输出: 04_physics/_collision_frames.json
"""
import json, numpy as np, warp as wp
from pathlib import Path

wp.init()

GRAVITY = wp.vec3(0.0, -9.81, 0.0)
DT = 1.0 / 120.0
RESTITUTION = 0.7
GROUND_RESTITUTION = 0.6

@wp.kernel
def apply_gravity_and_ground(pos: wp.array(dtype=wp.vec3), vel: wp.array(dtype=wp.vec3),
    radius: wp.array(dtype=float), gravity: wp.vec3, dt: float, restitution: float):
    i = wp.tid()
    vel[i] = vel[i] + gravity * dt
    pos[i] = pos[i] + vel[i] * dt
    floor_y = radius[i]
    if pos[i][1] < floor_y:
        pos[i] = wp.vec3(pos[i][0], floor_y, pos[i][2])
        if vel[i][1] < 0.0:
            vel[i] = wp.vec3(vel[i][0], -vel[i][1] * restitution, vel[i][2])

@wp.kernel
def resolve_sphere_collisions(pos: wp.array(dtype=wp.vec3), vel: wp.array(dtype=wp.vec3),
    radius: wp.array(dtype=float), mass: wp.array(dtype=float),
    delta_pos: wp.array(dtype=wp.vec3), delta_vel: wp.array(dtype=wp.vec3),
    restitution: float, n: int):
    i = wp.tid()
    pi, vi, ri, mi = pos[i], vel[i], radius[i], mass[i]
    dp, dv = wp.vec3(0.0), wp.vec3(0.0)
    for j in range(n):
        if j == i: continue
        diff = pi - pos[j]
        dist = wp.length(diff)
        min_dist = ri + radius[j]
        if dist < min_dist and dist > 1e-6:
            normal = diff / dist
            overlap = min_dist - dist
            dp = dp + normal * (overlap * mass[j] / (mi + mass[j]))
            rel_vel = wp.dot(vi - vel[j], normal)
            if rel_vel < 0.0:
                j_imp = -(1.0 + restitution) * rel_vel / (1.0 / mi + 1.0 / mass[j])
                dv = dv + normal * (j_imp / mi)
    delta_pos[i] = dp
    delta_vel[i] = dv

@wp.kernel
def apply_corrections(pos: wp.array(dtype=wp.vec3), vel: wp.array(dtype=wp.vec3),
    delta_pos: wp.array(dtype=wp.vec3), delta_vel: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    pos[i] = pos[i] + delta_pos[i]
    vel[i] = vel[i] + delta_vel[i]
    delta_pos[i] = wp.vec3(0.0)
    delta_vel[i] = wp.vec3(0.0)

device = "cuda" if wp.is_cuda_available() else "cpu"
rng = np.random.default_rng(99)
n = 20
radii_np = rng.uniform(0.15, 0.35, n).astype(np.float32)
mass_np = (radii_np ** 3 * np.pi * 4.0 / 3.0).astype(np.float32)
pos_np = np.zeros((n, 3), dtype=np.float32)
pos_np[:, 0] = rng.uniform(-2.0, 2.0, n)
pos_np[:, 1] = rng.uniform(1.0, 5.0, n)
pos_np[:, 2] = rng.uniform(-2.0, 2.0, n)
vel_np = np.zeros((n, 3), dtype=np.float32)
vel_np[:, 1] = rng.uniform(-1.0, 0.5, n)

pos = wp.array(pos_np, dtype=wp.vec3, device=device)
vel = wp.array(vel_np, dtype=wp.vec3, device=device)
radii = wp.array(radii_np, dtype=float, device=device)
masses = wp.array(mass_np, dtype=float, device=device)
delta_pos = wp.zeros(n, dtype=wp.vec3, device=device)
delta_vel = wp.zeros(n, dtype=wp.vec3, device=device)

frames, n_steps, save_every = [], 300, 5
print(f"Simulating {n} spheres × {n_steps} steps…")
for step in range(n_steps):
    wp.launch(apply_gravity_and_ground, dim=n, inputs=[pos, vel, radii, GRAVITY, DT, GROUND_RESTITUTION], device=device)
    wp.launch(resolve_sphere_collisions, dim=n, inputs=[pos, vel, radii, masses, delta_pos, delta_vel, RESTITUTION, n], device=device)
    wp.launch(apply_corrections, dim=n, inputs=[pos, vel, delta_pos, delta_vel], device=device)
    if step % save_every == 0:
        frames.append({"pos": pos.numpy().tolist(), "r": radii_np.tolist()})

wp.synchronize()
out = Path(__file__).parent / "_collision_frames.json"
json.dump({"n": n, "frames": frames}, open(out, "w"))
print(f"Saved {len(frames)} frames to {out}")
