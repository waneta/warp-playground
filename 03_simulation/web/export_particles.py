"""
导出粒子仿真帧数据为 JSON 供 HTML 渲染器使用
用法: python 03_simulation/export_particles.py
输出: 03_simulation/_particles_frames.json
"""
import json, numpy as np, warp as wp
from pathlib import Path

wp.init()

GRAVITY = wp.vec3(0.0, -9.81, 0.0)
DT = 1.0 / 60.0
RESTITUTION = 0.6
GROUND_Y = 0.0

@wp.kernel
def step_particles(pos: wp.array(dtype=wp.vec3), vel: wp.array(dtype=wp.vec3),
                   gravity: wp.vec3, dt: float, restitution: float, ground_y: float):
    i = wp.tid()
    vel[i] = vel[i] + gravity * dt
    pos[i] = pos[i] + vel[i] * dt
    if pos[i][1] < ground_y:
        pos[i] = wp.vec3(pos[i][0], ground_y, pos[i][2])
        vel[i] = wp.vec3(vel[i][0], -vel[i][1] * restitution, vel[i][2])

device = "cuda" if wp.is_cuda_available() else "cpu"
print(f"Running on {device}")

rng = np.random.default_rng(42)
n = 200
pos_np = np.zeros((n, 3), dtype=np.float32)
pos_np[:, 0] = rng.uniform(-5.0, 5.0, n)
pos_np[:, 1] = rng.uniform(1.0, 5.0, n)
pos_np[:, 2] = rng.uniform(-5.0, 5.0, n)
vel_np = np.zeros((n, 3), dtype=np.float32)
vel_np[:, 0] = rng.uniform(-2.0, 2.0, n)
vel_np[:, 1] = rng.uniform(0.0, 4.0, n)
vel_np[:, 2] = rng.uniform(-2.0, 2.0, n)

pos = wp.array(pos_np, dtype=wp.vec3, device=device)
vel = wp.array(vel_np, dtype=wp.vec3, device=device)

frames, n_steps, save_every = [], 300, 5
print(f"Simulating {n} particles × {n_steps} steps…")
for step in range(n_steps):
    wp.launch(step_particles, dim=n, inputs=[pos, vel, GRAVITY, DT, RESTITUTION, GROUND_Y], device=device)
    if step % save_every == 0:
        frames.append(pos.numpy().tolist())

wp.synchronize()
out = Path(__file__).parent / "_particles_frames.json"
json.dump({"n": n, "frames": frames}, open(out, "w"))
print(f"Saved {len(frames)} frames to {out}")
