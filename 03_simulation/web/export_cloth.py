"""
导出布料仿真帧数据为 JSON 供 HTML 渲染器使用
用法: python 03_simulation/export_cloth.py
输出: 03_simulation/_cloth_frames.json
"""
import json, numpy as np, warp as wp
from pathlib import Path

wp.init()

@wp.kernel
def apply_spring_forces(pos: wp.array(dtype=wp.vec3), vel: wp.array(dtype=wp.vec3),
    spring_i: wp.array(dtype=int), spring_j: wp.array(dtype=int),
    rest_len: wp.array(dtype=float), stiffness: float, damping: float,
    forces: wp.array(dtype=wp.vec3)):
    s = wp.tid()
    i, j = spring_i[s], spring_j[s]
    delta = pos[j] - pos[i]
    length = wp.length(delta)
    if length < 1e-6: return
    dir_ = delta / length
    stretch = length - rest_len[s]
    rel_vel = wp.dot(vel[j] - vel[i], dir_)
    fm = stiffness * stretch + damping * rel_vel
    f = dir_ * fm
    wp.atomic_add(forces, i, f)
    wp.atomic_add(forces, j, -f)

@wp.kernel
def integrate_cloth(pos: wp.array(dtype=wp.vec3), vel: wp.array(dtype=wp.vec3),
    forces: wp.array(dtype=wp.vec3), pinned: wp.array(dtype=int),
    gravity: wp.vec3, mass: float, dt: float):
    i = wp.tid()
    if pinned[i] == 1: return
    total_force = forces[i] + gravity * mass
    vel[i] = vel[i] + (total_force / mass) * dt
    pos[i] = pos[i] + vel[i] * dt

@wp.kernel
def clear_forces(forces: wp.array(dtype=wp.vec3)):
    forces[wp.tid()] = wp.vec3(0.0, 0.0, 0.0)

def build_grid(rows, cols, spacing):
    n = rows * cols
    pos = np.zeros((n, 3), dtype=np.float32)
    for r in range(rows):
        for c in range(cols):
            pos[r * cols + c] = [c * spacing, 0.0, r * spacing]
    si, sj, rest = [], [], []
    def add(a, b):
        si.append(a); sj.append(b)
        rest.append(float(np.linalg.norm(pos[a] - pos[b])))
    for r in range(rows):
        for c in range(cols):
            idx = r * cols + c
            if c + 1 < cols: add(idx, idx + 1)
            if r + 1 < rows: add(idx, idx + cols)
            if c + 1 < cols and r + 1 < rows: add(idx, idx + cols + 1)
            if c > 0 and r + 1 < rows: add(idx, idx + cols - 1)
            if c + 2 < cols: add(idx, idx + 2)
            if r + 2 < rows: add(idx, idx + 2 * cols)
    return pos, np.array(si, dtype=np.int32), np.array(sj, dtype=np.int32), np.array(rest, dtype=np.float32)

device = "cuda" if wp.is_cuda_available() else "cpu"
ROWS, COLS = 10, 10
pos_np, si, sj, rest_np = build_grid(ROWS, COLS, 0.1)
n, ns = len(pos_np), len(si)
pinned_np = np.zeros(n, dtype=np.int32)
pinned_np[0] = pinned_np[COLS - 1] = 1

pos = wp.array(pos_np, dtype=wp.vec3, device=device)
vel = wp.zeros(n, dtype=wp.vec3, device=device)
forces = wp.zeros(n, dtype=wp.vec3, device=device)
pinned = wp.array(pinned_np, dtype=int, device=device)
spring_i = wp.array(si, dtype=int, device=device)
spring_j = wp.array(sj, dtype=int, device=device)
rest_len = wp.array(rest_np, dtype=float, device=device)

frames, n_steps, save_every = [], 600, 10
print(f"Cloth {ROWS}×{COLS}, {ns} springs, {n_steps} steps…")
for step in range(n_steps):
    wp.launch(clear_forces, dim=n, inputs=[forces], device=device)
    wp.launch(apply_spring_forces, dim=ns, inputs=[pos, vel, spring_i, spring_j, rest_len, 200.0, 2.0, forces], device=device)
    wp.launch(integrate_cloth, dim=n, inputs=[pos, vel, forces, pinned, wp.vec3(0,-9.81,0), 0.1, 1.0/300.0], device=device)
    if step % save_every == 0:
        frames.append({"pos": pos.numpy().tolist(), "pinned": pinned_np.tolist()})

wp.synchronize()
out = Path(__file__).parent / "_cloth_frames.json"
json.dump({"rows": ROWS, "cols": COLS, "frames": frames}, open(out, "w"))
print(f"Saved {len(frames)} frames to {out}")
