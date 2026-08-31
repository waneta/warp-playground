"""
导出刚体仿真帧数据为 JSON 供 HTML 渲染器使用
用法: python 04_physics/export_rigid_body.py
输出: 04_physics/_rigid_body_frames.json
"""
import json, numpy as np, warp as wp
from pathlib import Path

wp.init()

GRAVITY = wp.vec3(0.0, -9.81, 0.0)
DT = 1.0 / 120.0
RESTITUTION = 0.5
HALF_EXTENTS = 0.25

@wp.kernel
def integrate_rigid_bodies(pos: wp.array(dtype=wp.vec3), ori: wp.array(dtype=wp.quat),
    lin_vel: wp.array(dtype=wp.vec3), ang_vel: wp.array(dtype=wp.vec3),
    gravity: wp.vec3, dt: float, restitution: float, half_ext: float):
    i = wp.tid()
    lin_vel[i] = lin_vel[i] + gravity * dt
    pos[i] = pos[i] + lin_vel[i] * dt
    bottom = pos[i][1] - half_ext
    if bottom < 0.0:
        pos[i] = wp.vec3(pos[i][0], half_ext, pos[i][2])
        if lin_vel[i][1] < 0.0:
            lin_vel[i] = wp.vec3(lin_vel[i][0], -lin_vel[i][1] * restitution, lin_vel[i][2])
        ang_vel[i] = ang_vel[i] * 0.85
    w = ang_vel[i]
    qw, qx, qy, qz = ori[i][3], ori[i][0], ori[i][1], ori[i][2]
    wx, wy, wz = w[0], w[1], w[2]
    dqw = 0.5 * (-wx * qx - wy * qy - wz * qz)
    dqx = 0.5 * ( wx * qw + wz * qy - wy * qz)
    dqy = 0.5 * ( wy * qw - wz * qx + wx * qz)
    dqz = 0.5 * ( wz * qw + wy * qx - wx * qy)
    new_q = wp.quat(qx + dqx * dt, qy + dqy * dt, qz + dqz * dt, qw + dqw * dt)
    ori[i] = wp.normalize(new_q)

device = "cuda" if wp.is_cuda_available() else "cpu"
rng = np.random.default_rng(17)
n = 16
pos_np = np.zeros((n, 3), dtype=np.float32)
pos_np[:, 0] = rng.uniform(-3.0, 3.0, n)
pos_np[:, 1] = rng.uniform(1.0, 6.0, n)
pos_np[:, 2] = rng.uniform(-3.0, 3.0, n)
ori_np = np.zeros((n, 4), dtype=np.float32)
ori_np[:, 3] = 1.0
lin_vel_np = rng.uniform(-1.0, 1.0, (n, 3)).astype(np.float32)
lin_vel_np[:, 1] = 0.0
ang_vel_np = rng.uniform(-3.0, 3.0, (n, 3)).astype(np.float32)

pos = wp.array(pos_np, dtype=wp.vec3, device=device)
ori = wp.array(ori_np, dtype=wp.quat, device=device)
lin_vel = wp.array(lin_vel_np, dtype=wp.vec3, device=device)
ang_vel = wp.array(ang_vel_np, dtype=wp.vec3, device=device)

frames, n_steps, save_every = [], 500, 8
print(f"Simulating {n} boxes × {n_steps} steps…")
for step in range(n_steps):
    wp.launch(integrate_rigid_bodies, dim=n, inputs=[pos, ori, lin_vel, ang_vel, GRAVITY, DT, RESTITUTION, HALF_EXTENTS], device=device)
    if step % save_every == 0:
        frames.append({"pos": pos.numpy().tolist(), "ori": ori.numpy().tolist()})

wp.synchronize()
out = Path(__file__).parent / "_rigid_body_frames.json"
json.dump({"n": n, "half_ext": HALF_EXTENTS, "frames": frames}, open(out, "w"))
print(f"Saved {len(frames)} frames to {out}")
