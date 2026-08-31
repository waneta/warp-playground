"""导出 N 体引力仿真帧数据为 JSON，供 HTML 渲染器使用"""
import json, numpy as np, warp as wp
from pathlib import Path

wp.init()

G, SOFTENING, DT = 0.5, 1.5, 0.002

@wp.kernel
def compute_accel(pos: wp.array(dtype=wp.vec3), mass: wp.array(dtype=float),
                  accel: wp.array(dtype=wp.vec3), G: float, eps2: float, n: int):
    i = wp.tid()
    a = wp.vec3(0.0)
    for j in range(n):
        if j != i:
            r = pos[j] - pos[i]
            dist2 = wp.dot(r, r) + eps2
            a = a + r * (G * mass[j] / wp.pow(dist2, 1.5))
    accel[i] = a

@wp.kernel
def half_kick(vel: wp.array(dtype=wp.vec3), accel: wp.array(dtype=wp.vec3), dt: float):
    i = wp.tid(); vel[i] = vel[i] + accel[i] * (dt * 0.5)

@wp.kernel
def drift(pos: wp.array(dtype=wp.vec3), vel: wp.array(dtype=wp.vec3), dt: float):
    i = wp.tid(); pos[i] = pos[i] + vel[i] * dt

device = "cuda" if wp.is_cuda_available() else "cpu"
rng = np.random.default_rng(7)
n = 64
mass_np = rng.uniform(0.5, 2.0, n).astype(np.float32)
pos_np = rng.uniform(-5.0, 5.0, (n, 3)).astype(np.float32)
vel_np = rng.uniform(-0.5, 0.5, (n, 3)).astype(np.float32)
vcm = np.average(vel_np, axis=0, weights=mass_np)
vel_np -= vcm

pos = wp.array(pos_np, dtype=wp.vec3, device=device)
vel = wp.array(vel_np, dtype=wp.vec3, device=device)
mass = wp.array(mass_np, dtype=float, device=device)
accel = wp.zeros(n, dtype=wp.vec3, device=device)

frames, n_steps, save_every, eps2 = [], 200, 4, SOFTENING**2
print(f"Gravity n={n}, {n_steps} steps…")

wp.launch(compute_accel, dim=n, inputs=[pos, mass, accel, G, eps2, n], device=device)
for step in range(n_steps):
    wp.launch(half_kick, dim=n, inputs=[vel, accel, DT], device=device)
    wp.launch(drift, dim=n, inputs=[pos, vel, DT], device=device)
    wp.launch(compute_accel, dim=n, inputs=[pos, mass, accel, G, eps2, n], device=device)
    wp.launch(half_kick, dim=n, inputs=[vel, accel, DT], device=device)
    if step % save_every == 0:
        frames.append({"pos": pos.numpy().tolist(), "mass": mass_np.tolist()})

wp.synchronize()
out = Path(__file__).parent / "_gravity_frames.json"
json.dump({"n": n, "frames": frames}, open(out, "w"))
print(f"Saved {len(frames)} frames to {out}")
