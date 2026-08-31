"""
Isaac Sim 3D 渲染：粒子系统（重力 + 地面碰撞）

用法（Isaac Sim 环境）:
    /path/to/isaac-sim/python.sh 03_simulation/isaac/run_particles_isaac.py

用法（无 Isaac Sim — 控制台模式）:
    python 03_simulation/isaac/run_particles_isaac.py --no-isaac
"""
import argparse, os, sys, time, traceback
import numpy as np
import warp as wp

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# ── 参数 ──────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=200, help="粒子数量")
parser.add_argument("--steps", type=int, default=600)
parser.add_argument("--no-isaac", action="store_true", help="控制台模式（无需 Isaac Sim）")
parser.add_argument("--dt", type=float, default=1/60)
args = parser.parse_args()

DT = args.dt
GRAVITY = wp.vec3(0.0, -9.81, 0.0)
RESTITUTION = 0.6
GROUND_Y = 0.0

# ── Warp 内核 ──────────────────────────────────────────────
@wp.kernel
def step_particles(pos: wp.array(dtype=wp.vec3), vel: wp.array(dtype=wp.vec3),
                   gravity: wp.vec3, dt: float, restitution: float, ground_y: float):
    i = wp.tid()
    vel[i] = vel[i] + gravity * dt
    pos[i] = pos[i] + vel[i] * dt
    if pos[i][1] < ground_y:
        pos[i] = wp.vec3(pos[i][0], ground_y, pos[i][2])
        vel[i] = wp.vec3(vel[i][0], -vel[i][1] * restitution, vel[i][2])


def run_standalone(n: int, steps: int):
    """纯 Warp + 控制台输出（无 Isaac Sim）。"""
    device = "cuda" if wp.is_cuda_available() else "cpu"
    print(f"独立模式 — 设备: {device}, {n} 粒子, {steps} 步")

    rng = np.random.default_rng(42)
    pos_np = np.zeros((n, 3), dtype=np.float32)
    pos_np[:, 0] = rng.uniform(-5, 5, n)
    pos_np[:, 1] = rng.uniform(1, 5, n)
    pos_np[:, 2] = rng.uniform(-5, 5, n)
    vel_np = np.zeros((n, 3), dtype=np.float32)
    vel_np[:, 0] = rng.uniform(-2, 2, n)
    vel_np[:, 1] = rng.uniform(0, 4, n)
    vel_np[:, 2] = rng.uniform(-2, 2, n)

    pos = wp.array(pos_np, dtype=wp.vec3, device=device)
    vel = wp.array(vel_np, dtype=wp.vec3, device=device)

    t0 = time.perf_counter()
    for step in range(steps):
        wp.launch(step_particles, dim=n, inputs=[pos, vel, GRAVITY, DT, RESTITUTION, GROUND_Y], device=device)
        if step % 60 == 0:
            p = pos.numpy()
            print(f"  步 {step:4d}  avg_y={p[:,1].mean():.3f}")
    wp.synchronize()
    elapsed = time.perf_counter() - t0
    final = pos.numpy()
    print(f"  完成! {elapsed:.2f}s  地面以下: {np.sum(final[:,1]<-1e-4)}  平均高度: {final[:,1].mean():.3f}")


def run_with_isaac(n: int, steps: int):
    """Isaac Sim 3D 渲染模式。"""
    try:
        from isaac_bridge import (create_ground_plane, create_spheres,
                                  read_rigid_body_states, apply_forces_to_bodies)
        from pxr import Usd, UsdGeom, Gf
        import omni
    except ImportError:
        print("⚠  Isaac Sim 不可用，回退到控制台模式。")
        run_standalone(n, steps)
        return

    device = "cuda" if wp.is_cuda_available() else "cpu"
    print(f"Isaac Sim 模式 — 设备: {device}, {n} 粒子, {steps} 步")

    # ── 获取 Stage ──
    ctx = omni.usd.get_context()
    stage = ctx.get_stage()

    # ── 创建场景 ──
    create_ground_plane(stage)

    rng = np.random.default_rng(42)
    radii = np.full(n, 0.1, dtype=np.float32)
    sphere_paths = create_spheres(stage, n, radii.tolist())

    # 设置初始位姿
    for i, p in enumerate(sphere_paths):
        prim = stage.GetPrimAtPath(p)
        if prim.IsValid():
            x = float(rng.uniform(-5, 5))
            y = float(rng.uniform(1, 5))
            z = float(rng.uniform(-5, 5))
            UsdGeom.XformCommonAPI(prim).SetTranslate((x, y, z))

    # ── Warp 数组：力/力矩（此例只用力，无力矩） ──
    force = wp.zeros(n, dtype=wp.vec3, device=device)
    torque = wp.zeros(n, dtype=wp.vec3, device=device)

    print("仿真运行中… 关闭窗口或 Ctrl+C 停止。")

    for step in range(steps):
        # 1. 从 PhysX 读取当前状态
        pos_np, ori_np, lv_np, av_np = read_rigid_body_states(stage, sphere_paths)

        # 2. 上传到 Warp
        pos = wp.array(pos_np, dtype=wp.vec3, device=device)
        vel = wp.array(lv_np, dtype=wp.vec3, device=device)

        # 3. Warp 内核更新
        wp.launch(step_particles, dim=n, inputs=[pos, vel, GRAVITY, DT, RESTITUTION, GROUND_Y], device=device)

        # 4. 施加力（Warp 算的速度变化量转成力）
        new_vel = vel.numpy()
        force_np = (new_vel - lv_np) / DT * 0.018  # F = m*a, m=0.018kg
        torque_np = np.zeros_like(force_np)

        # 5. 写回 PhysX
        apply_forces_to_bodies(stage, sphere_paths, force_np, torque_np)

        # 6. 步进 PhysX
        ctx.step(render=True)

        if step % 120 == 0:
            print(f"  步 {step:4d}/{steps}")

    print("仿真完成。")


# ── 入口 ──────────────────────────────────────────────────
if __name__ == "__main__":
    if args.no_isaac:
        run_standalone(args.n, args.steps)
    else:
        try:
            run_with_isaac(args.n, args.steps)
        except Exception:
            print("Isaac Sim 启动失败，回退控制台模式:")
            traceback.print_exc()
            run_standalone(args.n, args.steps)
