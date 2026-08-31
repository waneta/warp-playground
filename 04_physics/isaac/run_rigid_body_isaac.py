"""
Isaac Sim 3D 渲染：刚体动力学（重力 + 地面碰撞 + 四元数姿态）

用法（Isaac Sim 环境）:
    /path/to/isaac-sim/python.sh 04_physics/isaac/run_rigid_body_isaac.py

用法（无 Isaac Sim — 控制台模式）:
    python 04_physics/isaac/run_rigid_body_isaac.py --no-isaac


    /home/datamesh/ov_space/isaac-sim-standalone-6.0.1-linux-x86_64/python.sh 04_physics/isaac/run_rigid_body_isaac.py
"""
import argparse, os, sys, time, traceback
import numpy as np
import warp as wp

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=16, help="方块数量")
parser.add_argument("--steps", type=int, default=500)
parser.add_argument("--no-isaac", action="store_true")
args = parser.parse_args()

GRAVITY = wp.vec3(0.0, -9.81, 0.0)
DT = 1.0 / 120.0
RESTITUTION = 0.5
HALF_EXT = 0.25


@wp.kernel
def integrate(pos: wp.array(dtype=wp.vec3), ori: wp.array(dtype=wp.quat),
              lv: wp.array(dtype=wp.vec3), av: wp.array(dtype=wp.vec3),
              gravity: wp.vec3, dt: float, restitution: float, half_ext: float):
    i = wp.tid()
    lv[i] = lv[i] + gravity * dt
    pos[i] = pos[i] + lv[i] * dt
    bottom = pos[i][1] - half_ext
    if bottom < 0.0:
        pos[i] = wp.vec3(pos[i][0], half_ext, pos[i][2])
        if lv[i][1] < 0.0:
            lv[i] = wp.vec3(lv[i][0], -lv[i][1] * restitution, lv[i][2])
        av[i] = av[i] * 0.85

    w = av[i]
    qw, qx, qy, qz = ori[i][3], ori[i][0], ori[i][1], ori[i][2]
    wx, wy, wz = w[0], w[1], w[2]
    dqw = 0.5 * (-wx*qx - wy*qy - wz*qz)
    dqx = 0.5 * ( wx*qw + wz*qy - wy*qz)
    dqy = 0.5 * ( wy*qw - wz*qx + wx*qz)
    dqz = 0.5 * ( wz*qw + wy*qx - wx*qy)
    new_q = wp.quat(qx + dqx*dt, qy + dqy*dt, qz + dqz*dt, qw + dqw*dt)
    ori[i] = wp.normalize(new_q)


def run_standalone(n: int, steps: int):
    device = "cuda" if wp.is_cuda_available() else "cpu"
    print(f"独立模式 — 设备: {device}, {n} 方块, {steps} 步")

    rng = np.random.default_rng(17)
    pos_np = np.zeros((n, 3), dtype=np.float32)
    pos_np[:, 0] = rng.uniform(-3, 3, n)
    pos_np[:, 1] = rng.uniform(1, 6, n)
    pos_np[:, 2] = rng.uniform(-3, 3, n)
    ori_np = np.zeros((n, 4), dtype=np.float32); ori_np[:, 3] = 1.0
    lv_np = rng.uniform(-1, 1, (n, 3)).astype(np.float32); lv_np[:, 1] = 0
    av_np = rng.uniform(-3, 3, (n, 3)).astype(np.float32)

    pos = wp.array(pos_np, dtype=wp.vec3, device=device)
    ori = wp.array(ori_np, dtype=wp.quat, device=device)
    lv = wp.array(lv_np, dtype=wp.vec3, device=device)
    av = wp.array(av_np, dtype=wp.vec3, device=device)

    t0 = time.perf_counter()
    for step in range(steps):
        wp.launch(integrate, dim=n, inputs=[pos, ori, lv, av, GRAVITY, DT, RESTITUTION, HALF_EXT], device=device)
        if step % 100 == 0:
            p = pos.numpy()
            print(f"  步 {step:4d}  avg_y={p[:,1].mean():.3f}")
    wp.synchronize()
    elapsed = time.perf_counter() - t0
    final = pos.numpy()
    print(f"  完成! {elapsed:.2f}s  穿地: {np.sum(final[:,1]<-1e-3)}  平均高度: {final[:,1].mean():.3f}")


def run_with_isaac(n: int, steps: int):
    try:
        from isaac_bridge import create_ground_plane, create_boxes
        from pxr import Usd, UsdGeom, Gf
        import omni
    except ImportError as e:
        print(f"⚠  Isaac Sim 模块不可用: {e}")
        print("   提示: conda deactivate && " + sys.argv[0])
        run_standalone(n, steps)
        return

    device = "cuda" if wp.is_cuda_available() else "cpu"
    print(f"Isaac Sim 模式 — 设备: {device}, {n} 方块, {steps} 步")

    ctx = omni.usd.get_context()
    stage = ctx.get_stage()
    create_ground_plane(stage)
    box_paths = create_boxes(stage, n, HALF_EXT)

    rng = np.random.default_rng(17)
    for i, p in enumerate(box_paths):
        prim = stage.GetPrimAtPath(p)
        if prim.IsValid():
            x = float(rng.uniform(-3, 3))
            y = float(rng.uniform(1, 6))
            z = float(rng.uniform(-3, 3))
            UsdGeom.XformCommonAPI(prim).SetTranslate((x, y, z))

    # Warp 数组
    pos_wp = wp.zeros(n, dtype=wp.vec3, device=device)
    ori_wp = wp.zeros(n, dtype=wp.quat, device=device)
    lv_wp = wp.zeros(n, dtype=wp.vec3, device=device)
    av_wp = wp.zeros(n, dtype=wp.vec3, device=device)

    for step in range(steps):
        # 读 PhysX 状态
        from isaac_bridge import read_rigid_body_states
        pos_np, ori_np, lv_np, av_np = read_rigid_body_states(stage, box_paths)

        # 上传 + Warp 内核
        pos_wp = wp.array(pos_np, dtype=wp.vec3, device=device)
        ori_wp = wp.array(ori_np, dtype=wp.quat, device=device)
        lv_wp = wp.array(lv_np, dtype=wp.vec3, device=device)
        av_wp = wp.array(av_np, dtype=wp.vec3, device=device)

        wp.launch(integrate, dim=n, inputs=[pos_wp, ori_wp, lv_wp, av_wp, GRAVITY, DT, RESTITUTION, HALF_EXT], device=device)

        # 更新 USD prims
        new_pos = pos_wp.numpy()
        new_ori = ori_wp.numpy()
        for i, p in enumerate(box_paths):
            prim = stage.GetPrimAtPath(p)
            if prim.IsValid():
                xf = UsdGeom.XformCommonAPI(prim)
                xf.SetTranslate(tuple(float(v) for v in new_pos[i]))
                # ori 是 xyzw, USD 用 xyzw
                xf.SetRotate(tuple(float(v) for v in new_ori[i][:3]), new_ori[i][3])

        ctx.step(render=True)
        if step % 100 == 0:
            print(f"  步 {step:4d}/{steps}")

    print("仿真完成。")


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
