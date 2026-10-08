"""
01 – 带重力的粒子系统
==================================
一个简单的粒子模拟：给粒子随机初始位置和速度，
然后在恒定重力加速度下，用简单的欧拉步进向前积分。

涵盖的概念：
  - 用 wp.array 存储模拟状态：位置和速度
  - 时间步进循环：每一帧调用一次 wp.launch
  - 在内核中做基础的半隐式欧拉积分
  - 地面碰撞反弹：恢复系数 restitution
"""

import numpy as np
import warp as wp

wp.init()

GRAVITY = wp.vec3(0.0, -9.81, 0.0)  # 重力加速度，沿 y 轴向下
DT = 1.0 / 60.0                     # 60 Hz 时间步长
RESTITUTION = 0.6                    # 反弹恢复系数，越小能量损失越多
GROUND_Y = 0.0                       # 地面高度


@wp.kernel
def step_particles(
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    gravity: wp.vec3,
    dt: float,
    restitution: float,
    ground_y: float,
):
    i = wp.tid()  # 当前线程编号，每个线程更新一个粒子

    # 欧拉速度更新：v = v + a * dt
    vel[i] = vel[i] + gravity * dt

    # 位置更新：x = x + v * dt
    pos[i] = pos[i] + vel[i] * dt

    # 地面碰撞：如果低于地面，则拉回地面，并反转 y 方向速度
    if pos[i][1] < ground_y:
        pos[i] = wp.vec3(pos[i][0], ground_y, pos[i][2])
        vel[i] = wp.vec3(vel[i][0], -vel[i][1] * restitution, vel[i][2])


def main():
    # 优先使用 CUDA，不可用时回退到 CPU
    device = "cuda" if wp.is_cuda_available() else "cpu"
    print(f"Running on device: {device}\n")

    # 固定随机种子，保证每次运行生成相同的随机粒子
    rng = np.random.default_rng(42)
    n = 1000

    # 在 10x10 区域内生成粒子，高度为地面上方 1 到 5 米
    pos_np = np.zeros((n, 3), dtype=np.float32)
    pos_np[:, 0] = rng.uniform(-5.0, 5.0, n)   # x
    pos_np[:, 1] = rng.uniform(1.0,  5.0, n)   # y，高度
    pos_np[:, 2] = rng.uniform(-5.0, 5.0, n)   # z

    # 随机初始速度：水平随机，竖直方向初速度向上
    vel_np = np.zeros((n, 3), dtype=np.float32)
    vel_np[:, 0] = rng.uniform(-2.0, 2.0, n)
    vel_np[:, 1] = rng.uniform( 0.0, 4.0, n)
    vel_np[:, 2] = rng.uniform(-2.0, 2.0, n)

    # 将 NumPy 数组拷贝为 Warp 设备数组
    pos = wp.array(pos_np, dtype=wp.vec3, device=device)
    vel = wp.array(vel_np, dtype=wp.vec3, device=device)

    n_steps = 300  # 60 Hz 下约 5 秒

    print(f"Simulating {n} particles for {n_steps} steps …")
    for _ in range(n_steps):
        wp.launch(
            step_particles,
            dim=n,
            inputs=[pos, vel, GRAVITY, DT, RESTITUTION, GROUND_Y],
            device=device,
        )

    # 将结果拷回 CPU，方便用 NumPy 分析
    final_pos = pos.numpy()
    final_vel = vel.numpy()

    # 所有粒子都应位于地面及以上
    below_ground = np.sum(final_pos[:, 1] < -1e-4)
    print(f"Particles below ground: {below_ground}  (expected 0)")
    assert below_ground == 0, "Some particles fell through the floor!"

    # 输出最终平均高度和最大速度
    avg_height = np.mean(final_pos[:, 1])
    print(f"Average final height:   {avg_height:.3f} m")
    print(f"Max speed:              {np.max(np.linalg.norm(final_vel, axis=1)):.2f} m/s")
    print("\n✓ Simulation complete.")


if __name__ == "__main__":
    main()
