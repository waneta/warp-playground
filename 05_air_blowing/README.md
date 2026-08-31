# 05_air_blowing — 气嘴吹瓶盖仿真 MVP

> 📊 可视化：[air_blowing_pipeline.html](air_blowing_pipeline.html)

前四章的知识全部串起来，做一个完整的 GPU 物理仿真。

---

## 这是什么

**气嘴吹瓶盖**：高压气嘴喷出气流，吹动瓶盖（刚体）运动。每帧在 GPU 上计算气动力、气动力矩，更新刚体姿态。

核心数据流：

```
气嘴参数  →  采样风速  →  气动力  →  气动力矩  →  刚体积分
(nozzle)   (sample)    (force)    (torque)     (rigid)
```

四个内核逐帧 launch，全在 GPU 上，不跨 PCIe 桥。

---

## 目录结构

```
05_air_blowing/
├── air/
│   └── nozzle.py           # 气嘴参数定义 (NozzleParams)
├── kernels/
│   ├── sample_air.py       # 内核1: 采样空气速度场
│   ├── compute_force.py    # 内核2: 计算气动阻力
│   └── compute_torque.py   # 内核3: 计算气动力矩
├── physics/
│   └── rigid_solver.py     # 内核4: 刚体积分
├── isaac/
│   └── run_air_blowing_isaac.py  # Isaac Sim 桥接（3D 可视化）
└── main.py                 # 独立运行入口
```

---

## 四个内核详解

### 内核 1：`sample_air_velocity` — 采样风速

[完整源码](kernels/sample_air.py)

在每个瓶盖中心位置，计算气嘴喷流的速度向量：

```
轴向：指数衰减   speed_axial = exit_speed × e^(-axial_decay × x)
径向：高斯衰减   gaussian = e^(-r² / 2σ²)
湍流：正弦扰动   turb = amp × sin(freq × t + phase)
```

最终输出一个 `wp.vec3` 速度向量：**轴向主速度 + 径向/旋流扰动**。

```
瓶盖在气流外（轴向距离≤0）→ air_vel = (0,0,0)
瓶盖离轴线太远（径向 > 5×半径）→ air_vel = (0,0,0)
```

### 内核 2：`compute_aero_force` — 气动阻力

[完整源码](kernels/compute_force.py)

经典阻力公式：

```
v_rel = v_air - v_cap                    ← 空气相对瓶盖的速度
F = 0.5 × ρ × Cd × A_eff × |v_rel| × v_rel
```

**关键设计**：有效迎风面积 `A_eff` 随瓶盖朝向动态变化。用 `wp.quat_rotate(ori, local_axis)` 把瓶盖的对称轴转到世界坐标，算它和来流方向的夹角——来流正对瓶盖顶面时面积最大，侧向来流时面积缩小。

### 内核 3：`compute_aero_torque` — 气动力矩

[完整源码](kernels/compute_torque.py)

```
τ = r × F
```

`r` 是压力中心偏移（局部坐标 → 世界坐标），气动力不作用在质心，所以产生力矩让瓶盖旋转。

### 内核 4：`integrate_caps` — 刚体积分

[完整源码](physics/rigid_solver.py)

和 `04_physics/02_rigid_body.py` 一样，加了气动力和力矩：

```
① 线加速度：  a = F/m + gravity
② 位移：      pos += v * dt
③ 角加速度：  α = τ / I（对角惯量，逐分量除）
④ 四元数：    q += 0.5 * ω*q * dt，归一化
⑤ 地面碰撞：  回弹 + 阻尼
```

---

## 可调参数

在 [main.py](main.py) 的 `SimConfig` 和 `NozzleParams` 中：

| 参数 | 默认值 | 作用 |
|------|--------|------|
| `n_caps` | 8 | 瓶盖数量 |
| `steps` | 720 | 仿真步数 |
| `dt` | 1/120 | 时间步长 (s) |
| `exit_speed` | 20.0 | 气嘴出口速度 (m/s) |
| `radius` | 0.02 | 气嘴半径 (m) |
| `drag_coeff` | 1.1 | 阻力系数 |
| `air_density` | 1.225 | 空气密度 (kg/m³) |
| `area_front` | 3.2e-4 | 正面迎风面积 (m²) |
| `pressure_center_local` | (0.01, 0, 0) | 压力中心偏移，控制旋转敏感度 |
| `mass` | 0.018 | 瓶盖质量 (kg) |
| `restitution` | 0.2 | 地面回弹系数 |

调参建议：运动太弱 → 增大 `exit_speed` 或 `area_front`；运动发散 → 减小 `dt` 并增大 `linear_damping`。

---

## 运行

### 独立运行（控制台输出）

```bash
python 05_air_blowing/main.py
```

输出每步的平均位置、速度、受力。

### Isaac Sim 可视化运行

```bash
# 需要 Isaac Sim 环境
/path/to/isaac-sim/python.sh 05_air_blowing/isaac/run_air_blowing_isaac.py
```

桥接模式下，Warp 保留气动力/力矩计算，刚体求解交给 PhysX。3D 可视化包括气流矢量场、受力箭头、粒子示踪。

---

## 从学习到生产

```
01~04 章的基础  →  05_air_blowing (MVP)  →  air-parcel-solver (生产级)
    (10 个小例子)       (4 个内核)           (LBM CFD + 动量粒子法)
```

`05_air_blowing` 就是 `air-parcel-solver` 的简化版：
- 空气模型：简化的解析喷流剖面 → 生产级 LBM CFD 全流场求解
- 刚体：自写 Warp 积分器 → PhysX / Newton
- 瓶盖数：8 个 → 300 个、11 个气嘴、完整产线几何

但核心架构完全一致：**Warp 内核算力/力矩 → 传给刚体求解器**。

---

## 快速上手

```bash
pip install warp-lang numpy
python 05_air_blowing/main.py
```

## 相关文档

- [01_fundamentals/README.md](../01_fundamentals/README.md) — 内核基础
- [02_math/README.md](../02_math/README.md) — 向量/四元数
- [03_simulation/README.md](../03_simulation/README.md) — 仿真循环
- [04_physics/README.md](../04_physics/README.md) — 刚体动力学
- [docs/air_blowing_usage.md](../docs/air_blowing_usage.md) — 完整使用指南
- [Warp快速学习指南](../docs/Warp快速学习指南.md)
