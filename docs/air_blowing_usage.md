# 气嘴吹瓶盖仿真使用说明

本文档说明如何运行和扩展在 `05_air_blowing/` 中实现的空气吹瓶盖 MVP 仿真。

## 1. 包含内容

已实现流程：

1. 气嘴参数化
2. 在 GPU 上采样空气速度（Warp Kernel）
3. 气动力计算（阻力 + 与姿态相关的受风面积）
4. 气动力矩计算
5. 带重力与地面碰撞的刚体积分

这是一个基于 Warp 的 MVP，实现了目标架构的核心链路，并可在后续平滑对接 Isaac Sim / PhysX。

## 2. 目录结构

```text
05_air_blowing/
├── air/
│   ├── __init__.py
│   └── nozzle.py
├── kernels/
│   ├── __init__.py
│   ├── sample_air.py
│   ├── compute_force.py
│   └── compute_torque.py
├── physics/
│   ├── __init__.py
│   └── rigid_solver.py
└── main.py
```

## 3. 快速开始

在仓库根目录运行：

```bash
pip install -r requirements.txt
python 05_air_blowing/main.py
```

程序会在起始、中间、结束阶段输出日志，包含：

- 瓶盖平均位置
- 平均速度
- 平均气动力大小

## 4. MVP 物理模型

### 4.1 空气模型

气嘴风速采用喷流剖面：

- 轴向指数衰减
- 径向高斯衰减

Kernel 会基于每个瓶盖中心位置计算其局部空气速度向量。

### 4.2 力模型

相对速度：

v_rel = v_air - v_cap

阻力形式：

F = 0.5 * rho * Cd * A_eff * |v_rel| * v_rel

其中 A_eff 会随瓶盖姿态与来流方向的夹角变化。

### 4.3 力矩模型

由压力中心偏移产生的力矩：

tau = r x F

其中 r 为旋转到世界坐标后的局部压力中心偏移向量。

### 4.4 刚体更新

刚体求解器包含：

- 由力和重力产生的线加速度
- 由力矩和对角惯量产生的角加速度
- 基于四元数的姿态积分
- 地面碰撞与回弹阻尼

## 5. 关键可调参数

可在 `05_air_blowing/main.py` 中调参：

- `n_caps`：瓶盖数量
- `steps`, `dt`：仿真时长与时间步长
- `exit_speed`, `radius`, `axial_decay`, `radial_sigma`：气嘴行为
- `drag_coeff`, `air_density`, `area_front`, `area_side_ratio`：气动力行为
- `pressure_center_local`：力矩敏感度
- `mass`, `inertia_diag`：刚体动力学参数

## 6. 如何映射到 Isaac Sim / PhysX

当前状态：

- Air Solver：已通过 Warp Kernels 实现
- Force/Torque Solver：已通过 Warp Kernels 实现
- Rigid Integration：当前为本地 Warp 刚体积分器（MVP）

下一步集成方式：

1. 保留 `sample_air_velocity`、`compute_aero_force`、`compute_aero_torque`。
2. 用 Isaac Sim 中的 PhysX 刚体替换本地 `integrate_caps`。
3. 每帧将每个刚体的 force/torque 传给 PhysX。
4. 回读刚体位姿并更新 USD 场景。

这样可以保持最终目标架构，同时提前验证空气力模型质量。

## 7. 常见扩展任务

1. 增加多个气嘴并叠加气流。
2. 增加斜向来流下的升力近似。
3. 用网格采样点替代“瓶盖中心点”做压力积分。
4. 在 PhysX 阶段加入瓶盖间碰撞。
5. 加入气嘴参数优化搜索循环。

## 8. 故障排查

- 若没有可用 GPU，Warp 会自动回退到 CPU。
- 若运动过弱，增大 `exit_speed` 或 `area_front`。
- 若运动发散，减小 `dt` 并增大阻尼。
- 若瓶盖不旋转，增大 `pressure_center_local` 偏移。

## 9. Isaac Sim 运行

如果你要在 Isaac Sim 中运行并可视化该仿真，请使用桥接脚本：

- 脚本：`05_air_blowing/isaac/run_air_blowing_isaac.py`
- 指南：`docs/isaac_air_blowing_guide.md`

推荐命令（喷管高度 0.05m，圆柱沿喷流方向带状生成并下落穿过喷流核心）：

```bash
/path/to/isaac-sim/python.sh 05_air_blowing/isaac/run_air_blowing_isaac.py --infinite --spawn-every 20 --max-caps 300 --nozzle-height 0.05 --spawn-drop-height 0.20 --spawn-axial-min 0.05 --spawn-axial-max 0.35 --spawn-radial-jitter 0.006 --disturbance-amp 0.25 --disturbance-freq 20
```

受力观察增强（放大受力箭头并提高颜色上限）：

```bash
/path/to/isaac-sim/python.sh 05_air_blowing/isaac/run_air_blowing_isaac.py --infinite --spawn-every 20 --max-caps 300 --nozzle-height 0.05 --spawn-drop-height 0.20 --spawn-axial-min 0.05 --spawn-axial-max 0.35 --spawn-radial-jitter 0.006 --disturbance-amp 0.25 --disturbance-freq 20 --force-vis-scale 80 --force-vis-max 0.30
```

该桥接方案会保留 Warp 空气力和力矩计算，并将刚体求解交给 PhysX。