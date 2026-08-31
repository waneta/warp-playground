# Isaac Sim 运行指南：气嘴吹瓶盖

本文档说明如何在 Isaac Sim 中运行本仓库的空气吹瓶盖仿真桥接脚本。

对应脚本：`05_air_blowing/isaac/run_air_blowing_isaac.py`

该脚本现已支持：

1. 气嘴持续吹气（每帧施加空气力和力矩）
2. 在气嘴上方持续生成圆柱体并自然下落
2.1 生成位置沿喷流方向带状分布，确保圆柱穿过气流核心
3. 气流可视化（调试线段场）
4. 粒子小球气流示踪（默认开启）
5. 可见喷管实体（2cm 半径，5cm 长度）
6. 气流颜色按速度映射（蓝 -> 青 -> 黄 -> 红）

当前默认喷嘴设定：

- 喷口半径：`0.02 m`（2 cm）
- 管长：`0.05 m`（5 cm）
- 扰动：时间相关湍动 + 横向扰动

## 1. 运行前准备

1. 已安装 Isaac Sim（建议 2023.1+）。
2. 显卡驱动和 CUDA 环境正常。
3. 已拉取当前仓库代码。

注意：必须使用 Isaac Sim 自带的 Python 环境运行，不要用系统 Python。

## 2. 安装依赖（在 Isaac Python 环境）

进入 Isaac Sim 安装目录后执行：

```bash
./python.sh -m pip install warp-lang numpy
```

如果你的安装目录不是当前路径，请替换为绝对路径：

```bash
/path/to/isaac-sim/python.sh -m pip install warp-lang numpy
```

## 3. 启动仿真

在仓库根目录执行：

```bash
/path/to/isaac-sim/python.sh 05_air_blowing/isaac/run_air_blowing_isaac.py
```

默认行为是持续运行并保持窗口打开（不会自动关闭）。

推荐命令（持续吹气 + 持续掉落 + 气流可视化）：

```bash
/path/to/isaac-sim/python.sh 05_air_blowing/isaac/run_air_blowing_isaac.py --infinite --spawn-every 20 --max-caps 300 --nozzle-height 0.05 --spawn-drop-height 0.20 --spawn-axial-min 0.05 --spawn-axial-max 0.35 --spawn-radial-jitter 0.006
```

推荐命令（2cm 半径 + 5cm 管长 + 明显扰动 + 粒子示踪）：

```bash
/path/to/isaac-sim/python.sh 05_air_blowing/isaac/run_air_blowing_isaac.py --infinite --spawn-every 20 --max-caps 300 --nozzle-height 0.05 --spawn-drop-height 0.20 --spawn-axial-min 0.05 --spawn-axial-max 0.35 --spawn-radial-jitter 0.006 --disturbance-amp 0.25 --disturbance-freq 20
```

推荐命令（包含喷管实体 + 速度着色气流）：

```bash
/path/to/isaac-sim/python.sh 05_air_blowing/isaac/run_air_blowing_isaac.py --infinite --spawn-every 20 --max-caps 300 --nozzle-height 0.05 --spawn-drop-height 0.20 --spawn-axial-min 0.05 --spawn-axial-max 0.35 --spawn-radial-jitter 0.006 --disturbance-amp 0.25 --disturbance-freq 20
```

默认已开启：

- 喷管实体可视化
- 线段气流速度着色
- 圆柱受力矢量箭头（每个圆柱一根箭头）
- 粒子示踪

强制无限运行（直到你手动关闭窗口）：

```bash
/path/to/isaac-sim/python.sh 05_air_blowing/isaac/run_air_blowing_isaac.py --infinite --spawn-every 20 --max-caps 300 --nozzle-height 0.05 --spawn-drop-height 0.20 --spawn-axial-min 0.05 --spawn-axial-max 0.35 --spawn-radial-jitter 0.006
```

快速验证（先跑 2000 步）：

```bash
/path/to/isaac-sim/python.sh 05_air_blowing/isaac/run_air_blowing_isaac.py --steps 2000
```

为了避免仿真结束后窗口立即关闭，可增加停留帧数：

```bash
/path/to/isaac-sim/python.sh 05_air_blowing/isaac/run_air_blowing_isaac.py --steps 2000 --hold-frames 1200
```

如果你希望按步数结束并自动退出：

```bash
/path/to/isaac-sim/python.sh 05_air_blowing/isaac/run_air_blowing_isaac.py --steps 3000 --close-when-done
```

## 3.1 连续掉落与气流可视化

连续掉落频率和总数量：

```bash
/path/to/isaac-sim/python.sh 05_air_blowing/isaac/run_air_blowing_isaac.py --spawn-every 20 --max-caps 300 --nozzle-height 0.05 --spawn-drop-height 0.20 --spawn-axial-min 0.05 --spawn-axial-max 0.35 --spawn-radial-jitter 0.006
```

关闭气流可视化（只看物体运动）：

```bash
/path/to/isaac-sim/python.sh 05_air_blowing/isaac/run_air_blowing_isaac.py --no-vis
```

关闭受力箭头（保留气流线段和粒子）：

```bash
/path/to/isaac-sim/python.sh 05_air_blowing/isaac/run_air_blowing_isaac.py --no-force-vis
```

放大受力箭头长度并提高颜色上限（更适合高风速）：

```bash
/path/to/isaac-sim/python.sh 05_air_blowing/isaac/run_air_blowing_isaac.py --force-vis-scale 80 --force-vis-max 0.30
```

关闭粒子示踪（仅保留线段可视化）：

```bash
/path/to/isaac-sim/python.sh 05_air_blowing/isaac/run_air_blowing_isaac.py --no-air-particles
```

如果你想离线快速跑（不按实时速度）：

```bash
/path/to/isaac-sim/python.sh 05_air_blowing/isaac/run_air_blowing_isaac.py --fast --steps 5000 --close-when-done
```

脚本会自动完成：

1. 创建地面。
2. 创建多个圆柱刚体（作为瓶盖代理）。
3. 每帧读取 PhysX 刚体状态。
4. 调用 Warp kernels 计算空气力和力矩。
5. 将 force/torque 回写到 PhysX。

## 4. 你会看到什么

1. GUI 中出现一组圆柱刚体。
2. 刚体受气流影响产生移动和旋转。
3. 终端会输出关键步骤日志（step 0/中间/末尾）：
- 平均位置
- 平均速度
- 平均受力

## 5. 主要调参位置

文件：`05_air_blowing/isaac/run_air_blowing_isaac.py`

可优先调整：

- `IsaacBridgeConfig.n_caps`：瓶盖数量
- `IsaacBridgeConfig.physics_dt`：物理步长
- `IsaacBridgeConfig.max_steps`：最大仿真步数
- `NOZZLE.exit_speed`：出口风速
- `--nozzle-height`：喷管高度（你当前目标可设为 `0.05`）
- `NOZZLE.radius`：喷嘴半径
- `NOZZLE.axial_decay`：轴向衰减
- `NOZZLE.radial_sigma`：径向扩散
- `--spawn-drop-height`、`--spawn-axial-min`、`--spawn-axial-max`、`--spawn-radial-jitter`：控制圆柱沿喷流方向的穿流生成带
- `--force-vis-scale`、`--force-vis-max`：控制受力箭头长度和颜色映射范围
- `drag_coeff`、`air_density`、`area_front`：受力强度
- `pressure_center_local`：旋转敏感度

## 6. 版本差异说明（重要）

不同 Isaac Sim 版本在四元数顺序上可能不同。

配置项：

- `IsaacBridgeConfig.isaac_quat_is_wxyz = True`：输入四元数按 `(w, x, y, z)` 读取，再转为 Warp 需要的 `(x, y, z, w)`。
- 如果你确认当前 Isaac 返回的是 `(x, y, z, w)`，改成 `False`。

如果你看到姿态明显异常（比如无规律抖动、旋转方向错乱），优先检查这个参数。

## 7. 常见问题

1. 报错 `No module named omni` 或 `No module named isaacsim`
- 原因：不是 Isaac 自带 Python。
- 解决：用 `python.sh` 启动脚本。

1.1 报错 `No module named 'omni.isaac.core'`
- 原因：Isaac Sim 6.x 使用 `isaacsim.core.api` 命名空间，旧教程常写 `omni.isaac.core`。
- 解决：当前桥接脚本已内置两套导入路径自动兼容，更新后直接重跑即可。

2. 物体几乎不动
- 增大 `NOZZLE.exit_speed`。
- 增大 `area_front`。
- 减小 `physics_dt`。

3. 运动发散或抖动
- 减小 `exit_speed`。
- 减小 `physics_dt`（例如改为 `1.0/240.0`）。
- 检查四元数顺序配置 `isaac_quat_is_wxyz`。

4. 只看到地面没有瓶盖
- 检查脚本是否完整执行到 scene 创建。
- 确认显卡驱动正常，Isaac GUI 无渲染报错。

## 8. 与当前 MVP 的关系

这个桥接脚本保留了你现有 Warp 气动力链路：

- `sample_air_velocity`
- `compute_aero_force`
- `compute_aero_torque`

只把本地积分器替换为 Isaac Sim 的 PhysX 刚体求解。

因此它是从 MVP 过渡到完整 Isaac 方案的直接路径。
