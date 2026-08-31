# GPU 与仿真：深入理解

本文件整理了 warp-playground 学习过程中涉及的 GPU 底层概念，从寄存器到物理引擎架构。

---

## 一、CPU vs GPU：为什么 GPU 能几万个线程同时跑

### 1.1 核心差异：芯片面积是固定的

同一块硅片上，CPU 和 GPU 把晶体管花在了完全不同的地方：

```
CPU 核心（1 个）:
┌────────────────────────────────────┐
│ 分支预测 │ 乱序执行 │ 大缓存(32MB) │  ← 配套设施占 80% 面积
│         └── ALU（真正干活的）───── │  ← 只占一小块
└────────────────────────────────────┘

GPU SM（1 个，含 128 个 CUDA 核心）:
┌────────────────────────────────────┐
│ ALU│ALU│ALU│ALU│... ×128          │  ← 全是 ALU
│      小缓存(128KB) │ 共享内存(48KB) │  ← 配套设施极简
└────────────────────────────────────┘
```

**CPU 把面积花在"让单个任务更快"**——分支预测猜代码走 if 还是 else，乱序执行可以不按顺序提前算，大缓存把常用数据放身边减少等待。

**GPU 把面积花在"让更多任务同时跑"**——扔掉分支预测、乱序执行、大缓存，省下来的面积全堆 ALU。一个 CPU 核心的面积能塞 128 个 GPU 核心。

### 1.2 形象类比

```
CPU 厂房（32 个博士工程师）:
┌─────────────────────────┐
│ 博士工位：                │
│ ├── 书架（随时查资料）     │
│ ├── 三台显示器（看全局）    │
│ ├── 电话（随时接活切换）    │
│ └── 一张桌子（干活）       │
│                          │
│ 只能放 32 个工位           │
└─────────────────────────┘

GPU 厂房（16384 个小学生）:
┌─────────────────────────┐
│ 长条桌挤满人：            │
│ 🧑‍💼🧑‍💼🧑‍💼🧑‍💼🧑‍💼🧑‍💼🧑‍💼🧑‍💼  │
│ 没有书架 没有电话 没有显示器 │
│ 每人只有一张小桌板         │
│ 只会做加减乘除             │
│ 但 16384 人同时做          │
└─────────────────────────┘
```

CPU = 法拉利（快、聪明、设施齐备，但贵，只能造几辆）
GPU = 摩托车队（简单便宜，能造几万辆，同时送外卖）

### 1.3 在你的仿真代码里

```python
@wp.kernel
def compute_aero_force(...):
    i = wp.tid()
    v_rel = air_vel[i] - cap_vel[i]
    speed = wp.length(v_rel)
    ...
    force_out[i] = v_rel * factor
```

```
CPU 做 8 个瓶盖：1 个博士，8 步，每人排队做
GPU 做 8 个瓶盖：8 个工人，1 步，同时做

CPU 做 10 万个瓶盖：32 个博士 ÷ 3125 轮
GPU 做 10 万个瓶盖：16384 个工人 ÷ 6 轮
```

### 1.4 GPU 工人的代价：分支发散

GPU 工人被编成 32 人一组（warp），共享一个"组长"（指令指针）：

```python
if v < 0.0:
    category[i] = 0       # 3 个工人走 A
elif v <= 1.0:
    category[i] = 1       # 10 个工人走 B
else:
    category[i] = 2       # 19 个工人走 C
```

组长喊："走 A 的举手！"→ 3 人动，29 人干等
组长喊："走 B 的举手！"→ 10 人动，22 人干等
组长喊："走 C 的举手！"→ 19 人动，13 人干等

三条命令三圈才完成。这就是 warp divergence——GPU 工人太多但脑子简单，遇到 if/else 只能全部人轮流试每条路。

---

## 二、GPU 存储层级

### 2.1 三级存储

```
⚡ 寄存器 ≈ 脑子里想的数字（0 延迟）
   ~255 个/线程，每个 32-bit
   wp.vec3 = 3 个寄存器

📋 共享内存 ≈ 桌上一沓便签（~30 时钟周期）
   同 warp 内共享

📦 显存 ≈ 文件柜（~600 时钟周期）
   24 GB，wp.array 分配在这里
```

### 2.2 内核执行时

```python
# wp.array 在显存（文件柜）
a = wp.array(data, dtype=float, device="cuda")

# 内核执行：
@wp.kernel
def kernel(a, b, c):
    x = a[i]      # 从显存读到寄存器（开文件柜拿文件）
    y = b[i]      # 同上
    z = x * y     # 寄存器里算（脑子里想，瞬间完成）
    c[i] = z      # 写回显存（放回文件柜）
```

`a[i]` 和 `b[i]` 从显存加载到寄存器——这步慢（~600 时钟周期）。`x*y` 在寄存器里算——这步极快。`c[i] = z` 写回显存——这步慢。

### 2.3 寄存器溢出

每线程最多 ~255 个寄存器。超过的变量**自动溢到显存**——编译器处理，不会报错，但会变慢。Warp 的"一个线程一个元素"模式天然寄存器友好，仿真里很少溢出。

---

## 三、CPU ↔ GPU 数据传输（PCIe 桥）

### 3.1 物理模型

```
🖥 CPU 岛（内存 64GB）     ═══PCIe≈32GB/s═══     🎮 GPU 岛（显存 24GB）
```

数据在两个岛之间来回要过桥。过桥耗时远超 GPU 内部计算。

### 3.2 在你的代码里

```python
# 初始化：过桥 2 次
data = wp.array(np_array, device="cuda")    # CPU → GPU
result = data.numpy()                        # GPU → CPU

# 仿真循环：不过桥（这是关键！）
for step in range(720):
    wp.launch(kernel, ...)    # 全在 GPU 显存上
# ↑ 720 次 launch，0 次过桥
```

### 3.3 三条铁律

1. **减少来回次数**：一次传上去，全在 GPU 算，最后取回
2. **计算量不够别用 GPU**：8 个元素传输成本 > 计算收益
3. **内核间不跨桥**：多内核串联全在 GPU 上

---

## 四、张量视图：物理引擎的数组接口

### 4.1 什么是张量视图

把物理引擎内部状态（位置、速度、力）暴露成数组，一次读写所有刚体：

```python
# 传统方式（逐个调 API）
for body in bodies:
    pos = body.get_position()    # 100 次函数调用

# 张量视图（批量操作）
pos = view.get_body_transforms() # 1 次操作 → (100, 7) 数组
view.apply_body_wrenches(forces, torques)  # 1 次施加所有力
```

### 4.2 CPU vs GPU 张量视图的关键区别

```python
# CPU 张量视图（PhysX）
view = create_simulation_view("warp")       # device_ordinal=-1
pos = view.get_body_transforms()             # 数据在 CPU 内存
pos_wp = wp.array(pos.numpy(), device="cuda")  # 跨 PCIe 上传

# GPU 张量视图（Newton）
view = create_simulation_view("warp", device_ordinal=0)  # GPU
pos = view.get_body_transforms()             # 数据在 GPU 显存
pos_wp = wp.from_tensor(pos)                 # 零拷贝！
```

同样叫 `get_body_transforms()`，区别只是数据住在哪。

### 4.3 Isaac Sim 6.0 的实际架构

```
device_ordinal = -1 → CpuSimulationView (PhysX)
device_ordinal >= 0 → GpuSimulationView (Newton)
                       ↑ 类定义在 newton::tensors 命名空间
```

PhysX **没有** GPU 张量视图。GPU 路径就是 Newton。这不是"PhysX 还不支持"——而是 Isaac Sim 6.0 的架构设计就是 PhysX=CPU、Newton=GPU。

---

## 五、PhysX vs Newton：物理引擎架构

> 详见 [PhysX_vs_Newton.md](PhysX_vs_Newton.md)

### 5.1 核心差异

| | PhysX | Newton |
|---|---|---|
| 张量视图 | `CpuSimulationView` | `GpuSimulationView` |
| 数据路径 | CPU 内存 | GPU 显存 |
| step 接口 | `simulate(dt)` + `fetch_results()` | `step(dt)` 一步到位 |
| 与 Warp 集成 | 每帧 4 次 PCIe 桥 | 零拷贝（共享显存） |
| 成熟度 | 稳定 | API 迭代中，无 CCD |

### 5.2 air-parcel-solver 为什么两条线都需要

```
阶段一（PhysX）：验证物理模型正确性
  - 成熟的物理引擎，行为可预期
  - 即使慢，先确保"力算对了"

阶段二（Newton）：拿 GPU 性能
  - Warp 内核算力 → Newton 刚体积分，全 GPU
  - 物理模型代码完全不动，只换 Adapter
```

### 5.3 `PhysicsAdapter` 抽象模式

```
Warp 内核（sample_air / compute_force / compute_torque）
    │
    ├──→ 独立模式（纯 Warp 积分器）
    ├──→ PhysXAdapter（CPU，稳定）
    └──→ NewtonAdapter（GPU，快）
```

上层物理代码**完全不变**，下层物理引擎可插拔。

---

## 六、关键 API 速查

### 6.1 Warp 内核基础

| API | 作用 |
|-----|------|
| `@wp.kernel` | 声明 GPU 内核 |
| `wp.tid()` | 当前线程 ID |
| `wp.launch(kernel, dim=n, inputs=[...])` | 启动 n 个线程 |
| `.numpy()` | GPU → CPU 拷贝 |

### 6.2 Warp 类型

| 类型 | 寄存器占用 | 用途 |
|------|-----------|------|
| `float` | 1 (4B) | 标量 |
| `wp.vec3` | 3 (12B) | 位置/速度/力 |
| `wp.quat` | 4 (16B) | 刚体姿态 |
| `wp.mat33` | 9 (36B) | 旋转矩阵 |

### 6.3 仿真固定模式

```python
# ① 初始化：上传到显存（过桥 1 次）
pos = wp.array(initial_pos, dtype=wp.vec3, device="cuda")

# ② 主循环：全在 GPU（不过桥）
for step in range(n_steps):
    wp.launch(kernel_1, ...)
    wp.launch(kernel_2, ...)
    # 多个内核之间数据在显存里直接传递

# ③ 取回结果（过桥 1 次）
final = pos.numpy()
```

---

## 相关文档

- [Warp快速学习指南](Warp快速学习指南.md)
- [PhysX_vs_Newton.md](PhysX_vs_Newton.md)
- [01_fundamentals/README.md](../01_fundamentals/README.md)
- [NVIDIA Warp 官方文档](https://nvidia.github.io/warp/)
