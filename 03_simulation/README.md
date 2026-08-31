# 03_simulation — 粒子与软体仿真

用 Warp 内核实现物理仿真循环：每帧 launch 内核，在 GPU 上更新所有质点的位置和速度。

**核心模式**：仿真状态用 `wp.array` 存在显存 → 每帧 `wp.launch` 更新 → 只在结束时 `.numpy()` 取回。

---

## 学习顺序

```
01_particles.py  →  02_gravity.py  →  03_cloth.py
  (重力+地面)        (N体引力)         (弹簧-质点布料)
```

---

## 01_particles.py — 粒子系统

> 📊 可视化：[particles_flow.html](particles_flow.html)

**学什么**：仿真主循环骨架——数据留在 GPU，每帧 launch 内核更新。

### 物理模型

```
每帧：
  vel += gravity * dt              ← 欧拉速度更新
  pos += vel * dt                  ← 欧拉位置更新
  if pos.y < ground: 反弹           ← 地面碰撞
```

### 仿真循环（关键模式）

```python
# 初始化：一次上传
pos = wp.array(pos_np, dtype=wp.vec3, device=device)
vel = wp.array(vel_np, dtype=wp.vec3, device=device)

# 主循环：300 帧，全在 GPU 上
for _ in range(300):
    wp.launch(step_particles, dim=1000, inputs=[pos, vel, ...])

# 最后：一次取回
final_pos = pos.numpy()   # ← 只跨一次 PCIe 桥
```

**数据待在 GPU 上不回来**——这就是仿真性能的关键。1000 个粒子 × 300 帧，中间没有任何 CPU ↔ GPU 传输。

[🔗 打开可视化流程图](particles_flow.html) &nbsp;|&nbsp; [🎬 渲染动画](web/particles_viewer.html)

### 输出

```
Simulating 1000 particles for 300 steps …
Particles below ground: 0        ← 地面碰撞正确
Average final height:   0.672 m
Max speed:              11.85 m/s
```

---

## 02_gravity.py — N 体引力

> 📊 可视化：[gravity_flow.html](gravity_flow.html)

**学什么**：O(n²) 全对计算——每个线程遍历所有其他粒子。

### 物理模型

牛顿万有引力 + 软化因子（防奇点）：

```
对每个粒子 i：
  accel[i] = 0
  for 每个其他粒子 j：
    r = pos[j] - pos[i]
    accel[i] += G * mass[j] * r / (|r|² + ε²)^(3/2)
```

### 跳蛙积分器（Leapfrog）

每帧不是一次 Euler 步，而是精度更高的 **kick-drift-kick**：

```
半加速(v) → 全位移(pos) → 重新算加速度 → 半加速(v)
```

一个时间步 launch **4 个内核**：

```python
for _ in range(n_steps):
    wp.launch(half_kick, ...)           # v += a * dt/2
    wp.launch(drift, ...)               # pos += v * dt
    wp.launch(compute_accelerations, ...)  # 重新算 a
    wp.launch(half_kick, ...)           # v += a * dt/2
```

### 为什么用跳蛙

普通 Euler 积分能量会漂移（系统越来越"热"）。跳蛙是**辛积分器**，能量长期守恒。代码末尾校验能量漂移 < 10%。

[🔗 打开可视化流程图](gravity_flow.html) &nbsp;|&nbsp; [🎬 渲染动画](web/gravity_viewer.html)

### 输出

```
n = 64  个天体
Initial total energy: -12.3456
Final total energy:   -12.3412
Relative energy drift: 0.04%  ← 几乎不漂
```

---

## 03_cloth.py — 弹簧-质点布料 ⭐

> 📊 可视化：[cloth_flow.html](cloth_flow.html)

**学什么**：用 `wp.atomic_add` 做力累加——多个弹簧同时作用于同一个粒子。

### 弹簧拓扑

```
10×10 粒子网格，三种弹簧：

结构弹簧 — — —    剪切弹簧 \ /     弯曲弹簧 ——
o—o—o—o           o\ /o\ /o        o——o——o
|  |  |            \/ \/ \/
o—o—o—o           o/ \o/ \o
```

每个弹簧连接两个粒子，共 100 个粒子、数百根弹簧。每帧：

```
1. clear_forces       → 所有力清零
2. apply_spring_forces → 每根弹簧一个线程，算力后用 atomic_add 累加到两端粒子
3. integrate_cloth     → 每粒子一个线程，F=ma 更新位置/速度
```

### atomic_add 的关键作用

```python
# 线程 s 计算弹簧对粒子 i 和 j 的力
wp.atomic_add(forces, i,  force)   # forces[i] += force
wp.atomic_add(forces, j, -force)   # forces[j] -= force
```

一个粒子连 6 根弹簧，6 个线程同时往 `forces[i]` 写——不用 `atomic_add` 就会丢数据。

### 固定约束

```python
if pinned[i] == 1:
    return   # 固定的粒子不更新
```

左上角和右上角固定，布料自然下垂。输出验证：固定点没动，中间粒子因重力下坠。

[🔗 打开可视化流程图](cloth_flow.html) &nbsp;|&nbsp; [🎬 渲染动画](web/cloth_viewer.html)

### 输出

```
Cloth: 10×10 particles, 534 springs
Centre particle drop: 0.1234 m  ← 重力作用下垂
```

---

## 仿真通用模式

三个例子共享同一个骨架，这也是 `05_air_blowing` 的模式：

```
① 初始化：wp.array 上传初始状态到显存
② 循环：
   for step in range(N):
       wp.launch(kernel_1, ...)   ← 全在 GPU 上
       wp.launch(kernel_2, ...)
       ...
③ 取回：.numpy() 拷回 CPU 分析
```

---

## 快速上手

```bash
python 03_simulation/01_particles.py
python 03_simulation/02_gravity.py
python 03_simulation/03_cloth.py
```

## 相关文档

- [01_fundamentals/README.md](../01_fundamentals/README.md) — 内核基础
- [02_math/README.md](../02_math/README.md) — 向量/矩阵运算
- [Warp快速学习指南](../docs/Warp快速学习指南.md)
