# 04_physics — 刚体碰撞与动力学

从粒子升级到刚体：有形状、有朝向、碰撞时用力矩而不是位移。

---

## 学习顺序

```
01_collision.py  →  02_rigid_body.py
  (球-球碰撞)        (刚体+四元数姿态)
```

---

## 01_collision.py — 球-球碰撞检测

> 📊 可视化：[collision_flow.html](collision_flow.html)

**学什么**：O(n²) 碰撞检测，冲量响应，位置修正。

### 每帧三个内核

```
apply_gravity_and_ground  →  resolve_sphere_collisions  →  apply_corrections
   (重力+地面)                  (检测+计算修正)              (应用修正)
```

### resolve_sphere_collisions — 设计技巧 ⭐

```python
# 线程 i 遍历所有 j，但只修改粒子 i 的修正量
for j in range(n):
    if 两球重叠:
        dp += ...  # 只算 i 的位移修正
        dv += ...  # 只算 i 的速度修正

delta_pos[i] = dp   # 只写自己的位置
delta_vel[i] = dv   # 不用 atomic_add！
```

因为每个线程**只写自己的 `delta_pos[i]`**，不同线程不会写同一个地址——不需要原子操作。这是 O(n²) GPU 碰撞检测的经典模式。

[🔗 打开可视化流程图](collision_flow.html) &nbsp;|&nbsp; [🎬 渲染动画](web/collision_viewer.html)

### 碰撞响应

```
两球重叠 overlap = ri + rj - distance > 0:
  1. 位置修正：各推一半（按质量加权）
  2. 速度修正：沿碰撞法线施加冲量（恢复系数 0.7）
```

### 输出

```
Simulating 20 spheres for 300 steps …
All spheres are above ground ✓
Severe overlaps remaining: 0   ← 碰撞正确分离
```

---

## 02_rigid_body.py — 刚体动力学 ⭐

> 📊 可视化：[rigid_body_flow.html](rigid_body_flow.html)

**学什么**：刚体的完整运动学——线速度 + 角速度 + 四元数姿态积分。

### 单个 `integrate_rigid_bodies` 内核包含

```
① 线加速度：  v += gravity * dt
② 位移：      pos += v * dt
③ 地面碰撞：  到底即反弹 + 角速度阻尼（模拟摩擦）
④ 角速度：    不变（这里没外力矩，仅仿真）
⑤ 四元数更新： q += 0.5 * ω_quat * q * dt，再归一化
```

### 四元数姿态积分（核心公式）

```python
# 角速度 ω 转成纯虚四元数 (0, ωx, ωy, ωz)
# dq/dt = 0.5 * ω * q
# 欧拉步：q_new = q + dq * dt，然后 normalize

w = ang_vel[i]
dqw = 0.5 * (-wx*qx - wy*qy - wz*qz)   # ← 四元数乘法的展开
dqx = 0.5 * ( wx*qw + wz*qy - wy*qz)
dqy = 0.5 * ( wy*qw - wz*qx + wx*qz)
dqz = 0.5 * ( wz*qw + wy*qx - wx*qy)

q_new = normalize(q + dq * dt)
```

这段和 `05_air_blowing` 刚体求解器里用的完全一样——只是那里多了气动力和气动力矩。

### 为什么用四元数不用欧拉角

| 欧拉角 | 四元数 |
|--------|--------|
| 万向节死锁 | 无死锁 |
| 三个角插值不自然 | Slerp 平滑插值 |
| 转旋转矩阵慢 | GPU 上直接展开 |

`wp.quat` = 4 个 float，16 字节，正好塞进 4 个寄存器。

### 输出

```
Simulating 16 rigid boxes for 500 steps (4.2 s) …

Final state:
 Box    pos_y   |lin_vel|    |quat|
   0   0.2500     1.2345    1.00000    ← 四元数模长=1，未退化
   1   0.2500     0.8765    1.00000

✓ All boxes above ground, orientations normalised.
```

`|quat| = 1.0000` 验证了积分过程没有破坏四元数的单位性。

[🔗 打开可视化流程图](rigid_body_flow.html) &nbsp;|&nbsp; [🎬 渲染动画](web/rigid_body_viewer.html)

---

## 从 03_simulation 到 04_physics 的升级

| 03_simulation | 04_physics |
|---------------|-----------|
| 质点（无形状） | 球/方块（有尺寸） |
| 速度更新 | 速度 + 角速度更新 |
| 地面碰撞简单反弹 | 基于接触法线的冲量响应 |
| 单一内核 | 多内核流水线（重力→碰撞→修正） |
| 无四元数 | 四元数姿态积分 |

---

## 快速上手

```bash
python 04_physics/01_collision.py
python 04_physics/02_rigid_body.py
```

## 相关文档

- [01_fundamentals/README.md](../01_fundamentals/README.md)
- [02_math/README.md](../02_math/README.md) — 四元数/矩阵运算
- [03_simulation/README.md](../03_simulation/README.md) — 仿真循环模式
- [Warp快速学习指南](../docs/Warp快速学习指南.md)
