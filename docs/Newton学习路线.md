# Newton 物理引擎 — 0 基础学习路线

## 先搞清楚：Newton 是什么，跟你已经学的东西什么关系

```
你已学的                      Newton 的位置
────────                     ────────
Warp (@wp.kernel)    →  Newton 用 Warp 写的内核做物理求解
                            （接触检测、约束求解、积分的 GPU 实现）

PhysX / Isaac Sim     →  Newton 是 PhysX 的 GPU 替代方案
                            （刚体、布料、颗粒全在 GPU 上）

air-parcel-solver     →  Newton 是 Phase 2 的目标后端
                            （Warp 算力 → GPU 零拷贝 → Newton 积分）
```

**一句话**：Newton = 用 Warp 写的 GPU 原生物理引擎，替代 PhysX 跑刚体/布料/颗粒仿真。开源（Apache 2.0），由 Disney Research、Google DeepMind、NVIDIA 共同维护。

核心优势：
- **全 GPU**：不像 PhysX 张量视图在 CPU，Newton 全链路 GPU
- **可微分**：支持梯度反传，能做 ML 优化
- **多求解器**：刚性（MuJoCo/XPBD/Featherstone）、布料（VBD）、颗粒（MPM）
- **MuJoCo Warp** 作为默认求解器，RTX 4090 上比 MJX 快 152 倍（运动）到 313 倍（操作）

---

## 第一层：装环境（20 分钟）

### 前置条件

你已经有：
- ✅ Python 3.10+（你有 `.venv-1`）
- ✅ RTX 4090 D GPU
- ✅ `warp-lang` 已安装
- ✅ Isaac Sim 6.0.1（可选，Newton 可不依赖 Isaac Sim 独立跑）

### 安装

```bash
# 最简单：pip 安装
pip install "newton[examples]"

# 验证
python -m newton.examples basic_pendulum
```

如果 `basic_pendulum` 弹出一个窗口显示单摆动画，环境就 OK 了。

**注意**：Newton 自带轻量渲染器。如果只想跑物理不要渲染：

```bash
python -m newton.examples basic_pendulum --viewer null
```

---

## 第二层：理解核心概念（1 小时）

Newton 把仿真拆成五个独立对象，每个只做一件事：

```
┌──────────────┐
│ ModelBuilder  │  ← 搭建场景：加地面、加刚体、加关节、导入 URDF
└──────┬───────┘
       │ .finalize()
       ▼
┌──────────────┐
│    Model     │  ← 固化到 GPU 的物理描述（几何、拓扑、参数）
└──────┬───────┘
       │
       ├──→ model.state()    → State   ← 随时间变化的数据（位置、速度）
       ├──→ model.control()  → Control ← 控制输入（关节力、目标位置）
       └──→ model.contacts() → Contacts ← 碰撞检测结果
              │
              ▼
         ┌─────────┐
         │ Solver  │  ← 读 Model + State + Control + Contacts
         └─────────┘     写回新的 State
```

### 对比你已经熟悉的 Warp 概念

| Warp | Newton |
|------|--------|
| `wp.array(dtype=wp.vec3)` | `model.state()` — 所有刚体状态 |
| `wp.launch(kernel, dim=n)` | `solver.step(state_in, state_out, ...)` |
| `@wp.kernel` 手写物理 | Solver 内置，不用手写 |
| 只算力，积分自己写 | 碰撞+约束+积分全自动 |

**Newton 帮你做了你目前在 `05_air_blowing` 里手写的事**——刚体积分、碰撞检测、约束求解，都封装好了。

### 每帧的固定流程

```python
# 这就是 Newton 的"仿真循环"
for substep in range(8):                     # 8 个子步
    state_0.clear_forces()                   # 清空外力
    model.collide(state_0, contacts)          # 碰撞检测
    solver.step(state_0, state_1, control, contacts, dt)  # 求解一步
    state_0, state_1 = state_1, state_0      # 交换双缓冲
```

对比你 `05_air_blowing` 的循环：

```python
# 你目前手写的
for step in range(720):
    wp.launch(sample_air, ...)       # 自己算风速
    wp.launch(compute_force, ...)    # 自己算力
    wp.launch(compute_torque, ...)   # 自己算力矩
    wp.launch(integrate_caps, ...)   # 自己积分
```

Newton 里：
- 前三个内核（sample_air / compute_force / compute_torque）——**还是你写**，这是你的物理模型
- 第四个内核（integrate_caps）——**Newton 接管**，碰撞+约束+积分

---

## 第三层：跑通例子（2-3 小时）

按这个顺序跑，每个看懂再换下一个：

### 3.1 基础刚体

```bash
# 1. 单摆——最简例子
python -m newton.examples basic_pendulum

# 2. 自由落体 + 碰撞
python -m newton.examples basic_bouncing_balls

# 3. 多米诺骨牌——多体碰撞
python -m newton.examples basic_domino
```

**看什么**：`ModelBuilder` 怎么搭场景、`solver.step()` 怎么用。

### 3.2 机器人（MuJoCo 求解器）

```bash
# 4. 倒立摆——关节 + PD 控制
python -m newton.examples robot_cartpole

# 5. 四足机器人（ANYmal）——完整机器人
python -m newton.examples robot_anymal_d
```

**看什么**：URDF 导入、关节控制、MuJoCo 求解器的 `control` 怎么设。

### 3.3 布料和软体

```bash
# 6. 布料弯曲
python -m newton.examples cloth_bending

# 7. 布料 + 机械臂操作
python -m newton.examples cloth_franka
```

**看什么**：VBD 求解器、多物理耦合（刚体+布料）。

### 3.4 颗粒材料

```bash
# 8. MPM 颗粒
python -m newton.examples mpm_granular

# 9. 四足在沙地上走
python -m newton.examples mpm_anymal
```

**看什么**：MPM 求解器、颗粒-刚体耦合。

---

## 第四层：改代码（1-2 天）

### 4.1 最小可改例子

把 `basic_bouncing_balls` 改成你自己的场景：

```python
import warp as wp
import newton

# 1. 搭场景
builder = newton.ModelBuilder()
builder.add_ground_plane()

# 加 8 个球，不同位置
for i in range(8):
    body = builder.add_body(
        xform=wp.transform(
            [0.0, 1.0 + i * 0.3, 0.0],    # 不同高度
            wp.quat_identity()
        )
    )
    builder.add_shape_sphere(body, radius=0.1)

model = builder.finalize(device="cuda:0")

# 2. 分配状态
state = model.state()
contacts = model.contacts()
solver = newton.solvers.SolverXPBD(model, iterations=10)

# 3. 跑仿真
dt = 1.0 / 480
for _ in range(480):
    state.clear_forces()
    model.collide(state, contacts)
    solver.step(state, state, newton.Control(), contacts, dt)
    # 读取状态做你想做的事
    transforms = state.get_body_transforms()
```

### 4.2 把 Newton 和你的 Warp 内核结合 ⭐

这是最终目标——像 `air-parcel-solver` 那样，**你写外力计算，Newton 处理刚体**：

```python
import warp as wp
import newton

# Newton 场景搭建（同上）
model = builder.finalize(device="cuda:0")
state = model.state()
contacts = model.contacts()
solver = newton.solvers.SolverXPBD(model, iterations=10)

# 你的 Warp 外力量内核（从 05_air_blowing 拿过来）
@wp.kernel
def compute_aero_force(
    body_pos: wp.array(dtype=wp.vec3),   # 从 Newton 读的刚体位置
    body_vel: wp.array(dtype=wp.vec3),   # 从 Newton 读的刚体速度
    force_out: wp.array(dtype=wp.vec3),  # 写给 Newton 的力
    ...
):
    i = wp.tid()
    # 你的气动力公式（和现在完全一样）
    v_rel = air_vel[i] - body_vel[i]
    force_out[i] = 0.5 * rho * Cd * area * wp.length(v_rel) * v_rel

dt = 1.0 / 480
for step in range(1000):
    # 1. 从 Newton 读刚体位置/速度（GPU 零拷贝！）
    transforms = state.get_body_transforms()
    
    # 2. 你的 Warp 内核算外力
    wp.launch(compute_aero_force, dim=n_caps,
              inputs=[transforms.pos, transforms.vel, force_wp, ...])
    
    # 3. 把力写给 Newton
    state.apply_body_wrenches(force_wp, torque_wp)
    
    # 4. Newton 处理碰撞+积分
    model.collide(state, contacts)
    solver.step(state, state, control, contacts, dt)
```

**你的 Warp 代码完全不变**——只是数据来源从"自己维护的 `wp.array`"变成了"Newton 的 `state` 读写的数组"，且都在 GPU 上零拷贝。

### 4.3 求解器速查

| 场景 | 用哪个 |
|------|--------|
| 瓶盖/自由刚体碰撞 | **SolverXPBD** |
| 机器人关节 + PD 控制 | **SolverMuJoCo** |
| 布料/服装 | **SolverVBD** / **SolverStyle3D** |
| 沙子/颗粒 | **SolverImplicitMPM** |
| 快速原型 | **SolverSemiImplicit** |

> 一个场景一个求解器。多物理场景的拆解详见 [求解器与碰撞深入](求解器与碰撞深入.md)

---

## 第五层：深入（按需选学）

### 5.1 CUDA Graph 加速

第一次跑 Newton 会 JIT 编译（慢），之后可以用 CUDA Graph 消除重复启动开销：

```python
if wp.get_device().is_cuda:
    with wp.ScopedCapture() as capture:
        simulate()              # 你的仿真循环
    graph = capture.graph

# 之后用 graph 重放，极快
for _ in range(1000):
    wp.capture_launch(graph)
```

### 5.2 可微分仿真

Newton 支持梯度反传——可以优化物理参数：

```python
# 让参数可微分
wp.require_autodiff(True)
# 跑仿真 → 算 loss → 反传梯度 → 更新参数
```

### 5.3 Isaac Lab 集成（RL 训练）

```bash
./isaaclab.sh -p scripts/train.py --task Velocity-Anymal-D \
    --num_envs 4096 --headless
```

4096 个环境并行在 GPU 上训练四足机器人走路。

### 5.4 自定义求解器

Newton 的求解器是模块化的——你可以写自己的 `@wp.kernel` 替代默认的约束求解。

---

## 和你已学知识的对照表

| 你会的 | Newton 里的对应 |
|--------|----------------|
| `wp.array` + `wp.launch` | Solver 内部全用这个，你不需要写 |
| `05_air_blowing` 四个内核 | 前三个（力/力矩）你写，第四个（积分）Newton 替 |
| `wp.quat_rotate` 旋转姿态 | `state.get_body_transforms()` 直接给位置+四元数 |
| `wp.atomic_add` 力累加 | `state.apply_body_wrenches()` 替你累加 |
| CPU↔GPU 数据传输 | Newton 全 GPU，**不需要关心这层** |
| `@wp.kernel` 手写积分器 | Solver(XPBD/MuJoCo) 内置，更准更稳定 |

---

## 建议的学习节奏

```
Day 1:  安装 + 看 5 个核心概念（ModelBuilder/Model/State/Solver/Contacts）
        跑 basic_pendulum + basic_bouncing_balls
Day 2:  跑 robot_cartpole + cloth_bending
        看懂一个例子的完整源码
Day 3:  改 basic_bouncing_balls——换成自己的场景参数
Day 4:  把你的 compute_aero_force 内核接上 Newton adapter
        实现 "Warp算力 → Newton积分" 的完整链路
```

---

## 资源

| 资源 | 链接 |
|------|------|
| GitHub | [newton-physics/newton](https://github.com/newton-physics/newton) |
| 官方文档 | [newton-physics.github.io](https://newton-physics.github.io/newton/) |
| MuJoCo Warp | [github.com/google-deepmind/mujoco_warp](https://github.com/google-deepmind/mujoco_warp) |
| NVIDIA 开发者 | [developer.nvidia.com/newton](https://developer.nvidia.com/newton) |
| Isaac Lab 集成 | [isaac-sim.github.io/IsaacLab](https://isaac-sim.github.io/IsaacLab) |

## 相关文档

- [Warp快速学习指南](Warp快速学习指南.md)
- [GPU与仿真深入理解](GPU与仿真深入理解.md)
- [PhysX_vs_Newton](PhysX_vs_Newton.md)
