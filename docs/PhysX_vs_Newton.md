# PhysX vs Newton：物理引擎架构对比

## 先看结论

| | PhysX | Newton |
|---|---|---|
| 运行位置 | 碰撞检测 GPU，数据路径 **CPU** | **全 GPU（cuda:0）** |
| 与 Warp 数据搬运 | 每帧 4 次 PCIe 桥 | **0 次（共享显存）** |
| 刚体视图设备 | `sim.device = "cpu"` | `device = "cuda:0"` |
| step 接口 | `simulate(dt)` + `fetch_results()` | `step(dt)` 一步到位 |
| 成熟度 | 稳定，文档完善 | API 迭代中，部分功能缺失（无 CCD） |
| 在 air-parcel-solver 的角色 | 阶段一：算法验证 | 阶段二：性能迁移 |

---

## 一、核心差异：数据住在哪

这是最本质的区别。用 `compute_force.py` 每帧的完整数据路径来说明：

### PhysX（CPU 数据路径）

```
帧开始
  │
  ├─① read_rigid_body_states()
  │     GPU(PhysX碰撞检测结果) ──PCIe──→ CPU(tensor数组)
  │     位置、速度、朝向从显存拷到内存
  │
  ├─② wp.array(pos_np, dtype=wp.vec3, device="cuda")
  │     CPU(tensor数组) ──PCIe──→ GPU(Warp数组)
  │     数据从内存拷回显存
  │
  ├─③ wp.launch(compute_aero_force, ...)
  │     GPU(Warp)计算气动力/力矩
  │     ← 全程在显存，无跨桥
  │
  ├─④ force.numpy() / torque.numpy()
  │     GPU(Warp结果) ──PCIe──→ CPU(NumPy)
  │     力/力矩从显存拷到内存
  │
  └─⑤ apply_forces_to_bodies()
        CPU(NumPy) ──PCIe──→ GPU(PhysX)
        力/力矩从内存传回显存
```

**每帧 4 次 PCIe 桥**。800 个刚体 × 720 帧 = 576,000 次无效的数据搬家。

### Newton（GPU 原生数据路径）

```
帧开始
  │
  ├─① read_rigid_body_states()
  │     GPU(tensor数组) → GPU(Warp数组)
  │     同一块显存，只传指针，不拷贝数据
  │
  ├─② wp.launch(compute_aero_force, ...)
  │     GPU(Warp)计算气动力/力矩
  │
  └─③ apply_forces_to_bodies()
        GPU(Warp结果) → GPU(tensor数组)
        同一块显存，只传指针
```

**每帧 0 次 PCIe 桥**。Warp 和 Newton 的数据都在同一块显存上，不需要跨桥。

---

## 二、从原理上理解差异

### 2.1 内存模型

```
┌─────────────────────────────────────────────────────────┐
│                    CPU 岛                               │
│  ┌──────────────┐    PCIe 桥     ┌──────────────────┐  │
│  │  内存 (64GB) │ ←─32GB/s─→    │  显存 (24GB)     │  │
│  │              │               │                  │  │
│  │  PhysX       │               │  Warp 内核       │  │
│  │  tensor数组   │               │  wp.array 数据    │  │
│  │  (位置/速度/力)│               │  Newton tensor数组 │  │
│  │              │               │  PhysX 碰撞检测    │  │
│  └──────────────┘               └──────────────────┘  │
└─────────────────────────────────────────────────────────┘

PhysX Adapter: 数据住在 CPU 岛上，Warp 住在 GPU 岛上
              ── 每次计算都要在两个岛之间运货

Newton Adapter: 数据和计算都在 GPU 岛上
              ── 不用过桥
```

### 2.2 代码接口差异

```python
# ── PhysX Adapter ──
class PhysXAdapter:
    def __init__(self):
        sim_iface = omni.physx.get_physx_simulation_interface()
        sim_iface.attach_stage()
        self.sim = create_simulation_view("warp")
        # self.sim.device → "cpu"
        # 所有 tensor 分配在 CPU 内存上

    def step(self, dt):
        self.sim.simulate(dt, current_time)   # 提交 PhysX 步进
        self.sim.fetch_results()              # 等待 + 拷回 CPU
        # ↑ 两步操作：先模拟、再取结果

    def get_body_transforms(self):
        t = self.sim.get_body_transforms()    # 从 CPU tensor 读
        return t.numpy()                      # 转成 NumPy（已在 CPU）
        # ↑ 数据已经在 CPU 上了，numpy() 不跨桥


# ── Newton Adapter ──
class NewtonAdapter:
    def __init__(self):
        acquire_stage()
        initialize_newton(device="cuda:0")
        self.sim = create_simulation_view(
            "warp", backend="newton", stage_id=stage_id)
        # device → "cuda:0"
        # 所有 tensor 分配在 GPU 显存上

    def step(self, dt):
        self.sim.step(dt)
        # ↑ 一步完成，内部全在 GPU 上

    def get_body_transforms(self):
        t = self.sim.get_body_transforms()    # 从 GPU tensor 读
        return t.numpy()                      # GPU → CPU 拷贝
        # ↑ 仅在需要日志/渲染时才跨桥
```

### 2.3 为什么 PhysX 会设计成 CPU 路径

PhysX 是 2008 年诞生、历经 PS3/Xbox/PC 多代演进的物理引擎。它的设计哲学是**平台兼容优先**：

- Tensor API（`omni.physics.tensors`）是 Isaac Sim 在 PhysX 之上加的一层抽象
- 底层的 PhysX 5 SDK 支持 GPU 刚体动力学，但 Isaac Sim 的 tensor view **默认走 CPU**
- GPU tensor view 在 Isaac Sim 中标注为"实验性"，需要手动设置 `device_ordinal` 参数

air-parcel-solver 的 Phase-A 冒烟测试直接写了注释：

```python
# phase_a_smoke.py
# tensor 数组必须分配在 sim.device 上（本机为 cpu；GPU 视图待查 device_ordinal 参数）
```

**不是做不到 GPU，而是当时 API 不成熟**，团队选择先验证物理模型，性能优化留给 Newton。

---

## 三、实际性能差异

STATUS.md 记录的实测数据：

```
同一任务（group-cap 批量仿真）:
  PhysX (4090 + CPU tensor): 1092s
  Newton (5090 + GPU tensor): 205s
  
  差距: ~5.3 倍
```

5 倍的来源拆解：

| 因素 | 贡献 |
|------|------|
| 5090 vs 4090 GPU 代差 | ~1.5-2x |
| 省去 PCIe 搬运（4 次/帧 → 0 次/帧） | ~2-3x |
| Newton `step(dt)` 单步接口 vs PhysX `simulate+fetch` 双步 | ~1.1x |

**PCIe 搬运是大头**。这也是为什么 GPU 原生的 Newton 是"性能候选"。

---

## 四、air-parcel-solver 为什么两条线都需要

### 阶段一：PhysX 验证（当前）

```
目的：验证物理模型正确性
  - 算法：动量粒子 / LBM CFD 算力
  - 刚体：PhysX（成熟稳定，行为可预期）
  - 关键：E21 平板解析对账（力误差 <1.2%）

为什么不用 Newton 做第一阶段？
  - Newton 没有 CCD（连续碰撞检测），瓶盖高速碰撞会穿模
    → CCD 原理详见 [求解器与碰撞深入 §四](求解器与碰撞深入.md#四普通碰撞-vs-ccd)
  - Newton 的 contact 参数（ke/kd）仍在调试，行为不稳定
  - 先用可信的物理引擎把模型参数调对，再切后端
```

### 阶段二：Newton 迁移（进行中）

```
目的：性能优化，GPU 全链路
  - 算法：不变（Air Parcel Core / LBM 原封不动）
  - 刚体：Newton（GPU 原生，零拷贝）
  - 关键：与 PhysX 结果逐位一致（力误差 <1.2%，已验证）

迁移策略（design_v2.md）：
  1. 阶段一调出一套"Line A"参数（无 CCD、GPU dynamics）
     作为 Newton 的对照基线
  2. 阶段二用相同参数跑 Newton，对账结果
  3. 微调 Newton contact 参数消除差异
  4. 切到 Newton 拿完整 GPU 性能
```

---

## 五、对你的 warp-playground 意味着什么

```
05_air_blowing 的架构:

  Warp 内核（算力/力矩）──→  刚体引擎
                               │
                    ┌───────────┴───────────┐
                    │                       │
              独立模式                    Isaac Sim 桥接
              (纯Warp积分器)              (PhysX/Newton)
                    │                       │
              控制台输出               ┌─────┴─────┐
              + Web 动画              │           │
                                  PhysX       Newton
                                  (CPU)       (GPU)
                                  稳定         快
```

你的 Warp 内核（`sample_air` / `compute_force` / `compute_torque`）**不需要任何改动**。区别只在下面的刚体引擎怎么读 Warp 算出来的力：

- 独立模式：Warp 自己积分刚体，全 GPU，最快
- + PhysX：跨桥搬运，稳定可靠，适合调试可视化
- + Newton：GPU 原生，速度快，但 API 还在成熟

这就是 air-parcel-solver 的 `PhysicsAdapter` 抽象层的设计意图——**上层物理模型不动，下层物理引擎可插拔**。

---

## 六、总结

| 问题 | 答案 |
|------|------|
| Newton "cuda:0" 和 PhysX "cpu" 的区别 | 张量数组在显存 vs 内存 |
| 为什么 PhysX 不能直接在 GPU 上跑 | 可以，但 Isaac Sim 的 Tensor API 默认 CPU 路径，GPU 视图实验性 |
| Newton 的最大优势 | Warp ⇄ 刚体引擎零拷贝，省 4 次/帧 PCIe |
| air-parcel-solver 为什么物理模型不动 | `PhysicsAdapter` 抽象：`compute_force` 只算力，不管谁读 |

## 参考

- air-parcel-solver STATUS.md §四 "Newton 线"
- air-parcel-solver phase_a_smoke.py — PhysX GPU dynamics + CPU tensor
- air-parcel-solver newton_adapter.py — `create_simulation_view("warp", backend="newton")`
- NVIDIA Isaac Sim 文档 — [Physics Tensor API](https://docs.omniverse.nvidia.com/isaacsim/latest/)
