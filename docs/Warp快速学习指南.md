# Warp 快速学习指南

## 快速上手 Warp 的学习路线

本项目已经包含一套完整的学习材料。最快的学习方法就是**按编号顺序跑 + 改**。

### 第一步：装环境（2 分钟）

```bash
pip install warp-lang numpy
```

没 GPU 也没关系，Warp 会自动回退到 CPU 执行，所有 example 都能跑。

### 第二步：按顺序过完 10 个核心例子

每个都很短（30-80 行），一个下午能过完。

---

#### 第一层：内核三要素（30 分钟）

| 文件 | 你学到什么 |
|------|-----------|
| `01_fundamentals/01_hello_warp.py` | `@wp.kernel` 声明内核、`wp.tid()` 获取线程 ID、`wp.launch` 启动 GPU 并行、`.numpy()` 取回结果 |
| `01_fundamentals/02_arrays_and_types.py` | Warp 的类型系统：`float`/`int`/`wp.vec3`/`wp.mat33`，数组创建 `wp.zeros`/`wp.array` |
| `01_fundamentals/03_kernels.py` | `@wp.func` 设备函数、内核里的 `if`/`for` 分支循环、`wp.atomic_add` 原子操作 |

**跑完这三段，就掌握了 Warp 的核心 API。** 之后所有复杂项目都是这三个模式的组合。

---

#### 第二层：数学运算（20 分钟）

| 文件 | 你学到什么 |
|------|-----------|
| `02_math/01_vector_math.py` | `wp.dot`、`wp.cross`、`wp.normalize`、`wp.quat_rotate` 四元数旋转 |
| `02_math/02_matrix_ops.py` | 矩阵乘法、`wp.transform_point`、仿射变换 |

---

#### 第三层：仿真基础（40 分钟）

| 文件 | 你学到什么 |
|------|-----------|
| `03_simulation/01_particles.py` | 粒子系统：速度积分 + 重力 + 地面碰撞 |
| `03_simulation/02_gravity.py` | N 体引力：每个粒子遍历所有其他粒子（O(n²) 并行） |
| `03_simulation/03_cloth.py` | 弹簧-质点布料：结构弹簧 + 剪切弹簧 + 弯曲弹簧 |

---

#### 第四层：刚体（30 分钟）

| 文件 | 你学到什么 |
|------|-----------|
| `04_physics/01_collision.py` | 球-球碰撞检测 + 冲量响应 |
| `04_physics/02_rigid_body.py` | 刚体 + 四元数姿态积分 |

---

#### 第五层：综合项目（1 小时）

`05_air_blowing/main.py` 就是把上面所有知识串起来，四个内核逐帧跑 600 步：

```
sample_air_velocity  →  compute_aero_force  →  compute_aero_torque  →  integrate_caps
```

---

### 第三步：改代码的学习方法

每个例子跑通后，做一个小改动来确认真的理解了：

```python
# 01_hello_warp.py — 把平方改成立方
output[i] = input[i] * input[i] * input[i]

# 03_kernels.py — 把 classify 的分界线从 0/1 改成 -1/1
# 03_simulation/01_particles.py — 增大粒子数从 1000 到 10000
# 03_simulation/03_cloth.py — 改弹簧刚度看布料变软变硬
```

---

### Warp 的核心心智模型

记住一句话：

> **Warp = 一个 GPU 线程 = 一个数组元素**

写的 `@wp.kernel` 函数会被 N 个线程同时执行，`wp.tid()` 告诉你"我是第几个线程"。这和 NumPy 的向量化思维一致 —— 但写的是 GPU 原生代码，不是 NumPy 的 Python 层广播。

NumPy 思维 → Warp 思维：

```python
# NumPy: 隐式广播
c = a + b  # 底层是 C，不能控制怎么加

# Warp: 显式线程
@wp.kernel
def add(a, b, c):
    i = wp.tid()
    c[i] = a[i] + b[i]  # 明确告诉每个线程做什么
```

---

### 建议的学习节奏

1. **第一天**：跑完 01_fundamentals + 02_math（5 个文件，不到 1 小时）
2. **第二天**：跑完 03_simulation + 04_physics（5 个文件）
3. **第三天**：精读 05_air_blowing/main.py，追踪四个内核的数据流

到第三天再回头看 `air-parcel-solver`，它就不再是天书了 —— 它只是把 05_air_blowing 里看到的四个内核，升级成了生产级的 LBM CFD 求解器 + 动量粒子法。

---

### 相关资源

- [NVIDIA Warp 官方文档](https://nvidia.github.io/warp/)
- [Warp GitHub](https://github.com/NVIDIA/warp)
- [air-parcel-solver 参考项目](https://github.com/DataMeshAI/air-parcel-solver)
