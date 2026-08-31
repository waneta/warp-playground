# warp-playground

通过动手例子学习 [NVIDIA Warp](https://github.com/NVIDIA/warp)，从 GPU 编程基础到物理仿真。

## NVIDIA Warp 是什么

Warp 是一个 Python GPU 编程框架——用 Python 语法写 GPU 内核，JIT 编译成 CUDA 直接跑在显卡上。不需要 C++ 或 CUDA 经验。

核心能力：
- Python 原生 API 写 GPU 代码
- 自动微分，支持机器学习工作流
- 内置数学类型（`wp.vec3`、`wp.quat`、`wp.mat33`）
- 物理仿真工具（碰撞检测、布料、刚体）
- 无 GPU 时自动回退 CPU

## 环境要求

- Python 3.8+
- NVIDIA GPU（没有也能跑，自动回退 CPU）
- CUDA Toolkit 11.5+（GPU 执行需要）

## 安装

```bash
pip install -r requirements.txt
```

## 目录结构

```
warp-playground/
├── 01_fundamentals/              # 内核三要素
│   ├── 01_hello_warp.py          # 第一个 GPU 内核：逐元素平方
│   ├── 02_arrays_and_types.py    # 类型系统：float/int/vec3
│   ├── 03_kernels.py             # 设备函数、分支循环、原子操作
│   └── README.md + *_flow.html   # 学习文档 + 数据流可视化
├── 02_math/                      # GPU 数学运算
│   ├── 01_vector_math.py         # 向量运算、点积/叉积、四元数旋转
│   ├── 02_matrix_ops.py          # 矩阵乘法、转置、transform 变换
│   └── README.md + *_flow.html
├── 03_simulation/                # 粒子与软体仿真
│   ├── 01_particles.py           # 粒子系统：重力 + 地面碰撞
│   ├── 02_gravity.py             # N 体引力：跳蛙积分器
│   ├── 03_cloth.py               # 弹簧-质点布料
│   ├── web/                      # 🎬 浏览器动画（数据内嵌）
│   └── isaac/                    # Isaac Sim 桥接脚本
├── 04_physics/                   # 刚体碰撞与动力学
│   ├── 01_collision.py           # 球-球碰撞检测 + 冲量响应
│   ├── 02_rigid_body.py          # 刚体 + 四元数姿态积分
│   ├── web/                      # 🎬 浏览器动画
│   └── isaac/                    # Isaac Sim 桥接脚本
├── 05_air_blowing/               # 气嘴吹瓶盖仿真（综合 MVP）
│   ├── air/                      # 气嘴参数
│   ├── kernels/                  # Warp 内核：风速采样 / 力 / 力矩
│   ├── physics/                  # 刚体积分内核
│   ├── isaac/                    # Isaac Sim 3D 可视化
│   └── main.py                   # 仿真入口
├── isaac_bridge.py               # 公共 Isaac Sim USD/PhysX 工具
└── docs/                         # 文档体系
    ├── Warp快速学习指南.md
    ├── GPU与仿真深入理解.md
    ├── PhysX_vs_Newton.md
    ├── Newton学习路线.md
    ├── 求解器与碰撞深入.md
    └── *.html                     # 交互可视化
```

## 运行例子

每个例子是独立的 Python 脚本：

```bash
python 01_fundamentals/01_hello_warp.py
```

有 GPU 自动用 GPU，没 GPU 自动回退 CPU。

### 气嘴吹瓶盖 MVP

```bash
python 05_air_blowing/main.py
```

使用指南：[docs/air_blowing_usage.md](docs/air_blowing_usage.md)

## 学习路线

按编号顺序阅读，每个目录的 README 包含完整解读和上下游衔接：

| 章节 | 文档 | 学什么 |
|------|------|--------|
| 01_fundamentals | [📖 README](01_fundamentals/README.md) | `@wp.kernel`、`wp.tid()`、`wp.launch`、类型系统、设备函数、原子操作 |
| 02_math | [📖 README](02_math/README.md) | 向量/矩阵运算、四元数旋转、`wp.transform` |
| 03_simulation | [📖 README](03_simulation/README.md) | 粒子系统、N 体引力、弹簧-质点布料、仿真循环模式 |
| 04_physics | [📖 README](04_physics/README.md) | 球-球碰撞、刚体动力学、四元数姿态积分 |
| 05_air_blowing | [📖 README](05_air_blowing/README.md) | 综合 MVP：四个内核串联，气嘴 → 力 → 力矩 → 刚体 |

```bash
# 快速开始
pip install -r requirements.txt
python 01_fundamentals/01_hello_warp.py
```

## 文档体系

### 学习文档

| 文档 | 内容 |
|------|------|
| [Warp快速学习指南](docs/Warp快速学习指南.md) | 从零学 Warp，10 个例子 + 学习节奏 |
| [GPU与仿真深入理解](docs/GPU与仿真深入理解.md) | CPU vs GPU 芯片架构、存储层级、PCIe 传输代价、张量视图 |
| [PhysX_vs_Newton](docs/PhysX_vs_Newton.md) | 两个物理引擎架构对比、数据路径差异、两条线设计原因 |
| [Newton学习路线](docs/Newton学习路线.md) | 0 基础学 Newton，五层递进，含求解器速查 |
| [求解器与碰撞深入](docs/求解器与碰撞深入.md) | 求解器本质、9 种求解器对比、碰撞管线、CCD 原理、多物理耦合 |

### 交互可视化

浏览器直接打开，无需服务器：

| 可视化 | 内容 |
|--------|------|
| [solver_explained.html](docs/solver_explained.html) | 求解器是什么、气流为什么不是求解器 |
| [newton_solvers.html](docs/newton_solvers.html) | Newton 9 种求解器全景对比 + 决策图 |
| [collision_pipeline.html](docs/collision_pipeline.html) | 碰撞检测发生在哪一帧、CCD 原理 |
| [multi_physics_scene.html](docs/multi_physics_scene.html) | 多物理场景拆解、耦合原理 |

### 各章可视化

| 章节 | 数据流图 | 浏览器动画 |
|------|---------|-----------|
| 01_fundamentals | hello_warp / arrays_and_types / classify_kernel | — |
| 02_math | vector_math / matrix_ops | — |
| 03_simulation | particles / gravity / cloth | particles / gravity / cloth |
| 04_physics | collision / rigid_body | collision / rigid_body |
| 05_air_blowing | — | air_blowing_pipeline |

### 外部链接

- [NVIDIA Warp 文档](https://nvidia.github.io/warp/)
- [Warp GitHub](https://github.com/NVIDIA/warp)
- [Newton 物理引擎](https://github.com/newton-physics/newton)
- [air-parcel-solver](https://github.com/DataMeshAI/air-parcel-solver) — 生产级参考项目（动量粒子 + LBM CFD）
