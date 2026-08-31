# 01_fundamentals — Warp 内核基础

三个例子，从零掌握 Warp GPU 编程的核心 API。

---

## 学习顺序

```
01_hello_warp.py  →  02_arrays_and_types.py  →  03_kernels.py
   (内核三要素)         (类型系统)               (设备函数/原子操作)
```

---

## 01_hello_warp.py — 第一个 GPU 内核

> 📊 可视化：[hello_warp_flow.html](hello_warp_flow.html)

**学什么**：Warp 程序的最小骨架。

| API | 作用 |
|-----|------|
| `@wp.kernel` | 声明一个 GPU 内核函数 |
| `wp.tid()` | 获取当前线程 ID（0 ~ N-1） |
| `wp.array(data, dtype, device)` | 把 NumPy 数组上传到 GPU 显存 |
| `wp.zeros(n, dtype, device)` | 在 GPU 上分配全零数组 |
| `wp.launch(kernel, dim=n, inputs=[...])` | 启动 n 个线程并行执行内核 |
| `.numpy()` | 把 GPU 数组拷回 CPU，变成 NumPy 数组 |

**内核代码**：

```python
@wp.kernel
def square(input: wp.array(dtype=float), output: wp.array(dtype=float)):
    i = wp.tid()
    output[i] = input[i] * input[i]
```

**核心心智模型**：一个 GPU 线程 = 一个数组元素。8 个线程同时跑，每个处理 `input[i]`。

**数据流五步模板**（所有 Warp 程序的固定模式）：

```
🖥 NumPy(CPU)  →  📤 wp.array(上传显存)  →  ⚡ wp.launch(GPU并行)  →  📥 结果在显存  →  🖥 .numpy(拷回CPU)
```

> `assert np.allclose(result, expected)` — 用 CPU 的 NumPy 结果校验 GPU 计算结果。`np.allclose` 允许微小浮点误差（而 `==` 可能因为第 15 位小数不同而误报）。

[🔗 打开可视化流程图](hello_warp_flow.html)

---

## 02_arrays_and_types.py — 类型系统

> 📊 可视化：[arrays_and_types_flow.html](arrays_and_types_flow.html)

**学什么**：Warp 的类型体系和数据在 GPU/CPU 之间怎么流转。

### 四个内核

| 内核 | 展示内容 |
|------|---------|
| `fill_float` | Python 标量 → GPU 广播到所有线程 |
| `add_int` | `dtype=int`（int32）逐元素加法 |
| `make_vectors` | `dtype=wp.vec3`，一个元素 = 一个三维向量 |
| `vector_lengths` | `wp.length()` — GPU 硬件数学指令 |

### `inputs` 参数规则

`inputs` 里的东西按顺序传给内核参数，但行为不同：

| 传入类型 | 内核中怎么用 | 例子 |
|---------|-------------|------|
| `wp.array` | 每线程用 `arr[tid()]` 取自己那一格 | `inputs=[floats, 3.14]` → `arr[i] = 3.14` |
| Python 标量 / `wp.vec3` | 所有线程共享同一个值（**广播**） | 一个 `3.14`，所有线程看到同一个值 |

> **"广播"（broadcast）**：一个值自动复制到所有线程，无需显式复制。就像 NumPy 的 `arr + 3.14` 把标量广播到整个数组。

### `dim` 参数

`dim=n` 就是启动 n 个线程。每个线程执行同一份内核代码，`wp.tid()` 返回 0 ~ n-1。如果数组有 n 个元素，`dim=n` 让每个线程处理一个元素。

### Warp 常用类型

| 类型 | 对应 CUDA | 寄存器占用 | 用途 |
|------|-----------|-----------|------|
| `float` | `float` (32-bit) | 1 个寄存器 (4B) | 标量：质量、密度、时间步长 |
| `int` | `int32_t` | 1 个寄存器 (4B) | 索引、计数、分类标签 |
| `wp.vec3` | `float3` | 3 个寄存器 (12B) | 位置、速度、力 |
| `wp.quat` | 四元数 | 4 个寄存器 (16B) | 刚体姿态旋转 |
| `wp.mat33` | 3×3 矩阵 | 9 个寄存器 (36B) | 旋转矩阵、惯量张量 |

> ⚡ **`wp.vec3` 是 GPU 原生类型**，直接映射到 CUDA 寄存器（`float3`），不是 Python 对象。NumPy 需要 `shape=(N,3)`，Warp 直接 `wp.array(dtype=wp.vec3)`，一个数组元素就是一个完整的三维向量。

### 类型转换速查

```python
# Python → Warp 标量
value = 3.14                           # Python float，传入内核自动转换

# NumPy → Warp 数组
arr = wp.array(np_array, dtype=float, device="cuda")

# Warp → NumPy（拷回 CPU）
result = arr.numpy()
```

### 辅助函数

`np.linspace(0.0, 1.0, n)` — 在 0 到 1 之间等间距取 n 个点。`n=6` 时输出 `[0. 0.2 0.4 0.6 0.8 1.]`。本例中用它验证 GPU ↔ CPU 数据来回传不丢精度。

[🔗 打开可视化流程图](arrays_and_types_flow.html)

---

## 03_kernels.py — 设备函数与原子操作

> 📊 可视化：[classify_kernel_flow.html](classify_kernel_flow.html)

**学什么**：内核的高级特性——代码复用、分支、线程安全累加。

### 三个新概念

#### 1. `@wp.func` — 设备函数

```python
@wp.func
def clamp_to_unit(x: float) -> float:
    if x < 0.0:  return 0.0
    if x > 1.0:  return 1.0
    return x
```

只能在 GPU 上调用（内核或其他 `@wp.func` 里），类似于 CUDA 的 `__device__` 函数。

| | `@wp.kernel` | `@wp.func` |
|---|---|---|
| 谁调用 | Python `wp.launch` | 内核 / 其他 `@wp.func` |
| 有 `wp.tid()` | ✅ 有 | ❌ 没有 |
| 类比 | `__global__` | `__device__` |

#### 2. 分支发散（Warp Divergence）

```python
if v < 0.0:
    category[i] = 0       # 路径 A
elif v <= 1.0:
    category[i] = 1       # 路径 B
else:
    category[i] = 2       # 路径 C
```

GPU 以 **warp（32 个线程）** 为单位执行，一个 warp 共享一个指令指针。如果 32 个线程走了不同的分支，GPU 会**串行**执行所有路径，走不到那条路的线程原地空转。

> 类比军训教官：一个教官（指令指针）指挥 32 个兵（warp），教官一次只能喊一种口令。如果 32 个兵需要做三种不同动作，教官只能轮流喊三种口令——每次只有部分兵在动，其余干站着。

- **轻量分支**（每路一行赋值）：无所谓，代价≈零
- **重分支**（每路 100 行计算）：用排序拆分数据、或用 `wp.max`/`wp.clamp`/`wp.select` 等无分支指令替代
- **`if i >= n: return` 做越界保护**：只有边界 warp 发散，代价极小

#### 3. `wp.atomic_add` — 原子累加

```python
wp.atomic_add(counts, cat, 1)   # counts[cat] += 1，线程安全
```

多个线程同时写同一个内存地址时，保证"读-改-写"是不可分割的硬件操作。计数器、直方图、求和归约的必备工具。

### `classify` 内核数据流

```
输入 [-0.5, 0.0, 0.25, 0.75, 1.0, 1.5, 2.0, -1.0]
     │
     ▼  8 个线程并行，每个判断自己的值
     │
     ├── v < 0  ──→ category = 0, clamped = 0.0    （2 个：-0.5, -1.0）
     ├── v∈[0,1] → category = 1, clamped = v       （4 个：0.0, 0.25, 0.75, 1.0）
     └── v > 1  ──→ category = 2, clamped = 1.0    （2 个：1.5, 2.0）
```

[🔗 打开可视化流程图](classify_kernel_flow.html)

---

## 深入理解：GPU 编程核心概念

### GPU 存储层级

GPU 上的数据存在不同速度的"仓库"里：

```
⚡ 寄存器 (Register) — 最快，零延迟
   每线程 ~255 个，每个 32-bit (4 字节)
   wp.vec3 = 3 个寄存器，wp.quat = 4 个

📋 共享内存 (Shared Memory) — 次快，~30 时钟周期
   同一线程块内共享

📦 显存 (VRAM) — 最慢，~600 时钟周期
   RTX 4090: 24 GB，wp.array 分配的数据都在这里
```

**`wp.array` 永远在显存上**。内核执行时，数据从显存加载到寄存器，在寄存器里计算，结果写回显存。寄存器里的临时变量内核执行完就没了，但显存里的 `wp.array` 数据持久存在。

> 寄存器不够用时会**溢出（register spill）**到显存——编译器自动处理，性能会降但不会报错。Warp "一个线程一个元素"的模式天然寄存器友好，物理仿真里很少溢出。

### CPU ↔ GPU 数据传输

CPU 和 GPU 是两个独立的岛，中间隔一条 PCIe 总线（桥）：

```
🖥 CPU 内存    ═══PCIe≈32GB/s═══    🎮 GPU 显存
```

数据传输过桥是 GPU 编程最大的性能瓶颈之一。**三条铁律**：

1. **减少来回次数**：数据一次性传上去，在 GPU 上跑完所有计算，最后一次取回
2. **计算量不够大就别用 GPU**：8 个元素传输成本 > 计算收益，NumPy 更划算
3. **内核间不跨桥**：多个内核串联执行时全在 GPU 上，中间不传回 CPU

> 看 `05_air_blowing/main.py`：720 步仿真，数组初始化时传一次，中间 720 次内核调用全在 GPU 上，只在关键步取回日志数据。

### 内核缓存机制

Warp 是 **JIT 编译器**——第一次运行 `@wp.kernel` 时编译成 CUDA 二进制，存到 `~/.cache/warp/`。

```
第一次运行：Python → JIT编译(362ms) → 存缓存 → 执行
第二次运行：Python → 代码没变？→ 直接读缓存(0.36ms) → 执行
```

快了 **1000 倍**。只要内核代码有任何字符变化，哈希改变，触发重新编译。

---

## 快速上手

```bash
# 1. 装依赖
pip install warp-lang numpy

# 2. 按顺序跑
python 01_fundamentals/01_hello_warp.py
python 01_fundamentals/02_arrays_and_types.py
python 01_fundamentals/03_kernels.py
```

没 GPU 也能跑——Warp 自动回退到 CPU。

## 相关文档

- [Warp快速学习指南](../docs/Warp快速学习指南.md)
- [NVIDIA Warp 官方文档](https://nvidia.github.io/warp/)
