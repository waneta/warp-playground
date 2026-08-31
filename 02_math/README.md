# 02_math — GPU 数学运算

Warp 内置向量/矩阵/四元数类型，所有运算都编译成 GPU 硬件指令。

---

## 学习顺序

```
01_vector_math.py  →  02_matrix_ops.py
  (向量/四元数)         (矩阵/变换)
```

---

## 01_vector_math.py — 向量运算与四元数

> 📊 可视化：[vector_math_flow.html](vector_math_flow.html)

**学什么**：`wp.vec3` 的加减、点积、叉积、归一化，以及 `wp.quat_rotate` 旋转。

### 四个内核

| 内核 | 做什么 | 关键 API |
|------|--------|---------|
| `vec3_arithmetic` | 逐元素加减、点积、叉积 | `+`, `-`, `wp.dot`, `wp.cross` |
| `normalise_and_project` | 求模长 + 归一化 | `wp.length`, `wp.normalize` |
| `rotate_points` | 用四元数旋转点 | `wp.quat_rotate(q, v)` |
| `trig_ops` | 三角函数 | `wp.sin`, `wp.cos` |

### 核心概念

#### 向量运算（Kernel 1）

```python
a = wp.vec3(1, 0, 0)    # x 轴单位向量
b = wp.vec3(0, 1, 0)    # y 轴单位向量

a + b      → (1, 1, 0)   # 向量加法
wp.dot(a, b)   → 0.0        # 点积：垂直 → 0
wp.cross(a, b) → (0, 0, 1)  # 叉积：右手定则 → z 轴
```

> `wp.dot` / `wp.cross` 在 GPU 上就是一条 FMA（乘加融合）指令，不是 Python 函数调用。

#### 归一化（Kernel 2）

```python
v = wp.vec3(3, 4, 0)
wp.length(v)     → 5.0
wp.normalize(v)  → (0.6, 0.8, 0)  # 单位向量
```

归零向量做归一化需要防除零——代码里用 `if lengths[i] > 0.0` 保护。

#### 四元数旋转（Kernel 3）⭐

```python
# 90° 绕 Z 轴旋转：(1,0,0) → (0,1,0)
half = np.pi / 4                            # 半角
q = wp.quat(0, 0, sin(half), cos(half))     # 绕 Z 轴旋转的四元数
rotated = wp.quat_rotate(q, wp.vec3(1, 0, 0))  # → (0, 1, 0)
```

`wp.quat_rotate(q, v)` 等价于 $q v q^{-1}$，GPU 上直接展开成乘加运算，无分支。

### 输出

```
a + b:  (1,1,0), (0,1,1), (1,2,1)
a · b:  [0. 0. 1.]
a × b:  (0,0,1), (1,0,0), (-1,1,0)

Lengths: [5. 5. 3.]
Unit vectors: (0.6, 0.8, 0), (0, 0, 1), (0.33, 0.67, 0.67)

90° Z-rotation of (1,0,0) → (0, 1, 0)  ✓

Angle | sin      | cos
0.000 | 0.0000   | 1.0000
0.524 | 0.5000   | 0.8660
0.785 | 0.7071   | 0.7071
1.047 | 0.8660   | 0.5000
1.571 | 1.0000   | 0.0000
```

> 在 `05_air_blowing` 里，**每一帧**都在用 `wp.quat_rotate` 把瓶盖的局部坐标系（对称轴方向、压力中心）转到世界坐标系，再算气动力。

[🔗 打开可视化流程图](vector_math_flow.html)

---

## 02_matrix_ops.py — 矩阵运算与变换

> 📊 可视化：[matrix_ops_flow.html](matrix_ops_flow.html)

**学什么**：`wp.mat33` 矩阵×向量、转置，以及 `wp.transform` 做平移+旋转。

### 三个内核

| 内核 | 做什么 | 关键 API |
|------|--------|---------|
| `mat33_mul_vec3` | 矩阵 × 向量 | `matrices[i] * vectors[i]` |
| `mat33_transpose` | 矩阵转置 | `wp.transpose(mat)` |
| `apply_transform` | 对点施加变换（平移+旋转） | `wp.transform_point(tf, pt)` |

### 核心概念

#### mat33 × vec3（Kernel 1）

```python
# 单位矩阵 × 向量 = 向量本身
I = [[1,0,0], [0,1,0], [0,0,1]]
I × (1,2,3) = (1,2,3)  # 不变
```

直接用 `*` 运算符，和数学写法一样。

#### wp.transform（Kernel 3）⭐

这是 Warp 为 3D 仿真量身定做的复合变换类型：

```python
p = wp.vec3(1.0, 2.0, 3.0)    # 平移向量
q = wp.quat_identity()          # 无旋转
tf = wp.transform(p, q)         # 打包成变换

# 对点 (0,0,0) 施加变换 → (1, 2, 3)
wp.transform_point(tf, wp.vec3(0,0,0))  → (1, 2, 3)
```

一个 `wp.transform` 把**平移 + 旋转 + 缩放**打包在一起，一次函数调用完成。`05_air_blowing` 的刚体求解器里就是用四元数做旋转、`wp.vec3` 做平移，等价于这套操作。

[🔗 打开可视化流程图](matrix_ops_flow.html)

### 输出

```
I × v:
  (1,2,3), (4,5,6), (7,8,9), (0,-1,2)  ← 单位矩阵，结果=输入 ✓

Transposed:
  [[1,4,7], [2,5,8], [3,6,9]]  ← 原矩阵 [[1,2,3],[4,5,6],[7,8,9]]

Translated points:
  (1,2,3), (2,2,3)  ← (0,0,0)+(1,2,3) 和 (1,0,0)+(1,2,3) ✓
```

---

## 和 01_fundamentals 的关系

| 01_fundamentals | 02_math |
|-----------------|---------|
| `wp.vec3(x,y,z)` 创建向量 | `wp.dot` / `wp.cross` / `wp.normalize` 操作向量 |
| `wp.tid()` 线程索引 | 每线程拿自己的向量/矩阵做运算 |
| 标量 `float` 类型 | `wp.mat33` / `wp.quat` / `wp.transform` 复合类型 |
| `@wp.kernel` + `wp.launch` | 完全相同的启动模式 |

---

## 快速上手

```bash
python 02_math/01_vector_math.py
python 02_math/02_matrix_ops.py
```

## 相关文档

- [01_fundamentals/README.md](../01_fundamentals/README.md) — 内核基础（先修）
- [Warp快速学习指南](../docs/Warp快速学习指南.md)
- [NVIDIA Warp 官方文档](https://nvidia.github.io/warp/)
