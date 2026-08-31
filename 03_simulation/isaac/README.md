# Isaac Sim 3D 渲染桥接

## 用法

需要 Isaac Sim 环境。**务必先 `conda deactivate`**（conda 环境会干扰 Isaac Sim 的 Python 路径）。

在仓库根目录运行：

```bash
# 粒子系统
/path/to/isaac-sim/python.sh 03_simulation/isaac/run_particles_isaac.py

# 布料（TODO）
# /path/to/isaac-sim/python.sh 03_simulation/isaac/run_cloth_isaac.py
```

无 Isaac Sim 时，加 `--no-isaac` 回退控制台模式：

```bash
python 03_simulation/isaac/run_particles_isaac.py --no-isaac
```

## 架构

```
Warp 内核算物理 → 读 PhysX 刚体状态 → 施加力/力矩 → PhysX 步进 → Isaac Sim 渲染
```

公共工具函数在 [isaac_bridge.py](../../isaac_bridge.py)，避免每个脚本重复编写 USD Stage 管理逻辑。
