# Isaac Sim 3D 渲染桥接

## 用法

```bash
# 刚体动力学
/path/to/isaac-sim/python.sh 04_physics/isaac/run_rigid_body_isaac.py

# 球-球碰撞（TODO）
# /path/to/isaac-sim/python.sh 04_physics/isaac/run_collision_isaac.py
```

无 Isaac Sim 时，加 `--no-isaac` 回退控制台模式：

```bash
python 04_physics/isaac/run_rigid_body_isaac.py --no-isaac
```

## 架构

```
Warp 内核算物理 → 读 PhysX 刚体状态 → 施加力/力矩 → PhysX 步进 → Isaac Sim 渲染
```

公共工具函数在 [isaac_bridge.py](../../isaac_bridge.py)。
