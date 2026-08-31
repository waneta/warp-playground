"""
Isaac Sim bridge — 粒子/刚体仿真 3D 渲染通用工具。

每个仿真脚本（particles / cloth / collision / rigid_body）复用此模块，
不必重复编写 USD Stage 创建、PhysX 状态读写、Warp↔PhysX 数据搬运逻辑。

用法：在 Isaac Sim Python 环境中导入:
    from isaac.bridge import IsaacBridge, create_ground_plane
"""

from __future__ import annotations

import numpy as np
import warp as wp
from typing import Optional, Tuple


# ── 安全的 Isaac Sim 导入 ──────────────────────────────────────
def _try_import_omni():
    """延迟导入 omni 模块（仅在 Isaac Sim 环境中可用）。"""
    try:
        import omni  # noqa: F401
        import omni.physx  # noqa: F401
        from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema, Gf, Sdf
        return Usd, UsdGeom, UsdPhysics, PhysxSchema, Gf, Sdf
    except ImportError:
        return None


def is_isaac_available() -> bool:
    return _try_import_omni() is not None


# ── 场景搭建 ──────────────────────────────────────────────────
def create_ground_plane(stage, path: str = "/World/Ground"):
    """在 USD Stage 上创建静态地面碰撞平面。"""
    pxr = _try_import_omni()
    if pxr is None:
        return None
    UsdGeom, UsdPhysics, PhysxSchema = pxr.UsdGeom, pxr.UsdPhysics, pxr.PhysxSchema

    ground = UsdGeom.Plane.Define(stage, path)
    ground.AddScaleOp().Set((10.0, 1.0, 10.0))
    UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
    PhysxSchema.PhysxCollisionAPI.Apply(ground.GetPrim())
    return ground


def create_spheres(stage, n: int, radii: list[float], base_path: str = "/World/Sphere"):
    """创建 n 个球体刚体，返回 prim paths 列表。"""
    pxr = _try_import_omni()
    if pxr is None:
        return []
    UsdGeom, UsdPhysics = pxr.UsdGeom, pxr.UsdPhysics

    paths = []
    for i in range(n):
        path = f"{base_path}_{i}"
        sphere = UsdGeom.Sphere.Define(stage, path)
        sphere.AddRadiusAttr().Set(radii[i])
        UsdPhysics.RigidBodyAPI.Apply(sphere.GetPrim())
        UsdPhysics.CollisionAPI.Apply(sphere.GetPrim())
        paths.append(path)
    return paths


def create_boxes(stage, n: int, half_ext: float = 0.25, base_path: str = "/World/Box"):
    """创建 n 个立方体刚体。"""
    pxr = _try_import_omni()
    if pxr is None:
        return []
    UsdGeom, UsdPhysics = pxr.UsdGeom, pxr.UsdPhysics
    size = half_ext * 2

    paths = []
    for i in range(n):
        path = f"{base_path}_{i}"
        cube = UsdGeom.Cube.Define(stage, path)
        cube.AddSizeAttr().Set(size)
        UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        paths.append(path)
    return paths


# ── 物理状态读写 ──────────────────────────────────────────────
def read_rigid_body_states(stage, paths: list[str]
                           ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """从 USD/PhysX 读取刚体位姿和速度。

    Returns:
        pos (N,3), ori_xyzw (N,4), lin_vel (N,3), ang_vel (N,3)
        若 Isaac Sim 不可用则返回零数组。
    """
    pxr = _try_import_omni()
    if pxr is None:
        n = len(paths)
        return np.zeros((n, 3)), np.zeros((n, 4)), np.zeros((n, 3)), np.zeros((n, 3))

    n = len(paths)
    pos = np.zeros((n, 3), dtype=np.float32)
    ori = np.zeros((n, 4), dtype=np.float32)
    lv = np.zeros((n, 3), dtype=np.float32)
    av = np.zeros((n, 3), dtype=np.float32)

    for i, p in enumerate(paths):
        prim = stage.GetPrimAtPath(p)
        if not prim.IsValid():
            continue
        # 需要 omni.physx 提供的 API 读取刚体状态
        # 具体实现依赖 Isaac Sim 版本，此处提供骨架
        try:
            import omni.physx
            rb = omni.physx.get_rigid_body(prim)
            if rb is not None:
                pv = rb.get_position()
                qv = rb.get_orientation()  # (w, x, y, z)
                lvv = rb.get_linear_velocity()
                avv = rb.get_angular_velocity()
                pos[i] = [pv[0], pv[1], pv[2]]
                ori[i] = [qv[1], qv[2], qv[3], qv[0]]  # wxyz → xyzw
                lv[i] = [lvv[0], lvv[1], lvv[2]]
                av[i] = [avv[0], avv[1], avv[2]]
        except Exception:
            continue
    return pos, ori, lv, av


def apply_forces_to_bodies(stage, paths: list[str],
                           forces: np.ndarray, torques: np.ndarray):
    """将 Warp 计算的力/力矩施加到 PhysX 刚体。"""
    pxr = _try_import_omni()
    if pxr is None:
        return
    for i, p in enumerate(paths):
        prim = stage.GetPrimAtPath(p)
        if not prim.IsValid():
            continue
        try:
            import omni.physx
            rb = omni.physx.get_rigid_body(prim)
            if rb is not None:
                f = forces[i]
                t = torques[i]
                rb.add_force((float(f[0]), float(f[1]), float(f[2])))
                rb.add_torque((float(t[0]), float(t[1]), float(t[2])))
        except Exception:
            continue


# ── 便利初始化 ─────────────────────────────────────────────────
def init_warp():
    """初始化 Warp，选择最佳设备。"""
    wp.init()
    return "cuda" if wp.is_cuda_available() else "cpu"
