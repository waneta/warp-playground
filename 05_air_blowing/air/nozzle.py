from dataclasses import dataclass

import warp as wp


@dataclass
class NozzleParams:
    position: tuple[float, float, float]
    direction: tuple[float, float, float]
    exit_speed: float
    radius: float
    axial_decay: float
    radial_sigma: float


def vec3_from_tuple(value: tuple[float, float, float]) -> wp.vec3:
    return wp.vec3(float(value[0]), float(value[1]), float(value[2]))


def normalized_direction(direction: tuple[float, float, float]) -> wp.vec3:
    d = vec3_from_tuple(direction)
    norm = wp.length(d)
    if norm < 1.0e-8:
        raise ValueError("Nozzle direction must be non-zero")
    return d / norm