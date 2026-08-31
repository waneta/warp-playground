import warp as wp


@wp.kernel
def compute_aero_force(
    air_vel: wp.array(dtype=wp.vec3),
    cap_vel: wp.array(dtype=wp.vec3),
    cap_ori: wp.array(dtype=wp.quat),
    local_axis: wp.vec3,
    air_density: float,
    drag_coeff: float,
    area_front: float,
    area_side_ratio: float,
    force_out: wp.array(dtype=wp.vec3),
):
    i = wp.tid()

    v_rel = air_vel[i] - cap_vel[i]
    speed = wp.length(v_rel)
    if speed < 1.0e-6:
        force_out[i] = wp.vec3(0.0, 0.0, 0.0)
        return

    flow_dir = v_rel / speed
    axis_world = wp.quat_rotate(cap_ori[i], local_axis)
    alignment = wp.abs(wp.dot(axis_world, flow_dir))

    area_side = area_front * area_side_ratio
    area_eff = area_side + (area_front - area_side) * alignment

    factor = 0.5 * air_density * drag_coeff * area_eff * speed
    force_out[i] = v_rel * factor