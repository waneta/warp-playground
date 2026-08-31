import warp as wp


@wp.kernel
def compute_aero_torque(
    cap_ori: wp.array(dtype=wp.quat),
    force: wp.array(dtype=wp.vec3),
    pressure_center_local: wp.vec3,
    torque_out: wp.array(dtype=wp.vec3),
):
    i = wp.tid()

    arm_world = wp.quat_rotate(cap_ori[i], pressure_center_local)
    torque_out[i] = wp.cross(arm_world, force[i])