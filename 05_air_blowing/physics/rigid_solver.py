import warp as wp


@wp.kernel
def integrate_caps(
    pos: wp.array(dtype=wp.vec3),
    ori: wp.array(dtype=wp.quat),
    lin_vel: wp.array(dtype=wp.vec3),
    ang_vel: wp.array(dtype=wp.vec3),
    force: wp.array(dtype=wp.vec3),
    torque: wp.array(dtype=wp.vec3),
    mass: float,
    inertia_diag: wp.vec3,
    gravity: wp.vec3,
    dt: float,
    restitution: float,
    linear_damping: float,
    angular_damping: float,
    ground_y: float,
    cap_half_height: float,
):
    i = wp.tid()

    inv_mass = 1.0 / wp.max(mass, 1.0e-8)
    inv_inertia = wp.vec3(
        1.0 / wp.max(inertia_diag[0], 1.0e-8),
        1.0 / wp.max(inertia_diag[1], 1.0e-8),
        1.0 / wp.max(inertia_diag[2], 1.0e-8),
    )

    lin_acc = force[i] * inv_mass + gravity
    lin_vel[i] = (lin_vel[i] + lin_acc * dt) * linear_damping
    pos[i] = pos[i] + lin_vel[i] * dt

    ang_acc = wp.cw_mul(torque[i], inv_inertia)
    ang_vel[i] = (ang_vel[i] + ang_acc * dt) * angular_damping

    w = ang_vel[i]
    q = ori[i]
    qw = q[3]
    qx = q[0]
    qy = q[1]
    qz = q[2]

    dqw = 0.5 * (-w[0] * qx - w[1] * qy - w[2] * qz)
    dqx = 0.5 * (w[0] * qw + w[2] * qy - w[1] * qz)
    dqy = 0.5 * (w[1] * qw - w[2] * qx + w[0] * qz)
    dqz = 0.5 * (w[2] * qw + w[1] * qx - w[0] * qy)

    ori[i] = wp.normalize(
        wp.quat(
            qx + dqx * dt,
            qy + dqy * dt,
            qz + dqz * dt,
            qw + dqw * dt,
        )
    )

    bottom = pos[i][1] - cap_half_height
    if bottom < ground_y:
        pos[i] = wp.vec3(pos[i][0], ground_y + cap_half_height, pos[i][2])
        if lin_vel[i][1] < 0.0:
            lin_vel[i] = wp.vec3(
                lin_vel[i][0] * 0.8,
                -lin_vel[i][1] * restitution,
                lin_vel[i][2] * 0.8,
            )
        ang_vel[i] = ang_vel[i] * 0.85