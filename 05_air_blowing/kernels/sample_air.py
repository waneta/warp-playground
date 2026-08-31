import warp as wp


@wp.kernel
def sample_air_velocity(
    cap_pos: wp.array(dtype=wp.vec3),
    nozzle_pos: wp.vec3,
    nozzle_dir: wp.vec3,
    nozzle_tube_length: float,
    exit_speed: float,
    nozzle_radius: float,
    axial_decay: float,
    radial_sigma: float,
    disturbance_amp: float,
    disturbance_freq: float,
    time_sec: float,
    air_vel_out: wp.array(dtype=wp.vec3),
):
    i = wp.tid()

    emit_pos = nozzle_pos + nozzle_dir * nozzle_tube_length
    rel = cap_pos[i] - emit_pos
    axial = wp.dot(rel, nozzle_dir)
    if axial <= 0.0:
        air_vel_out[i] = wp.vec3(0.0, 0.0, 0.0)
        return

    radial_vec = rel - nozzle_dir * axial
    radial = wp.length(radial_vec)

    if radial > nozzle_radius * 5.0:
        air_vel_out[i] = wp.vec3(0.0, 0.0, 0.0)
        return

    sigma = wp.max(radial_sigma, 1.0e-4)
    gaussian = wp.exp(-(radial * radial) / (2.0 * sigma * sigma))
    decay = wp.exp(-axial_decay * axial)
    speed = exit_speed * gaussian * decay

    # Add mild time-varying turbulence with radial/axial phase offsets.
    phase_1 = disturbance_freq * (time_sec + 0.2 * axial) + 40.0 * radial
    phase_2 = disturbance_freq * 1.7 * (time_sec - 0.1 * radial) + 30.0 * axial
    turb = disturbance_amp * speed * (0.6 * wp.sin(phase_1) + 0.4 * wp.sin(phase_2))

    speed_axial = wp.max(speed + turb, 0.0)

    if radial > 1.0e-6:
        radial_dir = radial_vec / radial
    else:
        radial_dir = wp.vec3(0.0, 0.0, 0.0)

    swirl_dir = wp.cross(nozzle_dir, radial_dir)
    lateral_strength = 0.2 * turb

    air_vel_out[i] = nozzle_dir * speed_axial + radial_dir * lateral_strength + swirl_dir * (0.15 * turb)