static inline float abs_float(float value) {
    return value < 0.0f ? -value : value;
}

static __attribute__((noinline)) bool obb_aabb_intersects(
    const obb_t& obb,
    const aabb_t& aabb) {

    const float epsilon = 1.0e-6f;

    const float b_center[3] = {
        0.5f * (aabb.min_x + aabb.max_x),
        0.5f * (aabb.min_y + aabb.max_y),
        0.5f * (aabb.min_z + aabb.max_z)
    };

    const float b_extent[3] = {
        0.5f * (aabb.max_x - aabb.min_x),
        0.5f * (aabb.max_y - aabb.min_y),
        0.5f * (aabb.max_z - aabb.min_z)
    };

    // R[i][j] is the dot product of OBB axis i and AABB axis j.
    float rotation[3][3];
    float abs_rotation[3][3];

    for (uint32_t i = 0; i < 3; ++i) {
        for (uint32_t j = 0; j < 3; ++j) {
            rotation[i][j] = obb.rotation[j * 3 + i];
            abs_rotation[i][j] =
                abs_float(rotation[i][j]) + epsilon;
        }
    }

    const float displacement[3] = {
        b_center[0] - obb.center[0],
        b_center[1] - obb.center[1],
        b_center[2] - obb.center[2]
    };

    // Express center displacement in the OBB coordinate frame.
    float t[3];
    for (uint32_t i = 0; i < 3; ++i) {
        t[i] =
            displacement[0] * rotation[i][0] +
            displacement[1] * rotation[i][1] +
            displacement[2] * rotation[i][2];
    }

    // Test the three OBB face normals.
    for (uint32_t i = 0; i < 3; ++i) {
        const float radius_b =
            b_extent[0] * abs_rotation[i][0] +
            b_extent[1] * abs_rotation[i][1] +
            b_extent[2] * abs_rotation[i][2];

        if (abs_float(t[i]) > obb.half_extents[i] + radius_b) {
            return false;
        }
    }

    // Test the three AABB face normals.
    for (uint32_t j = 0; j < 3; ++j) {
        const float projected_center = abs_float(displacement[j]);

        const float radius_a =
            obb.half_extents[0] * abs_rotation[0][j] +
            obb.half_extents[1] * abs_rotation[1][j] +
            obb.half_extents[2] * abs_rotation[2][j];

        if (projected_center > b_extent[j] + radius_a) {
            return false;
        }
    }

    // Test the nine cross-product axes: OBB_i x AABB_j.
    for (uint32_t i = 0; i < 3; ++i) {
        const uint32_t i1 = (i + 1) % 3;
        const uint32_t i2 = (i + 2) % 3;

        for (uint32_t j = 0; j < 3; ++j) {
            const uint32_t j1 = (j + 1) % 3;
            const uint32_t j2 = (j + 2) % 3;

            const float radius_a =
                obb.half_extents[i1] * abs_rotation[i2][j] +
                obb.half_extents[i2] * abs_rotation[i1][j];

            const float radius_b =
                b_extent[j1] * abs_rotation[i][j2] +
                b_extent[j2] * abs_rotation[i][j1];

            const float projected_center = abs_float(
                t[i2] * rotation[i1][j] -
                t[i1] * rotation[i2][j]);

            if (projected_center > radius_a + radius_b) {
                return false;
            }
        }
    }

    return true;
}

// -----------------------------------------------------------------------------
