#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include <vortex2.h>
#include <VX_types.h>

#include "common.h"

#define RT_CHECK(_expr)                                      \
    do {                                                     \
        int _ret = (_expr);                                  \
        if (_ret != 0) {                                     \
            std::cerr << "Error: '" << #_expr                \
                      << "' returned " << _ret << std::endl; \
            cleanup();                                       \
            return 1;                                        \
        }                                                    \
    } while (false)

static vx_device_h device = nullptr;
static vx_buffer_h scenes_buffer = nullptr;
static vx_buffer_h rays_buffer = nullptr;
static vx_buffer_h results_buffer = nullptr;
static vx_buffer_h obbs_buffer = nullptr;
static vx_buffer_h obstacles_buffer = nullptr;
static vx_queue_h queue = nullptr;
static vx_module_h module = nullptr;
static vx_kernel_h kernel = nullptr;

static void cleanup() {
    if (device) {
        if (scenes_buffer) vx_buffer_release(scenes_buffer);
        if (rays_buffer) vx_buffer_release(rays_buffer);
        if (results_buffer) vx_buffer_release(results_buffer);
        if (obbs_buffer) vx_buffer_release(obbs_buffer);
        if (obstacles_buffer) vx_buffer_release(obstacles_buffer);
        if (kernel) vx_kernel_release(kernel);
        if (module) vx_module_release(module);
        if (queue) vx_queue_release(queue);
        vx_device_dump_perf(device, stdout);
        vx_device_release(device);
    }
}

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kEpsilon = 1.0e-6f;
constexpr uint32_t kSceneHeaderOffset = 32;
constexpr uint32_t kSceneBytes =
    kSceneHeaderOffset +
    NUM_OBSTACLES * VX_BVH_INSTANCE_STRIDE +
    VX_BVH_LEAF_HDR_BYTES +
    VX_BVH_PROC_AABB_BYTES;
constexpr uint32_t kSceneStride = (kSceneBytes + 63u) & ~63u;

struct mat4_t {
    float m[4][4];
};

struct link_ray_t {
    ray_data_t ray;
    float radius;
    float expansion[3];
    uint32_t longitudinal_axis;
    uint32_t false_positive_axis;
};

mat4_t identity_matrix() {
    mat4_t result{};
    for (uint32_t i = 0; i < 4; ++i)
        result.m[i][i] = 1.0f;
    return result;
}

mat4_t multiply(const mat4_t& a, const mat4_t& b) {
    mat4_t result{};
    for (uint32_t i = 0; i < 4; ++i) {
        for (uint32_t j = 0; j < 4; ++j) {
            for (uint32_t k = 0; k < 4; ++k)
                result.m[i][j] += a.m[i][k] * b.m[k][j];
        }
    }
    return result;
}

mat4_t give_dh(float d, float r, float theta, float alpha) {
    const float ct = std::cos(theta);
    const float st = std::sin(theta);
    const float ca = std::cos(alpha);
    const float sa = std::sin(alpha);

    mat4_t result = identity_matrix();

    result.m[0][0] = ct;
    result.m[0][1] = -ca * st;
    result.m[0][2] = sa * st;
    result.m[0][3] = r * ct;

    result.m[1][0] = st;
    result.m[1][1] = ca * ct;
    result.m[1][2] = -sa * ct;
    result.m[1][3] = r * st;

    result.m[2][0] = 0.0f;
    result.m[2][1] = sa;
    result.m[2][2] = ca;
    result.m[2][3] = d;

    return result;
}

void set_obb(obb_t& obb, const mat4_t& transform,
             const float dimensions[3]) {
    for (uint32_t i = 0; i < 3; ++i) {
        obb.center[i] = transform.m[i][3];
        obb.half_extents[i] = dimensions[i] * 0.5f;

        for (uint32_t j = 0; j < 3; ++j)
            obb.rotation[i * 3 + j] = transform.m[i][j];
    }
}

void generate_jaco_obbs(const float q[7], obb_t* obbs) {
    constexpr float dimensions[7][3] = {
        {0.100f, 0.091f, 0.160f},
        {0.494f, 0.083f, 0.053f},
        {0.250f, 0.064f, 0.100f},
        {0.072f, 0.064f, 0.096f},
        {0.084f, 0.066f, 0.100f},
        {0.092f, 0.116f, 0.110f},
        {0.084f, 0.089f, 0.1535f}
    };

    mat4_t base = identity_matrix();
    base.m[2][3] = dimensions[6][2] * 0.5f;
    set_obb(obbs[0], base, dimensions[6]);

    const mat4_t dh01 = give_dh(0.1535f, 0.0f, 0.0f, 0.0f);
    const mat4_t dh1e = give_dh(0.080f, 0.0f, q[1], 0.0f);

    const mat4_t dh12 =
        give_dh(0.1185f, 0.0f, q[1], -kPi * 0.5f);
    const mat4_t dh2e =
        give_dh(-0.029f, 0.206f, q[2], 0.0f);

    const mat4_t dh23 =
        give_dh(0.0f, 0.410f, q[2], 0.0f);
    const mat4_t dh3e =
        give_dh(0.014f, -0.080f, -kPi * 0.5f + q[3],
                -kPi * 0.5f);

    const mat4_t dh34 =
        give_dh(0.01125f, 0.0f, q[3], -kPi * 0.5f);
    const mat4_t dh4e =
        give_dh(0.207f, 0.0f, q[4], 0.0f);

    const mat4_t dh4ed = multiply(
        give_dh(0.050f, 0.0f, 0.0f, 0.61f),
        give_dh(0.0f, 0.014f, -kPi * 0.5f, 0.0f));

    const mat4_t dh45 =
        give_dh(0.207f + 0.0658f, 0.0f, q[4], kPi + 0.9599f);

    const mat4_t dh5e =
        give_dh(-0.028f, 0.01968f, kPi * 0.5f, 0.0f);
    const mat4_t dh5ed =
        give_dh(-0.050f, 0.010f, -q[5], 0.0f);

    const mat4_t dh56 = multiply(
        give_dh(-0.028f, 0.01968f, kPi * 0.5f, 0.0f),
        give_dh(0.0f, 0.0f, -q[5], 0.0f));

    const mat4_t dh6e = multiply(
        give_dh(0.0f, 0.0f, -kPi * 0.5f, 0.9599f),
        give_dh(-0.0658f, -0.0343f, kPi * 0.5f, 0.0f));

    const mat4_t dh6ed =
        give_dh(-0.055f, 0.0f, -q[6], 0.0f);

    const mat4_t transforms[6] = {
        multiply(dh01, dh1e),
        multiply(multiply(dh01, dh12), dh2e),
        multiply(multiply(multiply(dh01, dh12), dh23), dh3e),
        multiply(
            multiply(multiply(multiply(dh01, dh12), dh23), dh34),
            multiply(dh4e, dh4ed)),
        multiply(
            multiply(
                multiply(multiply(dh01, dh12), dh23), dh34),
            multiply(dh45, multiply(dh5e, dh5ed))),
        multiply(
            multiply(
                multiply(
                    multiply(multiply(dh01, dh12), dh23), dh34),
                dh45),
            multiply(dh56, multiply(dh6e, dh6ed)))
    };

    for (uint32_t link = 0; link < 6; ++link)
        set_obb(obbs[link + 1], transforms[link], dimensions[link]);
}

float abs_float(float value) {
    return value < 0.0f ? -value : value;
}

bool obb_aabb_intersects(const obb_t& obb, const aabb_t& aabb) {
    const float a[3] = {
        obb.half_extents[0],
        obb.half_extents[1],
        obb.half_extents[2]
    };

    const float b[3] = {
        (aabb.max_x - aabb.min_x) * 0.5f,
        (aabb.max_y - aabb.min_y) * 0.5f,
        (aabb.max_z - aabb.min_z) * 0.5f
    };

    const float center[3] = {
        (aabb.min_x + aabb.max_x) * 0.5f,
        (aabb.min_y + aabb.max_y) * 0.5f,
        (aabb.min_z + aabb.max_z) * 0.5f
    };

    const float displacement[3] = {
        center[0] - obb.center[0],
        center[1] - obb.center[1],
        center[2] - obb.center[2]
    };

    float rotation[3][3];
    float abs_rotation[3][3];
    float t[3];

    for (uint32_t i = 0; i < 3; ++i) {
        t[i] = 0.0f;
        for (uint32_t j = 0; j < 3; ++j) {
            rotation[i][j] = obb.rotation[j * 3 + i];
            abs_rotation[i][j] =
                abs_float(rotation[i][j]) + kEpsilon;
            t[i] += displacement[j] * rotation[i][j];
        }
    }

    for (uint32_t i = 0; i < 3; ++i) {
        const float radius_b =
            b[0] * abs_rotation[i][0] +
            b[1] * abs_rotation[i][1] +
            b[2] * abs_rotation[i][2];
        if (abs_float(t[i]) > a[i] + radius_b)
            return false;
    }

    for (uint32_t j = 0; j < 3; ++j) {
        const float radius_a =
            a[0] * abs_rotation[0][j] +
            a[1] * abs_rotation[1][j] +
            a[2] * abs_rotation[2][j];
        if (abs_float(displacement[j]) > b[j] + radius_a)
            return false;
    }

    for (uint32_t i = 0; i < 3; ++i) {
        const uint32_t i1 = (i + 1) % 3;
        const uint32_t i2 = (i + 2) % 3;

        for (uint32_t j = 0; j < 3; ++j) {
            const uint32_t j1 = (j + 1) % 3;
            const uint32_t j2 = (j + 2) % 3;

            const float radius_a =
                a[i1] * abs_rotation[i2][j] +
                a[i2] * abs_rotation[i1][j];

            const float radius_b =
                b[j1] * abs_rotation[i][j2] +
                b[j2] * abs_rotation[i][j1];

            const float projected_distance =
                abs_float(
                    t[i2] * rotation[i1][j] -
                    t[i1] * rotation[i2][j]);

            if (projected_distance > radius_a + radius_b)
                return false;
        }
    }

    return true;
}

aabb_t make_small_box(const float center[3], float half_size) {
    return {
        center[0] - half_size,
        center[1] - half_size,
        center[2] - half_size,
        center[0] + half_size,
        center[1] + half_size,
        center[2] + half_size
    };
}

void obb_local_to_world(const obb_t& obb, const float local[3],
                        float world[3]) {
    for (uint32_t i = 0; i < 3; ++i) {
        world[i] = obb.center[i];
        for (uint32_t j = 0; j < 3; ++j)
            world[i] += obb.rotation[i * 3 + j] * local[j];
    }
}

link_ray_t make_link_ray(const obb_t& obb) {
    link_ray_t result{};

    uint32_t longitudinal = 0;
    for (uint32_t i = 1; i < 3; ++i) {
        if (obb.half_extents[i] > obb.half_extents[longitudinal])
            longitudinal = i;
    }

    uint32_t transverse = (longitudinal + 1) % 3;
    const uint32_t other = (longitudinal + 2) % 3;

    if (obb.half_extents[other] < obb.half_extents[transverse])
        transverse = other;

    const uint32_t remaining =
        3 - longitudinal - transverse;

    float axis[3];
    for (uint32_t i = 0; i < 3; ++i)
        axis[i] = obb.rotation[i * 3 + longitudinal];

    for (uint32_t i = 0; i < 3; ++i) {
        result.ray.direction[i] = axis[i];
        result.ray.origin[i] =
            obb.center[i] - axis[i] * obb.half_extents[longitudinal];
    }

    result.ray.tmin = 0.0f;
    result.ray.tmax = 2.0f * obb.half_extents[longitudinal];

    result.radius = std::sqrt(
        obb.half_extents[transverse] * obb.half_extents[transverse] +
        obb.half_extents[remaining] * obb.half_extents[remaining]);

    for (uint32_t i = 0; i < 3; ++i) {
        result.expansion[i] =
            std::fabs(obb.rotation[i * 3 + transverse]) *
                obb.half_extents[transverse] +
            std::fabs(obb.rotation[i * 3 + remaining]) *
                obb.half_extents[remaining];
    }

    result.longitudinal_axis = longitudinal;
    result.false_positive_axis = transverse;
    return result;
}

aabb_t expand_obstacle(
    const aabb_t& box,
    const float expansion[3]) {
    return {
        box.min_x - expansion[0],
        box.min_y - expansion[1],
        box.min_z - expansion[2],
        box.max_x + expansion[0],
        box.max_y + expansion[1],
        box.max_z + expansion[2]
    };
}

void emit_instance(uint8_t* out, const aabb_t& expanded,
                   uint32_t blas_offset, uint32_t obstacle_id) {
    const float center[3] = {
        (expanded.min_x + expanded.max_x) * 0.5f,
        (expanded.min_y + expanded.max_y) * 0.5f,
        (expanded.min_z + expanded.max_z) * 0.5f
    };

    const float half[3] = {
        (expanded.max_x - expanded.min_x) * 0.5f,
        (expanded.max_y - expanded.min_y) * 0.5f,
        (expanded.max_z - expanded.min_z) * 0.5f
    };

    float* xform = reinterpret_cast<float*>(out);
    for (uint32_t axis = 0; axis < 3; ++axis) {
        for (uint32_t column = 0; column < 4; ++column)
            xform[axis * 4 + column] = 0.0f;

        xform[axis * 4 + axis] = 1.0f / half[axis];
        xform[axis * 4 + 3] = -center[axis] / half[axis];
    }

    *reinterpret_cast<uint32_t*>(out + VX_BVH_INSTANCE_BLAS_OFF) =
        blas_offset;
    *reinterpret_cast<uint32_t*>(out + VX_BVH_INSTANCE_CUSTOM_ID) =
        obstacle_id;
    *reinterpret_cast<uint32_t*>(out + VX_BVH_INSTANCE_ID_OFFSET) =
        obstacle_id + 1;
    *reinterpret_cast<uint32_t*>(out + VX_BVH_INSTANCE_CULL_MASK) =
        0xffu;
}

void build_scene(uint8_t* scene_data, const aabb_t* obstacles,
                 const float expansion[3]) {
    std::memset(scene_data, 0, kSceneBytes);

    const uint32_t blas_offset =
        kSceneHeaderOffset + NUM_OBSTACLES * VX_BVH_INSTANCE_STRIDE;

    uint32_t* header = reinterpret_cast<uint32_t*>(scene_data);
    header[0] = VX_BVH_SCENE_HDR_BYTES;
    header[1] = VX_BVH_SCENE_KIND;
    header[2] = kSceneBytes;
    header[3] = 2;

    uint32_t* root = reinterpret_cast<uint32_t*>(
        scene_data + VX_BVH_SCENE_HDR_BYTES);
    root[0] = VX_BVH_KIND_LEAF_INST |
              (NUM_OBSTACLES << VX_BVH_COUNT_SHIFT);

    for (uint32_t i = 0; i < NUM_OBSTACLES; ++i) {
        emit_instance(
            scene_data + kSceneHeaderOffset +
                i * VX_BVH_INSTANCE_STRIDE,
            expand_obstacle(obstacles[i], expansion),
            blas_offset,
            i);
    }

    uint32_t* blas_header =
        reinterpret_cast<uint32_t*>(scene_data + blas_offset);
    blas_header[0] = VX_BVH_KIND_LEAF_PROC |
                     (1u << VX_BVH_COUNT_SHIFT);

    float* unit_box = reinterpret_cast<float*>(
        scene_data + blas_offset + VX_BVH_LEAF_HDR_BYTES);

    unit_box[0] = -1.0f;
    unit_box[1] = -1.0f;
    unit_box[2] = -1.0f;
    unit_box[3] =  1.0f;
    unit_box[4] =  1.0f;
    unit_box[5] =  1.0f;
}

} // namespace

int main(int argc, char** argv) {
    constexpr uint32_t kDefaultSeed = 0x254A2026u;
    uint32_t seed = kDefaultSeed;
    uint32_t mode = MODE_RTU;
    bool seed_provided = false;

    if (argc > 3) {
        std::cerr << "Usage: " << argv[0] << " [--sat] [seed]"
                  << std::endl;
        return 1;
    }

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sat") == 0) {
            mode = MODE_SAT;
        } else {
            if (seed_provided) {
                std::cerr << "Unexpected argument: " << argv[i]
                          << std::endl;
                return 1;
            }

            char* end = nullptr;
            const unsigned long parsed =
                std::strtoul(argv[i], &end, 0);

            if (end == argv[i] || *end != '\0' ||
                parsed > UINT32_MAX) {
                std::cerr << "Invalid argument/seed: " << argv[i]
                          << std::endl;
                return 1;
            }

            seed = static_cast<uint32_t>(parsed);
            seed_provided = true;
        }
    }

    // Sample a reproducible Jaco configuration using representative
    // joint ranges shared with the collision-detection regression test.
    std::mt19937 pose_rng(seed);

    std::uniform_real_distribution<float> q1(-kPi, kPi);
    std::uniform_real_distribution<float> q2(-3.97935067f, 0.83775803f);
    std::uniform_real_distribution<float> q3(-4.41568301f, 1.274090357f);
    std::uniform_real_distribution<float> q456(-kPi, kPi);

    const float q[7] = {
        0.0f,
        q1(pose_rng),
        q2(pose_rng),
        q3(pose_rng),
        q456(pose_rng),
        q456(pose_rng),
        q456(pose_rng)
    };

    obb_t obbs[NUM_LINKS] = {};
    generate_jaco_obbs(q, obbs);

    link_ray_t link_rays[NUM_LINKS] = {};
    aabb_t obstacles[NUM_LINKS][NUM_OBSTACLES] = {};
    uint32_t exact_masks[NUM_LINKS] = {};

    // Seeded obstacle generation keeps every run reproducible.
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    std::uniform_real_distribution<float> signed_unit(-1.0f, 1.0f);

    for (uint32_t link = 0; link < NUM_LINKS; ++link) {
        link_rays[link] = make_link_ray(obbs[link]);

        const obb_t& obb = obbs[link];
        const link_ray_t& link_ray = link_rays[link];

        // Deterministic exact hit: a small box at the OBB center.
        obstacles[link][0] = make_small_box(obb.center, 0.002f);

        // Deterministic conservative false positive: outside the OBB
        // along a transverse axis, but inside the expanded ray bounds.
        float false_center[3] = {
            obb.center[0], obb.center[1], obb.center[2]
        };
        const uint32_t axis = link_ray.false_positive_axis;
        const float offset = obb.half_extents[axis] + 0.010f;
        for (uint32_t i = 0; i < 3; ++i)
            false_center[i] += obb.rotation[i * 3 + axis] * offset;
        obstacles[link][1] = make_small_box(false_center, 0.001f);

        // Randomized obstacles: interior, distant, boundary, and nearby.
        for (uint32_t obstacle = 2;
             obstacle < NUM_OBSTACLES; ++obstacle) {
            float local[3] = {};
            const uint32_t kind = obstacle % 4;

            if (kind == 0) {
                // Interior: center lies comfortably inside the OBB.
                for (uint32_t j = 0; j < 3; ++j)
                    local[j] = signed_unit(rng) *
                               0.65f * obb.half_extents[j];
            } else if (kind == 1) {
                // Distant: beyond one longitudinal endpoint.
                const float sign = (unit(rng) < 0.5f) ? -1.0f : 1.0f;
                const uint32_t longitudinal =
                    link_ray.longitudinal_axis;
                local[longitudinal] = sign *
                    (obb.half_extents[longitudinal] +
                     2.0f * link_ray.radius + 0.10f +
                     0.30f * unit(rng));
                for (uint32_t j = 0; j < 3; ++j) {
                    if (j != longitudinal)
                        local[j] = signed_unit(rng) *
                                   obb.half_extents[j];
                }
            } else if (kind == 2) {
                // Near an OBB face, with a small randomized offset.
                const uint32_t boundary_axis = obstacle % 3;
                const float sign =
                    (unit(rng) < 0.5f) ? -1.0f : 1.0f;
                local[boundary_axis] = sign *
                    (obb.half_extents[boundary_axis] +
                     0.020f * signed_unit(rng));
                for (uint32_t j = 0; j < 3; ++j) {
                    if (j != boundary_axis)
                        local[j] = signed_unit(rng) *
                                   0.80f * obb.half_extents[j];
                }
            } else {
                // Nearby transverse placement: often a broadphase
                // candidate, with SAT deciding whether it truly overlaps.
                const uint32_t transverse =
                    link_ray.false_positive_axis;
                const float sign =
                    (unit(rng) < 0.5f) ? -1.0f : 1.0f;
                local[transverse] = sign *
                    (obb.half_extents[transverse] +
                     (0.002f + 0.70f * link_ray.radius * unit(rng)));
                for (uint32_t j = 0; j < 3; ++j) {
                    if (j != transverse)
                        local[j] = signed_unit(rng) *
                                   0.50f * obb.half_extents[j];
                }
            }

            float world[3];
            obb_local_to_world(obb, local, world);
            const float half_size = 0.001f + 0.004f * unit(rng);
            obstacles[link][obstacle] =
                make_small_box(world, half_size);
        }

        // CPU SAT reference for all obstacles.
        for (uint32_t obstacle = 0;
             obstacle < NUM_OBSTACLES; ++obstacle) {
            if (obb_aabb_intersects(obb, obstacles[link][obstacle]))
                exact_masks[link] |= (1u << obstacle);
        }

        // Preserve the two deterministic regression expectations.
        if ((exact_masks[link] & 0x1u) == 0 ||
            (exact_masks[link] & 0x2u) != 0) {
            std::cerr << "Host test setup error on link " << link
                      << ": deterministic obstacles have unexpected "
                      << "SAT results (mask=0x"
                      << std::hex << exact_masks[link] << std::dec
                      << ")" << std::endl;
            return 1;
        }
    }

    // Flatten the same seeded geometry for the exhaustive GPU SAT mode.
    std::vector<obb_t> sat_obbs(obbs, obbs + NUM_LINKS);
    std::vector<aabb_t> sat_obstacles;
    sat_obstacles.reserve(NUM_LINKS * NUM_OBSTACLES);
    for (uint32_t link = 0; link < NUM_LINKS; ++link) {
        sat_obstacles.insert(
            sat_obstacles.end(),
            obstacles[link],
            obstacles[link] + NUM_OBSTACLES);
    }

    ray_data_t rays[NUM_LINKS] = {};
    for (uint32_t link = 0; link < NUM_LINKS; ++link)
        rays[link] = link_rays[link].ray;

    std::vector<uint8_t> scenes(NUM_LINKS * kSceneStride, 0);
    for (uint32_t link = 0; link < NUM_LINKS; ++link) {
        build_scene(
            scenes.data() + link * kSceneStride,
            obstacles[link],
            link_rays[link].expansion);
    }

    kernel_arg_t args = {};
    args.scene_stride = kSceneStride;
    args.mode = mode;

    RT_CHECK(vx_device_open(0, &device));

    vx_queue_info_t queue_info = {
        sizeof(queue_info), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0
    };
    RT_CHECK(vx_queue_create(device, &queue_info, &queue));

    RT_CHECK(vx_buffer_create(
        device, static_cast<uint32_t>(scenes.size()),
        VX_MEM_READ, &scenes_buffer));
    RT_CHECK(vx_buffer_address(scenes_buffer, &args.scenes_addr));

    RT_CHECK(vx_buffer_create(
        device, sizeof(rays),
        VX_MEM_READ, &rays_buffer));
    RT_CHECK(vx_buffer_address(rays_buffer, &args.rays_addr));

    if (mode == MODE_SAT) {
        const uint32_t obbs_bytes = static_cast<uint32_t>(
            sat_obbs.size() * sizeof(obb_t));
        const uint32_t obstacles_bytes = static_cast<uint32_t>(
            sat_obstacles.size() * sizeof(aabb_t));

        RT_CHECK(vx_buffer_create(
            device, obbs_bytes, VX_MEM_READ, &obbs_buffer));
        RT_CHECK(vx_buffer_address(obbs_buffer, &args.obbs_addr));

        RT_CHECK(vx_buffer_create(
            device, obstacles_bytes, VX_MEM_READ, &obstacles_buffer));
        RT_CHECK(vx_buffer_address(
            obstacles_buffer, &args.obstacles_addr));
    }

    const uint32_t result_count = NUM_LINKS * NUM_RAYS;
    const uint32_t result_bytes =
        result_count * sizeof(rtu_result_t);

    RT_CHECK(vx_buffer_create(
        device, result_bytes, VX_MEM_WRITE, &results_buffer));
    RT_CHECK(vx_buffer_address(results_buffer, &args.results_addr));

    RT_CHECK(vx_enqueue_write(
        queue, scenes_buffer, 0, scenes.data(),
        static_cast<uint32_t>(scenes.size()), 0, nullptr, nullptr));

    RT_CHECK(vx_enqueue_write(
        queue, rays_buffer, 0, rays,
        sizeof(rays), 0, nullptr, nullptr));

    if (mode == MODE_SAT) {
        RT_CHECK(vx_enqueue_write(
            queue, obbs_buffer, 0, sat_obbs.data(),
            static_cast<uint32_t>(
                sat_obbs.size() * sizeof(obb_t)),
            0, nullptr, nullptr));

        RT_CHECK(vx_enqueue_write(
            queue, obstacles_buffer, 0, sat_obstacles.data(),
            static_cast<uint32_t>(
                sat_obstacles.size() * sizeof(aabb_t)),
            0, nullptr, nullptr));
    }

    RT_CHECK(vx_module_load_file(device, "kernel.vxbin", &module));
    RT_CHECK(vx_module_get_kernel(module, "main", &kernel));

    std::cout << (mode == MODE_SAT
                      ? "Jaco seven-link exhaustive GPU SAT"
                      : "Jaco seven-link RTU broadphase")
              << ": seed=" << seed
              << " links=" << NUM_LINKS
              << " obstacles_per_link=" << NUM_OBSTACLES
              << " lanes_per_link=" << NUM_RAYS
              << " scene_stride=" << kSceneStride
              << std::endl;

    vx_launch_info_t launch = {};
    launch.struct_size = sizeof(launch);
    launch.kernel = kernel;
    launch.args_host = &args;
    launch.args_size = sizeof(args);
    launch.ndim = 1;
    launch.grid_dim[0] = NUM_LINKS;
    launch.block_dim[0] = NUM_RAYS;

    vx_event_h launch_event = nullptr;
    vx_event_h read_event = nullptr;

    RT_CHECK(vx_enqueue_launch(
        queue, &launch, 0, nullptr, &launch_event));

    rtu_result_t results[result_count] = {};

    RT_CHECK(vx_enqueue_read(
        queue, results, results_buffer, 0, result_bytes,
        1, &launch_event, &read_event));

    RT_CHECK(vx_event_wait_value(
        read_event, 1, VX_TIMEOUT_INFINITE));

    vx_event_release(read_event);
    vx_event_release(launch_event);

    if (mode == MODE_SAT) {
        int sat_errors = 0;
        uint32_t total_sat_hits = 0;

        for (uint32_t link = 0; link < NUM_LINKS; ++link) {
            uint32_t merged_mask = 0;
            uint32_t merged_count = 0;

            std::cout << "link " << link
                      << ": CPU exact_mask=0x" << std::hex
                      << exact_masks[link] << std::dec << std::endl;

            for (uint32_t lane = 0; lane < NUM_RAYS; ++lane) {
                const rtu_result_t& result =
                    results[link * NUM_RAYS + lane];

                uint32_t expected_lane_mask = 0;
                for (uint32_t obstacle = lane;
                     obstacle < NUM_OBSTACLES;
                     obstacle += NUM_RAYS) {
                    expected_lane_mask |= (1u << obstacle);
                }

                const uint32_t lane_hits =
                    static_cast<uint32_t>(
                        __builtin_popcount(result.candidate_mask));

                std::cout << "  lane " << lane
                          << ": status=" << result.status
                          << " hits=" << result.candidate_count
                          << " mask=0x" << std::hex
                          << result.candidate_mask << std::dec
                          << std::endl;

                if (result.status != VX_RT_STS_DONE_MISS) {
                    std::cerr << "    unexpected SAT lane status"
                              << std::endl;
                    ++sat_errors;
                }

                if ((result.candidate_mask & ~expected_lane_mask) != 0) {
                    std::cerr << "    lane tested an obstacle assigned "
                              << "to another lane" << std::endl;
                    ++sat_errors;
                }

                if (result.candidate_count != lane_hits) {
                    std::cerr << "    lane hit count does not match mask"
                              << std::endl;
                    ++sat_errors;
                }

                if ((merged_mask & result.candidate_mask) != 0) {
                    std::cerr << "    SAT lanes produced overlapping masks"
                              << std::endl;
                    ++sat_errors;
                }

                merged_mask |= result.candidate_mask;
                merged_count += result.candidate_count;
            }

            if (merged_mask != exact_masks[link]) {
                std::cerr << "  GPU SAT mismatch: GPU mask=0x"
                          << std::hex << merged_mask
                          << " CPU mask=0x" << exact_masks[link]
                          << std::dec << std::endl;
                ++sat_errors;
            }

            if (merged_count !=
                static_cast<uint32_t>(
                    __builtin_popcount(exact_masks[link]))) {
                std::cerr << "  merged SAT hit count mismatch"
                          << std::endl;
                ++sat_errors;
            }

            total_sat_hits += merged_count;
        }

        std::cout << "SAT aggregate: exact_hits=" << total_sat_hits
                  << " total_tests="
                  << NUM_LINKS * NUM_OBSTACLES
                  << " errors=" << sat_errors << std::endl;

        cleanup();

        if (sat_errors != 0) {
            std::cerr << "SAT FAILED with " << sat_errors
                      << " errors" << std::endl;
            return 1;
        }

        std::cout << "SAT PASSED!" << std::endl;
        return 0;
    }

    int errors = 0;
    uint32_t total_exact_hits = 0;
    uint32_t total_true_positives = 0;
    uint32_t total_candidates = 0;
    uint32_t total_false_positives = 0;

    for (uint32_t link = 0; link < NUM_LINKS; ++link) {
        const uint32_t exact_count =
            static_cast<uint32_t>(__builtin_popcount(exact_masks[link]));

        std::cout << "link " << link
                  << ": longitudinal_axis="
                  << link_rays[link].longitudinal_axis
                  << " radius=" << link_rays[link].radius
                  << " exact_hits=" << exact_count
                  << " exact_mask=0x" << std::hex
                  << exact_masks[link] << std::dec
                  << std::endl;

        const rtu_result_t& reference = results[link * NUM_RAYS];

        for (uint32_t lane = 0; lane < NUM_RAYS; ++lane) {
            const rtu_result_t& result =
                results[link * NUM_RAYS + lane];

            std::cout << "  lane " << lane
                      << ": status=" << result.status
                      << " candidates=" << result.candidate_count
                      << " mask=0x" << std::hex
                      << result.candidate_mask << std::dec
                      << std::endl;

            if (result.status != VX_RT_STS_DONE_MISS) {
                std::cerr << "    expected DONE_MISS after ignoring candidates"
                          << std::endl;
                ++errors;
            }

            // All lanes in this warp should observe the same traversal.
            if (result.status != reference.status ||
                result.candidate_mask != reference.candidate_mask ||
                result.candidate_count != reference.candidate_count) {
                std::cerr << "    RTU lane results disagree" << std::endl;
                ++errors;
            }

            // Broadphase must include every exact SAT collision.
            if ((result.candidate_mask & exact_masks[link]) !=
                exact_masks[link]) {
                std::cerr << "    broadphase missed an exact SAT collision"
                          << std::endl;
                ++errors;
            }

            // Each obstacle should be reported at most once.
            const uint32_t unique_candidates =
                static_cast<uint32_t>(
                    __builtin_popcount(result.candidate_mask));
            if (result.candidate_count != unique_candidates) {
                std::cerr << "    candidate count does not match unique IDs"
                          << std::endl;
                ++errors;
            }

            // The deterministic exact hit must remain a candidate.
            // The tighter projected expansion may correctly reject the
            // deterministic false-positive case (obstacle 1).
            if ((result.candidate_mask & 0x1u) != 0x1u) {
                std::cerr << "    deterministic exact-hit candidate is missing"
                          << std::endl;
                ++errors;
            }
        }

        // Accumulate once per link, not once per RTU lane.
        const uint32_t candidate_mask = reference.candidate_mask;
        const uint32_t true_positives =
            static_cast<uint32_t>(
                __builtin_popcount(candidate_mask & exact_masks[link]));
        const uint32_t false_positives =
            static_cast<uint32_t>(
                __builtin_popcount(candidate_mask & ~exact_masks[link]));
        const uint32_t candidate_count =
            static_cast<uint32_t>(__builtin_popcount(candidate_mask));

        total_exact_hits += exact_count;
        total_true_positives += true_positives;
        total_candidates += candidate_count;
        total_false_positives += false_positives;

        const float precision = candidate_count
            ? static_cast<float>(true_positives) / candidate_count
            : 1.0f;

        std::cout << "  broadphase: true_positives=" << true_positives
                  << " false_positives=" << false_positives
                  << " precision=" << precision
                  << std::endl;
    }

    const float overall_precision = total_candidates
        ? static_cast<float>(total_true_positives) / total_candidates
        : 1.0f;

    std::cout << "aggregate: exact_hits=" << total_exact_hits
              << " candidates=" << total_candidates
              << " false_positives=" << total_false_positives
              << " precision=" << overall_precision
              << std::endl;

    cleanup();

    if (errors != 0) {
        std::cerr << "FAILED with " << errors << " errors" << std::endl;
        return 1;
    }

    std::cout << "PASSED!" << std::endl;
    return 0;
}
