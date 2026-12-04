
#include <vx_spawn2.h>
#include <vx_raytrace.h>

#include "common.h"

__kernel void kernel_main(kernel_arg_t* arg) {
    const uint32_t tid = threadIdx.x;
    const uint32_t link = blockIdx.x;

    if (tid >= NUM_RAYS || link >= NUM_LINKS)
        return;

    const ray_data_t* rays =
        reinterpret_cast<const ray_data_t*>(
            static_cast<uintptr_t>(arg->rays_addr));

    const ray_data_t& ray_data = rays[link];

    vx_ray_t ray = {
        {
            ray_data.origin[0],
            ray_data.origin[1],
            ray_data.origin[2]
        },
        {
            ray_data.direction[0],
            ray_data.direction[1],
            ray_data.direction[2]
        },
        ray_data.tmin,
        ray_data.tmax
    };

    const uint32_t scene_addr =
        static_cast<uint32_t>(arg->scenes_addr) +
        link * arg->scene_stride;

    const uint32_t handle = vx_rt_wtrace(
        scene_addr, 0u, 0u, 0xffu, &ray);

    vx_hit_t hit = {};
    uint32_t status = vx_rt_wait(handle, &hit);

    uint32_t candidate_mask = 0;
    uint32_t candidate_count = 0;

    while (vx_rt_sts_is_yield(status)) {
        if (status == VX_RT_STS_YIELD_PROC) {
            const uint32_t obstacle_id = hit.instance_custom;

            if (obstacle_id < NUM_OBSTACLES) {
                candidate_mask |= (1u << obstacle_id);
                ++candidate_count;
            }
        }

        status = vx_rt_continue(
            handle, VX_RT_CB_IGNORE, 0.0f, 0u, &hit);
    }

    rtu_result_t* results =
        reinterpret_cast<rtu_result_t*>(
            static_cast<uintptr_t>(arg->results_addr));

    results[link * NUM_RAYS + tid].status = status;
    results[link * NUM_RAYS + tid].candidate_mask = candidate_mask;
    results[link * NUM_RAYS + tid].candidate_count = candidate_count;
}

