
#ifndef _RT_JACO_BROADPHASE_COMMON_H_
#define _RT_JACO_BROADPHASE_COMMON_H_

#include <stdint.h>

// Mirror of the BVH4 layout in sim/simx/rtu/rtu_bvh.h.
#define VX_BVH_SCENE_KIND          2
#define VX_BVH_SCENE_HDR_BYTES     16
#define VX_BVH_LEAF_HDR_BYTES      16
#define VX_BVH_PROC_AABB_BYTES     24
#define VX_BVH_INSTANCE_STRIDE     64
#define VX_BVH_INSTANCE_BLAS_OFF   48
#define VX_BVH_INSTANCE_CUSTOM_ID  52
#define VX_BVH_INSTANCE_ID_OFFSET  56
#define VX_BVH_INSTANCE_CULL_MASK  60
#define VX_BVH_KIND_LEAF_INST      2
#define VX_BVH_KIND_LEAF_PROC      3
#define VX_BVH_COUNT_SHIFT         8

#define NUM_LINKS      7
#define NUM_OBSTACLES  32
#define NUM_RAYS       4

#define MODE_RTU 0
#define MODE_SAT 1

typedef struct {
    float min_x, min_y, min_z;
    float max_x, max_y, max_z;
} aabb_t;

typedef struct {
    float center[3];
    float half_extents[3];
    float rotation[9];
} obb_t;

typedef struct {
    float origin[3];
    float direction[3];
    float tmin;
    float tmax;
} ray_data_t;

typedef struct {
    uint32_t status;
    uint32_t candidate_mask;
    uint32_t candidate_count;
} rtu_result_t;

typedef struct {
    uint64_t scenes_addr;
    uint64_t rays_addr;
    uint64_t results_addr;
    uint64_t obbs_addr;
    uint64_t obstacles_addr;
    uint32_t scene_stride;
    uint32_t mode;
} kernel_arg_t;

#endif

