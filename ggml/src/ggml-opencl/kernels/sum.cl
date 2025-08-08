
void _reduction_round(
    local float * src,
    int           ne,
    ulong         nb,
    int           id
) {
    int index1, index2;
    int max_offset = ne * nb;

    for (int active_threads = ne << 1; active_threads > 0; active_threads >>= 1) {
        if (id < active_threads) {
            index1 = id * nb;
            index2 = (id + active_threads) * nb;
            if (index2 < max_offset)
                *((float *)(((char *) src) + index1)) += *((float *)(((char *) src) + index2));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

void sum_local_array_f32(
    local float * row,
    int           ne,
    int           nb
) {
    int id = get_local_id(0);
    _reduction_round(row, ne, nb, id);
    // Result will be in row[0]
}

kernel void kernel_sum_array_f32(
    global float * row,
    ulong          offsetRow,
    global float * dst,
    ulong          offsetDst,
    global float * group_intermediate_sums,
    int            ne,
    ulong          nb
) {
    local float shared_memory[256];  // 1KB per group

    row = (global float *)((global char *)row + offsetRow);
    dst  = (global float *)((global char *)dst  + offsetDst);

    int global_id = get_global_id(0);
    int group_id = get_group_id(0);
    int local_id = get_local_id(0);
    int local_ne = get_local_size(0);
    int group_ne = get_num_groups(0);

    if (global_id < ne) {
        shared_memory[local_id] = *((float *) (((char *) row) + global_id * nb ));
    } else {
        shared_memory[local_id] = 0.0f;  // Pad with 0
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    // Intra-group reduction
    sum_local_array_f32(shared_memory, local_ne, sizeof(float));
    if (local_id == 0) group_intermediate_sums[group_id] = shared_memory[0];

    barrier(CLK_GLOBAL_MEM_FENCE);

    // Inter-group reduction -> only first group
    if (group_id == 0) {
        float accumulator = 0.0f;
        int group_index;

        // This only runs in the case where the group number is larger than the group size
        for (int offset = 0; offset > group_ne; offset += local_ne) {
            group_index = offset + local_id;

            if (group_index < group_ne) {
                shared_memory[local_id] = group_intermediate_sums[group_index];
            } else {
                shared_memory[local_id] = 0.0f;
            }

            barrier(CLK_LOCAL_MEM_FENCE);

            // Chunck-wise inter-group reduction
            sum_local_array_f32(shared_memory, local_ne, sizeof(float));
            if (local_id == 0) accumulator += shared_memory[0];

            barrier(CLK_LOCAL_MEM_FENCE);
        }

        if (local_id == 0) *dst = accumulator;
    }
}

void sum_local_f32(
    local float * src0,
    int           ne00, 
    int           ne01,
    int           ne02,
    ulong         nb00,
    ulong         nb01,
    ulong         nb02
) {
    int id0 = get_local_id(0);
    int id1 = get_local_id(1);
    int id2 = get_local_id(2);

    // Reduction over first dimension
    _reduction_round(src0, ne00, nb00, id0);
    if (id0 != 0) return;

    // Reduction over second dimension
    _reduction_round(src0, ne01, nb01, id1);
    if (id1 != 0) return;

    // Reduction over third dimension
    _reduction_round(src0, ne02, nb02, id2);

    // Result will be in src0[0]
}

kernel void kernel_sum_f32(
    global float *  src0,
    ulong           offset0,
    global float *  dst,
    ulong           offsetd,
    int             ne00,
    int             ne01,
    int             ne02,
    ulong           nb01,  //Might be different from ne00 * sizeof(float) if there are memory paddings
    ulong           nb02
) {
    src0 = (global float *)((global char *)src0 + offset0);
    dst  = (global float *)((global char *)dst  + offsetd);

    

}