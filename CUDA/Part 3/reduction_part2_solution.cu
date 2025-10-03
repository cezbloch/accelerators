/*
 * CUDA Reduction Solution - Part 2: Using Shared Memory
 * 
 * This solution converts the kernel to use shared memory instead of global memory
 * for intermediate storage, which provides much faster access between threads
 * in the same block.
 * 
 * Task 2: Converted to use shared memory and local thread IDs
 * 
 * Host code changes required:
 * - Remove d_intermediate_buffer allocation (shared memory is allocated per-block automatically)
 * - Pass only d_input_buffer and d_result to kernel
 */

__global__ void reduce(const int *in_buf, int *result)
{
    __shared__ int temp[128]; // Adjust size based on block size
    
    const unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int group_id = blockIdx.x;
    const int local_size = blockDim.x;
    const int lid = threadIdx.x;
    
    temp[lid] = in_buf[gid];

    for (int step = 1; step < local_size; step *= 2)
    {
        __syncthreads();
        if (gid % (step * 2) == 0)
        {
            temp[lid] = temp[lid] + temp[lid + step];
        }
    }
    
    if (lid == 0) {
        result[group_id] = temp[lid];
    }
}

/*
Host code changes:
- Remove intermediate buffer allocation
- Kernel call: reduce<<<num_blocks, threads_per_block>>>(d_input_buffer, d_result);
*/