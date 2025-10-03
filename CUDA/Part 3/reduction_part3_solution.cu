/*
 * CUDA Reduction Solution - Part 3: Optimized Thread Utilization
 * 
 * This solution optimizes the reduction by:
 * 1. Making each thread handle 2 elements initially (reduces global memory reads)
 * 2. Using a more efficient thread scheduling pattern that keeps threads busy
 * 3. Avoiding thread divergence by using a decreasing active thread pattern
 * 
 * Task 3: Optimized thread utilization and memory access patterns
 */

__global__ void reduce(const int *in_buf, int *result)
{
    __shared__ int temp[128]; // Adjust size based on block size
    
    const unsigned int gid = 2 * (blockIdx.x * blockDim.x + threadIdx.x);
    const unsigned int group_id = blockIdx.x;
    const int local_size = blockDim.x;
    const int lid = threadIdx.x;
    
    // Each thread processes 2 elements initially
    temp[lid] = in_buf[gid] + in_buf[gid + 1];   

    // Optimized reduction loop - decreasing active threads
    for (int active_threads = local_size/2; active_threads > 0; active_threads /= 2)
    {
        __syncthreads();
        if (lid < active_threads)
        {
            temp[lid] = temp[lid] + temp[lid + active_threads];
        }
    }
    
    if (lid == 0) {
        result[group_id] = temp[0];
    }
}

/*
Host code changes:
- Global work size should be half the input size since each thread processes 2 elements
- global_work_size = (N // 2,)
- Kernel call: reduce<<<num_blocks, threads_per_block>>>(d_input_buffer, d_result);
*/