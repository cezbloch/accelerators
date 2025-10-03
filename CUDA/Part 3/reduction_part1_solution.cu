/*
 * CUDA Reduction Solution - Part 1: Fixed Synchronization
 * 
 * This solution fixes the race condition in the original kernel by adding
 * proper synchronization barriers. Uses global memory for intermediate storage.
 * 
 * Task 1: Fixed synchronization by adding __syncthreads() barrier
 */

__global__ void reduce(const int *in_buf, int *temp, int *result)
{
    const unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int group_id = blockIdx.x;
    const int local_size = blockDim.x;
    const int local_id = threadIdx.x;
    
    // Task 2 - what ids should be used to store and later retrieve intermediate results?
    temp[gid] = in_buf[gid];

    // Task 3 - Is this looping most convenient for calculations?
    for (int step = 1; step < local_size; step *= 2)
    {   
        // Task 1 - fix synchronization
        __syncthreads();
        if (gid % (step * 2) == 0) // Task 3 - think which threads perform the actual addition
        {
            temp[gid] = temp[gid] + temp[gid + step];
        }        
    }
    
    if (local_id == 0) {
        result[group_id] = temp[gid];
    }
}