/*
 * CUDA solution for derivative computation using shared local memory (SLM)
 * 
 * This kernel demonstrates how to optimize memory access by using shared memory
 * to store computed function values and share them between neighboring threads.
 * 
 * The function f() is deliberately made inefficient to demonstrate the benefits
 * of sharing computation results through shared memory.
 */

// This function is deliberately made inefficient to demonstrate some complex computations
__device__ float f(float x)
{
    float y = 0;
    // make sure the result is just cos(x) but slow the execution down
    for (int i = -100; i < 1; i++)
    {
        y = cosf(x + i);
    }
    return y;
}

__global__ void compute_derivative_slm(const float *x, float *y_prime, int nr_elements)
{
    __shared__ float y_local[64];
    
    const int lid = threadIdx.x;
    const int local_size = blockDim.x - 1;
    const int num_groups = gridDim.x;
    const int group_id = blockIdx.x;
    
    const int grid_stride = num_groups * local_size;
    const int thread_id = lid + group_id * local_size;

    for(int i = thread_id; i < nr_elements; i += grid_stride) {
        float x_0 = x[i];
        float y_0 = f(x_0);
        
        y_local[lid] = y_0;
        
        __syncthreads();

        if (lid < local_size)
        {
            float y_1 = y_local[lid + 1];
            float x_1 = x[i + 1];
            y_prime[i] = (y_1 - y_0) / (x_1 - x_0);
        }
    }
}