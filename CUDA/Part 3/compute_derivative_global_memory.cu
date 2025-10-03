/*
 * CUDA solution for derivative computation using global memory
 * 
 * This kernel computes the derivative of a function using the basic formula:
 * y'[i] = (f(x[i+1]) - f(x[i])) / (x[i+1] - x[i])
 */

__device__ float f(float x)
{
    return cosf(x);
}

__global__ void compute_derivative(const float *x, float *y_prime, int nr_elements)
{
    int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    int grid_stride = gridDim.x * blockDim.x;
    
    for(int i = thread_id; i < nr_elements; i += grid_stride) {
        float x_0 = x[i];
        float x_1 = x[i + 1];
                
        float y_0 = f(x_0);
        float y_1 = f(x_1);
        
        y_prime[i] = (y_1 - y_0) / (x_1 - x_0);
    }    
}