"""OpenCL-specific utility functions for GPU profiling."""

import numpy as np


def profile_gpu(function, n, queue, global_size, local_size, *args):
    """
    Profiles the execution time of an OpenCL GPU kernel function over multiple runs.

    Args:
        function: The OpenCL GPU kernel function to profile.
            Should return an event with profiling info.
        n (int): Number of times to run the function for profiling.
        queue: The OpenCL command queue.
        global_size: Global work size for the kernel.
        local_size: Local work size for the kernel.
        *args: Additional arguments to pass to the kernel function.

    Returns:
        float: The median execution time in milliseconds.
    """
    times = np.zeros(n)
    function(queue, global_size, local_size, *args).wait()
    function(queue, global_size, local_size, *args).wait()

    for i in range(n):
        e = function(queue, global_size, local_size, *args)
        e.wait()
        elapsed = (e.profile.end - e.profile.start) * 1e-6
        times[i] = elapsed

    avg_ms = np.mean(times)
    median_ms = np.median(times)
    variance = np.var(times)
    std = np.std(times)
    min_ms = np.min(times)

    print(
        f"{function.function_name} took minimum = {min_ms:.4f} ms, "
        f"on average {avg_ms:.4f} ms, "
        f"with median {median_ms:.4f} ms, "
        f"variance {variance:.4f} ms, "
        f"standard deviation {std:.4f} ms."
    )

    return median_ms