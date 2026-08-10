#include <cuda_runtime.h>

#include <iostream>

__global__ void add_one(const int* input, int* output) {
    output[0] = input[0] + 1;
}

int main() {
    int device_count = 0;
    cudaError_t status = cudaGetDeviceCount(&device_count);
    if (status != cudaSuccess || device_count < 1) {
        std::cerr << "CUDA device query failed: " << cudaGetErrorString(status) << "\n";
        return 1;
    }

    cudaDeviceProp properties{};
    status = cudaGetDeviceProperties(&properties, 0);
    if (status != cudaSuccess) {
        std::cerr << "CUDA device properties failed: " << cudaGetErrorString(status) << "\n";
        return 2;
    }

    int host_input = 41;
    int host_output = 0;
    int* device_input = nullptr;
    int* device_output = nullptr;
    if (cudaMalloc(&device_input, sizeof(int)) != cudaSuccess || cudaMalloc(&device_output, sizeof(int)) != cudaSuccess) {
        std::cerr << "CUDA allocation failed\n";
        return 3;
    }
    cudaMemcpy(device_input, &host_input, sizeof(int), cudaMemcpyHostToDevice);
    add_one<<<1, 1>>>(device_input, device_output);
    status = cudaDeviceSynchronize();
    if (status == cudaSuccess) {
        status = cudaMemcpy(&host_output, device_output, sizeof(int), cudaMemcpyDeviceToHost);
    }
    cudaFree(device_input);
    cudaFree(device_output);
    if (status != cudaSuccess) {
        std::cerr << "CUDA kernel execution failed: " << cudaGetErrorString(status) << "\n";
        return 4;
    }

    std::cout << "device=" << properties.name << "\n";
    std::cout << "compute_capability=" << properties.major << "." << properties.minor << "\n";
    std::cout << "global_memory_bytes=" << properties.totalGlobalMem << "\n";
    std::cout << "kernel_result=" << host_output << "\n";
    return host_output == 42 ? 0 : 5;
}
