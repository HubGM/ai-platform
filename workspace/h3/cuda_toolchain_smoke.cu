#include <cuda_runtime.h>
#include <cstdio>
__global__ void test(int* p) { p[0] = 12345; }
int main() {
  int* device = nullptr;
  if (cudaMalloc(&device, sizeof(int)) != cudaSuccess) return 1;
  test<<<1, 1>>>(device);
  int value = 0;
  if (cudaMemcpy(&value, device, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) return 2;
  cudaFree(device);
  if (value != 12345) return 3;
  std::puts("ISOLATED_CUDA13_COMPILE_AND_RUN_PASS");
  return 0;
}
