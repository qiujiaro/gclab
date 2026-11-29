#include "gclab/cuda/device_info.h"

#include <cuda_runtime_api.h>

#include <vector>

#include "gclab/common/cuda_check.h"

namespace gclab::cuda {

std::vector<DeviceInfo> query_devices() {
  int count = 0;
  GCLAB_CUDA_CHECK(cudaGetDeviceCount(&count));
  std::vector<DeviceInfo> result;
  result.reserve(static_cast<std::size_t>(count));
  for (int ordinal = 0; ordinal < count; ++ordinal) {
    cudaDeviceProp properties{};
    GCLAB_CUDA_CHECK(cudaGetDeviceProperties(&properties, ordinal));
    result.push_back({ordinal,
                      properties.name,
                      properties.major,
                      properties.minor,
                      properties.totalGlobalMem,
                      properties.asyncEngineCount,
                      properties.unifiedAddressing != 0,
                      properties.managedMemory != 0});
  }
  return result;
}

std::vector<std::vector<bool>> query_peer_access_matrix(int device_count) {
  if (device_count < 0) throw CommError("device_count must be non-negative");
  std::vector<std::vector<bool>> matrix(
      static_cast<std::size_t>(device_count),
      std::vector<bool>(static_cast<std::size_t>(device_count), false));
  for (int source = 0; source < device_count; ++source) {
    for (int destination = 0; destination < device_count; ++destination) {
      if (source == destination) {
        matrix[source][destination] = true;
        continue;
      }
      int accessible = 0;
      GCLAB_CUDA_CHECK(cudaDeviceCanAccessPeer(&accessible, source, destination));
      matrix[source][destination] = accessible != 0;
    }
  }
  return matrix;
}

std::vector<std::vector<bool>> enable_peer_access_matrix(int device_count) {
  auto matrix = query_peer_access_matrix(device_count);
  for (int source = 0; source < device_count; ++source) {
    GCLAB_CUDA_CHECK(cudaSetDevice(source));
    for (int destination = 0; destination < device_count; ++destination) {
      if (source == destination || !matrix[source][destination]) continue;
      const cudaError_t status = cudaDeviceEnablePeerAccess(destination, 0);
      if (status != cudaSuccess && status != cudaErrorPeerAccessAlreadyEnabled) {
        GCLAB_CUDA_CHECK(status);
      }
      if (status == cudaErrorPeerAccessAlreadyEnabled) {
        // Clear the sticky runtime error before the next CUDA call.
        (void)cudaGetLastError();
      }
    }
  }
  return matrix;
}

}  // namespace gclab::cuda
