#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace gclab::cuda {

struct DeviceInfo {
  int ordinal = -1;
  std::string name;
  int compute_major = 0;
  int compute_minor = 0;
  std::size_t total_memory_bytes = 0;
  int async_engine_count = 0;
  bool unified_addressing = false;
  bool managed_memory = false;
};

std::vector<DeviceInfo> query_devices();
std::vector<std::vector<bool>> query_peer_access_matrix(int device_count);

// Enables both directions for every reachable device pair. Unsupported pairs
// remain false in the returned matrix and must not silently use P2P.
std::vector<std::vector<bool>> enable_peer_access_matrix(int device_count);

}  // namespace gclab::cuda
