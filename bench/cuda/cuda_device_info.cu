#include <cstdio>
#include <exception>

#include "gclab/cuda/device_info.h"

int main() {
  try {
    const auto devices = gclab::cuda::query_devices();
    const auto peers =
        gclab::cuda::query_peer_access_matrix(static_cast<int>(devices.size()));
    std::printf("devices=%zu\n", devices.size());
    for (const auto& device : devices) {
      std::printf(
          "device=%d name=%s cc=%d.%d memory_bytes=%zu async_engines=%d "
          "uva=%d managed_memory=%d\n",
          device.ordinal, device.name.c_str(), device.compute_major,
          device.compute_minor, device.total_memory_bytes,
          device.async_engine_count, device.unified_addressing ? 1 : 0,
          device.managed_memory ? 1 : 0);
    }
    std::printf("p2p_matrix\n");
    for (std::size_t source = 0; source < peers.size(); ++source) {
      for (std::size_t destination = 0; destination < peers.size(); ++destination) {
        std::printf("%d%s", peers[source][destination] ? 1 : 0,
                    destination + 1 == peers.size() ? "\n" : ",");
      }
    }
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "cuda_device_info: %s\n", error.what());
    return 2;
  }
}
