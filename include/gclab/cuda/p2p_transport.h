#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <vector>

namespace gclab::cuda {

// Single-process CUDA peer-copy primitive used by the M4 executor.
//
// This intentionally does not inherit sim::Transport: that interface assumes
// host-addressable buffers and CPU reductions. The reusable boundary is the
// RingStep schedule, not the CPU collective implementation.
class P2PTransport {
 public:
  P2PTransport(std::vector<int> devices, int rank, cudaStream_t stream);

  int rank() const { return rank_; }
  int size() const { return static_cast<int>(devices_.size()); }
  int device() const { return devices_.at(static_cast<std::size_t>(rank_)); }
  cudaStream_t stream() const { return stream_; }

  void copy_to_peer_async(int peer_rank, void* peer_destination,
                          const void* local_source, std::size_t bytes);
  void copy_from_peer_async(void* local_destination, int peer_rank,
                            const void* peer_source, std::size_t bytes);
  void synchronize();

 private:
  int peer_device(int peer_rank) const;

  std::vector<int> devices_;
  int rank_;
  cudaStream_t stream_;
};

}  // namespace gclab::cuda
