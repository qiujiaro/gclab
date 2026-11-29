#include "gclab/cuda/p2p_transport.h"

#include <cuda_runtime_api.h>

#include <string>
#include <utility>

#include "gclab/common/cuda_check.h"
#include "gclab/common/error.h"

namespace gclab::cuda {

P2PTransport::P2PTransport(std::vector<int> devices, int rank,
                           cudaStream_t stream)
    : devices_(std::move(devices)), rank_(rank), stream_(stream) {
  if (devices_.empty()) throw CommError("P2PTransport needs at least one device");
  if (rank_ < 0 || rank_ >= size()) throw CommError("P2PTransport rank out of range");
  if (stream_ == nullptr) throw CommError("P2PTransport requires a CUDA stream");
}

int P2PTransport::peer_device(int peer_rank) const {
  if (peer_rank < 0 || peer_rank >= size()) {
    throw CommError("P2PTransport peer rank out of range: " +
                    std::to_string(peer_rank));
  }
  return devices_[static_cast<std::size_t>(peer_rank)];
}

void P2PTransport::copy_to_peer_async(int peer_rank, void* peer_destination,
                                      const void* local_source,
                                      std::size_t bytes) {
  if (bytes != 0 && (peer_destination == nullptr || local_source == nullptr)) {
    throw CommError("null P2P copy buffer with non-zero size");
  }
  GCLAB_CUDA_CHECK(cudaSetDevice(device()));
  GCLAB_CUDA_CHECK(cudaMemcpyPeerAsync(peer_destination, peer_device(peer_rank),
                                       local_source, device(), bytes, stream_));
}

void P2PTransport::copy_from_peer_async(void* local_destination, int peer_rank,
                                        const void* peer_source,
                                        std::size_t bytes) {
  if (bytes != 0 && (local_destination == nullptr || peer_source == nullptr)) {
    throw CommError("null P2P copy buffer with non-zero size");
  }
  GCLAB_CUDA_CHECK(cudaSetDevice(device()));
  GCLAB_CUDA_CHECK(cudaMemcpyPeerAsync(local_destination, device(), peer_source,
                                       peer_device(peer_rank), bytes, stream_));
}

void P2PTransport::synchronize() {
  GCLAB_CUDA_CHECK(cudaSetDevice(device()));
  GCLAB_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

}  // namespace gclab::cuda
