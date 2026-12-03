#include "gclab/cuda/ring_allreduce.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "gclab/common/cuda_check.h"
#include "gclab/common/error.h"
#include "gclab/common/ring_schedule.h"
#include "gclab/cuda/p2p_transport.h"

#include "gclab/common/ring_schedule.h"

namespace gclab::cuda {
namespace {

struct BlockRange {
  std::size_t offset = 0;
  std::size_t count = 0;
};

BlockRange block_for_rank(std::size_t total_count, int nranks,
                                           int rank) {
  const auto world = static_cast<std::size_t>(nranks);
  const auto owner = static_cast<std::size_t>(rank);
  const std::size_t base = total_count / world;
  const std::size_t remainder = total_count % world;
  return {owner * base + std::min(owner, remainder),
          base + (owner < remainder ? 1 : 0)};
}

void enable_peer_access(int local_device, int peer_device) {
  int accessible = 0;
  GCLAB_CUDA_CHECK(
      cudaDeviceCanAccessPeer(&accessible, local_device, peer_device));
  if (accessible == 0) {
    throw CommError("CUDA P2P access is unavailable from device " +
                    std::to_string(local_device) + " to device " +
                    std::to_string(peer_device));
  }

  GCLAB_CUDA_CHECK(cudaSetDevice(local_device));
  const cudaError_t status = cudaDeviceEnablePeerAccess(peer_device, 0);
  if (status == cudaErrorPeerAccessAlreadyEnabled) {
    (void)cudaGetLastError();
    return;
  }
  GCLAB_CUDA_CHECK(status);
}

void synchronize_streams(const std::vector<int>& devices,
                         const std::vector<cudaStream_t>& streams) {
  for (std::size_t rank = 0; rank < devices.size(); ++rank) {
    GCLAB_CUDA_CHECK(cudaSetDevice(devices[rank]));
    GCLAB_CUDA_CHECK(cudaStreamSynchronize(streams[rank]));
  }
}

class ScratchBuffers {
 public:
  ScratchBuffers(const std::vector<int>& devices, std::size_t elements)
      : devices_(devices), pointers_(devices.size(), nullptr) {
    try {
      for (std::size_t rank = 0; rank < devices_.size(); ++rank) {
        GCLAB_CUDA_CHECK(cudaSetDevice(devices_[rank]));
        GCLAB_CUDA_CHECK(cudaMalloc(&pointers_[rank], elements * sizeof(float)));
      }
    } catch (...) {
      release();
      throw;
    }
  }

  ~ScratchBuffers() { release(); }

  ScratchBuffers(const ScratchBuffers&) = delete;
  ScratchBuffers& operator=(const ScratchBuffers&) = delete;

  float* at(std::size_t rank) const { return pointers_[rank]; }

 private:
  void release() noexcept {
    for (std::size_t rank = 0; rank < pointers_.size(); ++rank) {
      if (pointers_[rank] == nullptr) continue;
      (void)cudaSetDevice(devices_[rank]);
      (void)cudaFree(pointers_[rank]);
      pointers_[rank] = nullptr;
    }
  }

  std::vector<int> devices_;
  std::vector<float*> pointers_;
};

void run_reduce_scatter(
    const std::vector<int>& devices,
    const std::vector<cudaStream_t>& streams,
    const std::vector<float*>& receive_buffers, std::size_t count, ReduceOp op,
    ScratchBuffers& scratch, std::vector<P2PTransport>& transports,
    const std::vector<std::vector<RingStep>>& schedules)
    {
  const int nranks = static_cast<int>(devices.size());

  for (int step = 0; step < nranks - 1; ++step) {
    const std::size_t schedule_index =
        static_cast<std::size_t>(step);
    
    // Phase 1: every rank pulls its incoming block into local scratch.
    for (int rank = 0; rank < nranks; ++rank) {
      const std::size_t local = static_cast<std::size_t>(rank);

      
      const RingStep& plan =
          schedules[local][schedule_index];

      const BlockRange block =
          block_for_rank(count, nranks, plan.recv_block);

      const std::size_t peer =
          static_cast<std::size_t>(plan.recv_peer);

      transports[local].copy_from_peer_async(
          scratch.at(local),
          plan.recv_peer,
          receive_buffers[peer] + block.offset,
          block.count * sizeof(float));
    }

    // Ensure every peer read finishes before any source block is modified.
    synchronize_streams(devices, streams);

    // Phase 2: reduce each received block into the local working buffer.
    for (int rank = 0; rank < nranks; ++rank) {
      const std::size_t schedule_index =
        static_cast<std::size_t>(step);
      const RingStep& plan =schedules[local][schedule_index];

      const BlockRange block =
          block_for_rank(count, nranks, plan.recv_block);

      GCLAB_CUDA_CHECK(cudaSetDevice(devices[local]));

      launch_reduce_float(
          receive_buffers[local] + block.offset,
          scratch.at(local),
          block.count,
          op,
          streams[local]);
    }

    // The next step may forward the block reduced in this step.
    synchronize_streams(devices, streams);
  }
}

void run_all_gather(
    const std::vector<int>& devices,
    const std::vector<cudaStream_t>& streams,
    const std::vector<float*>& receive_buffers, std::size_t count,
    std::vector<P2PTransport>& transports,
    const std::vector<std::vector<RingStep>>& schedules) 
    {
  const int nranks = static_cast<int>(devices.size());

  for (int step = 0; step < nranks - 1; ++step) {
    const std::size_t schedule_index =
        static_cast<std::size_t>(nranks - 1 + step);

    for (int rank = 0; rank < nranks; ++rank) {
      const std::size_t local = static_cast<std::size_t>(rank);

      const RingStep& plan =
          schedules[local][schedule_index];

      const BlockRange block =
          block_for_rank(count, nranks, plan.recv_block);

      const std::size_t peer =
          static_cast<std::size_t>(plan.recv_peer);

      transports[local].copy_from_peer_async(
          receive_buffers[local] + block.offset,
          plan.recv_peer,
          receive_buffers[peer] + block.offset,
          block.count * sizeof(float));
    }

    // The block received in this step may be forwarded in the next step.
    synchronize_streams(devices, streams);
  }
}

RingAllReduceExecutor::~RingAllReduceExecutor() {
  for (std::size_t index = 0; index < streams_.size(); ++index) {
    (void)cudaSetDevice(devices_[index]);
    (void)cudaStreamDestroy(streams_[index]);
  }
}

void RingAllReduceExecutor::run(
    const std::vector<const float*>& send_buffers,
    const std::vector<float*>& receive_buffers, std::size_t count, ReduceOp op) {
  const std::size_t world = devices_.size();
  if (send_buffers.size() != world || receive_buffers.size() != world) {
    throw CommError("RingAllReduceExecutor needs one send and receive buffer "
                    "per device");
  }
  if (count == 0) return;

  for (std::size_t rank = 0; rank < world; ++rank) {
    if (send_buffers[rank] == nullptr || receive_buffers[rank] == nullptr) {
      throw CommError("RingAllReduceExecutor received a null non-empty buffer");
    }
  }

  // Each rank pulls from its left neighbor, so it needs access to that peer.
  if (world > 1) {
    for (std::size_t rank = 0; rank < world; ++rank) {
      const std::size_t left = (rank + world - 1) % world;
      enable_peer_access(devices_[rank], devices_[left]);
    }
  }

  const std::size_t bytes = count * sizeof(float);
  for (std::size_t rank = 0; rank < world; ++rank) {
    GCLAB_CUDA_CHECK(cudaSetDevice(devices_[rank]));
    if (send_buffers[rank] != receive_buffers[rank]) {
      GCLAB_CUDA_CHECK(cudaMemcpyAsync(receive_buffers[rank], send_buffers[rank],
                                       bytes, cudaMemcpyDeviceToDevice,
                                       streams_[rank]));
    }
  }
  synchronize_streams(devices_, streams_);
  if (world == 1) return;

  const int nranks = static_cast<int>(world);
  const std::size_t max_block_count =
      count / world + (count % world != 0 ? 1 : 0);
  ScratchBuffers scratch(devices_, max_block_count);

  std::vector<P2PTransport> transports;
  std::vector<std::vector<RingStep>> schedules;
  transports.reserve(world);
  schedules.reserve(world);
  for (std::size_t rank = 0; rank < world; ++rank) {
    transports.emplace_back(devices_, static_cast<int>(rank), streams_[rank]);
    schedules.push_back(
        make_ring_allreduce_schedule(nranks, static_cast<int>(rank)));
  }

  run_reduce_scatter(devices_, streams_, receive_buffers, count, 
    , scratch,
                     transports, schedules);
  run_all_gather(devices_, streams_, receive_buffers, count, transports,
                 schedules);
}

}  // namespace gclab::cuda
