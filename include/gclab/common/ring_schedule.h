#pragma once
// Hardware-independent Ring AllReduce schedule intended for CPU and CUDA.
//
// The schedule describes ownership and communication only. A backend decides
// how to copy a block and, during ReduceScatter, how to reduce received data.

#include <vector>

namespace gclab {

enum class RingPhase {
  ReduceScatter,
  AllGather,
};

struct RingStep {
  RingPhase phase;
  int step;
  int send_peer;
  int recv_peer;
  int send_block;
  int recv_block;
};

// Returns exactly 2 * (nranks - 1) steps for one rank. nranks must be
// positive and rank must be in [0, nranks).
std::vector<RingStep> make_ring_allreduce_schedule(int nranks, int rank);

}  // namespace gclab
