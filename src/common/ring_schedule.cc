#include "gclab/common/ring_schedule.h"

#include <string>

#include "gclab/common/error.h"

namespace gclab {

std::vector<RingStep> make_ring_allreduce_schedule(int nranks, int rank) {
  if (nranks <= 0) throw CommError("ring schedule requires nranks > 0");
  if (rank < 0 || rank >= nranks) {
    throw CommError("ring schedule rank out of range: " + std::to_string(rank));
  }

  std::vector<RingStep> schedule;
  schedule.reserve(2 * static_cast<std::size_t>(nranks - 1));
  const int left = (rank - 1 + nranks) % nranks;
  const int right = (rank + 1) % nranks;
  for (int step = 0; step < nranks - 1; ++step) {
    schedule.push_back({RingPhase::ReduceScatter, step, right, left,
                        (rank - step - 1 + nranks) % nranks,
                        (rank - step - 2 + nranks) % nranks});
  }
  for (int step = 0; step < nranks - 1; ++step) {
    schedule.push_back({RingPhase::AllGather, step, right, left,
                        (rank - step + nranks) % nranks,
                        (rank - step - 1 + nranks) % nranks});
  }
  return schedule;
}

}  // namespace gclab
