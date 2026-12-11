#include "gclab/sim/cost_model.h"

#include "gclab/common/error.h"

namespace gclab::sim {

double wire_time_us(const LinkParams& link, std::size_t bytes) {
  // One decimal GB/s is 1,000 bytes/us.
  return static_cast<double>(bytes) / (1000.0 * link.beta_GBps);
}

double transfer_time_us(const LinkParams& link, std::size_t bytes) {
  return link.alpha_us + wire_time_us(link, bytes);
}

}  // namespace gclab::sim
