#pragma once

#include <cuda_runtime_api.h>

namespace gclab::cuda {

// CUDA-event timer for work enqueued on one stream. end_ms() records the stop
// event and synchronizes it before returning elapsed device time.
class EventTimer {
 public:
  EventTimer();
  ~EventTimer();

  EventTimer(const EventTimer&) = delete;
  EventTimer& operator=(const EventTimer&) = delete;

  void begin(cudaStream_t stream);
  float end_ms(cudaStream_t stream);

 private:
  cudaEvent_t start_ = nullptr;
  cudaEvent_t stop_ = nullptr;
};

}  // namespace gclab::cuda
