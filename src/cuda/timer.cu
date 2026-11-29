#include "gclab/cuda/timer.h"

#include "gclab/common/cuda_check.h"

namespace gclab::cuda {

EventTimer::EventTimer() {
  GCLAB_CUDA_CHECK(cudaEventCreate(&start_));
  try {
    GCLAB_CUDA_CHECK(cudaEventCreate(&stop_));
  } catch (...) {
    (void)cudaEventDestroy(start_);
    start_ = nullptr;
    throw;
  }
}

EventTimer::~EventTimer() {
  if (stop_ != nullptr) (void)cudaEventDestroy(stop_);
  if (start_ != nullptr) (void)cudaEventDestroy(start_);
}

void EventTimer::begin(cudaStream_t stream) {
  GCLAB_CUDA_CHECK(cudaEventRecord(start_, stream));
}

float EventTimer::end_ms(cudaStream_t stream) {
  GCLAB_CUDA_CHECK(cudaEventRecord(stop_, stream));
  GCLAB_CUDA_CHECK(cudaEventSynchronize(stop_));
  float elapsed_ms = 0.0f;
  GCLAB_CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start_, stop_));
  return elapsed_ms;
}

}  // namespace gclab::cuda
