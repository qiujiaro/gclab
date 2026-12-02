#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime_api.h>
#include <nvtx3/nvToolsExt.h>

#include "benchmark_common.h"
#include "gclab/common/cuda_check.h"

namespace {

using gclab::cuda::bench::ResultRow;

enum class OverlapCase { kAll, kSerial, kIndependent, kEventDependent, kLegacyDefault };

struct Options {
  int device = 0;
  std::size_t bytes = 64ULL << 20;
  int streams = 2;
  int iterations = 20;
  int warmup_iterations = 3;
  int kernel_iterations = 1000;
  OverlapCase selected_case = OverlapCase::kAll;
};

struct Resources {
  float* pinned_host = nullptr;
  float* copy_buffer = nullptr;
  float* compute_input = nullptr;
  float* compute_output = nullptr;
  cudaStream_t control_stream = nullptr;
  cudaStream_t copy_stream = nullptr;
  cudaStream_t compute_stream = nullptr;
  cudaEvent_t start = nullptr;
  cudaEvent_t copy_done = nullptr;
  cudaEvent_t compute_done = nullptr;
  cudaEvent_t stop = nullptr;
};

__global__ void compute_kernel(const float* input, float* output,
                               std::size_t count, int work_iterations) {
  const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count) return;

  float value = input[index];
  for (int iteration = 0; iteration < work_iterations; ++iteration) {
    value = value * 1.000001F + 0.000001F;
  }
  output[index] = value;
}

constexpr int kThreadsPerBlock = 256;

void launch_compute(const Options& options, const Resources& resources,
                    cudaStream_t stream) {
  const std::size_t count = options.bytes / sizeof(float);
  const unsigned int blocks = static_cast<unsigned int>(
      (count + kThreadsPerBlock - 1) / kThreadsPerBlock);
  compute_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
      resources.compute_input, resources.compute_output, count,
      options.kernel_iterations);
  GCLAB_CUDA_CHECK(cudaGetLastError());
}

class NvtxRange {
 public:
  explicit NvtxRange(const char* name) { nvtxRangePushA(name); }
  ~NvtxRange() { nvtxRangePop(); }

  NvtxRange(const NvtxRange&) = delete;
  NvtxRange& operator=(const NvtxRange&) = delete;
};

[[noreturn]] void usage(const char* program, int exit_code) {
  std::FILE* output = exit_code == 0 ? stdout : stderr;
  std::fprintf(
      output,
      "Usage: %s [options]\n"
      "  --device N          CUDA device ordinal (default: 0)\n"
      "  --bytes N           bytes copied per iteration (default: 67108864)\n"
      "  --streams N         non-default stream count (default: 2)\n"
      "  --iters N           measured iterations (default: 20)\n"
      "  --warmup N          warmup iterations (default: 3)\n"
      "  --kernel-iters N    compute work per element (default: 1000)\n"
      "  --case NAME         all, serial, independent, event-dependent, or\n"
      "                      legacy-default (default: all)\n"
      "  -h, --help          show this help\n",
      program);
  std::exit(exit_code);
}

OverlapCase parse_case(const std::string& value) {
  if (value == "all") return OverlapCase::kAll;
  if (value == "serial") return OverlapCase::kSerial;
  if (value == "independent") return OverlapCase::kIndependent;
  if (value == "event-dependent") return OverlapCase::kEventDependent;
  if (value == "legacy-default") return OverlapCase::kLegacyDefault;
  throw std::invalid_argument("unknown overlap case: " + value);
}

Options parse_options(int argc, char** argv) {
  using gclab::cuda::bench::parse_integer;
  using gclab::cuda::bench::require_value;

  Options options;
  for (int index = 1; index < argc; ++index) {
    const std::string flag = argv[index];
    if (flag == "--help" || flag == "-h") usage(argv[0], 0);

    std::string value;
    require_value(argc, argv, index, flag, value);
    if (flag == "--device") {
      options.device = parse_integer<int>(value, "device", 0);
    } else if (flag == "--bytes") {
      options.bytes = parse_integer<std::size_t>(value, "bytes", 1);
    } else if (flag == "--streams") {
      options.streams = parse_integer<int>(value, "streams", 2);
    } else if (flag == "--iters") {
      options.iterations = parse_integer<int>(value, "iterations", 1);
    } else if (flag == "--warmup") {
      options.warmup_iterations = parse_integer<int>(value, "warmup", 0);
    } else if (flag == "--kernel-iters") {
      options.kernel_iterations = parse_integer<int>(value, "kernel iterations", 1);
    } else if (flag == "--case") {
      options.selected_case = parse_case(value);
    } else {
      throw std::invalid_argument("unknown flag: " + flag);
    }
  }
  if (options.bytes % sizeof(float) != 0) {
    throw std::invalid_argument("bytes must be a multiple of sizeof(float)");
  }
  return options;
}

void create_resources(const Options& options, Resources& resources) {
  GCLAB_CUDA_CHECK(cudaSetDevice(options.device));
  GCLAB_CUDA_CHECK(cudaMallocHost(&resources.pinned_host, options.bytes));
  GCLAB_CUDA_CHECK(cudaMalloc(&resources.copy_buffer, options.bytes));
  GCLAB_CUDA_CHECK(cudaMalloc(&resources.compute_input, options.bytes));
  GCLAB_CUDA_CHECK(cudaMalloc(&resources.compute_output, options.bytes));

  GCLAB_CUDA_CHECK(cudaStreamCreate(&resources.control_stream));
  GCLAB_CUDA_CHECK(cudaStreamCreateWithFlags(&resources.copy_stream,
                                              cudaStreamNonBlocking));
  GCLAB_CUDA_CHECK(cudaStreamCreateWithFlags(&resources.compute_stream,
                                              cudaStreamNonBlocking));

  GCLAB_CUDA_CHECK(cudaEventCreate(&resources.start));
  GCLAB_CUDA_CHECK(cudaEventCreateWithFlags(&resources.copy_done,
                                             cudaEventDisableTiming));
  GCLAB_CUDA_CHECK(cudaEventCreateWithFlags(&resources.compute_done,
                                             cudaEventDisableTiming));
  GCLAB_CUDA_CHECK(cudaEventCreate(&resources.stop));
}

void destroy_resources(Resources& resources) noexcept {
  if (resources.stop != nullptr) (void)cudaEventDestroy(resources.stop);
  if (resources.compute_done != nullptr) {
    (void)cudaEventDestroy(resources.compute_done);
  }
  if (resources.copy_done != nullptr) {
    (void)cudaEventDestroy(resources.copy_done);
  }
  if (resources.start != nullptr) (void)cudaEventDestroy(resources.start);
  if (resources.compute_stream != nullptr) {
    (void)cudaStreamDestroy(resources.compute_stream);
  }
  if (resources.copy_stream != nullptr) {
    (void)cudaStreamDestroy(resources.copy_stream);
  }
  if (resources.control_stream != nullptr) {
    (void)cudaStreamDestroy(resources.control_stream);
  }
  if (resources.compute_output != nullptr) {
    (void)cudaFree(resources.compute_output);
  }
  if (resources.compute_input != nullptr) {
    (void)cudaFree(resources.compute_input);
  }
  if (resources.copy_buffer != nullptr) {
    (void)cudaFree(resources.copy_buffer);
  }
  if (resources.pinned_host != nullptr) (void)cudaFreeHost(resources.pinned_host);
}

void initialize_resources(const Options& options, Resources& resources) {
  const std::size_t count = options.bytes / sizeof(float);
  std::vector<float> compute_input(count);
  for (std::size_t index = 0; index < count; ++index) {
    resources.pinned_host[index] =
        static_cast<float>(index % 251) / 251.0F;
    compute_input[index] = 0.25F + static_cast<float>(index % 1024) * 0.0001F;
  }
  GCLAB_CUDA_CHECK(cudaMemcpy(resources.compute_input, compute_input.data(),
                              options.bytes, cudaMemcpyHostToDevice));
  GCLAB_CUDA_CHECK(cudaMemset(resources.copy_buffer, 0, options.bytes));
  GCLAB_CUDA_CHECK(cudaMemset(resources.compute_output, 0, options.bytes));
}

ResultRow make_result(const Options& options, const char* path,
                      float elapsed_ms, int stream_count) {
  cudaDeviceProp properties{};
  int driver_version = 0;
  int runtime_version = 0;
  GCLAB_CUDA_CHECK(cudaGetDeviceProperties(&properties, options.device));
  GCLAB_CUDA_CHECK(cudaDriverGetVersion(&driver_version));
  GCLAB_CUDA_CHECK(cudaRuntimeGetVersion(&runtime_version));
  const auto format_version = [](int version) {
    return std::to_string(version / 1000) + "." +
           std::to_string((version % 1000) / 10);
  };
  char timestamp[32] = {};
  const std::time_t now = std::time(nullptr);
  std::tm utc{};
  gmtime_r(&now, &utc);
  std::strftime(timestamp, sizeof(timestamp), "%Y-%m-%dT%H:%M:%SZ", &utc);

  const double latency_us = static_cast<double>(elapsed_ms) * 1000.0 /
                            static_cast<double>(options.iterations);
  ResultRow row;
  row.initialize("stream_overlap", path, options.device, options.device,
                 options.bytes, true, options.iterations, latency_us,
                 static_cast<double>(options.bytes) / (latency_us * 1000.0),
                 properties.name, format_version(driver_version),
                 format_version(runtime_version), timestamp);
  row.streams = stream_count;
  return row;
}

float elapsed_time(const Resources& resources) {
  GCLAB_CUDA_CHECK(cudaEventSynchronize(resources.stop));
  float elapsed_ms = 0.0F;
  GCLAB_CUDA_CHECK(
      cudaEventElapsedTime(&elapsed_ms, resources.start, resources.stop));
  return elapsed_ms;
}

ResultRow run_serial_case(const Options& options, Resources& resources) {
  for (int iteration = 0; iteration < options.warmup_iterations; ++iteration) {
    GCLAB_CUDA_CHECK(cudaMemcpyAsync(
        resources.copy_buffer, resources.pinned_host, options.bytes,
        cudaMemcpyHostToDevice, resources.copy_stream));
    launch_compute(options, resources, resources.copy_stream);
  }
  GCLAB_CUDA_CHECK(cudaStreamSynchronize(resources.copy_stream));

  NvtxRange range("stream_overlap/serial");
  GCLAB_CUDA_CHECK(cudaEventRecord(resources.start, resources.copy_stream));
  for (int iteration = 0; iteration < options.iterations; ++iteration) {
    GCLAB_CUDA_CHECK(cudaMemcpyAsync(
        resources.copy_buffer, resources.pinned_host, options.bytes,
        cudaMemcpyHostToDevice, resources.copy_stream));
    launch_compute(options, resources, resources.copy_stream);
  }
  GCLAB_CUDA_CHECK(cudaEventRecord(resources.stop, resources.copy_stream));
  return make_result(options, "SERIAL", elapsed_time(resources), 1);
}

ResultRow run_independent_case(const Options& options, Resources& resources) {
  for (int iteration = 0; iteration < options.warmup_iterations; ++iteration) {
    GCLAB_CUDA_CHECK(cudaMemcpyAsync(
        resources.copy_buffer, resources.pinned_host, options.bytes,
        cudaMemcpyHostToDevice, resources.copy_stream));
    launch_compute(options, resources, resources.compute_stream);
  }
  GCLAB_CUDA_CHECK(cudaStreamSynchronize(resources.copy_stream));
  GCLAB_CUDA_CHECK(cudaStreamSynchronize(resources.compute_stream));

  NvtxRange range("stream_overlap/independent");
  GCLAB_CUDA_CHECK(cudaEventRecord(resources.start, resources.control_stream));
  GCLAB_CUDA_CHECK(cudaStreamWaitEvent(resources.copy_stream, resources.start));
  GCLAB_CUDA_CHECK(
      cudaStreamWaitEvent(resources.compute_stream, resources.start));
  for (int iteration = 0; iteration < options.iterations; ++iteration) {
    GCLAB_CUDA_CHECK(cudaMemcpyAsync(
        resources.copy_buffer, resources.pinned_host, options.bytes,
        cudaMemcpyHostToDevice, resources.copy_stream));
    launch_compute(options, resources, resources.compute_stream);
  }
  GCLAB_CUDA_CHECK(
      cudaEventRecord(resources.copy_done, resources.copy_stream));
  GCLAB_CUDA_CHECK(
      cudaEventRecord(resources.compute_done, resources.compute_stream));
  GCLAB_CUDA_CHECK(
      cudaStreamWaitEvent(resources.control_stream, resources.copy_done));
  GCLAB_CUDA_CHECK(
      cudaStreamWaitEvent(resources.control_stream, resources.compute_done));
  GCLAB_CUDA_CHECK(cudaEventRecord(resources.stop, resources.control_stream));
  return make_result(options, "INDEPENDENT", elapsed_time(resources), 2);
}

ResultRow run_event_dependent_case(const Options& options,
                                   Resources& resources) {
  for (int iteration = 0; iteration < options.warmup_iterations; ++iteration) {
    GCLAB_CUDA_CHECK(cudaMemcpyAsync(
        resources.copy_buffer, resources.pinned_host, options.bytes,
        cudaMemcpyHostToDevice, resources.copy_stream));
    GCLAB_CUDA_CHECK(
        cudaEventRecord(resources.copy_done, resources.copy_stream));
    GCLAB_CUDA_CHECK(
        cudaStreamWaitEvent(resources.compute_stream, resources.copy_done));
    launch_compute(options, resources, resources.compute_stream);
  }
  GCLAB_CUDA_CHECK(cudaStreamSynchronize(resources.compute_stream));

  NvtxRange range("stream_overlap/event-dependent");
  GCLAB_CUDA_CHECK(cudaEventRecord(resources.start, resources.control_stream));
  GCLAB_CUDA_CHECK(cudaStreamWaitEvent(resources.copy_stream, resources.start));
  for (int iteration = 0; iteration < options.iterations; ++iteration) {
    GCLAB_CUDA_CHECK(cudaMemcpyAsync(
        resources.copy_buffer, resources.pinned_host, options.bytes,
        cudaMemcpyHostToDevice, resources.copy_stream));
    GCLAB_CUDA_CHECK(
        cudaEventRecord(resources.copy_done, resources.copy_stream));
    GCLAB_CUDA_CHECK(
        cudaStreamWaitEvent(resources.compute_stream, resources.copy_done));
    launch_compute(options, resources, resources.compute_stream);
  }
  GCLAB_CUDA_CHECK(
      cudaEventRecord(resources.compute_done, resources.compute_stream));
  GCLAB_CUDA_CHECK(
      cudaStreamWaitEvent(resources.control_stream, resources.compute_done));
  GCLAB_CUDA_CHECK(cudaEventRecord(resources.stop, resources.control_stream));
  return make_result(options, "EVENT_DEPENDENT", elapsed_time(resources), 2);
}

ResultRow run_legacy_default_case(const Options& options,
                                  Resources& resources) {
  for (int iteration = 0; iteration < options.warmup_iterations; ++iteration) {
    GCLAB_CUDA_CHECK(cudaMemcpyAsync(resources.copy_buffer,
                                      resources.pinned_host, options.bytes,
                                      cudaMemcpyHostToDevice, nullptr));
    launch_compute(options, resources, resources.control_stream);
  }
  GCLAB_CUDA_CHECK(cudaStreamSynchronize(resources.control_stream));

  NvtxRange range("stream_overlap/legacy-default");
  GCLAB_CUDA_CHECK(cudaEventRecord(resources.start, nullptr));
  for (int iteration = 0; iteration < options.iterations; ++iteration) {
    GCLAB_CUDA_CHECK(cudaMemcpyAsync(resources.copy_buffer,
                                      resources.pinned_host, options.bytes,
                                      cudaMemcpyHostToDevice, nullptr));
    launch_compute(options, resources, resources.control_stream);
  }
  GCLAB_CUDA_CHECK(cudaEventRecord(resources.stop, nullptr));
  return make_result(options, "LEGACY_DEFAULT", elapsed_time(resources), 2);
}

void validate_result(const Options& options, Resources& resources,
                     OverlapCase overlap_case) {
  (void)overlap_case;
  GCLAB_CUDA_CHECK(cudaDeviceSynchronize());

  GCLAB_CUDA_CHECK(cudaMemcpy(resources.pinned_host, resources.copy_buffer,
                              options.bytes, cudaMemcpyDeviceToHost));
  const std::size_t count = options.bytes / sizeof(float);
  for (std::size_t index = 0; index < count; ++index) {
    const float expected = static_cast<float>(index % 251) / 251.0F;
    if (resources.pinned_host[index] != expected) {
      throw std::runtime_error("stream overlap copy validation failed");
    }
  }

  const std::size_t sample_count = std::min<std::size_t>(count, 32);
  for (std::size_t sample = 0; sample < sample_count; ++sample) {
    const std::size_t index = sample_count == 1
                                  ? 0
                                  : sample * (count - 1) / (sample_count - 1);
    float actual = 0.0F;
    GCLAB_CUDA_CHECK(cudaMemcpy(&actual, resources.compute_output + index,
                                sizeof(actual), cudaMemcpyDeviceToHost));
    float expected =
        0.25F + static_cast<float>(index % 1024) * 0.0001F;
    for (int iteration = 0; iteration < options.kernel_iterations;
         ++iteration) {
      expected = expected * 1.000001F + 0.000001F;
    }
    const float tolerance = 1.0e-4F * std::max(1.0F, std::fabs(expected));
    if (std::fabs(actual - expected) > tolerance) {
      throw std::runtime_error("stream overlap compute validation failed");
    }
  }
}

void run_case(const Options& options, Resources& resources,
              OverlapCase overlap_case, std::vector<ResultRow>& rows) {
  switch (overlap_case) {
    case OverlapCase::kSerial:
      rows.push_back(run_serial_case(options, resources));
      break;
    case OverlapCase::kIndependent:
      rows.push_back(run_independent_case(options, resources));
      break;
    case OverlapCase::kEventDependent:
      rows.push_back(run_event_dependent_case(options, resources));
      break;
    case OverlapCase::kLegacyDefault:
      rows.push_back(run_legacy_default_case(options, resources));
      break;
    case OverlapCase::kAll:
      throw std::logic_error("kAll must be expanded before run_case");
  }
  validate_result(options, resources, overlap_case);
}

std::vector<ResultRow> run_benchmark(const Options& options) {
  Resources resources;
  std::vector<ResultRow> rows;
  try {
    create_resources(options, resources);
    initialize_resources(options, resources);
    if (options.selected_case == OverlapCase::kAll) {
      for (OverlapCase overlap_case :
           {OverlapCase::kSerial, OverlapCase::kIndependent,
            OverlapCase::kEventDependent, OverlapCase::kLegacyDefault}) {
        run_case(options, resources, overlap_case, rows);
      }
    } else {
      run_case(options, resources, options.selected_case, rows);
    }
  } catch (...) {
    destroy_resources(resources);
    throw;
  }
  destroy_resources(resources);
  return rows;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options options = parse_options(argc, argv);
    const std::vector<ResultRow> rows = run_benchmark(options);
    gclab::cuda::bench::print_csv_header();
    for (const ResultRow& row : rows) gclab::cuda::bench::print_csv_row(row);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "stream_overlap: %s\n", error.what());
    return 2;
  }
}
