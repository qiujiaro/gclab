#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime_api.h>

#include "benchmark_common.h"
#include "gclab/common/cuda_check.h"

namespace {

using gclab::cuda::bench::ResultRow;

struct Options {
  int device = 0;
  std::size_t min_bytes = 1 << 10;
  std::size_t max_bytes = 1ULL << 30;
  int iterations = 50;
  int warmup_iterations = 5;
};

enum class CopyPath { kH2D, kD2H, kD2D };
enum class HostMemoryKind { kPageable, kPinned, kNotApplicable };

struct Resources {
  void* pageable_host = nullptr;
  void* pinned_host = nullptr;
  void* device_a = nullptr;
  void* device_b = nullptr;
  cudaStream_t stream = nullptr;
};

[[noreturn]] void usage(const char* program, int exit_code) {
  std::FILE* output = exit_code == 0 ? stdout : stderr;
  std::fprintf(output,
               "Usage: %s [options]\n"
               "  --device N       CUDA device ordinal (default: 0)\n"
               "  --min-bytes N    first transfer size (default: 1024)\n"
               "  --max-bytes N    last transfer size (default: 1073741824)\n"
               "  --iters N        measured iterations (default: 50)\n"
               "  --warmup N       warmup iterations (default: 5)\n"
               "  -h, --help       show this help\n",
               program);
  std::exit(exit_code);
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
    } else if (flag == "--min-bytes") {
      options.min_bytes = parse_integer<std::size_t>(value, "minimum bytes", 1);
    } else if (flag == "--max-bytes") {
      options.max_bytes = parse_integer<std::size_t>(value, "maximum bytes", 1);
    } else if (flag == "--iters") {
      options.iterations = parse_integer<int>(value, "iterations", 1);
    } else if (flag == "--warmup") {
      options.warmup_iterations = parse_integer<int>(value, "warmup", 0);
    } else {
      throw std::invalid_argument("unknown flag: " + flag);
    }
  }
  gclab::cuda::bench::validate_size_sweep(options.min_bytes, options.max_bytes);
  return options;
}

void create_resources(const Options& options, Resources& resources) {
  GCLAB_CUDA_CHECK(cudaSetDevice(options.device));

  resources.pageable_host = std::malloc(options.max_bytes);
  if (resources.pageable_host == nullptr) throw std::bad_alloc();

  GCLAB_CUDA_CHECK(cudaHostAlloc(&resources.pinned_host, options.max_bytes,
                                 cudaHostAllocDefault));
  GCLAB_CUDA_CHECK(cudaMalloc(&resources.device_a, options.max_bytes));
  GCLAB_CUDA_CHECK(cudaMalloc(&resources.device_b, options.max_bytes));
  GCLAB_CUDA_CHECK(
      cudaStreamCreateWithFlags(&resources.stream, cudaStreamNonBlocking));
}

void destroy_resources(Resources& resources) noexcept {
  if (resources.stream != nullptr) {
    (void)cudaStreamDestroy(resources.stream);
    resources.stream = nullptr;
  }
  if (resources.device_b != nullptr) {
    (void)cudaFree(resources.device_b);
    resources.device_b = nullptr;
  }
  if (resources.device_a != nullptr) {
    (void)cudaFree(resources.device_a);
    resources.device_a = nullptr;
  }
  if (resources.pinned_host != nullptr) {
    (void)cudaFreeHost(resources.pinned_host);
    resources.pinned_host = nullptr;
  }
  std::free(resources.pageable_host);
  resources.pageable_host = nullptr;
}

void initialize_resources(const Options& options, Resources& resources) {
  constexpr int kPattern = 0xa5;
  std::memset(resources.pageable_host, kPattern, options.max_bytes);
  std::memset(resources.pinned_host, kPattern, options.max_bytes);
  GCLAB_CUDA_CHECK(cudaMemcpyAsync(resources.device_a, resources.pinned_host,
                                   options.max_bytes, cudaMemcpyHostToDevice,
                                   resources.stream));
  GCLAB_CUDA_CHECK(cudaStreamSynchronize(resources.stream));
}

ResultRow measure_copy(const Options& options, Resources& resources,
                       CopyPath path, HostMemoryKind host_memory,
                       std::size_t bytes) {
  void* host = host_memory == HostMemoryKind::kPinned
                   ? resources.pinned_host
                   : resources.pageable_host;
  void* destination = nullptr;
  const void* source = nullptr;
  cudaMemcpyKind kind = cudaMemcpyDefault;
  const char* path_name = nullptr;
  if (path == CopyPath::kH2D) {
    destination = resources.device_a;
    source = host;
    kind = cudaMemcpyHostToDevice;
    path_name = "H2D";
  } else if (path == CopyPath::kD2H) {
    destination = host;
    source = resources.device_a;
    kind = cudaMemcpyDeviceToHost;
    path_name = "D2H";
  } else {
    destination = resources.device_b;
    source = resources.device_a;
    kind = cudaMemcpyDeviceToDevice;
    path_name = "D2D";
  }

  for (int iteration = 0; iteration < options.warmup_iterations; ++iteration) {
    GCLAB_CUDA_CHECK(cudaMemcpyAsync(destination, source, bytes, kind,
                                     resources.stream));
  }

  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  try {
    GCLAB_CUDA_CHECK(cudaEventCreate(&start));
    GCLAB_CUDA_CHECK(cudaEventCreate(&stop));
    GCLAB_CUDA_CHECK(cudaEventRecord(start, resources.stream));
    for (int iteration = 0; iteration < options.iterations; ++iteration) {
      GCLAB_CUDA_CHECK(cudaMemcpyAsync(destination, source, bytes, kind,
                                       resources.stream));
    }
    GCLAB_CUDA_CHECK(cudaEventRecord(stop, resources.stream));
    GCLAB_CUDA_CHECK(cudaEventSynchronize(stop));
  } catch (...) {
    if (stop != nullptr) (void)cudaEventDestroy(stop);
    if (start != nullptr) (void)cudaEventDestroy(start);
    throw;
  }

  float elapsed_ms = 0.0F;
  GCLAB_CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
  GCLAB_CUDA_CHECK(cudaEventDestroy(stop));
  GCLAB_CUDA_CHECK(cudaEventDestroy(start));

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
  row.initialize(
      "memcpy_bw", path_name,
      path == CopyPath::kH2D ? -1 : options.device,
      path == CopyPath::kD2H ? -1 : options.device, bytes,
      host_memory == HostMemoryKind::kPinned, options.iterations, latency_us,
      static_cast<double>(bytes) / (latency_us * 1000.0), properties.name,
      format_version(driver_version), format_version(runtime_version), timestamp);
  return row;
}

void validate_copy(const Options& options, Resources& resources, CopyPath path,
                   HostMemoryKind host_memory, std::size_t bytes) {
  (void)options;
  void* host = resources.pinned_host;
  if (path == CopyPath::kD2H) {
    host = host_memory == HostMemoryKind::kPinned ? resources.pinned_host
                                                  : resources.pageable_host;
  } else {
    const void* device_destination = path == CopyPath::kH2D
                                         ? resources.device_a
                                         : resources.device_b;
    GCLAB_CUDA_CHECK(cudaMemcpyAsync(host, device_destination, bytes,
                                     cudaMemcpyDeviceToHost,
                                     resources.stream));
  }
  GCLAB_CUDA_CHECK(cudaStreamSynchronize(resources.stream));

  const auto* data = static_cast<const unsigned char*>(host);
  for (std::size_t offset = 0; offset < bytes; ++offset) {
    if (data[offset] != 0xa5) {
      throw std::runtime_error("memcpy_bw validation failed at byte " +
                               std::to_string(offset));
    }
  }
}

std::vector<ResultRow> run_benchmark(const Options& options) {
  Resources resources;
  std::vector<ResultRow> rows;
  try {
    create_resources(options, resources);
    initialize_resources(options, resources);
    for (std::size_t bytes = options.min_bytes;;
         bytes = gclab::cuda::bench::next_size(bytes, options.max_bytes)) {
      for (HostMemoryKind memory :
           {HostMemoryKind::kPageable, HostMemoryKind::kPinned}) {
        rows.push_back(
            measure_copy(options, resources, CopyPath::kH2D, memory, bytes));
        validate_copy(options, resources, CopyPath::kH2D, memory, bytes);
        rows.push_back(
            measure_copy(options, resources, CopyPath::kD2H, memory, bytes));
        validate_copy(options, resources, CopyPath::kD2H, memory, bytes);
      }
      rows.push_back(measure_copy(options, resources, CopyPath::kD2D,
                                  HostMemoryKind::kNotApplicable, bytes));
      validate_copy(options, resources, CopyPath::kD2D,
                    HostMemoryKind::kNotApplicable, bytes);
      if (bytes == options.max_bytes) break;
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
    std::fprintf(stderr, "memcpy_bw: %s\n", error.what());
    return 2;
  }
}
