#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime_api.h>

#include "benchmark_common.h"
#include "gclab/common/cuda_check.h"

namespace {

using gclab::cuda::bench::ResultRow;

enum class PeerMode { kOn, kOff, kBoth };

struct Options {
  int src_device = 0;
  int dst_device = 1;
  std::size_t min_bytes = 1;
  std::size_t max_bytes = 1ULL << 30;
  int iterations = 50;
  int warmup_iterations = 5;
  bool bidirectional = false;
  PeerMode peer_mode = PeerMode::kBoth;
};

struct PeerSupport {
  bool src_to_dst = false;
  bool dst_to_src = false;
};

struct Resources {
  void* src_send = nullptr;
  void* src_receive = nullptr;
  void* dst_send = nullptr;
  void* dst_receive = nullptr;
  cudaStream_t src_stream = nullptr;
  cudaStream_t dst_stream = nullptr;
  cudaEvent_t src_start = nullptr;
  cudaEvent_t src_stop = nullptr;
  cudaEvent_t dst_start = nullptr;
  cudaEvent_t dst_stop = nullptr;
};

constexpr int kSrcPattern = 0xa5;
constexpr int kDstPattern = 0x5a;

[[noreturn]] void usage(const char* program, int exit_code) {
  std::FILE* output = exit_code == 0 ? stdout : stderr;
  std::fprintf(output,
               "Usage: %s [options]\n"
               "  --src N             source CUDA device (default: 0)\n"
               "  --dst N             destination CUDA device (default: 1)\n"
               "  --min-bytes N       first transfer size (default: 1)\n"
               "  --max-bytes N       last transfer size (default: 1073741824)\n"
               "  --iters N           measured iterations (default: 50)\n"
               "  --warmup N          warmup iterations (default: 5)\n"
               "  --peer-access MODE  on, off, or both (default: both)\n"
               "  --bidirectional     run simultaneous src<->dst traffic\n"
               "  -h, --help          show this help\n",
               program);
  std::exit(exit_code);
}

PeerMode parse_peer_mode(const std::string& value) {
  if (value == "on") return PeerMode::kOn;
  if (value == "off") return PeerMode::kOff;
  if (value == "both") return PeerMode::kBoth;
  throw std::invalid_argument("peer access must be on, off, or both: " + value);
}

Options parse_options(int argc, char** argv) {
  using gclab::cuda::bench::parse_integer;
  using gclab::cuda::bench::require_value;

  Options options;
  for (int index = 1; index < argc; ++index) {
    const std::string flag = argv[index];
    if (flag == "--help" || flag == "-h") usage(argv[0], 0);
    if (flag == "--bidirectional") {
      options.bidirectional = true;
      continue;
    }

    std::string value;
    require_value(argc, argv, index, flag, value);
    if (flag == "--src") {
      options.src_device = parse_integer<int>(value, "source device", 0);
    } else if (flag == "--dst") {
      options.dst_device = parse_integer<int>(value, "destination device", 0);
    } else if (flag == "--min-bytes") {
      options.min_bytes = parse_integer<std::size_t>(value, "minimum bytes", 1);
    } else if (flag == "--max-bytes") {
      options.max_bytes = parse_integer<std::size_t>(value, "maximum bytes", 1);
    } else if (flag == "--iters") {
      options.iterations = parse_integer<int>(value, "iterations", 1);
    } else if (flag == "--warmup") {
      options.warmup_iterations = parse_integer<int>(value, "warmup", 0);
    } else if (flag == "--peer-access") {
      options.peer_mode = parse_peer_mode(value);
    } else {
      throw std::invalid_argument("unknown flag: " + flag);
    }
  }
  if (options.src_device == options.dst_device) {
    throw std::invalid_argument("source and destination devices must differ");
  }
  gclab::cuda::bench::validate_size_sweep(options.min_bytes, options.max_bytes);
  return options;
}

PeerSupport query_peer_support(const Options& options) {
  int device_count = 0;
  GCLAB_CUDA_CHECK(cudaGetDeviceCount(&device_count));
  if (options.src_device >= device_count || options.dst_device >= device_count) {
    throw std::invalid_argument("source or destination device ordinal is out of range");
  }

  int src_to_dst = 0;
  int dst_to_src = 0;
  GCLAB_CUDA_CHECK(cudaDeviceCanAccessPeer(
      &src_to_dst, options.src_device, options.dst_device));
  GCLAB_CUDA_CHECK(cudaDeviceCanAccessPeer(
      &dst_to_src, options.dst_device, options.src_device));
  return {src_to_dst != 0, dst_to_src != 0};
}

void create_resources(const Options& options, Resources& resources) {
  GCLAB_CUDA_CHECK(cudaSetDevice(options.src_device));
  GCLAB_CUDA_CHECK(cudaMalloc(&resources.src_send, options.max_bytes));
  GCLAB_CUDA_CHECK(cudaMalloc(&resources.src_receive, options.max_bytes));
  GCLAB_CUDA_CHECK(cudaStreamCreateWithFlags(&resources.src_stream,
                                              cudaStreamNonBlocking));
  GCLAB_CUDA_CHECK(cudaEventCreate(&resources.src_start));
  GCLAB_CUDA_CHECK(cudaEventCreate(&resources.src_stop));

  GCLAB_CUDA_CHECK(cudaSetDevice(options.dst_device));
  GCLAB_CUDA_CHECK(cudaMalloc(&resources.dst_send, options.max_bytes));
  GCLAB_CUDA_CHECK(cudaMalloc(&resources.dst_receive, options.max_bytes));
  GCLAB_CUDA_CHECK(cudaStreamCreateWithFlags(&resources.dst_stream,
                                              cudaStreamNonBlocking));
  GCLAB_CUDA_CHECK(cudaEventCreate(&resources.dst_start));
  GCLAB_CUDA_CHECK(cudaEventCreate(&resources.dst_stop));
}

void destroy_resources(const Options& options, Resources& resources) noexcept {
  (void)cudaSetDevice(options.src_device);
  if (resources.src_stop != nullptr) {
    (void)cudaEventDestroy(resources.src_stop);
  }
  if (resources.src_start != nullptr) {
    (void)cudaEventDestroy(resources.src_start);
  }
  if (resources.src_stream != nullptr) {
    (void)cudaStreamDestroy(resources.src_stream);
  }
  if (resources.src_receive != nullptr) {
    (void)cudaFree(resources.src_receive);
  }
  if (resources.src_send != nullptr) {
    (void)cudaFree(resources.src_send);
  }

  (void)cudaSetDevice(options.dst_device);
  if (resources.dst_stop != nullptr) {
    (void)cudaEventDestroy(resources.dst_stop);
  }
  if (resources.dst_start != nullptr) {
    (void)cudaEventDestroy(resources.dst_start);
  }
  if (resources.dst_stream != nullptr) {
    (void)cudaStreamDestroy(resources.dst_stream);
  }
  if (resources.dst_receive != nullptr) {
    (void)cudaFree(resources.dst_receive);
  }
  if (resources.dst_send != nullptr) {
    (void)cudaFree(resources.dst_send);
  }
}

void initialize_resources(const Options& options, Resources& resources) {
  GCLAB_CUDA_CHECK(cudaSetDevice(options.src_device));
  GCLAB_CUDA_CHECK(cudaMemsetAsync(
      resources.src_send, kSrcPattern, options.max_bytes, resources.src_stream));
  GCLAB_CUDA_CHECK(cudaMemsetAsync(resources.src_receive, 0, options.max_bytes,
                                    resources.src_stream));
  GCLAB_CUDA_CHECK(cudaStreamSynchronize(resources.src_stream));

  GCLAB_CUDA_CHECK(cudaSetDevice(options.dst_device));
  GCLAB_CUDA_CHECK(cudaMemsetAsync(
      resources.dst_send, kDstPattern, options.max_bytes, resources.dst_stream));
  GCLAB_CUDA_CHECK(cudaMemsetAsync(resources.dst_receive, 0, options.max_bytes,
                                    resources.dst_stream));
  GCLAB_CUDA_CHECK(cudaStreamSynchronize(resources.dst_stream));
}

void set_peer_access(int accessor, int peer, bool enabled) {
  GCLAB_CUDA_CHECK(cudaSetDevice(accessor));
  const cudaError_t status = enabled ? cudaDeviceEnablePeerAccess(peer, 0)
                                     : cudaDeviceDisablePeerAccess(peer);
  const bool expected_state_error =
      (enabled && status == cudaErrorPeerAccessAlreadyEnabled) ||
      (!enabled && status == cudaErrorPeerAccessNotEnabled);
  if (expected_state_error) {
    (void)cudaGetLastError();
    return;
  }
  GCLAB_CUDA_CHECK(status);
}

struct DirectionResources {
  const void* source;
  void* destination;
  cudaStream_t stream;
  cudaEvent_t start;
  cudaEvent_t stop;
  unsigned char expected;
};

DirectionResources direction_resources(const Options& options,
                                       Resources& resources, int src) {
  if (src == options.src_device) {
    return {resources.src_send, resources.dst_receive, resources.src_stream,
            resources.src_start, resources.src_stop, kSrcPattern};
  }
  return {resources.dst_send, resources.src_receive, resources.dst_stream,
          resources.dst_start, resources.dst_stop, kDstPattern};
}

ResultRow measure_one_direction(const Options& options, Resources& resources,
                                int src, int dst, bool peer_enabled,
                                std::size_t bytes) {
  const DirectionResources direction =
      direction_resources(options, resources, src);

  GCLAB_CUDA_CHECK(cudaSetDevice(src));
  for (int iteration = 0; iteration < options.warmup_iterations; ++iteration) {
    GCLAB_CUDA_CHECK(cudaMemcpyPeerAsync(
        direction.destination, dst, direction.source, src, bytes,
        direction.stream));
  }
  GCLAB_CUDA_CHECK(cudaEventRecord(direction.start, direction.stream));
  for (int iteration = 0; iteration < options.iterations; ++iteration) {
    GCLAB_CUDA_CHECK(cudaMemcpyPeerAsync(
        direction.destination, dst, direction.source, src, bytes,
        direction.stream));
  }
  GCLAB_CUDA_CHECK(cudaEventRecord(direction.stop, direction.stream));
  GCLAB_CUDA_CHECK(cudaEventSynchronize(direction.stop));

  float elapsed_ms = 0.0F;
  GCLAB_CUDA_CHECK(cudaEventElapsedTime(
      &elapsed_ms, direction.start, direction.stop));

  cudaDeviceProp properties{};
  int driver_version = 0;
  int runtime_version = 0;
  GCLAB_CUDA_CHECK(cudaGetDeviceProperties(&properties, src));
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
  row.initialize("p2p_bw", peer_enabled ? "P2P" : "HOST_STAGED", src, dst,
                 bytes, false, options.iterations, latency_us,
                 static_cast<double>(bytes) / (latency_us * 1000.0),
                 properties.name, format_version(driver_version),
                 format_version(runtime_version), timestamp);
  return row;
}

ResultRow measure_bidirectional(const Options& options, Resources& resources,
                                bool peer_enabled, std::size_t bytes) {
  const DirectionResources forward =
      direction_resources(options, resources, options.src_device);
  const DirectionResources reverse =
      direction_resources(options, resources, options.dst_device);

  for (int iteration = 0; iteration < options.warmup_iterations; ++iteration) {
    GCLAB_CUDA_CHECK(cudaSetDevice(options.src_device));
    GCLAB_CUDA_CHECK(cudaMemcpyPeerAsync(
        forward.destination, options.dst_device, forward.source,
        options.src_device, bytes, forward.stream));
    GCLAB_CUDA_CHECK(cudaSetDevice(options.dst_device));
    GCLAB_CUDA_CHECK(cudaMemcpyPeerAsync(
        reverse.destination, options.src_device, reverse.source,
        options.dst_device, bytes, reverse.stream));
  }

  GCLAB_CUDA_CHECK(cudaSetDevice(options.src_device));
  GCLAB_CUDA_CHECK(cudaEventRecord(forward.start, forward.stream));
  for (int iteration = 0; iteration < options.iterations; ++iteration) {
    GCLAB_CUDA_CHECK(cudaMemcpyPeerAsync(
        forward.destination, options.dst_device, forward.source,
        options.src_device, bytes, forward.stream));
  }
  GCLAB_CUDA_CHECK(cudaEventRecord(forward.stop, forward.stream));

  GCLAB_CUDA_CHECK(cudaSetDevice(options.dst_device));
  GCLAB_CUDA_CHECK(cudaEventRecord(reverse.start, reverse.stream));
  for (int iteration = 0; iteration < options.iterations; ++iteration) {
    GCLAB_CUDA_CHECK(cudaMemcpyPeerAsync(
        reverse.destination, options.src_device, reverse.source,
        options.dst_device, bytes, reverse.stream));
  }
  GCLAB_CUDA_CHECK(cudaEventRecord(reverse.stop, reverse.stream));

  GCLAB_CUDA_CHECK(cudaSetDevice(options.src_device));
  GCLAB_CUDA_CHECK(cudaEventSynchronize(forward.stop));
  GCLAB_CUDA_CHECK(cudaSetDevice(options.dst_device));
  GCLAB_CUDA_CHECK(cudaEventSynchronize(reverse.stop));

  float src_ms = 0.0F;
  float dst_ms = 0.0F;
  GCLAB_CUDA_CHECK(cudaSetDevice(options.src_device));
  GCLAB_CUDA_CHECK(
      cudaEventElapsedTime(&src_ms, forward.start, forward.stop));
  GCLAB_CUDA_CHECK(cudaSetDevice(options.dst_device));
  GCLAB_CUDA_CHECK(
      cudaEventElapsedTime(&dst_ms, reverse.start, reverse.stop));

  cudaDeviceProp properties{};
  int driver_version = 0;
  int runtime_version = 0;
  GCLAB_CUDA_CHECK(
      cudaGetDeviceProperties(&properties, options.src_device));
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

  const double latency_us =
      static_cast<double>(std::max(src_ms, dst_ms)) * 1000.0 /
      static_cast<double>(options.iterations);
  const double bandwidth_GBps =
      2.0 * static_cast<double>(bytes) / (latency_us * 1000.0);
  ResultRow row;
  row.initialize("p2p_bw", peer_enabled ? "P2P" : "HOST_STAGED",
                 options.src_device, options.dst_device, bytes, false,
                 options.iterations, latency_us, bandwidth_GBps,
                 properties.name, format_version(driver_version),
                 format_version(runtime_version), timestamp);
  row.bidirectional = true;
  row.streams = 2;
  return row;
}


void validate_peer_copy(const Options& options, Resources& resources, int src,
                        int dst, std::size_t bytes) {
  const DirectionResources direction =
      direction_resources(options, resources, src);

  std::vector<unsigned char> host_buffer(bytes);
  GCLAB_CUDA_CHECK(cudaSetDevice(dst));
  GCLAB_CUDA_CHECK(cudaMemcpy(host_buffer.data(), direction.destination, bytes,
                              cudaMemcpyDeviceToHost));
  if (!std::all_of(host_buffer.begin(), host_buffer.end(),
                   [expected = direction.expected](unsigned char value) {
                     return value == expected;
                   })) {
    throw std::runtime_error("P2P copy validation failed");
  }
}

std::vector<bool> selected_peer_states(PeerMode mode) {
  if (mode == PeerMode::kOn) return {true};
  if (mode == PeerMode::kOff) return {false};
  return {false, true};
}

std::vector<ResultRow> run_benchmark(const Options& options) {
  const PeerSupport support = query_peer_support(options);
  Resources resources;
  std::vector<ResultRow> rows;
  try {
    create_resources(options, resources);
    initialize_resources(options, resources);
    for (bool peer_enabled : selected_peer_states(options.peer_mode)) {
      if (peer_enabled && (!support.src_to_dst || !support.dst_to_src)) {
        throw std::runtime_error(
            "peer access requested but the selected pair is not bidirectionally capable");
      }
      set_peer_access(options.src_device, options.dst_device, peer_enabled);
      set_peer_access(options.dst_device, options.src_device, peer_enabled);

      for (std::size_t bytes = options.min_bytes;;
           bytes = gclab::cuda::bench::next_size(bytes, options.max_bytes)) {
        rows.push_back(measure_one_direction(
            options, resources, options.src_device, options.dst_device,
            peer_enabled, bytes));
        validate_peer_copy(options, resources, options.src_device,
                           options.dst_device, bytes);

        rows.push_back(measure_one_direction(
            options, resources, options.dst_device, options.src_device,
            peer_enabled, bytes));
        validate_peer_copy(options, resources, options.dst_device,
                           options.src_device, bytes);

        if (options.bidirectional) {
          rows.push_back(measure_bidirectional(options, resources, peer_enabled,
                                               bytes));
          validate_peer_copy(options, resources, options.src_device,
                             options.dst_device, bytes);
          validate_peer_copy(options, resources, options.dst_device,
                             options.src_device, bytes);
        }
        if (bytes == options.max_bytes) break;
      }
    }
  } catch (...) {
    destroy_resources(options, resources);
    throw;
  }
  destroy_resources(options, resources);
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
    std::fprintf(stderr, "p2p_bw: %s\n", error.what());
    return 2;
  }
}
