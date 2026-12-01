#pragma once

#include <cstddef>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace gclab::cuda::bench {

inline const std::string& require_value(int argc, char** argv, int& index,
                                        const std::string& flag,
                                        std::string& storage) {
  if (index + 1 >= argc) {
    throw std::invalid_argument("missing value for " + flag);
  }
  storage = argv[++index];
  return storage;
}

template <typename Integer>
Integer parse_integer(const std::string& text, const char* name, Integer minimum,
                      Integer maximum = std::numeric_limits<Integer>::max()) {
  static_assert(std::is_integral_v<Integer>, "Integer must be an integral type");
  std::size_t consumed = 0;
  long long value = 0;
  try {
    value = std::stoll(text, &consumed);
  } catch (const std::exception&) {
    throw std::invalid_argument(std::string(name) + " must be an integer: " + text);
  }
  if (consumed != text.size()) {
    throw std::invalid_argument(std::string(name) + " must be an integer: " + text);
  }
  if (value < 0 || static_cast<unsigned long long>(value) >
                       static_cast<unsigned long long>(maximum) ||
      static_cast<unsigned long long>(value) <
          static_cast<unsigned long long>(minimum)) {
    throw std::invalid_argument(std::string(name) + " is out of range: " + text);
  }
  return static_cast<Integer>(value);
}

inline void validate_size_sweep(std::size_t minimum, std::size_t maximum) {
  if (minimum == 0) throw std::invalid_argument("minimum bytes must be positive");
  if (minimum > maximum) {
    throw std::invalid_argument("minimum bytes must not exceed maximum bytes");
  }
}

// Returns the next x2 sweep value without overflowing or skipping a non-power-of-two
// upper bound. A caller should stop when the current value equals maximum.
inline std::size_t next_size(std::size_t current, std::size_t maximum) {
  if (current >= maximum) return maximum;
  return current > maximum / 2 ? maximum : current * 2;
}

struct ResultRow {
  std::string mode = "MEASURED";
  std::string benchmark;
  std::string path;
  int src_device = -1;
  int dst_device = -1;
  std::size_t bytes = 0;
  bool pinned = false;
  bool bidirectional = false;
  int streams = 1;
  int iterations = 0;
  double latency_us = 0.0;
  double bandwidth_GBps = 0.0;
  std::string gpu;
  std::string driver;
  std::string cuda;
  std::string timestamp;

  void initialize(const std::string& benchmark_value,
                  const std::string& path_value, int src_device_value,
                  int dst_device_value, std::size_t bytes_value,
                  bool pinned_value, int iterations_value,
                  double latency_us_value, double bandwidth_GBps_value,
                  const std::string& gpu_value,
                  const std::string& driver_value,
                  const std::string& cuda_value,
                  const std::string& timestamp_value) {
    mode = "MEASURED";
    benchmark = benchmark_value;
    path = path_value;
    src_device = src_device_value;
    dst_device = dst_device_value;
    bytes = bytes_value;
    pinned = pinned_value;
    bidirectional = false;
    streams = 1;
    iterations = iterations_value;
    latency_us = latency_us_value;
    bandwidth_GBps = bandwidth_GBps_value;
    gpu = gpu_value;
    driver = driver_value;
    cuda = cuda_value;
    timestamp = timestamp_value;
  }
};

inline std::string csv_escape(const std::string& value) {
  if (value.find_first_of(",\"\n\r") == std::string::npos) return value;
  std::string escaped = "\"";
  for (char character : value) {
    if (character == '\"') escaped += '\"';
    escaped += character;
  }
  escaped += '\"';
  return escaped;
}

inline void print_csv_header() {
  std::puts("mode,benchmark,path,src_device,dst_device,bytes,pinned,bidirectional,"
            "streams,iterations,latency_us,bandwidth_GBps,gpu,driver,cuda,timestamp");
}

inline void print_csv_row(const ResultRow& row) {
  const std::string mode = csv_escape(row.mode);
  const std::string benchmark = csv_escape(row.benchmark);
  const std::string path = csv_escape(row.path);
  const std::string gpu = csv_escape(row.gpu);
  const std::string driver = csv_escape(row.driver);
  const std::string cuda = csv_escape(row.cuda);
  const std::string timestamp = csv_escape(row.timestamp);
  std::printf("%s,%s,%s,%d,%d,%zu,%d,%d,%d,%d,%.9f,%.9f,%s,%s,%s,%s\n",
              mode.c_str(), benchmark.c_str(), path.c_str(), row.src_device,
              row.dst_device, row.bytes, row.pinned ? 1 : 0,
              row.bidirectional ? 1 : 0, row.streams, row.iterations,
              row.latency_us, row.bandwidth_GBps, gpu.c_str(), driver.c_str(),
              cuda.c_str(), timestamp.c_str());
}

}  // namespace gclab::cuda::bench
