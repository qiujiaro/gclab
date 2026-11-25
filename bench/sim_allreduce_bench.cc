// Module-2 simulated AllReduce benchmark. CPU_ONLY.
//
// Sweeps algorithms, topology presets, rank counts, message sizes and chunk
// sizes. CSV is written to stdout and diagnostics to stderr, so callers can
// redirect stdout directly into analysis/plot_allreduce.py.

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gclab/sim/bandwidth.h"
#include "gclab/sim/collectives.h"
#include "gclab/sim/topology.h"
#include "gclab/sim/world.h"

using namespace gclab::sim;

namespace {

struct Args {
  std::vector<int> ranks{2, 4, 8};
  std::vector<std::string> algorithms{"ring", "tree", "double_tree"};
  std::vector<std::string> topologies{"pcie_switch", "nvlink_mesh"};
  std::vector<std::size_t> chunks{0, 4 << 10, 64 << 10};
  std::size_t min_bytes = 1 << 10;
  std::size_t max_bytes = 4 << 20;
  LinkParams pcie_device{1.0, 32.0};
  LinkParams pcie_uplink{2.0, 16.0};
  LinkParams nvlink{2.0, 150.0};
};

[[noreturn]] void usage(const char* program, int code) {
  std::FILE* stream = code == 0 ? stdout : stderr;
  std::fprintf(
      stream,
      "Usage: %s [options]\n"
      "  --ranks LIST             default: 2,4,8\n"
      "  --algorithms LIST        ring,tree,double_tree\n"
      "  --topologies LIST        pcie_switch,nvlink_mesh\n"
      "  --chunks LIST            bytes; 0 means one chunk per rank block\n"
      "  --min-bytes N            default: 1024\n"
      "  --max-bytes N            default: 4194304\n"
      "  --pcie-device-alpha-us X default: 1\n"
      "  --pcie-device-bw-GBps X  default: 32\n"
      "  --pcie-uplink-alpha-us X default: 2\n"
      "  --pcie-uplink-bw-GBps X  default: 16\n"
      "  --nvlink-alpha-us X      default: 2\n"
      "  --nvlink-bw-GBps X       default: 150\n",
      program);
  std::exit(code);
}

std::vector<std::string> split_list(const std::string& text) {
  std::vector<std::string> values;
  std::stringstream stream(text);
  std::string value;
  while (std::getline(stream, value, ',')) {
    if (value.empty()) throw std::invalid_argument("empty item in list: " + text);
    values.push_back(value);
  }
  if (values.empty()) throw std::invalid_argument("list must not be empty");
  return values;
}

long long parse_integer(const std::string& text, const char* name) {
  std::size_t consumed = 0;
  const long long value = std::stoll(text, &consumed);
  if (consumed != text.size()) {
    throw std::invalid_argument(std::string(name) + " must be an integer: " + text);
  }
  return value;
}

double parse_double(const std::string& text, const char* name) {
  std::size_t consumed = 0;
  const double value = std::stod(text, &consumed);
  if (consumed != text.size()) {
    throw std::invalid_argument(std::string(name) + " must be a number: " + text);
  }
  return value;
}

std::vector<int> parse_ranks(const std::string& text) {
  std::vector<int> ranks;
  for (const std::string& item : split_list(text)) {
    const long long value = parse_integer(item, "rank count");
    if (value < 2 || value > std::numeric_limits<int>::max()) {
      throw std::invalid_argument("rank counts must be in [2, INT_MAX]");
    }
    ranks.push_back(static_cast<int>(value));
  }
  return ranks;
}

std::vector<std::size_t> parse_chunks(const std::string& text) {
  std::vector<std::size_t> chunks;
  for (const std::string& item : split_list(text)) {
    const long long value = parse_integer(item, "chunk size");
    if (value < 0) throw std::invalid_argument("chunk sizes must be non-negative");
    const auto chunk = static_cast<std::size_t>(value);
    if (chunk != 0 && chunk % sizeof(float) != 0) {
      throw std::invalid_argument("non-zero chunk sizes must be float-aligned");
    }
    chunks.push_back(chunk);
  }
  return chunks;
}

Args parse_args(int argc, char** argv) {
  Args args;
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    if (flag == "--help" || flag == "-h") usage(argv[0], 0);
    if (i + 1 >= argc) throw std::invalid_argument("missing value for " + flag);
    const std::string value = argv[++i];
    if (flag == "--ranks") {
      args.ranks = parse_ranks(value);
    } else if (flag == "--algorithms") {
      args.algorithms = split_list(value);
    } else if (flag == "--topologies") {
      args.topologies = split_list(value);
    } else if (flag == "--chunks") {
      args.chunks = parse_chunks(value);
    } else if (flag == "--min-bytes") {
      const long long parsed = parse_integer(value, "minimum bytes");
      if (parsed <= 0) throw std::invalid_argument("minimum bytes must be positive");
      args.min_bytes = static_cast<std::size_t>(parsed);
    } else if (flag == "--max-bytes") {
      const long long parsed = parse_integer(value, "maximum bytes");
      if (parsed <= 0) throw std::invalid_argument("maximum bytes must be positive");
      args.max_bytes = static_cast<std::size_t>(parsed);
    } else if (flag == "--pcie-device-alpha-us") {
      args.pcie_device.alpha_us = parse_double(value, "PCIe device alpha");
    } else if (flag == "--pcie-device-bw-GBps") {
      args.pcie_device.beta_GBps = parse_double(value, "PCIe device bandwidth");
    } else if (flag == "--pcie-uplink-alpha-us") {
      args.pcie_uplink.alpha_us = parse_double(value, "PCIe uplink alpha");
    } else if (flag == "--pcie-uplink-bw-GBps") {
      args.pcie_uplink.beta_GBps = parse_double(value, "PCIe uplink bandwidth");
    } else if (flag == "--nvlink-alpha-us") {
      args.nvlink.alpha_us = parse_double(value, "NVLink alpha");
    } else if (flag == "--nvlink-bw-GBps") {
      args.nvlink.beta_GBps = parse_double(value, "NVLink bandwidth");
    } else {
      throw std::invalid_argument("unknown flag: " + flag);
    }
  }

  if (args.min_bytes > args.max_bytes) {
    throw std::invalid_argument("minimum bytes must not exceed maximum bytes");
  }
  if (args.min_bytes % sizeof(float) != 0 ||
      args.max_bytes % sizeof(float) != 0) {
    throw std::invalid_argument("message sizes must be float-aligned");
  }
  for (const std::string& algorithm : args.algorithms) {
    if (algorithm != "ring" && algorithm != "tree" && algorithm != "double_tree") {
      throw std::invalid_argument("unknown algorithm: " + algorithm);
    }
  }
  for (const std::string& topology : args.topologies) {
    if (topology != "pcie_switch" && topology != "nvlink_mesh") {
      throw std::invalid_argument("unknown topology: " + topology);
    }
  }
  return args;
}

std::shared_ptr<const Topology> make_topology(const Args& args,
                                               const std::string& name,
                                               int nranks) {
  if (name == "pcie_switch") {
    return std::make_shared<Topology>(
        Topology::pcie_switch(nranks, args.pcie_device, args.pcie_uplink));
  }
  return std::make_shared<Topology>(Topology::nvlink_mesh(nranks, args.nvlink));
}

RunResult run_case(const Args& args, const std::string& topology,
                   const std::string& algorithm, int nranks,
                   std::size_t bytes, std::size_t chunk_bytes) {
  WorldConfig config;
  config.nranks = nranks;
  config.topology = make_topology(args, topology, nranks);
  World world(std::move(config));
  const std::size_t count = bytes / sizeof(float);
  return world.run([&](Transport& transport) {
    std::vector<float> send(count, static_cast<float>(transport.rank() + 1));
    std::vector<float> recv(count);
    if (algorithm == "ring") {
      allreduce_ring(transport, send.data(), recv.data(), count, ReduceOp::Sum,
                     chunk_bytes);
    } else if (algorithm == "tree") {
      allreduce_tree(transport, send.data(), recv.data(), count, ReduceOp::Sum);
    } else {
      allreduce_double_binary_tree(transport, send.data(), recv.data(), count,
                                   ReduceOp::Sum, chunk_bytes);
    }
  });
}

std::vector<std::size_t> chunks_for(const Args& args,
                                    const std::string& algorithm) {
  if (algorithm == "tree") return {0};
  return args.chunks;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args args = parse_args(argc, argv);
    std::printf("mode,collective,algorithm,topology,nranks,count,bytes,chunk_bytes,"
                "latency_us,algbw_GBps,busbw_GBps\n");
    for (const std::string& topology : args.topologies) {
      for (int nranks : args.ranks) {
        for (const std::string& algorithm : args.algorithms) {
          for (std::size_t bytes = args.min_bytes;;) {
            for (std::size_t chunk_bytes : chunks_for(args, algorithm)) {
              const RunResult result = run_case(args, topology, algorithm, nranks,
                                                bytes, chunk_bytes);
              const double algbw = algorithm_bandwidth_GBps(bytes, result.makespan_us);
              const double busbw = bus_bandwidth_GBps(
                  CollectiveKind::AllReduce, nranks, bytes, result.makespan_us);
              std::printf("SIMULATED,allreduce,%s,%s,%d,%zu,%zu,%zu,%.9f,%.9f,%.9f\n",
                          algorithm.c_str(), topology.c_str(), nranks,
                          bytes / sizeof(float), bytes, chunk_bytes,
                          result.makespan_us, algbw, busbw);
            }
            if (bytes >= args.max_bytes) break;
            if (bytes > args.max_bytes / 2) {
              bytes = args.max_bytes;
            } else {
              bytes *= 2;
            }
          }
        }
      }
    }
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "sim_allreduce_bench: %s\n", error.what());
    return 2;
  }
}
