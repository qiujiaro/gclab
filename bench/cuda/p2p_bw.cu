#include <cstdio>
#include <cstring>

int main(int argc, char** argv) {
  if (argc == 2 && std::strcmp(argv[1], "--help") == 0) {
    std::puts("Usage: p2p_bw [--src GPU] [--dst GPU] [--bidirectional] [--iters N]");
    std::puts("M3: peer-enabled/disabled latency and bandwidth with path labels.");
    return 0;
  }
  std::fputs(
      "p2p_bw: M3 skeleton; detect peer support before enabling it and never "
      "label a host-staged fallback as P2P\n",
      stderr);
  return 2;
}
