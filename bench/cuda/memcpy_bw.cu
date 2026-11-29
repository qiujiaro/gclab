#include <cstdio>
#include <cstring>

int main(int argc, char** argv) {
  if (argc == 2 && std::strcmp(argv[1], "--help") == 0) {
    std::puts("Usage: memcpy_bw [--min-bytes N] [--max-bytes N] [--iters N]");
    std::puts("M3: pageable/pinned H2D, D2H and D2D bandwidth via CUDA events.");
    return 0;
  }
  std::fputs(
      "memcpy_bw: M3 skeleton; implement allocation, warmup, event timing, "
      "validation, and MEASURED CSV output\n",
      stderr);
  return 2;
}
