#include <cstdio>
#include <cstring>

int main(int argc, char** argv) {
  if (argc == 2 && std::strcmp(argv[1], "--help") == 0) {
    std::puts("Usage: stream_overlap [--bytes N] [--streams N] [--iters N]");
    std::puts("M3: compare serial, independent-stream, event-dependent, and default-stream cases.");
    return 0;
  }
  std::fputs(
      "stream_overlap: M3 skeleton; add a compute kernel, pinned copies, "
      "explicit events, and an nsys-friendly NVTX range layout\n",
      stderr);
  return 2;
}
