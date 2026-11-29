#include <cstdio>
#include <cstring>

int main(int argc, char** argv) {
  if (argc == 2 && std::strcmp(argv[1], "--help") == 0) {
    std::puts("Usage: ring_allreduce [--devices LIST] [--bytes N] [--iters N]");
    std::puts("M4: own CUDA Ring AllReduce correctness and timing driver.");
    return 0;
  }
  std::fputs(
      "ring_allreduce: M4 skeleton; implement executor correctness before "
      "adding timing or NCCL comparison\n",
      stderr);
  return 2;
}
