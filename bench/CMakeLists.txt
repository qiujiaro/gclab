add_executable(sim_rooted_bench sim_rooted_bench.cc)
target_link_libraries(sim_rooted_bench PRIVATE gclab_core)

add_executable(sim_allreduce_bench sim_allreduce_bench.cc)
target_link_libraries(sim_allreduce_bench PRIVATE gclab_core)

if(GCLAB_BUILD_TESTS)
  add_test(
    NAME sim_allreduce_bench_smoke
    COMMAND sim_allreduce_bench
      --ranks 2
      --algorithms ring,tree,double_tree
      --topologies pcie_switch,nvlink_mesh
      --chunks 0,256
      --min-bytes 1024
      --max-bytes 2048)
  set_tests_properties(sim_allreduce_bench_smoke PROPERTIES
    TIMEOUT 30
    LABELS "cpu_only;module2"
    PASS_REGULAR_EXPRESSION "SIMULATED,allreduce")
endif()

if(GCLAB_ENABLE_CUDA)
  add_subdirectory(cuda)
endif()
