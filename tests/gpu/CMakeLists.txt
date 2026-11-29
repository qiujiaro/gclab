# Compile-only target for GPU_COMPILE environments. Runtime GPU tests arrive
# with M3/M4 and must carry the CTest label "gpu".
add_executable(test_cuda_compile test_cuda_compile.cu)
target_link_libraries(test_cuda_compile PRIVATE gclab_cuda CUDA::cudart)
