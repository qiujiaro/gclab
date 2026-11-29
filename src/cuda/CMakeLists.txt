add_library(gclab_cuda
  device_info.cu
  timer.cu
  p2p_transport.cu
  reduce_kernels.cu
  ring_allreduce.cu)

target_include_directories(gclab_cuda PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(gclab_cuda PUBLIC gclab_core CUDA::cudart)
set_target_properties(gclab_cuda PROPERTIES
  CUDA_SEPARABLE_COMPILATION ON
  POSITION_INDEPENDENT_CODE ON)
target_compile_options(gclab_cuda PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
