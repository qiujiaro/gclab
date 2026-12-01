foreach(target
    cuda_device_info
    memcpy_bw
    p2p_bw
    stream_overlap
    ring_allreduce)
  add_executable(${target} ${target}.cu)
  target_link_libraries(${target} PRIVATE gclab_cuda CUDA::cudart)
  set_target_properties(${target} PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
endforeach()

target_link_libraries(stream_overlap PRIVATE CUDA::nvToolsExt)
