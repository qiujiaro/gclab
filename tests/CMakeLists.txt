add_library(testlib_main STATIC testlib_main.cc)
target_include_directories(testlib_main PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(testlib_main PUBLIC gclab_core)

# One binary per Module-1 step so you can make them pass one at a time.
foreach(t
    test_step1_cost_model
    test_step2_channel
    test_step3_transport
    test_step4_collectives)
  add_executable(${t} ${t}.cc)
  target_link_libraries(${t} PRIVATE testlib_main)
  add_test(NAME ${t} COMMAND ${t})
  # Every test is bounded: a hang becomes a failure, never a stuck terminal.
  set_tests_properties(${t} PROPERTIES TIMEOUT 60 LABELS "cpu_only;module1")
endforeach()

# Module-2 algorithm, transport, topology, and bandwidth tests.
# Run M1 alone with: ctest -L module1
foreach(t
    test_step5_async
    test_step6_ring
    test_step7_pipeline
    test_step8_tree_topology)
  add_executable(${t} ${t}.cc)
  target_link_libraries(${t} PRIVATE testlib_main)
  add_test(NAME ${t} COMMAND ${t})
  set_tests_properties(${t} PROPERTIES TIMEOUT 60 LABELS "cpu_only;module2")
endforeach()

add_executable(test_step9_ring_schedule test_step9_ring_schedule.cc)
target_link_libraries(test_step9_ring_schedule PRIVATE testlib_main)
add_test(NAME test_step9_ring_schedule COMMAND test_step9_ring_schedule)
set_tests_properties(test_step9_ring_schedule PROPERTIES
  TIMEOUT 60
  LABELS "cpu_only;module4")

find_package(Python3 3.10 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
  add_test(
    NAME test_m2_analysis
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_m2_analysis.py)
  set_tests_properties(test_m2_analysis PROPERTIES
    TIMEOUT 30
    LABELS "cpu_only;module2")
  add_test(
    NAME test_m3_analysis
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_m3_analysis.py)
  set_tests_properties(test_m3_analysis PROPERTIES
    TIMEOUT 30
    LABELS "cpu_only;module3")

  execute_process(
    COMMAND ${Python3_EXECUTABLE}
            -c "import torch; assert torch.distributed.is_available()"
    RESULT_VARIABLE GCLAB_TORCH_IMPORT_RESULT
    OUTPUT_QUIET
    ERROR_QUIET)
  if(GCLAB_TORCH_IMPORT_RESULT EQUAL 0)
    add_test(
      NAME test_torch_distributed
      COMMAND ${Python3_EXECUTABLE} -m unittest discover
              -s ${CMAKE_SOURCE_DIR}/pytorch/tests
              -p test_*.py
              -v)
    set_tests_properties(test_torch_distributed PROPERTIES
      TIMEOUT 120
      LABELS "cpu_only;torch_cpu;module7"
      ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/pytorch")
  endif()
endif()

if(GCLAB_ENABLE_CUDA)
  add_subdirectory(gpu)
endif()
