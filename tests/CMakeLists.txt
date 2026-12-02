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
endif()

if(GCLAB_ENABLE_CUDA)
  add_subdirectory(gpu)
endif()
