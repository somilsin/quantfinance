cmake_minimum_required(VERSION 3.22)
project(lockfree_l2_lob LANGUAGES CXX)

option(LOB_BUILD_TESTS "Build the GoogleTest suite" ON)
option(LOB_BUILD_PYTHON "Build the Python module" ON)
option(LOB_BUILD_BENCHMARKS "Build the Google Benchmark executable" ON)
option(LOB_NATIVE_TUNING "Tune GCC or Clang output for the build host" ON)

include(FetchContent)
add_library(lob_options INTERFACE)
target_compile_features(lob_options INTERFACE cxx_std_20)
if(MSVC)
  target_compile_options(lob_options INTERFACE /O2 /W4 /WX)
else()
  target_compile_options(lob_options INTERFACE -O3 -Wall -Wextra -Werror)
  if(LOB_NATIVE_TUNING)
    target_compile_options(lob_options INTERFACE -march=native)
  endif()
endif()

add_library(lob STATIC src/order_book.cpp src/replay_engine.cpp)
target_include_directories(lob PUBLIC include)
target_link_libraries(lob PUBLIC lob_options)
set_target_properties(lob PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_EXTENSIONS OFF)

if(LOB_BUILD_TESTS)
  enable_testing()
  find_package(Threads REQUIRED)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  FetchContent_Declare(googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.16.0
    GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(googletest)
  add_executable(lob_tests tests/test_order_book.cpp tests/test_spsc.cpp)
  target_link_libraries(lob_tests PRIVATE lob GTest::gtest_main Threads::Threads)
  include(GoogleTest)
  gtest_discover_tests(lob_tests)
endif()

if(LOB_BUILD_PYTHON)
  set(PYBIND11_FINDPYTHON ON)
  find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
  FetchContent_Declare(pybind11
    GIT_REPOSITORY https://github.com/pybind/pybind11.git
    GIT_TAG v2.13.6
    GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(pybind11)
  pybind11_add_module(lob_py src/python_bindings.cpp)
  target_link_libraries(lob_py PRIVATE lob)
  if(MINGW AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    # Python does not search PATH for extension module runtime DLLs on Windows.
    target_link_options(lob_py PRIVATE -static)
  endif()
endif()

if(LOB_BUILD_BENCHMARKS)
  set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
  if(MINGW AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    # Google Benchmark 1.9.1 omits a cache enum case with LLVM-MinGW headers.
    set(BENCHMARK_ENABLE_WERROR OFF)
  endif()
  FetchContent_Declare(benchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG v1.9.1
    GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(benchmark)
  add_executable(bench_lob benchmarks/bench_lob.cpp)
  target_link_libraries(bench_lob PRIVATE lob benchmark::benchmark_main)
endif()
