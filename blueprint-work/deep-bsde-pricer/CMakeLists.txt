cmake_minimum_required(VERSION 3.22)
project(finite_difference_pricer LANGUAGES CXX)

set(PYBIND11_FINDPYTHON ON)
find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(fd_native fd_native.cpp)
target_compile_features(fd_native PRIVATE cxx_std_20)
set_target_properties(fd_native PROPERTIES CXX_EXTENSIONS OFF)
if(MINGW AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  target_link_options(fd_native PRIVATE -static)
endif()
