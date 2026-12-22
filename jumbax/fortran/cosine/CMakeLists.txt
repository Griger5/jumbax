cmake_minimum_required(VERSION 3.18)
project(fortran_cosine_ext LANGUAGES C CXX Fortran)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)

add_library(cosine_fortran STATIC src/cosine.F90)
nanobind_add_module(fortran_cosine_ext NOMINSIZE src/cosine_bindings.cpp)

target_link_libraries(fortran_cosine_ext PRIVATE cosine_fortran)

install(TARGETS fortran_cosine_ext LIBRARY DESTINATION .)