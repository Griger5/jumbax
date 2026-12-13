cmake_minimum_required(VERSION 3.18)
project(cpp_cosine_ext LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(cpp_cosine_ext NOMINSIZE src/cosine_bindings.cpp)
target_link_libraries(cpp_cosine_ext PRIVATE ${cpp_cosine_ext_LIBRARIES})

target_include_directories(cpp_cosine_ext PRIVATE ${cpp_cosine_ext_INCLUDE_DIRS})
target_compile_definitions(cpp_cosine_ext PRIVATE RELEASE)

install(TARGETS cpp_cosine_ext LIBRARY DESTINATION .)