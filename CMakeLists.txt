cmake_minimum_required(VERSION 3.24)
project(llm_inference_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(LIE_CUDA "Build the CUDA backend" ON)
option(LIE_NATIVE "Use -march=native" ON)

find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)

set(CMAKE_CXX_FLAGS_RELEASE "-O3")
if(LIE_NATIVE)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-march=native>)
endif()
add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall>)

add_library(lie_core STATIC
  src/json.cpp
  src/safetensors.cpp
  src/tokenizer.cpp
  src/config.cpp
  src/cpu_model.cpp
  src/sampler.cpp
  src/quant.cpp)
target_include_directories(lie_core PUBLIC src)
target_link_libraries(lie_core PUBLIC OpenMP::OpenMP_CXX Threads::Threads)

add_executable(lie-cpu tools/cpu_ref.cpp)
target_link_libraries(lie-cpu lie_core)
add_executable(lie-tokenize tools/tokenize.cpp)
target_link_libraries(lie-tokenize lie_core)

enable_testing()
add_executable(lie-tests tests/test_main.cpp)
target_link_libraries(lie-tests lie_core)
add_test(NAME unit COMMAND lie-tests)

if(LIE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES 120)  # RTX 50xx; override with -DCMAKE_CUDA_ARCHITECTURES=86 etc.
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --use_fast_math -lineinfo")
    add_library(lie_cuda STATIC
      src/cuda/kernels.cu
      src/cuda/gpu_model.cu)
    target_include_directories(lie_cuda PUBLIC src)
    target_link_libraries(lie_cuda PUBLIC lie_core CUDA::cudart)

    if(EXISTS ${CMAKE_SOURCE_DIR}/src/engine.cpp)
      add_library(lie_engine STATIC src/engine.cpp src/http_server.cpp)
      target_link_libraries(lie_engine PUBLIC lie_cuda)
    else()
      add_library(lie_engine INTERFACE)
      target_link_libraries(lie_engine INTERFACE lie_cuda)
    endif()

    foreach(t run bench ppl server)
      if(EXISTS ${CMAKE_SOURCE_DIR}/tools/${t}.cpp)
        add_executable(lie-${t} tools/${t}.cpp)
        target_link_libraries(lie-${t} lie_engine)
      endif()
    endforeach()
    add_executable(lie-kernel-tests tests/test_kernels.cu)
    target_link_libraries(lie-kernel-tests lie_cuda)
  else()
    message(STATUS "CUDA compiler not found: building CPU reference only")
  endif()
endif()
