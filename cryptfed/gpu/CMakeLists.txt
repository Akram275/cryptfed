# CrypTFed GPU worker (FIDESlib). Build with ./build.sh; see docs/gpu.md.
cmake_minimum_required(VERSION 3.25)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()
project(cryptfed_gpu_worker LANGUAGES CXX CUDA)
find_package(fideslib REQUIRED CONFIG)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${FIDESLIB_CXX_FLAGS}")
# FIDESlib's CKKS headers include OpenFHE's, installed under the same prefix
set(FIDES_PREFIX "" CACHE PATH "FIDESlib + OpenFHE install prefix")
set(OFHE ${FIDES_PREFIX}/include/openfhe)
add_executable(cryptfed_gpu_worker worker.cu)
target_link_libraries(cryptfed_gpu_worker PRIVATE fideslib::fideslib)
target_include_directories(cryptfed_gpu_worker PRIVATE ${OFHE} ${OFHE}/third-party/include ${OFHE}/core ${OFHE}/pke
                           ${OFHE}/binfhe ${FIDES_PREFIX}/include/fideslib)
