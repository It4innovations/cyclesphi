# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: Apache-2.0

# cyclesphi rafi: data-parallel rendering with one MPI rank per GPU, the rays exchanged with the
# rafi library (https://github.com/ingowald/rafi, Apache-2.0). See docs/RAFI_MULTI_GPU.md.
#
# rafi is header-only (rafi/rafi.h, rafi/implementation.h). A patched copy of it is vendored in
# extern/rafi (commit 7a7bb93, Apache-2.0, see extern/rafi/rafi/implementation.h and
# docs/RAFI_MULTI_GPU.md): persistent sort buffers, its own CUDA stream, no device-wide
# synchronization, and no owl/OptiX dependency. It needs a CUDA-aware MPI (device pointers are
# passed to MPI_Isend/MPI_Irecv).
#
#   RAFI_SOURCE_DIR   another rafi source tree with the same patches (default: extern/rafi)

enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)
find_package(MPI REQUIRED COMPONENTS C)

set(RAFI_SOURCE_DIR "" CACHE PATH
  "rafi sources (rafi/rafi.h, rafi/implementation.h); the vendored extern/rafi when empty")
set(RAFI_CUDA_ARCHITECTURES "75" CACHE STRING
  "CUDA architectures of the rafi exchange kernels")

if(NOT RAFI_SOURCE_DIR)
  set(RAFI_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/extern/rafi)
endif()
if(NOT EXISTS "${RAFI_SOURCE_DIR}/rafi/implementation.h")
  message(FATAL_ERROR "rafi not found in RAFI_SOURCE_DIR=${RAFI_SOURCE_DIR}")
endif()
message(STATUS "rafi: ${RAFI_SOURCE_DIR}, MPI: ${MPI_C_LIBRARIES}")

add_library(cycles_rafi_comm STATIC
  rafi_comm.h
  rafi_mpi.cu
)
set_target_properties(cycles_rafi_comm PROPERTIES
  CUDA_ARCHITECTURES "${RAFI_CUDA_ARCHITECTURES}"
  CUDA_STANDARD 17
  CUDA_RUNTIME_LIBRARY Static
  POSITION_INDEPENDENT_CODE ON
)
target_include_directories(cycles_rafi_comm
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/..
  PRIVATE
    ${RAFI_SOURCE_DIR}
)
target_compile_definitions(cycles_rafi_comm PUBLIC WITH_CYCLES_RAFI)
target_link_libraries(cycles_rafi_comm PUBLIC MPI::MPI_C CUDA::cudart_static)
