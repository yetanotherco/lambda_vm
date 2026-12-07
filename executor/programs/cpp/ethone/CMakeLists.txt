# The LambdaVM build of ziskethone's C++ block guest (evmone backend). Driven by
# build.sh, which fetches and patches the sources and passes their paths:
#   ZISKETHONE_SRC  ziskethone's cpp-guest/ directory
#   EVMONE_SRC      evmone with ziskethone's evmone patches applied
#   INTX_INCLUDE    intx's include/ directory
#   ETHONE_SYSROOT  the LambdaVM sysroot (newlib C and GNU libstdc++ headers)
#
# Derived from ziskethone's cpp-guest/zisk/CMakeLists.txt. The guest sources and
# evmone are compiled as there; the ZisK platform layer (startup, runtime, memory
# DMA, accelerator thunks) is replaced by platform/.
cmake_minimum_required(VERSION 3.22)
project(lambda_ethone CXX C ASM)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

foreach(_v ZISKETHONE_SRC EVMONE_SRC INTX_INCLUDE ETHONE_SYSROOT)
  if(NOT ${_v})
    message(FATAL_ERROR "${_v} is not set (run build.sh)")
  endif()
endforeach()

set(ZE ${ZISKETHONE_SRC})
set(ZK ${ZISKETHONE_SRC}/zisk)
set(PLATFORM ${CMAKE_CURRENT_SOURCE_DIR}/platform)

set(ETHONE_OPT "-O2" CACHE STRING "Guest optimization flags")
separate_arguments(ETHONE_OPT_LIST UNIX_COMMAND "${ETHONE_OPT}")

# --- sources -----------------------------------------------------------------
# The guest's block-validation pipeline. Its entry point is platform/main.cpp
# (LambdaVM input and public statement), not ziskethone's main.cpp.
file(GLOB GUEST_SRC ${ZE}/src/*.cpp)
list(FILTER GUEST_SRC EXCLUDE REGEX "/ffi\\.cpp$|/main\\.cpp$")

# evmone's interpreter, as in the ZisK build (no x86 cpu check, no tracer).
file(GLOB EVMONE_CORE ${EVMONE_SRC}/lib/evmone/*.cpp)
list(FILTER EVMONE_CORE EXCLUDE REGEX "/cpu_check\\.cpp$|/tracing\\.cpp$")

# evmone's software precompiles, for every family with no LambdaVM call here:
# RIPEMD-160, BLAKE2F, BN254 (with its pairing), P-256 and the secp256k1 software
# recovery (the fallback of platform/accel.cpp). The families with a LambdaVM
# call (Keccak, SHA-256, secp256k1 recovery) or with no implementation yet
# (MODEXP, BLS12-381, KZG) go through ziskethone's EF-ABI wrappers below.
file(GLOB PRECOMP_SRC ${EVMONE_SRC}/lib/evmone_precompiles/*.cpp)
list(FILTER PRECOMP_SRC EXCLUDE REGEX "/bls\\.cpp$|/kzg\\.cpp$|/kzg_precomputed_lines\\.cpp$|/modexp\\.cpp$|/sha256\\.cpp$")
file(GLOB PAIRING_SRC ${EVMONE_SRC}/lib/evmone_precompiles/pairing/bn254/*.cpp)
set(STATE_SRC ${EVMONE_SRC}/test/state/precompiles.cpp)

set(ZISK_WRAPPERS
  ${ZK}/keccak_zisk.cpp
  ${ZK}/sha256_zisk.cpp
  ${ZK}/secp256k1.cpp
  ${ZK}/modexp_zisk.cpp
  ${ZK}/bls12_381_eip2537.cpp
  ${ZK}/bls12_381_kzg.cpp
  ${ZK}/stdcxx_stubs.cpp
  ${ZK}/tracer_stubs.cpp)

set(PLATFORM_SRC
  ${PLATFORM}/main.cpp
  ${PLATFORM}/start.S
  ${PLATFORM}/mem.S
  ${PLATFORM}/runtime.cpp
  ${PLATFORM}/accel.cpp)

add_executable(ethone.elf
  ${GUEST_SRC} ${EVMONE_CORE} ${PRECOMP_SRC} ${PAIRING_SRC} ${STATE_SRC}
  ${ZISK_WRAPPERS} ${PLATFORM_SRC})

# ZEG_ZISK selects the guest paths of ziskethone (in-memory input, bump-allocator
# arenas, the EF-ABI precompile wrappers); ZEG_LAMBDA selects this platform where
# ziskethone's ZisK code would issue ZisK instructions.
target_compile_definitions(ethone.elf PRIVATE
  ZEG_ZISK
  ZEG_LAMBDA
  ZEG_JUMPDEST_SW
  ZEG_BSWAP_BUILTIN
  ZEG_PUBLIC_OUTPUT_BLOCK_HASH
  ZEG_ANALYSIS_CACHE_SLOTS=1152
  PROJECT_VERSION="0.24.0")
target_compile_options(ethone.elf PRIVATE ${ETHONE_OPT_LIST}
  -Wno-unknown-attributes $<$<COMPILE_LANGUAGE:CXX>:-nostdinc++>)

# runtime.cpp's allocator copies with memcpy: keep it an out-of-line call.
set_source_files_properties(${PLATFORM}/runtime.cpp PROPERTIES COMPILE_OPTIONS "-fno-builtin")

target_include_directories(ethone.elf PRIVATE
  ${PLATFORM}
  ${ZE}/include
  ${ZK}
  ${EVMONE_SRC}/include
  ${EVMONE_SRC}/evmc/include
  ${EVMONE_SRC}
  ${EVMONE_SRC}/lib
  ${EVMONE_SRC}/lib/evmone_precompiles
  ${INTX_INCLUDE})
# The pinned sysroot's GNU libstdc++ and newlib headers, after clang's own.
target_include_directories(ethone.elf SYSTEM PRIVATE
  ${ETHONE_SYSROOT}/include/c++/15.2.0
  ${ETHONE_SYSROOT}/include/c++/15.2.0/riscv64-unknown-elf
  ${ETHONE_SYSROOT}/include)

# Freestanding static link: lld's default layout, entry _start, no libc. libgcc
# (RV64IM multilib of the bare-metal GCC) supplies any compiler helper the
# runtime does not.
if(NOT ETHONE_LIBGCC)
  execute_process(COMMAND riscv64-unknown-elf-gcc -march=rv64im -mabi=lp64 -print-libgcc-file-name
    OUTPUT_VARIABLE ETHONE_LIBGCC OUTPUT_STRIP_TRAILING_WHITESPACE)
endif()
target_link_options(ethone.elf PRIVATE
  -fuse-ld=lld -nostdlib -static
  -Wl,--gc-sections -Wl,-e,_start -Wl,-Map,${CMAKE_CURRENT_BINARY_DIR}/ethone.map)
target_link_libraries(ethone.elf PRIVATE ${ETHONE_LIBGCC})
