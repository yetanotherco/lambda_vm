# The LambdaVM build of ziskethone's C++ block guest (evmone backend). Driven by
# build.sh, which fetches and patches the sources and passes their paths:
#   ZISKETHONE_SRC  ziskethone's cpp-guest/ directory
#   EVMONE_SRC      evmone with ziskethone's evmone patches applied
#   INTX_INCLUDE    intx's include/ directory
#   ETHONE_SYSROOT  the LambdaVM sysroot (newlib C and GNU libstdc++ headers)
#   ETHONE_ACCEL_LIB  the accelerator bindings (accel/, liblambda_accel.a)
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
set(ACCEL ${CMAKE_CURRENT_SOURCE_DIR}/accel)

# The guest's optimization flags (the Release flags, so -mllvm pairs stay together):
# -O3 with the LLVM inlining and unrolling limits of the Rust guests' build
# (executor/programs/rust/ethrex_gp2/.cargo/config.toml), and full LTO. Against -O2:
# -3.5 % cycles on the 15 bench blocks; LTO another -2.9 %.
set(ETHONE_OPT "-O3 -flto -mllvm -inline-threshold=4749 -mllvm -unroll-threshold=378 -mllvm -jump-threading-threshold=16 -mllvm -inline-instr-cost=1 -mllvm -inline-memaccess-cost=1 -mllvm -max-uses-for-sinking=119 -mllvm -early-ifcvt-limit=29"
    CACHE STRING "Guest optimization flags")
set(CMAKE_BUILD_TYPE Release)
set(CMAKE_C_FLAGS_RELEASE "${ETHONE_OPT} -DNDEBUG")
set(CMAKE_CXX_FLAGS_RELEASE "${ETHONE_OPT} -DNDEBUG")

# --- sources -----------------------------------------------------------------
# The guest's block-validation pipeline. Its entry point is platform/main.cpp
# (LambdaVM input and public statement), not ziskethone's main.cpp.
file(GLOB GUEST_SRC ${ZE}/src/*.cpp)
list(FILTER GUEST_SRC EXCLUDE REGEX "/ffi\\.cpp$|/main\\.cpp$")

# evmone's interpreter, as in the ZisK build (no x86 cpu check, no tracer).
file(GLOB EVMONE_CORE ${EVMONE_SRC}/lib/evmone/*.cpp)
list(FILTER EVMONE_CORE EXCLUDE REGEX "/cpu_check\\.cpp$|/tracing\\.cpp$")

# Every precompile family goes through ziskethone's EF-ABI wrappers below onto the
# accelerator bindings (accel/, liblambda_accel.a), as in ziskethone's ZisK build.
# evmone's secp256k1.cpp stays: the ECRECOVER precompile's own path.
file(GLOB PRECOMP_SRC ${EVMONE_SRC}/lib/evmone_precompiles/*.cpp)
list(FILTER PRECOMP_SRC EXCLUDE REGEX "/bls\\.cpp$|/kzg\\.cpp$|/kzg_precomputed_lines\\.cpp$|/modexp\\.cpp$|/bn254\\.cpp$|/secp256r1\\.cpp$|/sha256\\.cpp$|/blake2b\\.cpp$|/ripemd160\\.cpp$")
set(STATE_SRC ${EVMONE_SRC}/test/state/precompiles.cpp)

set(ZISK_WRAPPERS
  ${ZK}/keccak_zisk.cpp
  ${ZK}/sha256_zisk.cpp
  ${ZK}/secp256k1.cpp
  ${ZK}/modexp_zisk.cpp
  ${ZK}/bls12_381_eip2537.cpp
  ${ZK}/bls12_381_kzg.cpp
  ${ZK}/bn254_eip196.cpp
  ${ZK}/secp256r1_p256.cpp
  ${ZK}/ripemd160_zisk.cpp
  ${ZK}/blake2b_zisk.cpp
  ${ZK}/stdcxx_stubs.cpp
  ${ZK}/tracer_stubs.cpp)

set(PLATFORM_SRC
  ${PLATFORM}/main.cpp
  ${PLATFORM}/start.S
  ${PLATFORM}/mem.S
  ${PLATFORM}/runtime.cpp)

add_executable(ethone.elf
  ${GUEST_SRC} ${EVMONE_CORE} ${PRECOMP_SRC} ${STATE_SRC}
  ${ZISK_WRAPPERS} ${PLATFORM_SRC})

# ZEG_ZISK selects the guest paths of ziskethone (in-memory input, bump-allocator
# arenas, the EF-ABI precompile wrappers); ZEG_LAMBDA selects this platform where
# ziskethone's ZisK code would issue ZisK instructions.
target_compile_definitions(ethone.elf PRIVATE
  ZEG_ZISK
  ZEG_LAMBDA
  ZEG_BSWAP_BUILTIN
  ZEG_PUBLIC_OUTPUT_BLOCK_HASH
  ZEG_ANALYSIS_CACHE_SLOTS=1152
  PROJECT_VERSION="0.24.0")
target_compile_options(ethone.elf PRIVATE
  -Wno-unknown-attributes $<$<COMPILE_LANGUAGE:CXX>:-nostdinc++>)

# ECADD reaches evmone's generic add_affine inside precompiles.cpp: the BN254
# specialization routes it to zkvm_bn254_g1_add (as in ziskethone's ZisK build).
set_source_files_properties(${STATE_SRC} PROPERTIES
  COMPILE_OPTIONS "-include;${ZK}/bn254/add_affine_spec.hpp")

# Keccak-256 (every caller goes through keccak_zisk.cpp's ethash_keccak256): the
# bindings' inline call (LAMBDA_ACCEL_KECCAK_DIRECT), so their header must win over
# ziskethone's zisk/zkvm_accelerators.h, which the wrapper includes from its own
# directory; both share one include guard. Against the bindings' cached call: -1.9 %
# cycles and -1.8 M DMA rows on the 15 bench blocks for 18 % more Keccak calls, and
# no slower to prove on n18.
set_source_files_properties(${ZK}/keccak_zisk.cpp PROPERTIES
  COMPILE_OPTIONS "-include;${ACCEL}/include/zkvm_accelerators.h"
  COMPILE_DEFINITIONS LAMBDA_ACCEL_KECCAK_DIRECT)

# runtime.cpp's allocator copies with memcpy: keep it an out-of-line call.
set_source_files_properties(${PLATFORM}/runtime.cpp PROPERTIES COMPILE_OPTIONS "-fno-builtin")

# ziskethone's zisk/ ABI headers come before the bindings' (accel/include): its
# patched zkvm_u256_le.h takes platform/zkvm_u256_le_lambda.h (ADD/SUB/MUL/EXP inline,
# the division ops the bindings'); the other headers declare the same functions.
target_include_directories(ethone.elf PRIVATE
  ${PLATFORM}
  ${ZE}/include
  ${ZK}
  ${ACCEL}/include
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
if(NOT ETHONE_ACCEL_LIB)
  message(FATAL_ERROR "ETHONE_ACCEL_LIB is not set (run build.sh)")
endif()
target_link_libraries(ethone.elf PRIVATE ${ETHONE_ACCEL_LIB} ${ETHONE_LIBGCC})
