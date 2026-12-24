# Cross toolchain for the LambdaVM C++ guest: clang targeting bare-metal RV64IM.
#
# LambdaVM executes RV64IM only: no A, C, F/D, bit-manipulation or CSR instructions.
# Unaligned scalar loads and stores are single instructions, so the compiler may use
# them (-mno-strict-align) instead of byte-wise access.
set(CMAKE_SYSTEM_NAME Generic)
set(CMAKE_SYSTEM_PROCESSOR riscv64)
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

set(_LAMBDA_ARCH "--target=riscv64-unknown-elf -march=rv64im -mabi=lp64 -mcmodel=medany -mno-relax -mno-strict-align")
set(_LAMBDA_FREE "-fno-exceptions -fno-rtti -fno-unwind-tables -fno-asynchronous-unwind-tables -ffunction-sections -fdata-sections")

set(CMAKE_C_FLAGS_INIT   "${_LAMBDA_ARCH} ${_LAMBDA_FREE}")
set(CMAKE_CXX_FLAGS_INIT "${_LAMBDA_ARCH} ${_LAMBDA_FREE}")
set(CMAKE_ASM_FLAGS_INIT "${_LAMBDA_ARCH}")

set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
