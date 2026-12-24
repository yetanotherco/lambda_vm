/*
 * The selftests' runtime, the part the C++ guest's platform/ provides there:
 * _start (main's return value is the halt code) and malloc / calloc /
 * aligned_alloc on a bump heap over [_end, 0xC0000000). memcpy and friends come from the archive's
 * compiler_builtins.
 */
#include <stddef.h>
#include <stdint.h>

extern char _end[];
int main(void);

static uintptr_t next;

void* aligned_alloc(size_t alignment, size_t size) {
    if (next == 0) next = (uintptr_t)_end;
    uintptr_t p = (next + alignment - 1) & ~(uintptr_t)(alignment - 1);
    if (p + size > 0xC0000000u) return 0;
    next = p + size;
    return (void*)p;
}

void* malloc(size_t size) { return aligned_alloc(16, size); }

/* Rust's zeroed allocations reach here: LLVM folds malloc + memset into calloc. */
void* calloc(size_t n, size_t size) {
    if (size != 0 && n > SIZE_MAX / size) return 0;
    unsigned char* p = malloc(n * size);
    if (p)
        for (size_t i = 0; i < n * size; ++i) p[i] = 0;
    return p;
}

void _start(void) {
    register long a0 __asm__("a0") = main();
    register long a7 __asm__("a7") = 93;
    __asm__ volatile("ecall" : : "r"(a0), "r"(a7) : "memory");
    for (;;) {
    }
}
