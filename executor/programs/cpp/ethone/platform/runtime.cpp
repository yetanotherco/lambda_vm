// runtime.cpp: freestanding C/C++ runtime of the C++ guest on LambdaVM.
//
// Adapted from ziskethone's cpp-guest/zisk/runtime.cpp (MIT/Apache-2.0): the same
// two-ended bump allocator (main heap up, per-transaction arena down), the same
// libstdc++ ABI surface and integer-only rehash policy. What differs is the
// platform: the EF I/O functions on LambdaVM's input region and commit call,
// termination through the panic call, and the heap bounds.
//
// LambdaVM calls used here (a7 = number):
//   2   panic   a0 = UTF-8 message, a1 = length; ends the run with an error
//   64  commit  a0 = 1, a1 = bytes, a2 = length; appends to the public output

#include <cstddef>
#include <cstdint>
#include <new>
#include <unordered_map>  // declares std::__detail::_Prime_rehash_policy
#include <utility>

#include <zeg/bswap.hpp>

namespace {

// The private input region: a 4-byte little-endian length at 0xFF00_0000, then the
// bytes. The length is clamped to the host's input cap, as every LambdaVM reader does.
constexpr uintptr_t kInputStart = 0xFF000000;
constexpr size_t kMaxInput = 512u * 1024 * 1024;

// The heap: from the end of the image to 0xC000_0000, the Rust guests' bound. Every
// heap address is below 2^32, so no heap buffer crosses a 2^32 boundary (the calls in
// the accelerator bindings rely on it).
constexpr uintptr_t kHeapTop = 0xC0000000;

// Failure message buffer: fatal() writes its line here (zeg::zisk::uart_*), and
// the panic call carries it.
char g_msg[256];
size_t g_msg_len = 0;

}  // namespace

extern "C" {

extern char _end[];  // lld: end of the image

void zeg_lambda_putc(char c) {
    if (g_msg_len < sizeof g_msg) g_msg[g_msg_len++] = c;
}

[[noreturn]] void zeg_lambda_panic(const char* msg, size_t len) {
    register uintptr_t a0 asm("a0") = reinterpret_cast<uintptr_t>(msg);
    register uintptr_t a1 asm("a1") = len;
    register uintptr_t a7 asm("a7") = 2;
    asm volatile("ecall" : : "r"(a0), "r"(a1), "r"(a7) : "memory");
    for (;;) {}
}

// Every abnormal end: the panic call, with what fatal() wrote, if anything.
[[noreturn]] void zeg_zisk_halt() {
    if (g_msg_len == 0) {
        static const char kMsg[] = "guest: abort";
        zeg_lambda_panic(kMsg, sizeof kMsg - 1);
    }
    zeg_lambda_panic(g_msg, g_msg_len);
}

// main returned nonzero (start.S).
[[noreturn]] void zeg_lambda_fail() {
    static const char kMsg[] = "guest: main returned nonzero";
    zeg_lambda_panic(kMsg, sizeof kMsg - 1);
}

void abort() { zeg_zisk_halt(); }

// ---- EF zkVM I/O (zkvm_io.h) -----------------------------------------------------
void read_input(const uint8_t** buf_ptr, size_t* buf_size) {
    uint32_t len = *reinterpret_cast<const volatile uint32_t*>(kInputStart);
    *buf_ptr = reinterpret_cast<const uint8_t*>(kInputStart + 4);
    *buf_size = len < kMaxInput ? len : kMaxInput;
}

void write_output(const uint8_t* output, size_t size) {
    register uintptr_t a0 asm("a0") = 1;
    register uintptr_t a1 asm("a1") = reinterpret_cast<uintptr_t>(output);
    register uintptr_t a2 asm("a2") = size;
    register uintptr_t a7 asm("a7") = 64;
    asm volatile("ecall" : "+r"(a0) : "r"(a1), "r"(a2), "r"(a7) : "memory");
}

// ---- allocator ---------------------------------------------------------------------
// Single-shot run: free() is a no-op. Main heap [_end, g_tx_low) grows up; the
// per-transaction arena (zeg/tx_arena.hpp) [g_tx_low, kHeapTop) grows down and is
// reset between transactions. malloc'd memory is not guaranteed zero (the heap can
// grow into arena memory already used and reset).
static char* g_next = nullptr;
static char* g_tx_low = reinterpret_cast<char*>(kHeapTop);

void* memcpy(void* dst, const void* src, size_t n);
void* memset(void* dst, int c, size_t n);

[[noreturn]] static void out_of_memory() {
    static const char kMsg[] = "guest: out of memory";
    zeg_lambda_panic(kMsg, sizeof kMsg - 1);
}

static inline char* heap_base() {
    if (!g_next) g_next = reinterpret_cast<char*>((reinterpret_cast<uintptr_t>(_end) + 15) & ~uintptr_t(15));
    return g_next;
}

// Rounds `size` up to 16 bytes, refusing a block that does not fit in `avail`.
static inline size_t fit16(size_t size, size_t avail) {
    if (size > avail) out_of_memory();
    size = (size + 15) & ~size_t(15);
    if (size > avail) out_of_memory();
    return size;
}

static inline char* heap_alloc(size_t size) {
    char* p = heap_base();
    g_next = p + fit16(size, static_cast<size_t>(g_tx_low - p));
    return p;
}

void* zeg_tx_arena_alloc(size_t size) noexcept {
    char* base = heap_base();
    g_tx_low -= fit16(size, static_cast<size_t>(g_tx_low - base));
    return g_tx_low;
}

void zeg_tx_arena_reset() noexcept { g_tx_low = reinterpret_cast<char*>(kHeapTop); }

void* malloc(size_t size) { return heap_alloc(size); }
void free(void*) {}

void* calloc(size_t n, size_t size) {
    if (size != 0 && n > SIZE_MAX / size) out_of_memory();
    void* p = heap_alloc(n * size);
    memset(p, 0, n * size);
    return p;
}

// The old block ends at or before the current heap end, so copy the lesser of the
// new size and what lies between the block and the heap end: never past memory the
// heap handed out.
void* realloc(void* ptr, size_t size) {
    if (!ptr) return heap_alloc(size);
    char* old_end = heap_base();
    char* p = heap_alloc(size);
    size_t avail = static_cast<size_t>(old_end - static_cast<char*>(ptr));
    memcpy(p, ptr, size < avail ? size : avail);
    return p;
}

void* aligned_alloc(size_t alignment, size_t size) {
    if (alignment < 16) alignment = 16;
    uintptr_t cur = reinterpret_cast<uintptr_t>(heap_base());
    uintptr_t aligned = (cur + (alignment - 1)) & ~(uintptr_t)(alignment - 1);
    if (aligned > reinterpret_cast<uintptr_t>(g_tx_low)) out_of_memory();
    g_next = reinterpret_cast<char*>(aligned);
    return heap_alloc(size);
}

// ---- str* ------------------------------------------------------------------------
size_t strlen(const char* s) { size_t n = 0; while (s[n]) ++n; return n; }

int strcmp(const char* a, const char* b) {
    while (*a && (*a == *b)) { ++a; ++b; }
    return (int)(unsigned char)*a - (int)(unsigned char)*b;
}

// ---- compiler helpers --------------------------------------------------------------
uint64_t __bswapdi2(uint64_t x) { return zeg::bswap64(x); }
uint32_t __bswapsi2(uint32_t x) {
    return (x >> 24) | ((x >> 8) & 0xFF00u) | ((x << 8) & 0xFF0000u) | (x << 24);
}

// ---- no-op stdio / env (debug-logging sites only; getenv returns null) ----------
static void* g_impure_storage[64];
void* _impure_ptr = g_impure_storage;
int fprintf(void*, const char*, ...) { return 0; }
int fputc(int c, void*) { return c; }
size_t fwrite(const void*, size_t, size_t n, void*) { return n; }
char* getenv(const char*) { return nullptr; }
int atoi(const char*) { return 0; }

// ---- C++ ABI ---------------------------------------------------------------------
int __cxa_atexit(void (*)(void*), void*, void*) { return 0; }
int __cxa_guard_acquire(uint64_t* g) { return !*reinterpret_cast<char*>(g); }
void __cxa_guard_release(uint64_t* g) { *reinterpret_cast<char*>(g) = 1; }
void* __dso_handle = nullptr;

}  // extern "C"

namespace std {
void __throw_length_error(const char*) { zeg_zisk_halt(); }
void __throw_bad_alloc() { zeg_zisk_halt(); }
void __throw_bad_array_new_length() { zeg_zisk_halt(); }
void terminate() noexcept { zeg_zisk_halt(); }
const nothrow_t nothrow{};
}  // namespace std

void* operator new(size_t n) { return malloc(n); }
void* operator new[](size_t n) { return malloc(n); }
void* operator new(size_t n, std::align_val_t a) { return aligned_alloc(static_cast<size_t>(a), n); }
void* operator new[](size_t n, std::align_val_t a) { return aligned_alloc(static_cast<size_t>(a), n); }
void* operator new(size_t n, const std::nothrow_t&) noexcept { return malloc(n); }
void* operator new[](size_t n, const std::nothrow_t&) noexcept { return malloc(n); }
void operator delete(void*) noexcept {}
void operator delete[](void*) noexcept {}
void operator delete(void*, size_t) noexcept {}
void operator delete[](void*, size_t) noexcept {}
void operator delete(void*, std::align_val_t) noexcept {}
void operator delete[](void*, std::align_val_t) noexcept {}
void operator delete(void*, size_t, std::align_val_t) noexcept {}
void operator delete[](void*, size_t, std::align_val_t) noexcept {}

// ---- std::unordered_map rehash policy, integer-only (as in ziskethone) -------------
namespace {
bool is_prime(std::size_t n) {
    if (n < 2) return false;
    if (n % 2 == 0) return n == 2;
    for (std::size_t i = 3; i * i <= n; i += 2)
        if (n % i == 0) return false;
    return true;
}
std::size_t next_prime(std::size_t n) {
    static const std::size_t kSmall[] = {
        2, 5, 11, 23, 47, 97, 197, 397, 797, 1597, 3203, 6421, 12853,
        25717, 51437, 102877, 205759, 411527, 823117, 1646237, 3292489,
        6584983, 13169977, 26339969, 52679969, 105359939, 210719881};
    for (std::size_t p : kSmall)
        if (p >= n) return p;
    std::size_t c = n | 1;
    while (!is_prime(c)) c += 2;
    return c;
}
}  // namespace

namespace std::__detail {

std::size_t _Prime_rehash_policy::_M_next_bkt(std::size_t __n) const {
    const std::size_t __b = next_prime(__n < 2 ? 2 : __n);
    _M_next_resize = __b;
    return __b;
}

std::pair<bool, std::size_t> _Prime_rehash_policy::_M_need_rehash(
    std::size_t __n_bkt, std::size_t __n_elt, std::size_t __n_ins) const {
    if (__n_elt + __n_ins > _M_next_resize) {
        std::size_t __min = __n_elt + __n_ins;
        if (__min >= __n_bkt) {
            std::size_t __want = __min + 1;
            if (__n_bkt * 2 > __want) __want = __n_bkt * 2;
            return {true, _M_next_bkt(__want)};
        }
        _M_next_resize = __n_bkt;
        return {false, 0};
    }
    return {false, 0};
}

}  // namespace std::__detail
