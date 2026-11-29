// tests/hip_pinned_lock_test.cpp - MAYA_HIP_MLOCK_PINNED (include/maya/hip_compat/pinned_lock.hpp) with the host
// compiler alone (no GPU, no HIP): which parts of a registration are anonymous memory, the switch, the auto rule,
// and a real lock and unlock of anonymous memory - the memlock limit's refusal included.
#include "maya/hip_compat/pinned_lock.hpp"

#include <cstdio>
#include <string>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace P = maya::hip_compat::pinned;

static int failures = 0;
#define CHECK(c)                                                                \
    do {                                                                        \
        if (!(c)) {                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);   \
            ++failures;                                                         \
        }                                                                       \
    } while (0)

static void spans_from_maps() {
    const std::string maps =
        "1000-3000 rw-p 00000000 00:00 0 \n"                                         // private anonymous
        "3000-4000 rw-p 00000000 00:00 0 \n"                                         // adjacent: one span
        "4000-5000 r--p 00000000 08:01 1234 /models/glm.gguf\n"                      // a file: never
        "5000-6000 rw-s 00000000 00:01 77 /dev/zero (deleted)\n"                     // hipHostMalloc's
        "6000-7000 rw-p 00000000 00:0f 99 /anon_hugepage (deleted)\n"                // hugetlb: left alone
        "7000-8000 rw-p 00000000 00:00 0 [heap]\n"
        "8000-9000 rw-p 00000000 00:00 0 [stack]\n"
        "9000-a000 rw-s 00000000 00:05 12 /dev/dri/renderD128\n";
    std::vector<P::Span> s = P::anon_spans(maps, 0x0, 0x10000);
    CHECK(s.size() == 3);
    if (s.size() == 3) {
        CHECK(s[0].a == 0x1000 && s[0].b == 0x4000);
        CHECK(s[1].a == 0x5000 && s[1].b == 0x6000);
        CHECK(s[2].a == 0x7000 && s[2].b == 0x8000);
    }
    s = P::anon_spans(maps, 0x2800, 0x3000);                                         // [0x2800, 0x5800)
    CHECK(s.size() == 2);
    if (s.size() == 2) {
        CHECK(s[0].a == 0x2800 && s[0].b == 0x4000);
        CHECK(s[1].a == 0x5000 && s[1].b == 0x5800);
    }
    CHECK(P::anon_spans(maps, 0x4000, 0x1000).empty());                             // the file alone
    CHECK(P::anon_spans(maps, 0x1000, 0).empty());
    CHECK(P::anon_spans("garbage\n\n", 0, 0x10000).empty());
}

static void the_switch() {
    CHECK(P::mode_of(nullptr) == 2);
    CHECK(P::mode_of("") == 2);
    CHECK(P::mode_of("auto") == 2);
    CHECK(P::mode_of("0") == 0 && P::mode_of("off") == 0);
    CHECK(P::mode_of("1") == 1 && P::mode_of("on") == 1);
    CHECK(P::auto_on({{"gfx1030", false}, {"gfx1030", false}}));                      // four V620s
    CHECK(P::auto_on({{"gfx1010", false}}));                                          // RDNA 1
    CHECK(!P::auto_on({{"gfx1036", true}}));                                          // an RDNA 2 iGPU
    CHECK(!P::auto_on({{"gfx1100", false}, {"gfx1201", false}, {"gfx1151", true}}));  // RDNA 3 / 4, Strix Halo
    CHECK(!P::auto_on({}));
}

#if defined(__linux__)
static bool locked_now(void* p) {   // VmLck-free check: the mapping's "Locked:" in /proc/self/smaps
    char want[32];
    std::snprintf(want, sizeof want, "%lx-", (unsigned long) (uintptr_t) p);
    FILE* f = std::fopen("/proc/self/smaps", "r");
    if (!f) return false;
    char line[512];
    bool in = false, flagged = false;
    while (std::fgets(line, sizeof line, f)) {
        if (std::strncmp(line, want, std::strlen(want)) == 0) in = true;
        else if (in && std::strncmp(line, "VmFlags:", 8) == 0) {
            flagged = std::strstr(line, " lf") != nullptr || std::strstr(line, " lo") != nullptr;   // locked (on fault)
            break;
        }
    }
    std::fclose(f);
    return flagged;
}

// CAP_IPC_LOCK (root, mostly): the memlock limit does not apply, so its refusal cannot be shown
static bool may_lock_anything() {
    FILE* f = std::fopen("/proc/self/status", "r");
    if (!f) return false;
    char line[256];
    unsigned long long eff = 0;
    while (std::fgets(line, sizeof line, f))
        if (std::sscanf(line, "CapEff: %llx", &eff) == 1) break;
    std::fclose(f);
    return (eff >> 14) & 1ull;
}

static void a_real_lock() {
    const bool privileged = may_lock_anything();
    const size_t n = 4 << 20;
    void* anon = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(anon != MAP_FAILED);
    struct rlimit rl{};
    getrlimit(RLIMIT_MEMLOCK, &rl);
    const bool room = privileged || rl.rlim_cur == RLIM_INFINITY || rl.rlim_cur >= n + (1 << 20);
    CHECK(P::lock(anon, n, false) == 0);                                              // off: nothing
    CHECK(!locked_now(anon));
    const uint64_t got = P::lock(anon, n, true);
    if (room) {
        CHECK(got == n);
        CHECK(locked_now(anon));
        CHECK(P::state().locked_bytes >= n);
    } else {
        std::fprintf(stderr, "(memlock limit %llu bytes: the refusal path)\n", (unsigned long long) rl.rlim_cur);
        CHECK(got == 0);
        CHECK(P::state().refused_bytes >= n);
    }
    P::unlock(anon);
    CHECK(!locked_now(anon));
    P::unlock(anon);                                                                  // twice: nothing
    munmap(anon, n);

    // a file mapping is never locked
    char path[] = "/tmp/maya-pinned-lock-XXXXXX";
    const int fd = mkstemp(path);
    CHECK(fd >= 0);
    if (fd >= 0) {
        CHECK(ftruncate(fd, (off_t) n) == 0);
        void* file = mmap(nullptr, n, PROT_READ, MAP_SHARED, fd, 0);
        CHECK(file != MAP_FAILED);
        CHECK(P::lock(file, n, true) == 0);
        CHECK(!locked_now(file));
        P::unlock(file);
        munmap(file, n);
        close(fd);
        unlink(path);
    }

    // a limit below the request: refused, said, nothing locked, nothing left to unlock
    struct rlimit low = rl;
    low.rlim_cur = 64 << 10;
    if (privileged) {
        std::printf("(CAP_IPC_LOCK: the memlock limit's refusal is not checked here - run as a user)\n");
    } else if (setrlimit(RLIMIT_MEMLOCK, &low) == 0) {
        void* big = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        const uint64_t before = P::state().refused_bytes;
        CHECK(P::lock(big, n, true) == 0);
        CHECK(P::state().refused_bytes - before == n);
        CHECK(!locked_now(big));
        P::unlock(big);
        munmap(big, n);
        setrlimit(RLIMIT_MEMLOCK, &rl);
    }
}
#endif

int main() {
    spans_from_maps();
    the_switch();
#if defined(__linux__)
    a_real_lock();
#endif
    if (failures) {
        std::fprintf(stderr, "hip_pinned_lock_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("hip_pinned_lock_test: ok\n");
    return 0;
}
