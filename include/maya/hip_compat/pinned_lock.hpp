#pragma once
// Pinned host memory locked against KFD userptr evictions (MAYA_HIP_MLOCK_PINNED; Linux, HIP builds).
//
// On a discrete AMD GPU, ROCr backs registered host memory (hipHostRegister) and paged hipHostMalloc memory with a KFD
// userptr buffer object over ordinary pages, which the driver does not pin. When the kernel's page reclaim (swap-out)
// or compaction moves one of those pages, the MMU notifier invalidates the whole buffer object and KFD evicts EVERY GPU
// queue of the process until it is valid again: a stall of seconds (KFD's evicted_ms counts it). Measured on Radeon
// PRO V620s (gfx1030) by jmacpolin/vllm-rdna (docs/rdna2/rdna-ar-wedge-2026-11-04.md and
// pinned-host-evictions-2026-11-05.md): 4-29 s per event under memory pressure, 0 ms once every such mapping was
// mlock()ed with vm.compact_unevictable_allowed=0; there it is VLLM_ROCM_MLOCK_PINNED_HOST, on for gfx10x.
//
// Here every successful hipHostRegister / hipHostMalloc of the HIP compat layer (cuda_runtime.h) is locked the same
// way, with mlock2(MLOCK_ONFAULT): pages are locked as they are faulted in, so a registration still costs nothing up
// front. Only ANONYMOUS memory is locked - private anonymous ranges (Maya's RAM tier, its staging buffers) and
// hipHostMalloc's shared "/dev/zero (deleted)" mappings. A registered FILE mapping (a model read in place through the
// page cache) is never locked: the page cache must stay free to drop it. Hugetlb mappings are left alone (never
// reclaimed). munlock follows hipHostUnregister / hipHostFree.
//
//   MAYA_HIP_MLOCK_PINNED=auto (default): on when a discrete gfx10x GPU (RDNA 1 / RDNA 2) is visible, as the fork's
//                                         default; =1 on for every AMD GPU; =0 off.
//
// A lock the memlock limit refuses leaves that memory as it was (registered, evictable) and says so once on stderr.
// This header has no HIP dependency: tests/hip_pinned_lock_test.cpp checks it with the host compiler alone.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <cerrno>
#include <fstream>
#include <sstream>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace maya::hip_compat::pinned {

struct Span {
    uintptr_t a = 0, b = 0;   // [a, b)
};

// The parts of [p, p + n) that lie in anonymous mappings of /proc/self/maps text (`maps`): a mapping with no path
// (inode 0), "[heap]", or a shared anonymous one ("/dev/zero (deleted)", "/dev/zero", what hipHostMalloc leaves).
// File mappings, hugetlb ("/anon_hugepage (deleted)"), stacks and device nodes are left out.
inline std::vector<Span> anon_spans(const std::string& maps, uintptr_t p, size_t n) {
    std::vector<Span> out;
    if (n == 0) return out;
    const uintptr_t lo = p, hi = p + n;
    size_t pos = 0;
    while (pos < maps.size()) {
        size_t eol = maps.find('\n', pos);
        if (eol == std::string::npos) eol = maps.size();
        const std::string line = maps.substr(pos, eol - pos);
        pos = eol + 1;
        // start-end perms offset dev inode [path]  (the path may hold spaces)
        unsigned long long a = 0, b = 0, inode = 0;
        char perms[8] = {0}, dev[32] = {0};
        unsigned long long off = 0;
        int used = 0;
        if (std::sscanf(line.c_str(), "%llx-%llx %7s %llx %31s %llu %n", &a, &b, perms, &off, dev, &inode, &used) < 6)
            continue;
        std::string path = used > 0 && (size_t) used <= line.size() ? line.substr((size_t) used) : std::string();
        while (!path.empty() && (path.back() == ' ' || path.back() == '\r')) path.pop_back();
        while (!path.empty() && path.front() == ' ') path.erase(path.begin());
        const bool anon = (path.empty() && inode == 0) || path == "[heap]" || path == "/dev/zero (deleted)" ||
                          path == "/dev/zero";
        if (!anon) continue;
        const uintptr_t s = (uintptr_t) a > lo ? (uintptr_t) a : lo, e = (uintptr_t) b < hi ? (uintptr_t) b : hi;
        if (s >= e) continue;
        if (!out.empty() && out.back().b == s) out.back().b = e;   // adjacent mappings: one span
        else out.push_back({s, e});
    }
    return out;
}

// MAYA_HIP_MLOCK_PINNED: 0 off, 1 on, 2 auto (the default; an unknown value is auto too)
inline int mode_of(const char* v) {
    if (v == nullptr || *v == 0) return 2;
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "no") == 0) return 0;
    if (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0 || std::strcmp(v, "yes") == 0) return 1;
    return 2;
}

// auto: a discrete gfx10x GPU (the arch names of the visible GPUs, and whether each is integrated)
inline bool auto_on(const std::vector<std::pair<std::string, bool>>& gpus) {
    for (const auto& g : gpus)
        if (g.first.compare(0, 5, "gfx10") == 0 && !g.second) return true;
    return false;
}

// "512 KiB", "4 MiB", "1.20 GiB" - for the one line a refusal prints
inline std::string size_text(uint64_t b) {
    char buf[32];
    if (b >= (1ull << 30)) std::snprintf(buf, sizeof buf, "%.2f GiB", (double) b / (double) (1ull << 30));
    else if (b >= (1ull << 20)) std::snprintf(buf, sizeof buf, "%llu MiB", (unsigned long long) (b >> 20));
    else std::snprintf(buf, sizeof buf, "%llu KiB", (unsigned long long) (b >> 10));
    return buf;
}

struct State {
    std::mutex mu;
    std::map<uintptr_t, std::vector<Span>> locked;   // registration base -> the spans locked for it
    uint64_t locked_bytes = 0, refused_bytes = 0;
    bool said_on = false, said_refused = false;
};
inline State& state() {
    static State s;
    return s;
}

#if defined(__linux__)
inline std::string read_maps() {
    std::ifstream f("/proc/self/maps");
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// mlock2(MLOCK_ONFAULT) (Linux 4.4+), else mlock: 0 or an errno
inline int lock_onfault(void* p, size_t n) {
#if defined(SYS_mlock2)
    if (syscall(SYS_mlock2, p, n, 1 /* MLOCK_ONFAULT */) == 0) return 0;
    if (errno != ENOSYS && errno != EINVAL) return errno;
#endif
    return mlock(p, n) == 0 ? 0 : errno;
}
#endif

// Lock the anonymous parts of a registration that just succeeded (on: the mode said yes). Returns the bytes locked.
inline uint64_t lock(void* p, size_t n, bool on) {
#if defined(__linux__)
    if (!on || p == nullptr || n == 0) return 0;
    const long page = sysconf(_SC_PAGESIZE) > 0 ? sysconf(_SC_PAGESIZE) : 4096;
    const uintptr_t a = (uintptr_t) p & ~(uintptr_t) (page - 1);
    const uintptr_t b = ((uintptr_t) p + n + (uintptr_t) page - 1) & ~(uintptr_t) (page - 1);
    std::vector<Span> spans = anon_spans(read_maps(), a, (size_t) (b - a)), done;
    uint64_t got = 0;
    int err = 0;
    for (const Span& s : spans) {
        const int e = lock_onfault((void*) s.a, (size_t) (s.b - s.a));
        if (e == 0) {
            done.push_back(s);
            got += s.b - s.a;
        } else if (err == 0) {
            err = e;
        }
    }
    State& st = state();
    std::lock_guard<std::mutex> g(st.mu);
    if (!done.empty()) {
        auto& v = st.locked[(uintptr_t) p];
        v.insert(v.end(), done.begin(), done.end());
        st.locked_bytes += got;
        if (!st.said_on) {
            st.said_on = true;
            std::fprintf(stderr, "[maya] pinned host memory: locked against KFD evictions as it is used "
                                 "(MAYA_HIP_MLOCK_PINNED; mlock, on fault)\n");
        }
    }
    if (err != 0) {
        uint64_t asked = 0;
        for (const Span& s : spans) asked += s.b - s.a;
        st.refused_bytes += asked - got;
        if (!st.said_refused) {
            st.said_refused = true;
            struct rlimit rl{};
            const bool lim = getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY;
            std::fprintf(stderr, "[maya] pinned host memory: mlock refused (%s)%s - %s stays evictable: the kernel can "
                                 "move its pages, and KFD then stops every GPU queue of the engine for seconds. Raise "
                                 "the memlock limit (ulimit -l unlimited; a container: --ulimit memlock=-1:-1 under the "
                                 "user's own hard limit). Said once; later refusals are counted\n",
                         std::strerror(err), lim ? (" under a memlock limit of " + size_text(rl.rlim_cur)).c_str() : "",
                         size_text(asked - got).c_str());
        }
    }
    return got;
#else
    (void) p; (void) n; (void) on;
    return 0;
#endif
}

// Before hipHostUnregister / hipHostFree of `p`: munlock what was locked for it.
inline void unlock(void* p) {
#if defined(__linux__)
    if (p == nullptr) return;
    std::vector<Span> spans;
    {
        State& st = state();
        std::lock_guard<std::mutex> g(st.mu);
        auto it = st.locked.find((uintptr_t) p);
        if (it == st.locked.end()) return;
        spans = std::move(it->second);
        st.locked.erase(it);
        for (const Span& s : spans) st.locked_bytes -= s.b - s.a;
    }
    for (const Span& s : spans) munlock((void*) s.a, (size_t) (s.b - s.a));
#else
    (void) p;
#endif
}

}  // namespace maya::hip_compat::pinned
