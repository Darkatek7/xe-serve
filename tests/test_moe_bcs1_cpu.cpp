// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free tests for opt-in XE_MOE_BCS1 copy_cl2_ routing and aligned O_DIRECT staging in MoeTierStore.
//   g++ -std=c++20 -O3 -Wall -Wextra -Werror -pthread -Isrc tests/test_moe_bcs1_cpu.cpp -o test_moe_bcs1_cpu
#include "../src/qwen4_moe_bcs_policy.hpp"
#include "../src/qwen4_moe_tiers.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace xe2;

#define CHECK(c) do { \
    if (!(c)) { \
        std::fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, #c); \
        std::exit(1); \
    } \
} while (0)

template <class F>
static bool throws_runtime(F&& f) {
    try {
        f();
    } catch (const std::runtime_error&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

static uint8_t* aligned_alloc_4k(size_t n) {
    void* p = nullptr;
    if (::posix_memalign(&p, kMoeIoAlign, n) != 0 || p == nullptr) throw std::bad_alloc();
    return static_cast<uint8_t*>(p);
}

static std::string read_file_text(const std::string& path) {
    std::ifstream ifs(path);
    CHECK(ifs.good());
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

static bool fs_supports_o_direct(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) return false;
    void* buf = nullptr;
    const bool ok = (::posix_memalign(&buf, kMoeIoAlign, kMoeIoAlign) == 0 && buf != nullptr &&
                     ::pread(fd, buf, kMoeIoAlign, 0) == (ssize_t)kMoeIoAlign);
    std::free(buf);
    ::close(fd);
    return ok;
}

struct TempShard {
    std::string path;
    std::vector<uint8_t> bytes;
    std::vector<std::vector<MoeColdRow>> cold;
    int E = 4;
    int T = 2;

    ~TempShard() {
        if (!path.empty()) std::remove(path.c_str());
    }
};

static TempShard make_temp_shard(const std::string& dir, bool aligned_rows) {
    TempShard s;
    s.path = dir + "/xe_bcs1_test_" + std::to_string(::getpid()) + (aligned_rows ? "_al.bin" : "_un.bin");
    const size_t sizes[2] = {aligned_rows ? 4096u : 4123u, aligned_rows ? 8192u : 5003u};
    const size_t pad = aligned_rows ? 0u : 137u;
    s.bytes.assign(pad, 0xAA);
    s.cold.resize(1);
    for (int t = 0; t < s.T; ++t) {
        if (!aligned_rows && t == 1) s.bytes.insert(s.bytes.end(), 211u, 0x55);
        const uint64_t base = s.bytes.size();
        s.cold[0].push_back({0u, base, sizes[t]});
        for (int e = 0; e < s.E; ++e) {
            for (size_t i = 0; i < sizes[t]; ++i) {
                s.bytes.push_back(static_cast<uint8_t>((t * 53 + e * 29 + i * 7 + 13) & 0xFF));
            }
        }
    }
    // Pad tail so fs_supports_o_direct() reads a full 4 KiB block cleanly.
    if (s.bytes.size() % kMoeIoAlign != 0) {
        s.bytes.resize(moe_align_up(s.bytes.size()), 0);
    }
    std::ofstream ofs(s.path, std::ios::binary | std::ios::trunc);
    CHECK(ofs.good());
    ofs.write(reinterpret_cast<const char*>(s.bytes.data()), static_cast<std::streamsize>(s.bytes.size()));
    ofs.close();
    CHECK(ofs.good());
    return s;
}

static void test_env_parser() {
    CHECK(!moe_bcs1_parse_switch(nullptr));
    CHECK(!moe_bcs1_parse_switch("0"));
    CHECK(moe_bcs1_parse_switch("1"));

    for (const char* bad : {"", "2", "-1", "true", "false", "on", "off", "yes", "no", " 1", "1 ", "01", "maybe"}) {
        CHECK(throws_runtime([&] { (void)moe_bcs1_parse_switch(bad); }));
    }
    try {
        (void)moe_bcs1_parse_switch("invalid");
        CHECK(false);
    } catch (const std::runtime_error& e) {
        CHECK(std::string(e.what()).find("XE_MOE_BCS1 must be 0 or 1") == 0);
    }
}

static void test_copy_cl2_routing_contract() {
    for (int req = 0; req <= 1; ++req) {
        for (int has_ce = 0; has_ce <= 1; ++has_ce) {
            for (int has_dual = 0; has_dual <= 1; ++has_dual) {
                const MoeBcsRouteIn in{req != 0, has_ce != 0, has_dual != 0};
                const MoeCopyEngine eng = moe_select_copy_engine(in);
                if (!in.has_copy_engine) {
                    CHECK(eng == MoeCopyEngine::ComputeList);
                    CHECK(!moe_use_bcs1(in));
                    CHECK(!moe_bcs_wait_uses_cl2(in));
                    CHECK(std::strcmp(moe_copy_engine_name(eng), "compute-list") == 0);
                } else if (in.request_bcs1 && in.has_dual_copy_engine) {
                    CHECK(eng == MoeCopyEngine::Bcs1);
                    CHECK(moe_use_bcs1(in));
                    CHECK(moe_bcs_wait_uses_cl2(in));
                    CHECK(std::strcmp(moe_copy_engine_name(eng), "BCS1") == 0);
                } else {
                    CHECK(eng == MoeCopyEngine::Bcs0);
                    CHECK(!moe_use_bcs1(in));
                    CHECK(!moe_bcs_wait_uses_cl2(in));
                    CHECK(std::strcmp(moe_copy_engine_name(eng), "BCS0") == 0);
                }
            }
        }
    }
}

static void test_source_wiring_contract() {
    const std::string l0_cpp = read_file_text("src/l0_runtime.cpp");
    CHECK(l0_cpp.find("zeCommandListHostSynchronize(copy_cl2_") != std::string::npos);
    CHECK(l0_cpp.find("sync_bcs2") != std::string::npos);
    CHECK(l0_cpp.find("if (copy_cl2_) record(zeCommandListDestroy(copy_cl2_));") != std::string::npos);
    CHECK(l0_cpp.find("h2d_bcs2 of zero bytes cannot signal its event") != std::string::npos);

    const std::string q4_cpp = read_file_text("src/qwen4_model.cpp");
    CHECK(q4_cpp.find("moe_bcs1_parse_switch(std::getenv(\"XE_MOE_BCS1\"))") != std::string::npos);
    CHECK(q4_cpp.find("if (moe_bcs1_) l0_.h2d_bcs2(dst, src, ct.per_expert, sig);") != std::string::npos);
    CHECK(q4_cpp.find("if (moe_bcs1_) l0_.bcs2_wait(moe_ev_done(l0_, fence));") != std::string::npos);
    size_t count = 0;
    for (size_t pos = 0; (pos = q4_cpp.find("/*avoid_direct_to_gpu_host=*/true", pos)) != std::string::npos; ++pos) {
        ++count;
    }
    CHECK(count >= 2);
}

static void test_staging_alignment_and_bounce_policy(const std::string& dir) {
    CHECK(kMoeIoAlign == 4096);
    CHECK(moe_align_up(0) == 0);
    CHECK(moe_align_up(1) == 4096);
    CHECK(moe_align_up(4096) == 4096);
    CHECK(moe_align_up(4097) == 8192);
    CHECK(moe_row_region_bytes(0) == 0);
    CHECK(moe_row_region_bytes(1) == 4096);
    CHECK(moe_row_region_bytes(2) == 8192);
    CHECK(moe_row_region_bytes(4096) == 8192);
    CHECK(moe_row_region_bytes(4097) == 8192);
    CHECK(moe_row_region_bytes(4098) == 12288);

    // Track heap allocations passed to MoeTierStore so we free them cleanly under ASan/LSan.
    struct TrackedAlloc {
        std::vector<uint8_t*> ptrs;
        ~TrackedAlloc() {
            for (uint8_t* p : ptrs) std::free(p);
        }
        uint8_t* alloc(size_t n) {
            uint8_t* p = aligned_alloc_4k(n);
            CHECK((reinterpret_cast<uintptr_t>(p) % kMoeIoAlign) == 0);
            ptrs.push_back(p);
            return p;
        }
    };

    TempShard sh = make_temp_shard(dir, /*aligned_rows=*/false);
    const bool direct_ok = fs_supports_o_direct(sh.path);

    // 1. avoid_direct_to_gpu_host=true without imported host (zeMemAllocHost path).
    {
        TrackedAlloc pool;
        MoeTierStore st(sh.E, sh.cold, {sh.path}, 4, 4,
                        [&](size_t n) { return pool.alloc(n); },
                        sh.bytes.data() + sh.cold[0][0].base_off, 2, nullptr,
                        nullptr, nullptr, {}, /*avoid_direct_to_gpu_host=*/true);
        if (direct_ok) {
            CHECK(st.mode() == MoeIoMode::Bounce);
            CHECK(st.mode_note().find("zeMemAllocHost GTT bounce") != std::string::npos);
        } else {
            CHECK(st.mode() == MoeIoMode::Buffered);
        }
        for (int e = 0; e < sh.E; ++e) {
            const uint8_t* out[2] = {nullptr, nullptr};
            st.resolve_decode(0, &e, 1, out);
            for (int t = 0; t < sh.T; ++t) {
                const auto& row = sh.cold[0][t];
                const uint64_t off = row.base_off + static_cast<uint64_t>(e) * row.per_expert;
                CHECK(std::memcmp(out[t], sh.bytes.data() + off, row.per_expert) == 0);
            }
        }
    }

    // 2. avoid_direct_to_gpu_host=true with imported host (imported GTT path).
    {
        TrackedAlloc imported;
        TrackedAlloc fallback;
        MoeTierStore st(sh.E, sh.cold, {sh.path}, 4, 4,
                        [&](size_t n) { return fallback.alloc(n); },
                        sh.bytes.data() + sh.cold[0][0].base_off, 2, nullptr,
                        [&](size_t n) { return imported.alloc(n); },
                        [](uint8_t*, size_t) {},
                        {}, /*avoid_direct_to_gpu_host=*/true);
        CHECK(st.using_imported_host());
        if (direct_ok) {
            CHECK(st.mode() == MoeIoMode::Bounce);
            CHECK(st.mode_note().find("imported GTT bounce") != std::string::npos);
        } else {
            CHECK(st.mode() == MoeIoMode::Buffered);
        }
        const int e = 2;
        const uint8_t* out[2] = {nullptr, nullptr};
        st.resolve_decode(0, &e, 1, out);
        for (int t = 0; t < sh.T; ++t) {
            const auto& row = sh.cold[0][t];
            const uint64_t off = row.base_off + static_cast<uint64_t>(e) * row.per_expert;
            CHECK(std::memcmp(out[t], sh.bytes.data() + off, row.per_expert) == 0);
        }
    }

    // 3. Explicit force_mode="direct" remains available for live AB/BA verification.
    if (direct_ok) {
        TrackedAlloc pool;
        MoeTierStore st(sh.E, sh.cold, {sh.path}, 4, 4,
                        [&](size_t n) { return pool.alloc(n); },
                        sh.bytes.data() + sh.cold[0][0].base_off, 2, "direct",
                        nullptr, nullptr, {}, /*avoid_direct_to_gpu_host=*/true);
        CHECK(st.mode() == MoeIoMode::Direct);
        // Wrong probe expectation fails closed even with avoid_direct_to_gpu_host=true.
        std::vector<uint8_t> bad(sh.cold[0][0].per_expert, 0x33);
        CHECK(throws_runtime([&] {
            MoeTierStore mismatch(sh.E, sh.cold, {sh.path}, 4, 4,
                                  [&](size_t n) { return pool.alloc(n); },
                                  bad.data(), 2, nullptr,
                                  nullptr, nullptr, {}, /*avoid_direct_to_gpu_host=*/true);
        }));
    }
}

int main() {
    const char* env_dir = std::getenv("XE_TIER_TEST_DIR");
    const std::string dir = (env_dir && *env_dir) ? env_dir : ".";
    test_env_parser();
    test_copy_cl2_routing_contract();
    test_source_wiring_contract();
    test_staging_alignment_and_bounce_policy(dir);
    std::puts("test_moe_bcs1_cpu: all checks passed");
    return 0;
}
