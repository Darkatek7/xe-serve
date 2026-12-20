// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "qwen4_graph_cache.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

void check(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(msg);
}

struct DummyGraph {
    uint64_t id = 0;
    uint64_t last_submission = 0;
};

void test_lru_eviction_and_pointer_stability() {
    xe2::GraphLruCache<int, DummyGraph> cache(4);
    std::vector<uint64_t> evicted;
    auto evict_fn = [&](DummyGraph& g) { evicted.push_back(g.id); };

    DummyGraph* p1 = cache.emplace(1, DummyGraph{10, 1});
    DummyGraph* p2 = cache.emplace(2, DummyGraph{20, 2});
    cache.emplace(3, DummyGraph{30, 3});
    cache.emplace(4, DummyGraph{40, 4});
    check(cache.size() == 4, "cache should hold 4 entries");

    // Promote key 1 to MRU; key 2 becomes LRU.
    DummyGraph* hit = cache.find(1);
    check(hit == p1 && hit->id == 10, "pointer stability or lookup failed for key 1");

    // Trigger eviction before inserting key 5.
    cache.evict_if_full(evict_fn);
    cache.emplace(5, DummyGraph{50, 5});
    check(cache.size() == 4, "cache exceeded capacity");
    check(evicted.size() == 1 && evicted[0] == 20, "expected LRU key 2 (id 20) to be evicted");
    check(cache.contains(1) && !cache.contains(2) && cache.contains(5), "unexpected membership after eviction");
    (void)p2;

    // Clear must visit all 4 live entries once.
    size_t destroyed = 0;
    cache.clear([&](DummyGraph&) { ++destroyed; });
    check(destroyed == 4 && cache.empty(), "clear did not destroy all entries");
}

void test_uniform_bucket_canonicalization() {
    // 16 active slots with arbitrary per-row buckets inside dense {0, 1} must share 1 key.
    std::array<int, 16> slots{};
    std::iota(slots.begin(), slots.end(), 0);
    std::array<int, 16> b_all_one{};
    b_all_one.fill(1);
    std::array<int, 16> b_mixed_dense{};
    for (int i = 0; i < 16; ++i) b_mixed_dense[(size_t)i] = (i % 2 == 0) ? 0 : 1;
    std::array<int, 16> b_all_zero{};

    const auto k_one = xe2::build_multi_slot_graph_key(
        slots.data(), b_all_one.data(), 16, true, false, 0, true, true, false);
    const auto k_mix = xe2::build_multi_slot_graph_key(
        slots.data(), b_mixed_dense.data(), 16, true, false, 0, true, true, false);
    const auto k_zero = xe2::build_multi_slot_graph_key(
        slots.data(), b_all_zero.data(), 16, true, false, 0, true, true, false);

    xe2::MultiSlotGraphKeyHash hasher;
    check(k_one == k_mix, "uniform dense plan must collapse mixed {0,1} buckets to ms_max_b=1");
    check(hasher(k_one) == hasher(k_mix), "hash mismatch for equal uniform dense keys");
    check(!(k_one == k_zero), "uniform dense ms_max_b=1 must differ from ms_max_b=0");

    // Sparse uniform plan: buckets in [2..4] with max=4 must share 1 key, distinct from max=3.
    std::array<int, 16> b_sparse_mix{};
    for (int i = 0; i < 16; ++i) b_sparse_mix[(size_t)i] = 2 + (i % 3); // 2,3,4
    std::array<int, 16> b_sparse_4{};
    b_sparse_4.fill(4);
    std::array<int, 16> b_sparse_3{};
    b_sparse_3.fill(3);

    const auto ks_mix = xe2::build_multi_slot_graph_key(
        slots.data(), b_sparse_mix.data(), 16, true, false, 0, true, true, false);
    const auto ks_4 = xe2::build_multi_slot_graph_key(
        slots.data(), b_sparse_4.data(), 16, true, false, 0, true, true, false);
    const auto ks_3 = xe2::build_multi_slot_graph_key(
        slots.data(), b_sparse_3.data(), 16, true, false, 0, true, true, false);
    check(ks_mix == ks_4 && hasher(ks_mix) == hasher(ks_4),
          "uniform sparse plan must collapse [2..4] buckets to ms_max_b=4");
    check(!(ks_mix == ks_3), "uniform sparse ms_max_b=4 must differ from ms_max_b=3");

    // Uniform plan must never collide with FallbackPerSpan.
    const auto k_fallback = xe2::build_multi_slot_graph_key(
        slots.data(), b_all_one.data(), 16, true, false, 0, true, false, false);
    check(!(k_one == k_fallback), "uniform plan key collided with FallbackPerSpan key");
}

void test_fallback_span_tail_canonicalization() {
    // Two verify spans of length 4 each: slot 0 [0..3], slot 1 [4..7].
    const int slots[8] = {0, 0, 0, 0, 1, 1, 1, 1};
    const int b_a[8] = {0, 0, 0, 1, 2, 2, 2, 3};
    const int b_b[8] = {0, 1, 1, 1, 2, 3, 3, 3};
    const int b_diff_tail[8] = {0, 0, 0, 1, 2, 2, 2, 4};

    const auto ka = xe2::build_multi_slot_graph_key(
        slots, b_a, 8, true, true, 0, true, false, false);
    const auto kb = xe2::build_multi_slot_graph_key(
        slots, b_b, 8, true, true, 0, true, false, false);
    const auto kc = xe2::build_multi_slot_graph_key(
        slots, b_diff_tail, 8, true, true, 0, true, false, false);
    xe2::MultiSlotGraphKeyHash hasher;
    check(ka == kb && hasher(ka) == hasher(kb),
          "FallbackPerSpan must ignore non-tail buckets inside each span");
    check(!(ka == kc), "FallbackPerSpan must distinguish different span-tail buckets");
}

void test_slot_independent_decoupling() {
    const int s1[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    const int s2[8] = {24, 25, 26, 27, 28, 29, 30, 31};
    const int b1[8] = {0, 1, 0, 1, 0, 0, 1, 0};
    const int b2[8] = {1, 1, 1, 1, 0, 0, 0, 0};

    const auto k1 = xe2::build_multi_slot_graph_key(s1, b1, 8, true, false, 1, true, true, true);
    const auto k2 = xe2::build_multi_slot_graph_key(s2, b2, 8, true, false, 1, true, true, true);
    xe2::MultiSlotGraphKeyHash hasher;
    check(k1 == k2 && hasher(k1) == hasher(k2),
          "slot-independent uniform keys must match across arbitrary slot subsets");

    // Must not collide with slot-dependent keys or different gdn_state_dtype / compute_topk.
    const auto k_dep = xe2::build_multi_slot_graph_key(s1, b1, 8, true, false, 1, true, true, false);
    const auto k_f32 = xe2::build_multi_slot_graph_key(s1, b1, 8, true, false, 0, true, true, true);
    const auto k_notopk = xe2::build_multi_slot_graph_key(s1, b1, 8, false, false, 1, true, true, true);
    check(!(k1 == k_dep), "slot-independent key collided with slot-dependent key");
    check(!(k1 == k_f32), "gdn_state_dtype mismatch collided");
    check(!(k1 == k_notopk), "compute_topk mismatch collided");
}

void test_rotating_c8_to_c32_hit_rates() {
    std::mt19937 rng(42);

    // 1. Slot-independent MultiSlotGraphCache across completely rotating C=8..32 subsets from pool 32.
    //    Old 64-entry LRU with raw per-row buckets suffered severe eviction storms;
    //    canonicalized key hits >99% even as active slot subsets rotate every step.
    {
        xe2::GraphLruCache<xe2::MultiSlotGraphKey, DummyGraph, xe2::MultiSlotGraphKeyHash> cache(
            xe2::kDefaultMultiSlotGraphCacheSize);
        std::array<int, 32> pool{};
        std::iota(pool.begin(), pool.end(), 0);
        uint64_t next_id = 1;
        constexpr int kSteps = 4000;
        for (int step = 0; step < kSteps; ++step) {
            const int M = 8 + (step % 25); // rotates C=8..32
            std::shuffle(pool.begin(), pool.end(), rng);
            std::array<int, 32> buckets{};
            const bool sparse = (step % 3 == 0);
            for (int m = 0; m < M; ++m) {
                buckets[(size_t)m] = sparse ? (2 + (int)(rng() % 3)) : (int)(rng() % 2);
            }
            const auto key = xe2::build_multi_slot_graph_key(
                pool.data(), buckets.data(), M, true, false, 0, true, true, true);
            if (cache.find(key) == nullptr) {
                cache.evict_if_full([](DummyGraph&) {});
                cache.emplace(key, DummyGraph{next_id++, (uint64_t)step});
            }
        }
        check(cache.hit_rate() > 0.95, "slot-independent MultiSlot C=8..32 hit rate must exceed 95%");
        check(cache.evictions() == 0, "slot-independent MultiSlot C=8..32 must not evict");
    }

    // 2. Slot-dependent MultiSlotGraphCache (PLE/MTP-save path) with canonical slot_id sorting +
    //    uniform bucket collapse across rotating arrival orders and advancing positions at C=8..32.
    {
        xe2::GraphLruCache<xe2::MultiSlotGraphKey, DummyGraph, xe2::MultiSlotGraphKeyHash> cache(
            xe2::kDefaultMultiSlotGraphCacheSize);
        std::vector<int> active_slots(32);
        std::iota(active_slots.begin(), active_slots.end(), 0);
        uint64_t next_id = 1;
        constexpr int kSteps = 4000;
        for (int step = 0; step < kSteps; ++step) {
            // Rotate concurrency level between 8..32 (first C slots active, randomized arrival order).
            const int C = 8 + ((step / 40) % 25);
            std::array<int, 32> arrival{};
            for (int i = 0; i < C; ++i) arrival[(size_t)i] = active_slots[(size_t)i];
            std::shuffle(arrival.begin(), arrival.begin() + C, rng);
            // Canonical sort by slot_id (as src/main.cpp now performs).
            std::sort(arrival.begin(), arrival.begin() + C);
            std::array<int, 32> buckets{};
            const int max_b = (step < 1500) ? 1 : 3;
            for (int i = 0; i < C; ++i) {
                buckets[(size_t)i] = (max_b == 1) ? (int)(rng() % 2) : (2 + (int)(rng() % 2));
            }
            const auto key = xe2::build_multi_slot_graph_key(
                arrival.data(), buckets.data(), C, true, false, 0, true, true, false);
            if (cache.find(key) == nullptr) {
                cache.evict_if_full([](DummyGraph&) {});
                cache.emplace(key, DummyGraph{next_id++, (uint64_t)step});
            }
        }
        check(cache.hit_rate() > 0.95, "slot-dependent canonical MultiSlot C=8..32 hit rate must exceed 95%");
        check(cache.evictions() == 0, "slot-dependent canonical MultiSlot C=8..32 must not evict");
    }

    // 3. MtpMultiSlotGraphCache across >64 distinct active configurations (rotating C=2..16,
    //    buckets 0..3, arrival order canonicalized) verifying 256-entry LRU avoids thrashing.
    {
        xe2::GraphLruCache<xe2::MtpMultiSlotGraphKey, DummyGraph, xe2::MtpMultiSlotGraphKeyHash> cache(
            xe2::kDefaultMtpMultiSlotGraphCacheSize);
        // Simulate 100 distinct hot working-set shapes (exceeds old 64-entry cap -> 0% hit rate previously!).
        std::vector<xe2::MtpMultiSlotGraphKey> working_set;
        for (int w = 0; w < 100; ++w) {
            xe2::MtpMultiSlotGraphKey k{};
            const int ns = 2 + (w % 15);
            k.num_slots = static_cast<uint8_t>(ns);
            k.M = static_cast<uint8_t>(ns);
            k.flags = static_cast<uint8_t>((w % 2) ? 0x0Fu : 0x0Eu);
            const int base_slot = w % 17;
            for (int i = 0; i < ns; ++i) {
                k.slot_ids[(size_t)i] = static_cast<uint8_t>(base_slot + i);
                k.state_lanes[(size_t)i] = static_cast<uint8_t>(i);
                k.n_rows[(size_t)i] = 1;
                k.buckets[(size_t)i] = static_cast<uint8_t>((w / 15) % 4);
                k.want_lmh[(size_t)i] = 1;
            }
            working_set.push_back(k);
        }
        uint64_t next_id = 1;
        for (int step = 0; step < 3000; ++step) {
            const auto& k = working_set[(size_t)(step % (int)working_set.size())];
            if (cache.find(k) == nullptr) {
                cache.evict_if_full([](DummyGraph&) {});
                cache.emplace(k, DummyGraph{next_id++, (uint64_t)step});
            }
        }
        check(cache.hit_rate() > 0.95, "MtpMultiSlot working set of 100 shapes must exceed 95% hit rate");
        check(cache.evictions() == 0, "MtpMultiSlot working set of 100 shapes must not evict");
    }

    // 4. BatchProposeGraphCache across >64 distinct rotating drafter subsets with canonical ordering.
    {
        xe2::GraphLruCache<xe2::BatchProposeGraphKey, DummyGraph, xe2::BatchProposeGraphKeyHash> cache(
            xe2::kDefaultBatchProposeGraphCacheSize);
        std::vector<xe2::BatchProposeGraphKey> working_set;
        for (int w = 0; w < 96; ++w) {
            xe2::BatchProposeGraphKey k{};
            const int ns = 2 + (w % 7); // 2..8 drafters per chunk
            k.n_slots = static_cast<uint8_t>(ns);
            const uintptr_t base = static_cast<uintptr_t>(0x10000 + (w % 24) * 0x100);
            for (int i = 0; i < ns; ++i) {
                k.drafters[(size_t)i] = base + (uintptr_t)i * 0x100;
                k.ks[(size_t)i] = static_cast<uint8_t>(1 + (w % 4));
                k.splits[(size_t)i] = static_cast<uint8_t>(1 + ((w + i) % 2));
            }
            working_set.push_back(k);
        }
        uint64_t next_id = 1;
        for (int step = 0; step < 3000; ++step) {
            const auto& k = working_set[(size_t)(step % (int)working_set.size())];
            if (cache.find(k) == nullptr) {
                cache.evict_if_full([](DummyGraph&) {});
                cache.emplace(k, DummyGraph{next_id++, (uint64_t)step});
            }
        }
        check(cache.hit_rate() > 0.95, "BatchPropose working set of 96 shapes must exceed 95% hit rate");
        check(cache.evictions() == 0, "BatchPropose working set of 96 shapes must not evict");
    }
}

} // namespace

int main() {
    try {
        test_lru_eviction_and_pointer_stability();
        test_uniform_bucket_canonicalization();
        test_fallback_span_tail_canonicalization();
        test_slot_independent_decoupling();
        test_rotating_c8_to_c32_hit_rates();
        std::printf("PASS: test_qwen4_graph_cache_cpu\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
