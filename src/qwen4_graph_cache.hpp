// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Canonical graph cache keys, bucket-invariant key builders, and O(1) bounded LRU cache
// for Qwen4 multi-slot, batched MTP, and batched DFlash-2/XeDraft recorded command lists.
// Pure CPU header with zero Level-Zero dependency so tests/test_qwen4_graph_cache_cpu.cpp
// verifies key canonicalization, collision safety, and hit rates across C=8..32 without a GPU.

#include "qwen4_multislot_dispatch.hpp"
#include "qwen4_verify_rows.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <list>
#include <unordered_map>
#include <utility>

namespace xe2 {

// Bounded LRU capacities for recorded Level-Zero command lists.
// Sized to absorb rotating C=8..32 active slot subsets without eviction storms while keeping
// host/driver command-list memory tightly bounded.
inline constexpr size_t kDefaultMultiSlotGraphCacheSize = 256;
inline constexpr size_t kDefaultMtpMultiSlotGraphCacheSize = 256;
inline constexpr size_t kDefaultBatchProposeGraphCacheSize = 256;
inline constexpr size_t kDefaultBatchIngestGraphCacheSize = 256;

// Flags for MultiSlotGraphKey.
inline constexpr uint8_t kMsGraphFlagComputeTopk  = 1u << 0;
inline constexpr uint8_t kMsGraphFlagVerify       = 1u << 1;
inline constexpr uint8_t kMsGraphFlagMsPlanActive = 1u << 2; // ms_rows || ms_verify
inline constexpr uint8_t kMsGraphFlagUniformPlan  = 1u << 3; // ms_plan.mode != FallbackPerSpan
inline constexpr uint8_t kMsGraphFlagSlotIndep    = 1u << 4; // k_ms_build_meta_ path; slot_ids not baked

struct MultiSlotGraphKey {
    uint8_t M = 0;
    uint8_t flags = 0;
    uint8_t gdn_state_dtype = 0; // GdnStateDtype (0 = F32, 1 = BF16)
    std::array<uint8_t, 32> slots{};
    std::array<uint8_t, 32> buckets{};
    bool operator==(const MultiSlotGraphKey& o) const noexcept {
        return M == o.M && flags == o.flags && gdn_state_dtype == o.gdn_state_dtype &&
               slots == o.slots && buckets == o.buckets;
    }
};

struct MultiSlotGraphKeyHash {
    size_t operator()(const MultiSlotGraphKey& k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint8_t b) {
            h ^= b;
            h *= 1099511628211ULL;
        };
        mix(k.M);
        mix(k.flags);
        mix(k.gdn_state_dtype);
        const bool slot_indep = (k.flags & kMsGraphFlagSlotIndep) != 0;
        const bool uniform_plan = (k.flags & kMsGraphFlagUniformPlan) != 0;
        if (!slot_indep) {
            for (int m = 0; m < k.M && m < 32; ++m) mix(k.slots[(size_t)m]);
        }
        if (uniform_plan) {
            mix(k.buckets[0]);
        } else {
            for (int m = 0; m < k.M && m < 32; ++m) mix(k.buckets[(size_t)m]);
        }
        return (size_t)h;
    }
};

// Build a canonical MultiSlotGraphKey matching every parameter actually baked into
// Qwen4Engine::enqueue_multi_slot_step_body().
//   - When slot_indep is true (ms_rows + uniform plan + k_ms_build_meta_ + no embedded
//     ple_conv_ring / mtp_h_save), slot_ids are decoupled completely (zeroed in key).
//   - When uniform_ms_plan is true (ms_plan.mode != FallbackPerSpan), only ms_max_b affects
//     launch grids / split counts / score stride, so per-row buckets collapse to buckets[0] = ms_max_b.
//   - In FallbackPerSpan, each contiguous slot span reads only depth_bucket(positions[m + n - 1]),
//     so per-row buckets collapse to one byte per span (buckets[span_idx] = b_m).
inline MultiSlotGraphKey build_multi_slot_graph_key(
    const int* slot_ids,
    const int* row_buckets,
    int M,
    bool compute_topk,
    bool verify,
    uint8_t gdn_state_dtype,
    bool ms_plan_active,
    bool uniform_ms_plan,
    bool slot_indep) noexcept {
    MultiSlotGraphKey key{};
    key.M = static_cast<uint8_t>(M);
    const bool use_uniform = ms_plan_active && uniform_ms_plan;
    const bool use_slot_indep = use_uniform && slot_indep;
    key.flags = static_cast<uint8_t>(
        (compute_topk ? kMsGraphFlagComputeTopk : 0u) |
        (verify ? kMsGraphFlagVerify : 0u) |
        (ms_plan_active ? kMsGraphFlagMsPlanActive : 0u) |
        (use_uniform ? kMsGraphFlagUniformPlan : 0u) |
        (use_slot_indep ? kMsGraphFlagSlotIndep : 0u));
    key.gdn_state_dtype = gdn_state_dtype;

    if (!use_slot_indep) {
        for (int m = 0; m < M && m < 32; ++m) {
            key.slots[(size_t)m] = static_cast<uint8_t>(slot_ids[m]);
        }
    }
    if (use_uniform) {
        int max_b = 0;
        for (int m = 0; m < M && m < 32; ++m) {
            max_b = std::max(max_b, row_buckets[m]);
        }
        key.buckets[0] = static_cast<uint8_t>(max_b);
    } else {
        int span_idx = 0;
        for (int m = 0; m < M && m < 32;) {
            int n = 1;
            while (m + n < M && m + n < 32 && slot_ids[m + n] == slot_ids[m]) ++n;
            key.buckets[(size_t)span_idx++] = static_cast<uint8_t>(row_buckets[m + n - 1]);
            m += n;
        }
    }
    return key;
}

// Bounded LRU cache key for recorded batched multi-slot MTP command lists (XE_MTP_BATCH_DRAFT=1).
struct MtpMultiSlotGraphKey {
    uint8_t num_slots = 0;
    uint8_t M = 0;
    uint8_t flags = 0; // bit0=from_target_h, bit1=compute_topk, bit2=contiguous_lanes, bit3=direct_lmh
    std::array<uint8_t, kQ4ExactVerifyRows> slot_ids{};
    std::array<uint8_t, kQ4ExactVerifyRows> state_lanes{};
    std::array<uint8_t, kQ4ExactVerifyRows> n_rows{};
    std::array<uint8_t, kQ4ExactVerifyRows> buckets{};
    std::array<uint8_t, kQ4ExactVerifyRows> want_lmh{};
    bool operator==(const MtpMultiSlotGraphKey& o) const noexcept {
        return num_slots == o.num_slots && M == o.M && flags == o.flags &&
               slot_ids == o.slot_ids && state_lanes == o.state_lanes &&
               n_rows == o.n_rows && buckets == o.buckets && want_lmh == o.want_lmh;
    }
};

struct MtpMultiSlotGraphKeyHash {
    size_t operator()(const MtpMultiSlotGraphKey& k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint8_t b) {
            h ^= b;
            h *= 1099511628211ULL;
        };
        mix(k.num_slots);
        mix(k.M);
        mix(k.flags);
        for (int i = 0; i < k.num_slots && i < kQ4ExactVerifyRows; ++i) {
            mix(k.slot_ids[(size_t)i]);
            mix(k.state_lanes[(size_t)i]);
            mix(k.n_rows[(size_t)i]);
            mix(k.buckets[(size_t)i]);
            mix(k.want_lmh[(size_t)i]);
        }
        return (size_t)h;
    }
};

// Bounded LRU cache key for recorded batched multi-slot DFlash-2 propose command lists.
struct BatchProposeGraphKey {
    uint8_t n_slots = 0;
    std::array<uintptr_t, 8> drafters{};
    std::array<uint8_t, 8> ks{};
    std::array<uint8_t, 8> splits{};
    bool operator==(const BatchProposeGraphKey& o) const noexcept {
        return n_slots == o.n_slots && drafters == o.drafters && ks == o.ks && splits == o.splits;
    }
};

struct BatchProposeGraphKeyHash {
    size_t operator()(const BatchProposeGraphKey& k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix64 = [&](uint64_t v) {
            h ^= v;
            h *= 1099511628211ULL;
        };
        mix64(k.n_slots);
        for (int i = 0; i < k.n_slots && i < 8; ++i) {
            mix64((uint64_t)k.drafters[(size_t)i]);
            mix64(((uint64_t)k.ks[(size_t)i] << 8) | k.splits[(size_t)i]);
        }
        return (size_t)h;
    }
};

// Bounded LRU cache key for recorded batched multi-slot DFlash-2 ingest command lists.
struct BatchIngestGraphKey {
    uint8_t n_slots = 0;
    std::array<uintptr_t, 8> drafters{};
    std::array<uint8_t, 8> ns{};
    bool operator==(const BatchIngestGraphKey& o) const noexcept {
        return n_slots == o.n_slots && drafters == o.drafters && ns == o.ns;
    }
};

struct BatchIngestGraphKeyHash {
    size_t operator()(const BatchIngestGraphKey& k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix64 = [&](uint64_t v) {
            h ^= v;
            h *= 1099511628211ULL;
        };
        mix64(k.n_slots);
        for (int i = 0; i < k.n_slots && i < 8; ++i) {
            mix64((uint64_t)k.drafters[(size_t)i]);
            mix64((uint64_t)k.ns[(size_t)i]);
        }
        return (size_t)h;
    }
};

// Pointer-stable O(1) LRU cache for recorded command lists.
// std::unordered_map guarantees value pointers stay valid across emplace() and rehash,
// and std::list::splice() promotes hits to MRU in O(1) with zero heap allocations.
template <class Key, class Value, class Hash = std::hash<Key>>
class GraphLruCache {
public:
    explicit GraphLruCache(size_t capacity) : capacity_(capacity) {}

    size_t size() const noexcept { return map_.size(); }
    bool empty() const noexcept { return map_.empty(); }
    size_t capacity() const noexcept { return capacity_; }
    uint64_t hits() const noexcept { return hits_; }
    uint64_t misses() const noexcept { return misses_; }
    uint64_t evictions() const noexcept { return evictions_; }

    // Non-promoting membership check (tests and diagnostics).
    bool contains(const Key& key) const { return map_.find(key) != map_.end(); }

    // Look up key; on hit, promotes entry to MRU in O(1) and returns a stable pointer to Value.
    Value* find(const Key& key) {
        auto it = map_.find(key);
        if (it == map_.end()) {
            ++misses_;
            return nullptr;
        }
        ++hits_;
        order_.splice(order_.begin(), order_, it->second.lru_it);
        return &it->second.value;
    }

    // Evict the least recently used entry if size >= capacity, in O(1).
    // `on_evict(Value&)` runs before erasing so callers can synchronize and destroy handles safely.
    template <class EvictFn>
    void evict_if_full(EvictFn&& on_evict) {
        while (capacity_ > 0 && map_.size() >= capacity_ && !order_.empty()) {
            auto it = map_.find(order_.back());
            if (it == map_.end()) {
                order_.pop_back();
                continue;
            }
            on_evict(it->second.value);
            map_.erase(it);
            order_.pop_back();
            ++evictions_;
        }
    }

    // Insert value at MRU (or update & promote if key already exists).
    Value* emplace(const Key& key, Value value) {
        if (capacity_ == 0) return nullptr;
        auto it = map_.find(key);
        if (it != map_.end()) {
            it->second.value = std::move(value);
            order_.splice(order_.begin(), order_, it->second.lru_it);
            return &it->second.value;
        }
        order_.push_front(key);
        try {
            auto [ins, ok] = map_.emplace(key, Entry{std::move(value), order_.begin()});
            (void)ok;
            return &ins->second.value;
        } catch (...) {
            order_.pop_front();
            throw;
        }
    }

    // Run `on_destroy(Value&)` on every entry and empty the cache.
    template <class DestroyFn>
    void clear(DestroyFn&& on_destroy) {
        for (auto& kv : map_) on_destroy(kv.second.value);
        map_.clear();
        order_.clear();
    }

    void reset_stats() noexcept {
        hits_ = 0;
        misses_ = 0;
        evictions_ = 0;
    }

    double hit_rate() const noexcept {
        const uint64_t total = hits_ + misses_;
        return total == 0 ? 0.0 : static_cast<double>(hits_) / static_cast<double>(total);
    }

private:
    struct Entry {
        Value value;
        typename std::list<Key>::iterator lru_it;
    };
    size_t capacity_ = 0;
    std::unordered_map<Key, Entry, Hash> map_;
    std::list<Key> order_; // front = MRU, back = LRU
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t evictions_ = 0;
};

} // namespace xe2
