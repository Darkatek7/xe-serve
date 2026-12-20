// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Pure CPU helpers for Muse Glimmer 1.5 single-slot (M=1) recorded Level-Zero command-list replay.
//
// Design:
//   - Controlled by XE_MUSE_GRAPH_REPLAY (default ON; set to 0/false/no/off to fall back to eager dispatch).
//   - Captures every shape/bucket/slot/buffer-epoch field baked into a recorded command-list set inside
//     MuseDecodeGraphKey so any change cleanly misses or invalidates stale device pointers.
//   - Keeps zero Level-Zero header dependencies here so CPU unit tests can verify key stability,
//     invalidation, LRU eviction, eligibility gating, and env rollback under ASan/UBSan.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace xe2 {

// Strict parser for XE_MUSE_GRAPH_REPLAY:
//   unset or "" -> true (default ON)
//   1/true/yes/on -> true
//   0/false/no/off -> false
//   anything else -> fail-closed exception
inline bool muse_parse_graph_replay_env(const char* v) {
    if (v == nullptr || v[0] == '\0') return true;
    const auto eq = [v](const char* lit) { return std::strcmp(v, lit) == 0; };
    if (eq("1") || eq("true") || eq("TRUE") || eq("True") || eq("yes") || eq("YES") || eq("Yes") ||
        eq("on") || eq("ON") || eq("On")) {
        return true;
    }
    if (eq("0") || eq("false") || eq("FALSE") || eq("False") || eq("no") || eq("NO") || eq("No") ||
        eq("off") || eq("OFF") || eq("Off")) {
        return false;
    }
    throw std::runtime_error(
        "Fail-closed: XE_MUSE_GRAPH_REPLAY must be 0/1, true/false, yes/no or on/off (got '" +
        std::string(v) + "')");
}

inline bool muse_graph_replay_enabled() {
    return muse_parse_graph_replay_env(std::getenv("XE_MUSE_GRAPH_REPLAY"));
}

// Encodes the attention split counts baked into recorded command lists.
// Fixed per layer type today (32 global, 16 SWA -> stable across all positions 0..max_seq_len);
// any future depth-bucketed split count automatically produces a distinct key.
constexpr int muse_decode_split_bucket(int n_splits_global, int n_splits_swa) noexcept {
    return (n_splits_global & 0xFFFF) | ((n_splits_swa & 0xFFFF) << 16);
}

struct MuseDecodeGraphKey {
    int batch_size = 0;         // M (1 for single-slot decode)
    int slot = 0;               // KV slot index
    int bucket = 0;             // attention split / context bucket tag
    int scratch_rows = 0;       // current device scratch row capacity
    uint64_t buf_epoch = 0;     // incremented whenever device scratch buffers are reallocated
    uint8_t kv_q4 = 0;          // 0=BF16 global KV, 1=Q4 global KV
    uint8_t has_dflash = 0;     // 1 when DFlash-2 tap copies are recorded inside step bodies
    uint8_t is_last_stage = 0;  // 1 when final norm + head are recorded
    uint8_t skip_logits = 0;    // 1 when head + top64 readback are omitted
    uint8_t all_logits = 0;     // 1 when all M rows produce logits
    uint8_t use_xmx_bf16 = 0;   // XE_MG_XMX_BF16
    uint8_t use_bf16_act = 0;   // XE_MG_BF16_ACT
    uint8_t xmx_verify = 0;     // XE_MG_XMX_VERIFY

    bool operator==(const MuseDecodeGraphKey&) const = default;
};

struct MuseDecodeGraphKeyHash {
    size_t operator()(const MuseDecodeGraphKey& k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) noexcept {
            h ^= v;
            h *= 1099511628211ULL;
        };
        mix(static_cast<uint64_t>(k.batch_size));
        mix(static_cast<uint64_t>(k.slot));
        mix(static_cast<uint64_t>(k.bucket));
        mix(static_cast<uint64_t>(k.scratch_rows));
        mix(k.buf_epoch);
        const uint64_t flags = (static_cast<uint64_t>(k.kv_q4) << 0) |
                               (static_cast<uint64_t>(k.has_dflash) << 1) |
                               (static_cast<uint64_t>(k.is_last_stage) << 2) |
                               (static_cast<uint64_t>(k.skip_logits) << 3) |
                               (static_cast<uint64_t>(k.all_logits) << 4) |
                               (static_cast<uint64_t>(k.use_xmx_bf16) << 5) |
                               (static_cast<uint64_t>(k.use_bf16_act) << 6) |
                               (static_cast<uint64_t>(k.xmx_verify) << 7);
        mix(flags);
        return static_cast<size_t>(h);
    }
};

struct MuseDecodeReplayEligibility {
    bool enabled = true;
    int batch_size = 1;
    int slots = 1;
    int tp_size = 1;
    bool is_last_stage = true;
    bool has_vision = false;
    bool has_io = false;
    bool has_abort_fn = false;
    bool has_logits_out = false;
    bool ts_active = false;
};

constexpr bool muse_can_use_m1_graph_replay(const MuseDecodeReplayEligibility& e) noexcept {
    return e.enabled &&
           e.batch_size == 1 &&
           e.slots == 1 &&
           e.tp_size == 1 &&
           e.is_last_stage &&
           !e.has_vision &&
           !e.has_io &&
           !e.has_abort_fn &&
           !e.has_logits_out &&
           !e.ts_active;
}

enum class MuseGraphPlan {
    Disabled = 0, // XE_MUSE_GRAPH_REPLAY=0 -> eager fallback
    Bypass = 1,   // Call shape/flags ineligible -> eager fallback
    Reuse = 2,    // Existing recorded entry matches key
    Record = 3,   // Record new entry and store under key
};

// Bounded LRU cache over recorded M=1 command-list entries.
// Any change to buf_epoch or scratch_rows invalidates every cached entry immediately because
// underlying device buffer addresses may have been freed/reallocated.
template <typename EntryT>
class MuseDecodeGraphCache {
public:
    static constexpr size_t kDefaultMaxEntries = 8;

    explicit MuseDecodeGraphCache(size_t max_entries = kDefaultMaxEntries,
                                  std::function<void(EntryT&)> destroy_fn = {})
        : max_entries_(std::max<size_t>(1, max_entries)),
          destroy_fn_(std::move(destroy_fn)) {}

    void set_destroy(std::function<void(EntryT&)> destroy_fn) {
        destroy_fn_ = std::move(destroy_fn);
    }

    MuseGraphPlan plan(bool enabled, bool eligible, const MuseDecodeGraphKey& key,
                       EntryT** out_entry = nullptr) {
        if (out_entry) *out_entry = nullptr;
        if (!enabled) return MuseGraphPlan::Disabled;
        if (!eligible) return MuseGraphPlan::Bypass;

        if (!entries_.empty() &&
            (key.buf_epoch != current_epoch_ || key.scratch_rows != current_scratch_rows_)) {
            invalidate_all();
        }

        for (auto& e : entries_) {
            if (e.key == key) {
                e.last_use = ++clock_;
                ++hits_;
                if (out_entry) *out_entry = &e.value;
                return MuseGraphPlan::Reuse;
            }
        }
        ++misses_;
        return MuseGraphPlan::Record;
    }

    EntryT& store(const MuseDecodeGraphKey& key, EntryT value) {
        if (!entries_.empty() &&
            (key.buf_epoch != current_epoch_ || key.scratch_rows != current_scratch_rows_)) {
            invalidate_all();
        }
        for (auto& e : entries_) {
            if (e.key == key) {
                if (destroy_fn_) destroy_fn_(e.value);
                e.value = std::move(value);
                e.last_use = ++clock_;
                return e.value;
            }
        }
        if (entries_.size() >= max_entries_) {
            size_t victim = 0;
            for (size_t i = 1; i < entries_.size(); ++i) {
                if (entries_[i].last_use < entries_[victim].last_use) victim = i;
            }
            if (destroy_fn_) destroy_fn_(entries_[victim].value);
            entries_.erase(entries_.begin() + static_cast<ptrdiff_t>(victim));
            ++evictions_;
        }
        current_epoch_ = key.buf_epoch;
        current_scratch_rows_ = key.scratch_rows;
        entries_.push_back(Slot{key, std::move(value), ++clock_});
        return entries_.back().value;
    }

    void invalidate_all() {
        if (entries_.empty()) return;
        for (auto& e : entries_) {
            if (destroy_fn_) destroy_fn_(e.value);
        }
        entries_.clear();
        ++invalidations_;
    }

    size_t size() const noexcept { return entries_.size(); }
    uint64_t hits() const noexcept { return hits_; }
    uint64_t misses() const noexcept { return misses_; }
    uint64_t invalidations() const noexcept { return invalidations_; }
    uint64_t evictions() const noexcept { return evictions_; }

private:
    struct Slot {
        MuseDecodeGraphKey key;
        EntryT value;
        uint64_t last_use = 0;
    };

    size_t max_entries_ = kDefaultMaxEntries;
    std::function<void(EntryT&)> destroy_fn_;
    std::vector<Slot> entries_;
    uint64_t current_epoch_ = 0;
    int current_scratch_rows_ = 0;
    uint64_t clock_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t invalidations_ = 0;
    uint64_t evictions_ = 0;
};

} // namespace xe2
