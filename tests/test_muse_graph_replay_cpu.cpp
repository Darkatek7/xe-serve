// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "muse_graph_replay.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace {

using xe2::MuseDecodeGraphCache;
using xe2::MuseDecodeGraphKey;
using xe2::MuseDecodeGraphKeyHash;
using xe2::MuseDecodeReplayEligibility;
using xe2::MuseGraphPlan;
using xe2::muse_can_use_m1_graph_replay;
using xe2::muse_decode_split_bucket;
using xe2::muse_parse_graph_replay_env;

MuseDecodeGraphKey base_key() {
    MuseDecodeGraphKey k;
    k.batch_size = 1;
    k.slot = 0;
    k.bucket = muse_decode_split_bucket(32, 16);
    k.scratch_rows = 256;
    k.buf_epoch = 1;
    k.kv_q4 = 0;
    k.has_dflash = 1;
    k.is_last_stage = 1;
    k.skip_logits = 0;
    k.all_logits = 0;
    k.use_xmx_bf16 = 0;
    k.use_bf16_act = 0;
    k.xmx_verify = 0;
    return k;
}

void test_env_parsing_and_rollback() {
    assert(muse_parse_graph_replay_env(nullptr) == true);
    assert(muse_parse_graph_replay_env("") == true);
    assert(muse_parse_graph_replay_env("1") == true);
    assert(muse_parse_graph_replay_env("true") == true);
    assert(muse_parse_graph_replay_env("ON") == true);
    assert(muse_parse_graph_replay_env("yes") == true);

    assert(muse_parse_graph_replay_env("0") == false);
    assert(muse_parse_graph_replay_env("false") == false);
    assert(muse_parse_graph_replay_env("OFF") == false);
    assert(muse_parse_graph_replay_env("no") == false);

    bool threw = false;
    try {
        (void)muse_parse_graph_replay_env("maybe");
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);

    // XE_MUSE_GRAPH_REPLAY=0 forces Disabled plan without touching cached entries.
    std::vector<int> destroyed;
    MuseDecodeGraphCache<int> cache(4, [&](int& h) { destroyed.push_back(h); });
    const MuseDecodeGraphKey k = base_key();
    int* hit = nullptr;
    assert(cache.plan(true, true, k, &hit) == MuseGraphPlan::Record);
    cache.store(k, 42);
    assert(cache.size() == 1);
    assert(cache.plan(false, true, k, &hit) == MuseGraphPlan::Disabled);
    assert(hit == nullptr);
    assert(cache.size() == 1);
    assert(destroyed.empty());
    cache.invalidate_all();
    assert(destroyed.size() == 1 && destroyed[0] == 42);
}

void test_key_stability_and_hash() {
    const MuseDecodeGraphKey a = base_key();
    const MuseDecodeGraphKey b = base_key();
    MuseDecodeGraphKeyHash hasher;
    assert(a == b);
    assert(hasher(a) == hasher(b));

    // Mutate every single field and confirm inequality.
    auto check_diff = [&](auto mutate) {
        MuseDecodeGraphKey c = base_key();
        mutate(c);
        assert(!(a == c));
    };
    check_diff([](MuseDecodeGraphKey& k) { k.batch_size = 2; });
    check_diff([](MuseDecodeGraphKey& k) { k.slot = 1; });
    check_diff([](MuseDecodeGraphKey& k) { k.bucket = muse_decode_split_bucket(64, 16); });
    check_diff([](MuseDecodeGraphKey& k) { k.bucket = muse_decode_split_bucket(32, 32); });
    check_diff([](MuseDecodeGraphKey& k) { k.scratch_rows = 512; });
    check_diff([](MuseDecodeGraphKey& k) { k.buf_epoch = 2; });
    check_diff([](MuseDecodeGraphKey& k) { k.kv_q4 = 1; });
    check_diff([](MuseDecodeGraphKey& k) { k.has_dflash = 0; });
    check_diff([](MuseDecodeGraphKey& k) { k.is_last_stage = 0; });
    check_diff([](MuseDecodeGraphKey& k) { k.skip_logits = 1; });
    check_diff([](MuseDecodeGraphKey& k) { k.all_logits = 1; });
    check_diff([](MuseDecodeGraphKey& k) { k.use_xmx_bf16 = 1; });
    check_diff([](MuseDecodeGraphKey& k) { k.use_bf16_act = 1; });
    check_diff([](MuseDecodeGraphKey& k) { k.xmx_verify = 1; });
}

void test_invalidation_on_shape_bucket_slot_and_epoch() {
    std::vector<int> destroyed;
    MuseDecodeGraphCache<int> cache(4, [&](int& h) { destroyed.push_back(h); });
    int next_id = 100;
    int* hit = nullptr;

    const MuseDecodeGraphKey k0 = base_key();
    assert(cache.plan(true, true, k0, &hit) == MuseGraphPlan::Record);
    cache.store(k0, next_id++);

    // Repeated decode steps with the same key reuse the recorded entry (pos is dynamic per step).
    for (int step = 0; step < 8; ++step) {
        assert(cache.plan(true, true, k0, &hit) == MuseGraphPlan::Reuse);
        assert(hit != nullptr && *hit == 100);
    }
    assert(cache.hits() == 8 && cache.misses() == 1);

    // Changing slot misses and creates a separate entry.
    MuseDecodeGraphKey k_slot = k0;
    k_slot.slot = 1;
    assert(cache.plan(true, true, k_slot, &hit) == MuseGraphPlan::Record);
    cache.store(k_slot, next_id++);
    assert(cache.size() == 2);

    // Changing bucket misses and creates a separate entry.
    MuseDecodeGraphKey k_bucket = k0;
    k_bucket.bucket = muse_decode_split_bucket(64, 16);
    assert(cache.plan(true, true, k_bucket, &hit) == MuseGraphPlan::Record);
    cache.store(k_bucket, next_id++);
    assert(cache.size() == 3);

    // Changing batch_size (shape) misses and creates a separate entry.
    MuseDecodeGraphKey k_m = k0;
    k_m.batch_size = 4;
    assert(cache.plan(true, true, k_m, &hit) == MuseGraphPlan::Record);
    cache.store(k_m, next_id++);
    assert(cache.size() == 4);

    // Adding a 5th distinct entry evicts the least-recently-used entry (k0 was hit before k_slot/k_bucket/k_m).
    MuseDecodeGraphKey k_skip = k0;
    k_skip.skip_logits = 1;
    assert(cache.plan(true, true, k_skip, &hit) == MuseGraphPlan::Record);
    cache.store(k_skip, next_id++);
    assert(cache.size() == 4);
    assert(cache.evictions() == 1);
    assert(destroyed.size() == 1 && destroyed[0] == 100);

    // Reallocating scratch (scratch_rows or buf_epoch change) invalidates ALL entries immediately.
    MuseDecodeGraphKey k_realloc = k_slot;
    k_realloc.scratch_rows = 512;
    k_realloc.buf_epoch = 2;
    assert(cache.plan(true, true, k_realloc, &hit) == MuseGraphPlan::Record);
    assert(cache.size() == 0);
    assert(cache.invalidations() == 1);
    assert(destroyed.size() == 5);
}

void test_eligibility_gate() {
    MuseDecodeReplayEligibility e;
    assert(muse_can_use_m1_graph_replay(e) == true);

    auto reject = [&](auto mutate) {
        MuseDecodeReplayEligibility bad = e;
        mutate(bad);
        assert(muse_can_use_m1_graph_replay(bad) == false);
    };
    reject([](MuseDecodeReplayEligibility& x) { x.enabled = false; });
    reject([](MuseDecodeReplayEligibility& x) { x.batch_size = 2; });
    reject([](MuseDecodeReplayEligibility& x) { x.slots = 2; });
    reject([](MuseDecodeReplayEligibility& x) { x.tp_size = 2; });
    reject([](MuseDecodeReplayEligibility& x) { x.is_last_stage = false; });
    reject([](MuseDecodeReplayEligibility& x) { x.has_vision = true; });
    reject([](MuseDecodeReplayEligibility& x) { x.has_io = true; });
    reject([](MuseDecodeReplayEligibility& x) { x.has_abort_fn = true; });
    reject([](MuseDecodeReplayEligibility& x) { x.has_logits_out = true; });
    reject([](MuseDecodeReplayEligibility& x) { x.ts_active = true; });

    // Ineligible calls return Bypass and leave valid cached entries intact.
    MuseDecodeGraphCache<int> cache(2, [](int&) {});
    const MuseDecodeGraphKey k = base_key();
    int* hit = nullptr;
    assert(cache.plan(true, true, k, &hit) == MuseGraphPlan::Record);
    cache.store(k, 7);
    assert(cache.plan(true, false, k, &hit) == MuseGraphPlan::Bypass);
    assert(hit == nullptr);
    assert(cache.size() == 1);
    assert(cache.plan(true, true, k, &hit) == MuseGraphPlan::Reuse);
    assert(hit != nullptr && *hit == 7);
}

} // namespace

int main() {
    test_env_parsing_and_rollback();
    test_key_stability_and_hash();
    test_invalidation_on_shape_bucket_slot_and_epoch();
    test_eligibility_gate();
    std::printf("[PASS] test_muse_graph_replay_cpu\n");
    return 0;
}
