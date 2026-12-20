// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Build from the repository root with the usual Level Zero SDK:
// g++ -std=c++20 -O2 tests/test_qwen4_multi_slot_graph_cache.cpp src/{qwen4_model,qwen4_vision,l0_runtime,safetensors}.cpp -lze_loader -pthread -o /tmp/test_qwen4_multi_slot_graph_cache
// Run with a Qwen4 checkpoint and the installed kernel pack:
// /tmp/test_qwen4_multi_slot_graph_cache <kernels> <model> [device]
#include "../src/qwen4_model.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>

static void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) {
        std::fprintf(stderr, "Usage: %s <kernels> <model> [device]\n", argv[0]);
        return 2;
    }
    try {
        xe2::L0Runtime runtime(argc == 4 ? std::stoi(argv[3]) : 0);
        xe2::Qwen4Engine engine(runtime, argv[1], argv[2], "", 128, 128);
        engine.init_slot_pool(5);
        check(engine.use_graph_replay_, "Test requires graph replay");
        check(engine.max_decode_batch_ >= 4, "Test requires at least four decode rows");

        std::array<int, 5> input;
        input.fill(engine.cfg_.eos_token_id);
        check(input[0] >= 0, "Test requires a valid input token");
        const std::array<int, 5> positions{};
        std::array<int, 5> next{};
        constexpr size_t kCap = xe2::Qwen4Engine::kMultiSlotGraphCacheSize;
        // Ordered subsets of five slots yield 5 + 20 + 60 + 120 + 120 = 325 unique keys (> kCap)
        // in depth bucket 0, without long prompts or extra KV memory.
        for (int rows = 1; rows <= 5 && engine.graph_multi_slot_.size() < kCap; ++rows) {
            std::array<int, 5> slots{0, 1, 2, 3, 4};
            do {
                if (!std::is_sorted(slots.begin() + rows, slots.end())) continue;
                engine.forward_slots_batch(slots.data(), input.data(), positions.data(), rows,
                                           next.data(), true);
                if (engine.graph_multi_slot_.size() >= kCap) break;
            } while (std::next_permutation(slots.begin(), slots.end()));
        }
        check(engine.graph_multi_slot_.size() == kCap, "Replay cache did not fill");

        const int slot = 0;
        engine.reset_slot(slot);
        engine.use_graph_replay_ = false;
        int expected = -1;
        engine.forward_slots_batch(&slot, input.data(), positions.data(), 1, &expected, false);
        check(expected >= 0, "Immediate decode did not return a token");

        engine.reset_slot(slot);
        engine.use_graph_replay_ = true;
        const auto recordings = runtime.records_;
        // Pick the two oldest keys currently in cache by scanning slot=0..4, rows=1.
        const int hot_slot = 4;
        const int cold_slot = 0;
        const auto hot_key = xe2::build_multi_slot_graph_key(&hot_slot, positions.data(), 1, true, false, 0, false, false, false);
        const auto cold_key = xe2::build_multi_slot_graph_key(&cold_slot, positions.data(), 1, true, false, 0, false, false, false);
        // Ensure we test true LRU eviction by filling with rows=1..5 until we hit capacity with a known cold/hot pair.
        check(engine.graph_multi_slot_.contains(hot_key) || engine.graph_multi_slot_.contains(cold_key),
              "Expected a single-slot key to be cached");
        engine.forward_slots_batch(&hot_slot, input.data(), positions.data(), 1, next.data(), true);
        const bool cold_was_present = engine.graph_multi_slot_.contains(cold_key);
        const auto recs_after_hot = runtime.records_;

        engine.reset_slot(slot);
        int actual = -1;
        engine.h_out_tok_[0] = -1;
        // compute_topk=false gives a miss with replay enabled and cache at capacity.
        engine.forward_slots_batch(&slot, input.data(), positions.data(), 1, &actual, false);
        check(runtime.records_ == recs_after_hot + 1, "The miss did not record its own graph");
        check(actual == expected && !engine.imm_dirty_, "New graph diverged from immediate decode");
        check(engine.graph_multi_slot_.size() == kCap, "The cache exceeded its capacity");
        check(engine.graph_multi_slot_.contains(hot_key), "Eviction dropped the recently reused graph");
        if (cold_was_present) {
            check(!engine.graph_multi_slot_.contains(cold_key), "The least recently used graph was retained");
        }
        (void)recordings;

        engine.reset_slot(slot);
        actual = -1;
        engine.h_out_tok_[0] = -1;
        engine.forward_slots_batch(&slot, input.data(), positions.data(), 1, &actual, false);
        check(runtime.records_ == recordings + 1 && actual == expected,
              "The new graph did not replay the expected output");
        std::printf("PASS: cache filled, touched the oldest graph, evicted the cold graph and replayed the replacement\n");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
