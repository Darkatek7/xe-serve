// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// GPU-free routing policy for opt-in MoE cold-expert H2D overlap on copy_cl2_ (BCS1).
//
// XE_MOE_BCS1=0 (default): cold-expert H2D and its WAR fence wait run on BCS0 (copy_cl_).
// XE_MOE_BCS1=1: when the device exposes a second copy queue (has_dual_copy_engine()),
// cold-expert H2D (h2d_bcs2) and its WAR fence wait (bcs2_wait) move together onto BCS1
// (copy_cl2_) so they can overlap BCS0 router/metadata DMA and other copy traffic.
// L0Runtime::sync_bcs() and ~L0Runtime() already drain both copy_cl_ and copy_cl2_.
// Falls back cleanly to BCS0 when only one copy queue is exposed, or to the compute list
// when no copy-only queue exists.
#include "qwen4_moe_route_order.hpp"

#include <cstdint>

namespace xe2 {

enum class MoeCopyEngine : uint8_t { ComputeList, Bcs0, Bcs1 };

inline const char* moe_copy_engine_name(MoeCopyEngine e) noexcept {
    switch (e) {
        case MoeCopyEngine::ComputeList: return "compute-list";
        case MoeCopyEngine::Bcs0:        return "BCS0";
        case MoeCopyEngine::Bcs1:        return "BCS1";
    }
    return "unknown";
}

struct MoeBcsRouteIn {
    bool request_bcs1 = false;          // XE_MOE_BCS1 (default false)
    bool has_copy_engine = false;       // L0Runtime::has_copy_engine()
    bool has_dual_copy_engine = false;  // L0Runtime::has_dual_copy_engine()
};

// Reuses the strict 0/1 parser shared by the Qwen4 MoE route controls.
inline bool moe_bcs1_parse_switch(const char* value) {
    return q4_moe_route_parse_switch("XE_MOE_BCS1", value, false);
}

// Selects which queue receives both cold-expert H2D copies and their WAR fence waits.
// Keeping copy + wait on the same IN_ORDER list preserves event ordering invariants.
inline MoeCopyEngine moe_select_copy_engine(const MoeBcsRouteIn& in) noexcept {
    if (!in.has_copy_engine) return MoeCopyEngine::ComputeList;
    if (in.request_bcs1 && in.has_dual_copy_engine) return MoeCopyEngine::Bcs1;
    return MoeCopyEngine::Bcs0;
}

inline bool moe_use_bcs1(const MoeBcsRouteIn& in) noexcept {
    return moe_select_copy_engine(in) == MoeCopyEngine::Bcs1;
}

// True when a cold-expert H2D wait/copy should target copy_cl2_ instead of copy_cl_.
inline bool moe_bcs_wait_uses_cl2(const MoeBcsRouteIn& in) noexcept {
    return moe_use_bcs1(in);
}

}  // namespace xe2
