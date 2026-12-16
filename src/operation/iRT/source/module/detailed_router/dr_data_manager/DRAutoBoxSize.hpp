// ***************************************************************************************
// Copyright (c) 2023-2025 Peng Cheng Laboratory
// Copyright (c) 2023-2025 Institute of Computing Technology, Chinese Academy of Sciences
// Copyright (c) 2023-2025 Beijing Institute of Open Source Chip
//
// iEDA is licensed under Mulan PSL v2.
// You can use this software according to the terms and conditions of Mulan PSL v2 at:
// http://license.coscl.org.cn/MulanPSL2
//
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
// EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
// MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
//
// See the Mulan PSL v2 for more details.
// ***************************************************************************************
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>

namespace irt {

struct DRAutoBoxDecision
{
  int32_t size = 12;
  int32_t offset = 0;
  int32_t max_safe_size = 12;
  double violation_density = 0.0;
  std::string reason = "legacy_default";
};

inline int32_t computeDRBoxOffset(int32_t iter, int32_t size)
{
  const int32_t safe_size = std::max<int32_t>(3, size);
  const int32_t phase = std::max<int32_t>(0, (iter - 1) % 3);
  const int32_t step = std::max<int32_t>(1, safe_size / 3);
  return (phase * step) % safe_size;
}

inline int32_t computeDRAutoBoxMaxSafeSize(int32_t gcell_x, int32_t gcell_y, int64_t net_count, int32_t manual_cap = 0)
{
  const int64_t total_gcells = static_cast<int64_t>(std::max<int32_t>(1, gcell_x))
                               * static_cast<int64_t>(std::max<int32_t>(1, gcell_y));
  int32_t max_safe = 12;
  if (net_count >= 150000 || total_gcells >= 250000) {
    // Ultra-large ISPD19 test7/8/9 scale: cap at 6 to prevent 250GB+ OOM while keeping 4x area of box=3.
    max_safe = 6;
  } else if (net_count >= 70000 || total_gcells >= 120000) {
    // Large ISPD18 test7/8 / ISPD19 test6 scale: cap at 9 for ~44% RSS reduction vs box=12.
    max_safe = 9;
  }
  if (manual_cap >= 3) {
    max_safe = std::min(max_safe, manual_cap);
  }
  return std::max<int32_t>(3, max_safe);
}

inline int32_t computeDRAutoBoxInitSize(int32_t gcell_x, int32_t gcell_y, int32_t max_safe_size)
{
  const int32_t min_span = std::min(std::max<int32_t>(1, gcell_x), std::max<int32_t>(1, gcell_y));
  // Start with a compact coarse window (6x6, or 3x3 on tiny dies) to accelerate initial routing
  // and maximize OpenMP box-level parallelism, then progressively expand only when residual DRC persists.
  const int32_t target = (min_span <= 9) ? 3 : 6;
  return std::max<int32_t>(3, std::min(max_safe_size, target));
}

inline DRAutoBoxDecision selectDRAutoBoxSize(int32_t iter, int32_t gcell_x, int32_t gcell_y, int64_t net_count,
                                             int32_t prev_size, int64_t prev_violation, int64_t curr_violation,
                                             int32_t manual_cap = 0)
{
  DRAutoBoxDecision d;
  d.max_safe_size = computeDRAutoBoxMaxSafeSize(gcell_x, gcell_y, net_count, manual_cap);
  const int64_t denom_nets = std::max<int64_t>(1, net_count);
  d.violation_density = (curr_violation > 0) ? (static_cast<double>(curr_violation) / static_cast<double>(denom_nets)) : 0.0;

  if (iter <= 1 || prev_size < 3) {
    d.size = computeDRAutoBoxInitSize(gcell_x, gcell_y, d.max_safe_size);
    d.offset = computeDRBoxOffset(iter, d.size);
    d.reason = (d.size <= 3) ? "tiny_die_init" : "coarse_init_6";
    return d;
  }

  const int32_t clamped_prev = std::clamp(prev_size, 3, d.max_safe_size);
  const double stall_ratio = (prev_violation > 0)
                                 ? (static_cast<double>(curr_violation) / static_cast<double>(prev_violation))
                                 : 1.0;

  if (iter == 2) {
    if (d.violation_density >= 0.08 && clamped_prev < d.max_safe_size) {
      d.size = std::min(d.max_safe_size, clamped_prev + 3);
      d.reason = "congested_iter1_expand";
    } else {
      d.size = clamped_prev;
      d.reason = "moderate_iter1_hold";
    }
  } else if (iter <= 4) {
    if (clamped_prev < d.max_safe_size && (d.violation_density >= 0.02 || (curr_violation > 10 && stall_ratio > 0.60))) {
      d.size = std::min(d.max_safe_size, clamped_prev + 3);
      d.reason = "residual_pressure_expand";
    } else {
      d.size = clamped_prev;
      d.reason = "converging_hold";
    }
  } else {
    if (clamped_prev < d.max_safe_size && curr_violation > 10 && (d.violation_density >= 0.01 || stall_ratio > 0.70)) {
      d.size = d.max_safe_size;
      d.reason = "late_closure_expand";
    } else {
      d.size = clamped_prev;
      d.reason = "late_converged_hold";
    }
  }

  d.offset = computeDRBoxOffset(iter, d.size);
  return d;
}

inline int32_t selectDRAutoHotspotBoxSize(int32_t last_size, int32_t max_safe_size, int64_t remaining_violations)
{
  const int32_t base = std::clamp(last_size, 3, std::max<int32_t>(3, max_safe_size));
  if (remaining_violations > 20) {
    return std::max<int32_t>(3, max_safe_size);
  }
  return std::min(std::max<int32_t>(3, max_safe_size), std::max<int32_t>(base, 9));
}

}  // namespace irt
