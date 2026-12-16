// ***************************************************************************************
// Copyright (c) 2023-2025 Peng Cheng Laboratory
// Copyright (c) 2023-2025 Institute of Computing Technology, Chinese Academy of Sciences
// Copyright (c) 2023-2025 Beijing Institute of Open Source Chip
//
// iEDA is licensed under Mulan PSL v2.
// ***************************************************************************************
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace irt {

// FINAL online policy. Reference numbers and action mapping match the legacy base run.
// Replays are not part of this policy; round six remains a valid in-process action.
enum class DRRQ2OnlineAction
{
  kNone,
  kKeep,
  kFollowReference,
  kAdvanceReference,
  kAbstain
};

struct DRRQ2OnlineDecision
{
  bool valid = true;
  bool lock = false;
  bool activation = false;
  DRRQ2OnlineAction action = DRRQ2OnlineAction::kNone;
  int64_t threshold = 0;
  double normalized_violation = 0.0;
  double convergence_rate = 0.0;
  const char* reason = "not_eligible";
};

inline const char* getDRRQ2OnlineActionName(DRRQ2OnlineAction action)
{
  switch (action) {
    case DRRQ2OnlineAction::kKeep:
      return "keep";
    case DRRQ2OnlineAction::kFollowReference:
      return "follow_reference";
    case DRRQ2OnlineAction::kAdvanceReference:
      return "advance_reference";
    case DRRQ2OnlineAction::kAbstain:
      return "abstain";
    case DRRQ2OnlineAction::kNone:
      return "none";
  }
  return "none";
}

struct DRRQ2ReferenceParams
{
  double routed_rect_scale = 1.0;
  double violation_scale = 1.0;
  int32_t max_routed_times = 3;
  int32_t level = 0;
};

inline DRRQ2ReferenceParams getDRRQ2ReferenceParams(int32_t iter, const std::string& action,
                                                    int32_t action_round)
{
  // The reference starts with two exploratory rounds, then increases the
  // violation and routed-resource prices.  The last increase also permits
  // one extra reroute attempt.  This is the already validated open-loop
  // schedule, exposed here as a small finite action space.
  static constexpr double kRouted[] = {1.00, 1.00, 1.05, 1.10, 1.10, 1.20};
  static constexpr double kViolation[] = {1.00, 1.00, 1.10, 1.20, 1.20, 1.50};
  static constexpr int32_t kMaxRouted[] = {3, 3, 3, 3, 3, 4};
  const int32_t index = std::clamp(iter - 1, 0, 5);
  int32_t level = index >= 4 ? 2 : (index >= 2 ? 1 : 0);
  bool advanced_now = false;

  const bool action_round_valid = action_round >= 2 && action_round <= 6;
  const bool candidate_advance = action == "advance_reference";
  const bool candidate_abstain = action == "abstain";
  if (action_round_valid && iter == action_round) {
    if (candidate_advance) {
      level = std::min(level + 1, 2);
      advanced_now = true;
    } else if (candidate_abstain) {
      level = std::max(level - 1, 0);
    }
  }

  if (advanced_now && level == 2) {
    return {1.15, 1.35, 4, level};
  }
  if (level == 1 && index >= 4) {
    return {1.10, 1.20, 3, level};
  }
  return {kRouted[index], kViolation[index], kMaxRouted[index], level};
}

inline DRRQ2OnlineDecision evaluateDRRQ2OnlineStateV43(int32_t iter, int64_t initial_violation,
                                                        int64_t previous_violation,
                                                        int64_t current_violation, double c, double h, double alignment,
                                                        double persistence, bool persistence_valid, bool invariant_valid,
                                                        bool alignment_valid)
{
  DRRQ2OnlineDecision result;
  // The reference schedule begins acting once roughly one percent of the
  // initial residual remains.  These values preserve that established scale
  // while leaving the CHA state to choose the action direction.
  constexpr double kMinNormalizedViolation = 0.01;
  constexpr double kMaxConvergenceRate = 0.45;
  constexpr double kMinPersistence = 0.25;
  constexpr double kMaxRebound = 0.20;

  result.threshold = std::max<int64_t>(10, static_cast<int64_t>(std::ceil(0.01 * std::max<int64_t>(initial_violation, 0))));
  result.normalized_violation = static_cast<double>(current_violation) / std::max<int64_t>(initial_violation, 1);
  result.convergence_rate = static_cast<double>(previous_violation - current_violation) / (previous_violation + 1.0);
  if (iter < 2 || iter > 5) {
    return result;
  }
  if (!invariant_valid || initial_violation < 0 || previous_violation < 0 || current_violation < 0
      || !std::isfinite(c) || !std::isfinite(h) || c < 0.0 || c > 1.0 || h < 0.0 || h > 1.0) {
    result.valid = false;
    result.reason = "invalid_state_v42";
    return result;
  }
  if (current_violation == 0) {
    result.lock = true;
    result.action = DRRQ2OnlineAction::kKeep;
    result.reason = "natural_convergence_v42";
    return result;
  }
  if (!persistence_valid || !std::isfinite(persistence) || persistence < 0.0 || persistence > 1.0) {
    result.reason = "persistence_missing_v42";
    return result;
  }

  const double rebound = std::max(0.0, static_cast<double>(current_violation - previous_violation) / (previous_violation + 1.0));
  const bool material = current_violation >= result.threshold && result.normalized_violation >= kMinNormalizedViolation;
  const bool trend_ok = result.convergence_rate <= kMaxConvergenceRate;
  const bool active = material && trend_ok && persistence >= kMinPersistence;
  if (!active) {
    if (iter == 5) {
      result.lock = true;
      result.action = DRRQ2OnlineAction::kKeep;
      result.reason = "abstain_activation_gate_v42";
    } else {
      result.reason = "continue_observation_v42";
    }
    return result;
  }
  if (rebound > kMaxRebound) {
    if (iter == 5) {
      result.lock = true;
      result.action = DRRQ2OnlineAction::kKeep;
    }
    result.reason = "abstain_rebound_v42";
    return result;
  }
  if (!alignment_valid || !std::isfinite(alignment) || alignment < 0.0 || alignment > 1.0) {
    result.valid = false;
    result.reason = "invalid_direction_state_v42";
    return result;
  }

  const double direction_score = 0.25 * (2.0 * c - 1.0) + 0.25 * (2.0 * h - 1.0) + 0.50 * (2.0 * alignment - 1.0);
  result.lock = true;
  result.activation = true;
  if (direction_score < -0.15) {
    result.action = DRRQ2OnlineAction::kAdvanceReference;
    result.reason = "reference_advance_v43";
  } else if (direction_score > 0.45) {
    result.action = DRRQ2OnlineAction::kFollowReference;
    result.reason = "reference_follow_v43";
  } else {
    result.activation = false;
    result.action = DRRQ2OnlineAction::kAbstain;
    result.reason = "reference_abstain_v43";
  }
  return result;
}

}  // namespace irt
