// SPDX-License-Identifier: MulanPSL-2.0
#pragma once

#include "ViolationType.hpp"

namespace irt {

// A DRC marker is an observation produced by the rule checker.  It becomes a
// routing feedback state after its current geometric witnesses are reconstructed.
// The family and encoding select the residual used by the cross-iteration price
// update; the rule checker remains the final legality authority.
enum class DRViolationFamily
{
  kPairwiseSpatial,       // two concrete features cannot coexist
  kRelationalGeometry,    // one feature must cover/support another feature
  kUnaryGeometry,         // one candidate feature is geometrically invalid
  kGlobalCompletion,      // route/patch completion or connected-component state
  kHardLegality,          // illegal graph state; remove the move directly
  kUnknown
};

enum class DRViolationAction
{
  kAvoid,   // discourage reusing a local feature that reproduces the rule violation
  kRepair,  // reward revisiting the local feature so the route/patch can repair it
  kHard     // handled by graph legality, never by a soft price
};

enum class DRViolationEncoding
{
  kPairwiseExclusion,     // x_i + x_j - 1 <= 0
  kCoverageRequirement,   // required coverage - supplied coverage <= 0
  kCapacity,              // resource use - capacity <= 0
  kUnaryPenalty,           // candidate-local penalty or candidate filtering
  kTerminalDeficit,       // completion deficit evaluated at path/patch closure
  kHardFilter,            // never enter the graph
  kUnmodeled
};

struct DRViolationModelSpec
{
  ViolationType type = ViolationType::kNone;
  DRViolationFamily family = DRViolationFamily::kUnknown;
  DRViolationEncoding encoding = DRViolationEncoding::kUnmodeled;
  DRViolationAction action = DRViolationAction::kAvoid;
  bool uses_required_size = false;
  bool needs_cut_geometry = false;
  bool cut_only_geometry = false;
  bool current_lazy_support = false;
};

inline DRViolationModelSpec getDRViolationModelSpec(ViolationType type)
{
  DRViolationModelSpec spec{type};
  switch (type) {
    // These rules can become pairwise exclusion only after the rule-specific
    // geometric predicate identifies the two incompatible features.  The
    // marker rectangle and net set alone are not enough to make a clique; the
    // current route witnesses are therefore retained as the local feature set.
    case ViolationType::kMetalShort:
    case ViolationType::kCutShort:
    case ViolationType::kAdjacentCutSpacing:
    case ViolationType::kCornerFillSpacing:
    case ViolationType::kCornerSpacing:
    case ViolationType::kCutEOLSpacing:
    case ViolationType::kDifferentLayerCutSpacing:
    case ViolationType::kEndOfLineSpacing:
    case ViolationType::kJogToJogSpacing:
    case ViolationType::kMacroObsSpacing:
    case ViolationType::kNotchSpacing:
    case ViolationType::kParallelRunLengthSpacing:
    case ViolationType::kSameLayerCutSpacing:
      spec.family = DRViolationFamily::kPairwiseSpatial;
      spec.encoding = DRViolationEncoding::kPairwiseExclusion;
      spec.action = DRViolationAction::kAvoid;
      spec.uses_required_size = type != ViolationType::kCutShort && type != ViolationType::kMetalShort;
      spec.needs_cut_geometry = type == ViolationType::kCutShort || type == ViolationType::kAdjacentCutSpacing
                                 || type == ViolationType::kCutEOLSpacing || type == ViolationType::kDifferentLayerCutSpacing
                                 || type == ViolationType::kSameLayerCutSpacing;
      spec.cut_only_geometry = type == ViolationType::kCutShort || type == ViolationType::kAdjacentCutSpacing
                               || type == ViolationType::kDifferentLayerCutSpacing || type == ViolationType::kSameLayerCutSpacing;
      spec.current_lazy_support = true;
      break;

    // These are relations between geometric features rather than mutual
    // exclusion.  For example, enclosure and overlap require enough support
    // from one feature for another; min-step compares adjacent segments.
    case ViolationType::kEnclosure:
    case ViolationType::kEnclosureEdge:
    case ViolationType::kEnclosureParallel:
    case ViolationType::kMinStep:
    case ViolationType::kNonsufficientMetalOverlap:
      spec.family = DRViolationFamily::kRelationalGeometry;
      spec.encoding = DRViolationEncoding::kCoverageRequirement;
      spec.action = DRViolationAction::kRepair;
      spec.uses_required_size = type != ViolationType::kNonsufficientMetalOverlap;
      spec.current_lazy_support = true;
      spec.needs_cut_geometry = type == ViolationType::kEnclosure || type == ViolationType::kEnclosureEdge
                                 || type == ViolationType::kEnclosureParallel;
      break;

    // These describe a candidate feature itself.  A candidate that is known
    // to be illegal should preferably be filtered; a soft penalty is useful
    // only when a repair action can still change the feature.
    case ViolationType::kFloatingPatch:
    case ViolationType::kMaximumWidth:
    case ViolationType::kMinimumWidth:
      spec.family = DRViolationFamily::kUnaryGeometry;
      spec.encoding = DRViolationEncoding::kUnaryPenalty;
      spec.action = type == ViolationType::kMinimumWidth ? DRViolationAction::kRepair : DRViolationAction::kAvoid;
      spec.current_lazy_support = true;
      break;

    // These depend on a connected component, a via stack, or the completed
    // routing/patch state and therefore cannot be priced correctly on one A*
    // edge without extending the search state.
    case ViolationType::kMaxViaStack:
      spec.family = DRViolationFamily::kGlobalCompletion;
      spec.encoding = DRViolationEncoding::kCapacity;
      spec.action = DRViolationAction::kAvoid;
      spec.needs_cut_geometry = true;
      spec.cut_only_geometry = true;
      spec.current_lazy_support = true;
      break;
    case ViolationType::kMinHole:
    case ViolationType::kMinimumArea:
    case ViolationType::kMinimumCut:
      spec.family = DRViolationFamily::kGlobalCompletion;
      spec.encoding = DRViolationEncoding::kTerminalDeficit;
      spec.action = DRViolationAction::kRepair;
      spec.uses_required_size = true;
      spec.needs_cut_geometry = type == ViolationType::kMinimumCut;
      spec.cut_only_geometry = type == ViolationType::kMinimumCut;
      spec.current_lazy_support = true;
      break;

    // These are legality conditions.  A learned price is not a safe
    // substitute for removing an off-grid, wrong-way, or out-of-die move.
    case ViolationType::kOffGridOrWrongWay:
    case ViolationType::kOutOfDie:
      spec.family = DRViolationFamily::kHardLegality;
      spec.encoding = DRViolationEncoding::kHardFilter;
      spec.action = DRViolationAction::kHard;
      break;
    case ViolationType::kNone:
    case ViolationType::kCount:
      break;
  }
  return spec;
}

inline bool isDRPairwiseSpatial(ViolationType type)
{
  return getDRViolationModelSpec(type).family == DRViolationFamily::kPairwiseSpatial;
}

inline bool isDRRepairAction(ViolationType type)
{
  return getDRViolationModelSpec(type).action == DRViolationAction::kRepair;
}

inline bool isDRCurrentlyModeled(ViolationType type)
{
  return getDRViolationModelSpec(type).current_lazy_support;
}

}  // namespace irt
