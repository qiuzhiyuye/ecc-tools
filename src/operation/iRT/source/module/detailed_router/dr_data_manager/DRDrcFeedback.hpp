// SPDX-License-Identifier: MulanPSL-2.0
#pragma once

#include "DRViolationModel.hpp"
#include "DRViaShortConstraints.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace irt {

// A stable local identity for one rule-checker observation.  The key is a
// marker identity, not a pointer identity, so it survives box rebuilding and
// segment splitting between detailed-routing iterations.
struct DRDrcFeedbackKey
{
  ViolationType type = ViolationType::kNone;
  int32_t layer = -1;
  DRLazyRect marker;
  std::set<int32_t> nets;
  int32_t required_size = 0;

  auto key() const
  {
    return std::tie(type, layer, marker.lx, marker.ly, marker.ux, marker.uy, nets, required_size);
  }
  bool operator<(const DRDrcFeedbackKey& other) const { return key() < other.key(); }
  bool operator==(const DRDrcFeedbackKey& other) const { return key() == other.key(); }
};

struct DRDrcFeedbackState
{
  // Historical witnesses are retained so a repaired location does not
  // immediately lose its memory.  current_members is only the witness set
  // reconstructed from the current DRC report and is used for the residual.
  // Full historical witness set.  It is retained for audit/reoccurrence analysis
  // but is not applied to A* indefinitely.
  std::set<DRShortMember> members;
  // Witnesses from the current report.
  std::set<DRShortMember> current_members;
  // Last usable witness set, kept only for the short history window.
  std::set<DRShortMember> recent_members;
  // Non-negative route price; repair_price is a separate negative patch reward.
  double price = 0.0;
  double repair_price = 0.0;
  double residual_value = 0.0;
  double current_measure = 0.0;
  int32_t first_seen = 0;
  int32_t last_seen = 0;
  int32_t observations = 0;
  int32_t updates = 0;
  int32_t occupied_members = 0;
  int32_t occupied_nets = 0;
  int32_t residual = 0;
  int32_t inactive_iterations = 0;
  bool represented = false;
  bool current_observed = false;
};

enum class DRDrcFeedbackObserve
{
  kAdded,
  kExisting,
  kLimit,
  kInvalid
};

struct DRDrcFeedbackUpdateStats
{
  size_t states = 0;
  size_t represented = 0;
  size_t active = 0;
  size_t hard = 0;
  size_t raised = 0;
  size_t lowered = 0;
  size_t priced = 0;
  size_t violated = 0;
  double price_mass = 0.0;
  std::map<ViolationType, size_t> active_by_type;
  std::map<ViolationType, size_t> priced_by_type;
};

class DRDrcFeedbackOccupancy
{
 public:
  explicit DRDrcFeedbackOccupancy(const std::set<DRShortMember>& wanted) : _occupancy(wanted) {}

  void add(const DRLazyWire& wire) { _occupancy.add(wire); }
  void add(const DRViaGeometry& via) { _occupancy.add(via); }
  bool contains(const DRShortMember& member) const { return _occupancy.contains(member); }

 private:
  DRViaShortOccupancy _occupancy;
};

// Type-aware local DRC feedback store.
//
// The store does not flatten all rules into MetalShort.  It uses a common
// event/state/price interface, while the residual is selected from the rule
// model:
//   pairwise rules       : simultaneous witness count - 1;
//   coverage rules       : missing geometric support;
//   capacity rules       : excess feature count;
//   terminal rules       : missing area/cut count;
//   unary rules          : one candidate-local violation unit;
//   hard rules           : graph legality, no soft price.
//
// Repair-type rules use a signed (negative) price.  A* therefore prefers to
// revisit a local region that needs material/support, whereas exclusion-type
// rules receive a positive price and are avoided.  The rule checker remains
// the final authority; this store only supplies cross-iteration guidance.
class DRDrcFeedback
{
 public:
  void clear()
  {
    _states.clear();
    _wire_prices.clear();
    _via_prices.clear();
    _repair_entries_by_layer.clear();
    _last_update = 0;
    _repair_price_cap = std::numeric_limits<double>::infinity();
    _applied_price_cap = std::numeric_limits<double>::infinity();
  }

  void setPairwiseSeverityCap(double cap)
  {
    if (!std::isfinite(cap) || cap <= 0.0) throw std::invalid_argument("DRC feedback pairwise severity cap must be positive and finite");
    _pairwise_severity_cap = cap;
  }

  void setStabilityPolicy(size_t history_ttl, double history_decay, double edge_cap_ratio, size_t min_observations = 1)
  {
    if (!std::isfinite(history_decay) || history_decay < 0.0 || history_decay > 1.0) {
      throw std::invalid_argument("DRC feedback history decay must be in [0, 1]");
    }
    if (!std::isfinite(edge_cap_ratio) || edge_cap_ratio <= 0.0) {
      throw std::invalid_argument("DRC feedback edge cap ratio must be positive and finite");
    }
    _history_ttl = history_ttl;
    _history_decay = history_decay;
    _edge_cap_ratio = edge_cap_ratio;
    _min_observations = std::max<size_t>(1, min_observations);
  }

  DRDrcFeedbackObserve observe(const DRDrcFeedbackKey& key, const std::set<DRShortMember>& members, int32_t iteration, size_t limit)
  {
    if (key.type == ViolationType::kNone || iteration <= 0 || key.layer < 0 || key.marker.lx > key.marker.ux || key.marker.ly > key.marker.uy) {
      return DRDrcFeedbackObserve::kInvalid;
    }
    auto it = _states.find(key);
    const bool inserted = it == _states.end();
    if (inserted) {
      if (_states.size() >= limit) return DRDrcFeedbackObserve::kLimit;
      it = _states.emplace(key, DRDrcFeedbackState{}).first;
      it->second.first_seen = iteration;
      if (getDRViolationModelSpec(key.type).action == DRViolationAction::kRepair) {
        _repair_entries_by_layer[key.layer].push_back({&it->first, &it->second});
      }
    }
    auto& state = it->second;
    if (state.last_seen != iteration) {
      state.recent_members = state.current_members;
      state.current_members.clear();
      state.current_measure = 0.0;
      state.current_observed = false;
      state.last_seen = iteration;
      ++state.observations;
    }
    state.members.insert(members.begin(), members.end());
    state.current_members.insert(members.begin(), members.end());
    state.represented = state.represented || !members.empty();
    state.current_observed = true;
    return inserted ? DRDrcFeedbackObserve::kAdded : DRDrcFeedbackObserve::kExisting;
  }

  std::set<DRShortMember> members() const
  {
    std::set<DRShortMember> result;
    for (const auto& [key, state] : _states) result.insert(state.members.begin(), state.members.end());
    return result;
  }

  DRDrcFeedbackUpdateStats update(const DRDrcFeedbackOccupancy& occupancy, double step, double cap, int32_t iteration)
  {
    return update(occupancy, step, cap, step, cap, iteration);
  }

  DRDrcFeedbackUpdateStats update(const DRDrcFeedbackOccupancy& occupancy, double route_step, double route_cap, double repair_step,
                                  double repair_cap, int32_t iteration)
  {
    if (!std::isfinite(route_step) || !std::isfinite(route_cap) || !std::isfinite(repair_step) || !std::isfinite(repair_cap)
        || route_step < 0 || route_cap < 0 || repair_step < 0 || repair_cap < 0
        || (route_cap > 0 && route_step <= 0) || (repair_cap > 0 && repair_step <= 0)
        || iteration <= _last_update) {
      throw std::invalid_argument(
          "DRC feedback update requires non-negative finite route/repair steps and caps (positive step when cap > 0), and increasing iteration");
    }

    _repair_price_cap = repair_cap;
    _applied_price_cap = route_cap * _edge_cap_ratio;
    DRDrcFeedbackUpdateStats stats;
    stats.states = _states.size();
    for (auto& [key, state] : _states) {
      const auto spec = getDRViolationModelSpec(key.type);
      const bool active = state.current_observed && state.last_seen == iteration;
      stats.active += active;
      stats.active_by_type[key.type] += active;

      if (!active) {
        // Preserve only the immediately preceding witness set as short-term
        // memory.  The complete historical set remains audit-only.
        if (!state.current_members.empty()) state.recent_members = state.current_members;
        state.current_members.clear();
        state.current_observed = false;
        ++state.inactive_iterations;
      } else if (!state.current_members.empty()) {
        state.inactive_iterations = 0;
      } else {
        ++state.inactive_iterations;
      }
      const bool represented_now = active && !state.current_members.empty();
      stats.represented += represented_now;

      if (spec.action == DRViolationAction::kHard || spec.encoding == DRViolationEncoding::kHardFilter) {
        ++stats.hard;
        state.price = 0.0;
        state.repair_price = 0.0;
        state.residual = 0;
        state.residual_value = 0.0;
        ++state.updates;
        continue;
      }

      state.occupied_members = 0;
      state.occupied_nets = 0;
      if (active) {
        std::set<int32_t> occupied_nets;
        for (const auto& member : state.current_members) {
          if (!occupancy.contains(member)) continue;
          ++state.occupied_members;
          occupied_nets.insert(member.net());
        }
        state.occupied_nets = static_cast<int32_t>(occupied_nets.size());
      }
      const double severity = represented_now ? calculateSeverity(key, state, spec) : 0.0;
      state.current_measure = represented_now ? calculateMeasure(key, state, spec) : 0.0;
      state.residual_value = severity;
      state.residual = static_cast<int32_t>(std::ceil(std::max(0.0, severity)));

      const double old = state.price;
      const double old_repair = state.repair_price;
      double route_update = 0.0;
      double repair_update = 0.0;
      const bool confidence_ready = state.observations >= static_cast<int32_t>(_min_observations);
      if (represented_now && severity > 0.0 && confidence_ready) {
        // Avoidance rules charge route edges.  Repair rules do not blindly
        // repel the existing route; they provide a negative patch reward.
        if (spec.action == DRViolationAction::kRepair) {
          route_update = -1.0;
          repair_update = -severity;
        } else {
          route_update = severity;
          repair_update = 0.0;
        }
        ++stats.violated;
      } else {
        if (old > 0.0) route_update = -1.0;
        if (old_repair < 0.0) repair_update = 1.0;
      }
      state.price = std::clamp(old + route_step * route_update, 0.0, route_cap);
      state.repair_price = std::clamp(old_repair + repair_step * repair_update, -repair_cap, 0.0);
      if (state.inactive_iterations > static_cast<int32_t>(_history_ttl)) {
        state.price = 0.0;
        state.repair_price = 0.0;
      }
      ++state.updates;
      stats.raised += state.price > old;
      stats.lowered += state.price < old;
      stats.priced += state.price > kEpsilon || state.repair_price < -kEpsilon;
      stats.price_mass += state.price + std::abs(state.repair_price);
      stats.priced_by_type[key.type] += state.price > kEpsilon || state.repair_price < -kEpsilon;
    }
    _last_update = iteration;
    rebuildPrices();
    return stats;
  }

  double cost(int32_t net, int32_t l1, int32_t x1, int32_t y1, int32_t l2, int32_t x2, int32_t y2) const
  {
    if (l1 != l2) {
      if (x1 != x2 || y1 != y2) return 0.0;
      double price = 0.0;
      for (int32_t lower = std::min(l1, l2); lower < std::max(l1, l2); ++lower) {
        auto it = _via_prices.find(DRViaKey{net, lower, x1, y1});
        if (it != _via_prices.end()) price += it->second;
      }
      return std::min(price, _applied_price_cap);
    }
    if ((x1 != x2 && y1 != y2) || (x1 == x2 && y1 == y2)) return 0.0;
    const bool vertical = x1 == x2;
    auto it = _wire_prices.find(DRLazyLine{net, l1, vertical, vertical ? x1 : y1});
    if (it == _wire_prices.end()) return 0.0;
    int32_t lo = vertical ? y1 : x1;
    int32_t hi = vertical ? y2 : x2;
    if (hi < lo) std::swap(lo, hi);
    const auto& index = it->second;
    const auto a = std::lower_bound(index.offsets.begin(), index.offsets.end(), lo) - index.offsets.begin();
    const auto b = std::lower_bound(index.offsets.begin(), index.offsets.end(), hi) - index.offsets.begin();
    return std::min(index.prefix[b] - index.prefix[a], _applied_price_cap);
  }

  double patchCost(int32_t net, int32_t layer, const DRLazyRect& patch) const
  {
    // Patch search is a repair action.  Route-avoidance prices must not be
    // charged to patches: doing so both gives the wrong sign to the repair
    // objective and makes every patch query scan all priced route states.
    auto layer_it = _repair_entries_by_layer.find(layer);
    if (layer_it == _repair_entries_by_layer.end()) return 0.0;

    double price = 0.0;
    for (const auto& [key_ptr, state_ptr] : layer_it->second) {
      const auto& key = *key_ptr;
      const auto& state = *state_ptr;
      const double scale = appliedScale(state);
      if (scale <= 0.0 || state.repair_price >= -kEpsilon || (!key.nets.empty() && !key.nets.count(net))) continue;
      if (std::max(key.marker.lx, patch.lx) < std::min(key.marker.ux, patch.ux)
          && std::max(key.marker.ly, patch.ly) < std::min(key.marker.uy, patch.uy)) {
        price += scale * state.repair_price;
      }
    }
    return std::clamp(price, -_repair_price_cap, 0.0);
  }

  const std::map<DRDrcFeedbackKey, DRDrcFeedbackState>& states() const { return _states; }
  bool hasPrices() const
  {
    if (!_wire_prices.empty() || !_via_prices.empty()) return true;
    return std::any_of(_states.begin(), _states.end(), [](const auto& item) { return std::abs(item.second.repair_price) > kEpsilon; });
  }

 private:
  static constexpr double kEpsilon = 1e-12;

  struct PriceIndex
  {
    std::vector<int32_t> offsets;
    std::vector<double> prefix;
  };

  using RepairEntry = std::pair<const DRDrcFeedbackKey*, DRDrcFeedbackState*>;

  std::map<DRDrcFeedbackKey, DRDrcFeedbackState> _states;
  std::map<DRLazyLine, PriceIndex> _wire_prices;
  std::map<DRViaKey, double> _via_prices;
  std::map<int32_t, std::vector<RepairEntry>> _repair_entries_by_layer;
  size_t _history_ttl = 1;
  double _history_decay = 0.5;
  double _edge_cap_ratio = 2.0;
  size_t _min_observations = 1;
  double _repair_price_cap = std::numeric_limits<double>::infinity();
  double _applied_price_cap = std::numeric_limits<double>::infinity();
  double _pairwise_severity_cap = std::numeric_limits<double>::max();
  int32_t _last_update = 0;

  static double area(const DRLazyRect& rect)
  {
    return static_cast<double>(std::max<int64_t>(0, rect.ux - rect.lx)) * static_cast<double>(std::max<int64_t>(0, rect.uy - rect.ly));
  }

  static double overlapArea(const DRLazyRect& a, const DRLazyRect& b)
  {
    DRLazyRect overlap{std::max(a.lx, b.lx), std::max(a.ly, b.ly), std::min(a.ux, b.ux), std::min(a.uy, b.uy)};
    return area(overlap);
  }

  static double supportMeasure(const DRDrcFeedbackKey& key, const DRDrcFeedbackState& state)
  {
    double measure = 0.0;
    for (const auto& member : state.current_members) {
      const auto rect = member.at(key.layer);
      if (!rect) continue;
      const auto& marker = key.marker;
      const double left = std::max<int64_t>(0, marker.lx - rect->lx);
      const double right = std::max<int64_t>(0, rect->ux - marker.ux);
      const double bottom = std::max<int64_t>(0, marker.ly - rect->ly);
      const double top = std::max<int64_t>(0, rect->uy - marker.uy);
      // A support relation is represented by the strongest observed margin;
      // the rule-specific checker has already decided which edge matters.
      measure = std::max(measure, std::max(std::max(left, right), std::max(bottom, top)));
      measure = std::max(measure, overlapArea(*rect, marker));
    }
    return measure;
  }

  static double featureWidth(const DRDrcFeedbackKey& key, const DRDrcFeedbackState& state)
  {
    double width = 0.0;
    for (const auto& member : state.current_members) {
      const auto rect = member.at(key.layer);
      if (!rect) continue;
      width = std::max(width, static_cast<double>(std::min(std::max<int64_t>(0, rect->ux - rect->lx),
                                                           std::max<int64_t>(0, rect->uy - rect->ly))));
    }
    return width;
  }

  static double calculateMeasure(const DRDrcFeedbackKey& key, const DRDrcFeedbackState& state, const DRViolationModelSpec& spec)
  {
    if (key.type == ViolationType::kMaximumWidth || key.type == ViolationType::kMinimumWidth) return featureWidth(key, state);
    if (spec.encoding == DRViolationEncoding::kPairwiseExclusion || spec.encoding == DRViolationEncoding::kUnaryPenalty) {
      return static_cast<double>(state.occupied_members);
    }
    if (key.type == ViolationType::kMinimumCut) {
      return static_cast<double>(std::count_if(state.current_members.begin(), state.current_members.end(), [](const DRShortMember& m) { return m.isVia(); }));
    }
    if (key.type == ViolationType::kMaxViaStack) {
      return static_cast<double>(std::count_if(state.current_members.begin(), state.current_members.end(), [](const DRShortMember& m) { return m.isVia(); }));
    }
    if (key.type == ViolationType::kMinimumArea || key.type == ViolationType::kMinHole) {
      double measure = 0.0;
      for (const auto& member : state.current_members) {
        if (const auto rect = member.at(key.layer)) measure += area(*rect);
      }
      return measure;
    }
    if (spec.encoding == DRViolationEncoding::kCoverageRequirement) return supportMeasure(key, state);
    return static_cast<double>(state.occupied_members);
  }

  double calculateSeverity(const DRDrcFeedbackKey& key, const DRDrcFeedbackState& state, const DRViolationModelSpec& spec) const
  {
    const double measure = calculateMeasure(key, state, spec);
    if (spec.encoding == DRViolationEncoding::kPairwiseExclusion) {
      // The current implementation does not yet retain the exact
      // incompatible pair for every marker.  Keep the conservative witness
      // residual, but allocate the resulting marker price over the witness
      // set in rebuildPrices().  This preserves enough pressure for markers
      // with several geometric witnesses without charging the full residual
      // independently to every witness.
      if (state.occupied_members <= 0) return 0.0;
      const double pairwise_severity = std::max(1.0, static_cast<double>(state.occupied_members) - 1.0);
      return std::min(pairwise_severity, _pairwise_severity_cap);
    }
    if (spec.encoding == DRViolationEncoding::kUnaryPenalty) {
      if ((key.type == ViolationType::kMaximumWidth || key.type == ViolationType::kMinimumWidth) && key.required_size > 0) {
        const double deficit = key.type == ViolationType::kMaximumWidth ? measure - key.required_size : key.required_size - measure;
        return std::max(1.0, std::min(4.0, deficit / std::max(1.0, static_cast<double>(key.required_size)) * 4.0));
      }
      return 1.0;
    }
    if (spec.encoding == DRViolationEncoding::kCoverageRequirement || spec.encoding == DRViolationEncoding::kTerminalDeficit
        || spec.encoding == DRViolationEncoding::kCapacity) {
      if (key.required_size <= 0) return 1.0;
      const double deficit = spec.encoding == DRViolationEncoding::kCapacity ? measure - key.required_size : key.required_size - measure;
      return std::max(1.0, std::min(4.0, deficit / std::max(1.0, static_cast<double>(key.required_size)) * 4.0));
    }
    return 1.0;
  }

  double appliedScale(const DRDrcFeedbackState& state) const
  {
    const bool active = state.current_observed && !state.current_members.empty();
    if (active) return 1.0;
    if (state.inactive_iterations <= 0 || state.inactive_iterations > static_cast<int32_t>(_history_ttl)
        || state.recent_members.empty()) return 0.0;
    return std::pow(_history_decay, static_cast<double>(state.inactive_iterations));
  }

  void rebuildPrices()
  {
    std::map<DRLazyLine, std::map<int32_t, double>> wire_values;
    std::map<DRViaKey, double> via_values;
    for (const auto& [key, state] : _states) {
      const auto spec = getDRViolationModelSpec(key.type);
      const double scale = appliedScale(state);
      if (scale <= 0.0 || state.price <= kEpsilon) continue;
      const auto& members = (state.current_observed && !state.current_members.empty()) ? state.current_members : state.recent_members;
      if (members.empty()) continue;
      // A DRC marker has one state price, but its witness set can contain
      // several candidate primitives.  Allocate the marker price over those
      // witnesses instead of charging the full price to every primitive.  The
      // latter multiplies one marker-level dual signal by the witness count
      // and can make A* avoid an entire local region.
      const double member_share = spec.encoding == DRViolationEncoding::kPairwiseExclusion
                                      ? 1.0 / static_cast<double>(members.size())
                                      : 1.0;
      for (const auto& member : members) {
        if (member.isVia()) {
          via_values[member.via().site] += scale * state.price * member_share;
        } else {
          wire_values[member.wire().line][member.wire().offset] += scale * state.price * member_share;
        }
      }
    }

    _wire_prices.clear();
    for (const auto& [line, values] : wire_values) {
      auto& index = _wire_prices[line];
      index.prefix.push_back(0.0);
      for (const auto& [offset, price] : values) {
        index.offsets.push_back(offset);
        index.prefix.push_back(index.prefix.back() + price);
      }
    }
    _via_prices.clear();
    for (const auto& [key, price] : via_values) _via_prices[key] = std::min(price, _applied_price_cap);
  }

};

}  // namespace irt
