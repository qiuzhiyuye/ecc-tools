// SPDX-License-Identifier: MulanPSL-2.0
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace irt {

// Standalone geometry and pricing kernel. No router pointers, box IDs, or
// candidate-path IDs survive an iteration boundary.
struct DRLazyRect
{
  int64_t lx = 0, ly = 0, ux = 0, uy = 0;
  bool overlaps(const DRLazyRect& b) const
  {
    return std::max(lx, b.lx) < std::min(ux, b.ux) && std::max(ly, b.ly) < std::min(uy, b.uy);
  }
};

struct DRLazyLine
{
  int32_t net = -1, layer = -1;
  bool vertical = false;
  int32_t track = 0;
  auto key() const { return std::tie(net, layer, vertical, track); }
  bool operator<(const DRLazyLine& b) const { return key() < b.key(); }
  bool operator==(const DRLazyLine& b) const { return key() == b.key(); }
};

struct DRLazyWire
{
  DRLazyLine line;
  int32_t low = 0, high = 0, half_width = 0;
  static std::optional<DRLazyWire> make(int32_t net, int32_t layer, int32_t x1, int32_t y1, int32_t x2, int32_t y2,
                                      int32_t half_width)
  {
    if (net < 0 || layer < 0 || half_width <= 0 || (x1 == x2 && y1 == y2) || (x1 != x2 && y1 != y2)) {
      return std::nullopt;
    }
    bool vertical = x1 == x2;
    int32_t a = vertical ? y1 : x1, b = vertical ? y2 : x2;
    return DRLazyWire{{net, layer, vertical, vertical ? x1 : y1}, std::min(a, b), std::max(a, b), half_width};
  }
  DRLazyRect rect() const
  {
    int64_t h = half_width, t = line.track;
    return line.vertical ? DRLazyRect{t - h, int64_t(low) - h, t + h, int64_t(high) + h}
                         : DRLazyRect{int64_t(low) - h, t - h, int64_t(high) + h, t + h};
  }
  auto key() const { return std::tie(line, low, high, half_width); }
  bool operator<(const DRLazyWire& b) const { return key() < b.key(); }
};

// A unit-DBU centerline interval is a witness, NOT a new routed wire. An
// integer-coordinate graph edge either contains the whole interval or none.
// Its identity remains valid when boxes shift or a long edge is subdivided.
struct DRLazyPrimitive
{
  DRLazyLine line;
  int32_t offset = 0, half_width = 0;
  auto key() const { return std::tie(line, offset, half_width); }
  bool operator<(const DRLazyPrimitive& b) const { return key() < b.key(); }
  bool operator==(const DRLazyPrimitive& b) const { return key() == b.key(); }
  bool valid() const
  {
    return line.net >= 0 && line.layer >= 0 && half_width > 0 && offset < std::numeric_limits<int32_t>::max();
  }
  DRLazyRect rect() const { return DRLazyWire{line, offset, offset + 1, half_width}.rect(); }
  bool coveredBy(const DRLazyWire& w) const
  {
    return line == w.line && half_width == w.half_width && w.low <= offset && offset < w.high;
  }
};

struct DRLazyConstraint
{
  DRLazyPrimitive first, second;
  static DRLazyConstraint canonical(DRLazyPrimitive a, DRLazyPrimitive b)
  {
    if (b < a) std::swap(a, b);
    return {a, b};
  }
  bool valid() const
  {
    return first.valid() && second.valid() && first.line.net != second.line.net && first.line.layer == second.line.layer
           && first.rect().overlaps(second.rect());
  }
  auto key() const { return std::tie(first, second); }
  bool operator<(const DRLazyConstraint& b) const { return key() < b.key(); }
};

inline std::optional<DRLazyConstraint> makeDRLazyShortConstraint(const DRLazyWire& a, const DRLazyWire& b)
{
  if (a.line.net == b.line.net || a.line.layer != b.line.layer || !a.rect().overlaps(b.rect())) return std::nullopt;
  const auto ar = a.rect(), br = b.rect();
  const int64_t lx = std::max(ar.lx, br.lx), ux = std::min(ar.ux, br.ux);
  const int64_t ly = std::max(ar.ly, br.ly), uy = std::min(ar.uy, br.uy);
  const int64_t x = lx + (ux - lx) / 2, y = ly + (uy - ly) / 2;
  auto witness = [&](const DRLazyWire& w) {
    int64_t pos = std::clamp(w.line.vertical ? y : x, int64_t(w.low), int64_t(w.high) - 1);
    return DRLazyPrimitive{w.line, static_cast<int32_t>(pos), w.half_width};
  };
  auto key = DRLazyConstraint::canonical(witness(a), witness(b));
  // Explicitly verify the smaller witnesses, not just the original rectangles.
  if (!key.valid()) return std::nullopt;
  return key;
}

class DRLazyOccupancy
{
 public:
  explicit DRLazyOccupancy(const std::set<DRLazyPrimitive>& wanted) : _wanted(wanted)
  {
    for (const auto& p : wanted) _lines[p.line].push_back(p);
  }
  void add(const DRLazyWire& wire)
  {
    auto line = _lines.find(wire.line);
    if (line == _lines.end()) return;
    auto it = std::lower_bound(line->second.begin(), line->second.end(), wire.low,
                               [](const DRLazyPrimitive& p, int32_t offset) { return p.offset < offset; });
    for (; it != line->second.end() && it->offset < wire.high; ++it) {
      if (it->coveredBy(wire)) _occupied.insert(*it);
    }
  }
  bool contains(const DRLazyPrimitive& p) const { return _occupied.count(p) != 0; }
  bool needsNet(int32_t net) const
  {
    auto it = _lines.lower_bound(DRLazyLine{net, -1, false, std::numeric_limits<int32_t>::min()});
    return it != _lines.end() && it->first.net == net;
  }
 private:
  std::set<DRLazyPrimitive> _wanted;
  std::map<DRLazyLine, std::vector<DRLazyPrimitive>> _lines;
  std::set<DRLazyPrimitive> _occupied;
};

struct DRLazyConstraintState
{
  double price = 0;
  int32_t first_seen = 0, last_seen = 0, observations = 0, updates = 0;
  int32_t first_used = 0, second_used = 0, residual = 0;
};

struct DRLazyUpdateStats
{
  size_t violated = 0, tight = 0, slack = 0, raised = 0, lowered = 0, priced = 0;
  double price_mass = 0;
};

enum class DRLazyObserve { kAdded, kExisting, kLimit, kInvalid };

class DRLazyConstraints
{
 public:
  void clear()
  {
    _states.clear();
    _prices.clear();
    _last_update = 0;
  }
  DRLazyObserve observe(const DRLazyConstraint& input, int32_t iteration, size_t limit)
  {
    if (!input.valid() || iteration <= 0) return DRLazyObserve::kInvalid;
    const auto key = DRLazyConstraint::canonical(input.first, input.second);
    auto it = _states.find(key);
    bool inserted = it == _states.end();
    if (inserted) {
      if (_states.size() >= limit) return DRLazyObserve::kLimit;
      it = _states.emplace(key, DRLazyConstraintState{}).first;
      it->second.first_seen = iteration;
    }
    auto& state = it->second;
    if (state.last_seen != iteration) {
      state.last_seen = iteration;
      ++state.observations;
    }
    return inserted ? DRLazyObserve::kAdded : DRLazyObserve::kExisting;
  }
  std::set<DRLazyPrimitive> primitives() const
  {
    std::set<DRLazyPrimitive> result;
    for (const auto& [key, state] : _states) {
      result.insert(key.first);
      result.insert(key.second);
    }
    return result;
  }
  DRLazyUpdateStats update(const DRLazyOccupancy& occupancy, double step, double cap, int32_t iteration)
  {
    if (!std::isfinite(step) || !std::isfinite(cap) || step <= 0 || cap <= 0 || iteration <= _last_update) {
      throw std::invalid_argument("lazy constraint update requires positive finite step/cap and increasing iteration");
    }
    DRLazyUpdateStats stats;
    for (auto& [key, state] : _states) {
      state.first_used = occupancy.contains(key.first);
      state.second_used = occupancy.contains(key.second);
      state.residual = state.first_used + state.second_used - 1;
      const double old = state.price;
      // One signed update per global snapshot, not per marker or A* visit.
      state.price = std::clamp(old + step * state.residual, 0.0, cap);
      ++state.updates;
      stats.violated += state.residual > 0;
      stats.tight += state.residual == 0;
      stats.slack += state.residual < 0;
      stats.raised += state.price > old;
      stats.lowered += state.price < old;
      stats.priced += state.price > 0;
      stats.price_mass += state.price;
    }
    _last_update = iteration;
    rebuildPrices();
    return stats;
  }
  double cost(int32_t net, int32_t layer, int32_t x1, int32_t y1, int32_t x2, int32_t y2) const
  {
    if (_prices.empty() || (x1 != x2 && y1 != y2) || (x1 == x2 && y1 == y2)) return 0;
    const bool vertical = x1 == x2;
    auto it = _prices.find(DRLazyLine{net, layer, vertical, vertical ? x1 : y1});
    if (it == _prices.end()) return 0;
    int32_t a = vertical ? y1 : x1, b = vertical ? y2 : x2;
    if (b < a) std::swap(a, b);
    const auto& index = it->second;
    size_t lo = std::lower_bound(index.offsets.begin(), index.offsets.end(), a) - index.offsets.begin();
    size_t hi = std::lower_bound(index.offsets.begin(), index.offsets.end(), b) - index.offsets.begin();
    return std::max(0.0, index.prefix[hi] - index.prefix[lo]);
  }
  const std::map<DRLazyConstraint, DRLazyConstraintState>& states() const { return _states; }
  bool hasPrices() const { return !_prices.empty(); }
 private:
  struct PriceIndex { std::vector<int32_t> offsets; std::vector<double> prefix; };
  std::map<DRLazyConstraint, DRLazyConstraintState> _states;
  std::map<DRLazyLine, PriceIndex> _prices;
  int32_t _last_update = 0;
  void rebuildPrices()
  {
    std::map<DRLazyLine, std::map<int32_t, double>> prices;
    for (const auto& [key, state] : _states) {
      if (state.price <= 0) continue;
      prices[key.first.line][key.first.offset] += state.price;
      prices[key.second.line][key.second.offset] += state.price;
    }
    _prices.clear();
    for (const auto& [line, values] : prices) {
      auto& index = _prices[line];
      index.prefix.push_back(0);
      for (const auto& [offset, price] : values) {
        index.offsets.push_back(offset);
        index.prefix.push_back(index.prefix.back() + price);
      }
    }
  }
};

}  // namespace irt
