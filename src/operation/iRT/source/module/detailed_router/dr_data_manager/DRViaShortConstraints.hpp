// SPDX-License-Identifier: MulanPSL-2.0
#pragma once

#include "DRLazyConstraints.hpp"
#include <array>
#include <variant>

namespace irt {

// Match iDRC MetalShort.cpp: boundary contact is a short too. A marker is
// only a discovery hint (RouteHybrid also replicates it on adjacent layers).
inline bool drClosedContact(const DRLazyRect& a, const DRLazyRect& b)
{
  return std::max(a.lx, b.lx) <= std::min(a.ux, b.ux) && std::max(a.ly, b.ly) <= std::min(a.uy, b.uy);
}
inline auto drRectKey(const DRLazyRect& r) { return std::make_tuple(r.lx, r.ly, r.ux, r.uy); }

struct DRViaKey
{
  int32_t net = -1, lower = -1, x = 0, y = 0;
  auto key() const { return std::tie(net, lower, x, y); }
  bool operator<(const DRViaKey& b) const { return key() < b.key(); }
  bool operator==(const DRViaKey& b) const { return key() == b.key(); }
};

// One adjacent-layer via decision, not an independent variable per enclosure.
// Both actual default-master enclosures are part of identity. This prevents
// charging the same via pair twice merely because both layers have markers.
struct DRViaGeometry
{
  DRViaKey site;
  DRLazyRect below, above;
  auto key() const { return std::make_tuple(site, drRectKey(below), drRectKey(above)); }
  bool operator<(const DRViaGeometry& b) const { return key() < b.key(); }
  bool operator==(const DRViaGeometry& b) const { return key() == b.key(); }
  bool valid() const
  {
    return site.net >= 0 && site.lower >= 0 && site.lower < std::numeric_limits<int32_t>::max()
           && below.lx < below.ux && below.ly < below.uy && above.lx < above.ux && above.ly < above.uy;
  }
  std::optional<DRLazyRect> at(int32_t layer) const
  {
    if (layer == site.lower) return below;
    if (layer == int64_t(site.lower) + 1) return above;
    return std::nullopt;
  }
};

struct DRShortMember
{
  std::variant<DRLazyPrimitive, DRViaGeometry> geometry;
  bool isVia() const { return std::holds_alternative<DRViaGeometry>(geometry); }
  int32_t net() const { return isVia() ? via().site.net : wire().line.net; }
  const DRLazyPrimitive& wire() const { return std::get<DRLazyPrimitive>(geometry); }
  const DRViaGeometry& via() const { return std::get<DRViaGeometry>(geometry); }
  bool valid() const { return isVia() ? via().valid() : wire().valid(); }
  std::optional<DRLazyRect> at(int32_t layer) const
  {
    if (isVia()) return via().at(layer);
    return wire().line.layer == layer ? std::optional<DRLazyRect>(wire().rect()) : std::nullopt;
  }
  bool operator<(const DRShortMember& b) const { return geometry < b.geometry; }
  bool operator==(const DRShortMember& b) const { return geometry == b.geometry; }
};

struct DRViaShortConstraint
{
  DRShortMember first, second;
  static DRViaShortConstraint canonical(DRShortMember a, DRShortMember b)
  {
    if (b < a) std::swap(a, b);
    return {a, b};
  }
  bool valid() const
  {
    if (!first.valid() || !second.valid() || first.net() == second.net() || (!first.isVia() && !second.isVia())) return false;
    const auto& v = first.isVia() ? first.via() : second.via();
    for (int32_t layer : {v.site.lower, v.site.lower + 1}) {
      auto a = first.at(layer), b = second.at(layer);
      if (a && b && drClosedContact(*a, *b)) return true;
    }
    return false;
  }
  auto key() const { return std::tie(first, second); }
  bool operator<(const DRViaShortConstraint& b) const { return key() < b.key(); }
};

// Full current objects used only during discovery. Wire geometry is reduced
// to a unit-DBU witness contained by the actual segment before being retained.
using DRShortObject = std::variant<DRLazyWire, DRViaGeometry>;
inline int32_t drObjectNet(const DRShortObject& o)
{
  return std::holds_alternative<DRLazyWire>(o) ? std::get<DRLazyWire>(o).line.net : std::get<DRViaGeometry>(o).site.net;
}
inline std::optional<DRLazyRect> drObjectAt(const DRShortObject& o, int32_t layer)
{
  if (const auto* w = std::get_if<DRLazyWire>(&o)) {
    return w->line.layer == layer ? std::optional<DRLazyRect>(w->rect()) : std::nullopt;
  }
  return std::get<DRViaGeometry>(o).at(layer);
}
inline std::optional<DRViaShortConstraint> makeDRViaShortConstraint(const DRShortObject& a, const DRShortObject& b,
                                                                  int32_t layer, const DRLazyRect& marker)
{
  auto valid_object = [](const DRShortObject& o) {
    if (const auto* w = std::get_if<DRLazyWire>(&o)) return w->line.net >= 0 && w->line.layer >= 0 && w->half_width > 0 && w->low < w->high;
    return std::get<DRViaGeometry>(o).valid();
  };
  if (!valid_object(a) || !valid_object(b)) return std::nullopt;
  if (drObjectNet(a) == drObjectNet(b) || (a.index() == 0 && b.index() == 0)) return std::nullopt;
  const auto ar = drObjectAt(a, layer), br = drObjectAt(b, layer);
  if (!ar || !br || !drClosedContact(*ar, *br)) return std::nullopt;
  DRLazyRect contact{std::max(ar->lx, br->lx), std::max(ar->ly, br->ly), std::min(ar->ux, br->ux), std::min(ar->uy, br->uy)};
  if (!drClosedContact(contact, marker)) return std::nullopt;
  const int64_t x = contact.lx + (contact.ux - contact.lx) / 2;
  const int64_t y = contact.ly + (contact.uy - contact.ly) / 2;
  auto member = [&](const DRShortObject& o) -> DRShortMember {
    if (const auto* w = std::get_if<DRLazyWire>(&o)) {
      const auto offset = std::clamp(w->line.vertical ? y : x, int64_t(w->low), int64_t(w->high) - 1);
      return {DRLazyPrimitive{w->line, static_cast<int32_t>(offset), w->half_width}};
    }
    return {std::get<DRViaGeometry>(o)};
  };
  auto c = DRViaShortConstraint::canonical(member(a), member(b));
  return c.valid() ? std::optional<DRViaShortConstraint>(c) : std::nullopt;
}

class DRViaShortOccupancy
{
 public:
  explicit DRViaShortOccupancy(const std::set<DRShortMember>& wanted) : _wires(wireMembers(wanted))
  {
    for (const auto& m : wanted) if (m.isVia()) _wanted_vias.insert(m.via());
  }
  void add(const DRLazyWire& w) { _wires.add(w); }
  void add(const DRViaGeometry& v) { if (_wanted_vias.count(v)) _occupied_vias.insert(v); }
  bool contains(const DRShortMember& m) const { return m.isVia() ? _occupied_vias.count(m.via()) != 0 : _wires.contains(m.wire()); }
 private:
  static std::set<DRLazyPrimitive> wireMembers(const std::set<DRShortMember>& wanted)
  {
    std::set<DRLazyPrimitive> result;
    for (const auto& m : wanted) if (!m.isVia()) result.insert(m.wire());
    return result;
  }
  DRLazyOccupancy _wires;
  std::set<DRViaGeometry> _wanted_vias, _occupied_vias;
};

class DRViaShortConstraints
{
 public:
  void clear() { _states.clear(); _wire_prices.clear(); _via_prices.clear(); _last_update = 0; }
  DRLazyObserve observe(const DRViaShortConstraint& input, int32_t iteration, size_t limit)
  {
    if (!input.valid() || iteration <= 0) return DRLazyObserve::kInvalid;
    const auto key = DRViaShortConstraint::canonical(input.first, input.second);
    auto it = _states.find(key);
    bool inserted = it == _states.end();
    if (inserted) {
      if (_states.size() >= limit) return DRLazyObserve::kLimit;
      it = _states.emplace(key, DRLazyConstraintState{}).first;
      it->second.first_seen = iteration;
    }
    auto& state = it->second;
    if (state.last_seen != iteration) { state.last_seen = iteration; ++state.observations; }
    return inserted ? DRLazyObserve::kAdded : DRLazyObserve::kExisting;
  }
  std::set<DRShortMember> members() const
  {
    std::set<DRShortMember> result;
    for (const auto& [key, state] : _states) { result.insert(key.first); result.insert(key.second); }
    return result;
  }
  DRLazyUpdateStats update(const DRViaShortOccupancy& occupancy, double step, double cap, int32_t iteration)
  {
    if (!std::isfinite(step) || !std::isfinite(cap) || step <= 0 || cap <= 0 || iteration <= _last_update)
      throw std::invalid_argument("via constraint update requires finite positive parameters and increasing iteration");
    DRLazyUpdateStats stats;
    for (auto& [key, state] : _states) {
      state.first_used = occupancy.contains(key.first); state.second_used = occupancy.contains(key.second);
      state.residual = state.first_used + state.second_used - 1;
      const double old = state.price;
      state.price = std::clamp(old + step * state.residual, 0.0, cap);
      ++state.updates;
      stats.violated += state.residual > 0; stats.tight += state.residual == 0; stats.slack += state.residual < 0;
      stats.raised += state.price > old; stats.lowered += state.price < old;
      stats.priced += state.price > 0; stats.price_mass += state.price;
    }
    _last_update = iteration;
    rebuildPrices();
    return stats;
  }
  // The router always uses layer_via_master_list[lower].front() throughout
  // this call. If selectable via masters are introduced, this API must also
  // receive the chosen master: a coordinate-only query would no longer suffice.
  double cost(int32_t net, int32_t l1, int32_t x1, int32_t y1, int32_t l2, int32_t x2, int32_t y2) const
  {
    if (l1 != l2) {
      if (x1 != x2 || y1 != y2) return 0;
      double price = 0;
      for (int32_t l = std::min(l1, l2); l < std::max(l1, l2); ++l) {
        auto it = _via_prices.find({net, l, x1, y1});
        if (it != _via_prices.end()) price += it->second;
      }
      return price;
    }
    if ((x1 != x2 && y1 != y2) || (x1 == x2 && y1 == y2)) return 0;
    bool vertical = x1 == x2;
    auto it = _wire_prices.find({net, l1, vertical, vertical ? x1 : y1});
    if (it == _wire_prices.end()) return 0;
    int32_t lo = vertical ? y1 : x1, hi = vertical ? y2 : x2;
    if (hi < lo) std::swap(lo, hi);
    const auto& idx = it->second;
    const auto a = std::lower_bound(idx.offsets.begin(), idx.offsets.end(), lo) - idx.offsets.begin();
    const auto b = std::lower_bound(idx.offsets.begin(), idx.offsets.end(), hi) - idx.offsets.begin();
    return std::max(0.0, idx.prefix[b] - idx.prefix[a]);
  }
  const std::map<DRViaShortConstraint, DRLazyConstraintState>& states() const { return _states; }
 private:
  struct Index { std::vector<int32_t> offsets; std::vector<double> prefix; };
  std::map<DRViaShortConstraint, DRLazyConstraintState> _states;
  std::map<DRLazyLine, Index> _wire_prices;
  std::map<DRViaKey, double> _via_prices;
  int32_t _last_update = 0;
  void rebuildPrices()
  {
    _wire_prices.clear(); _via_prices.clear();
    std::map<DRLazyLine, std::map<int32_t, double>> wires;
    for (const auto& [key, state] : _states) {
      if (state.price <= 0) continue;
      for (const auto* m : {&key.first, &key.second}) {
        if (m->isVia()) _via_prices[m->via().site] += state.price;
        else wires[m->wire().line][m->wire().offset] += state.price;
      }
    }
    for (const auto& [line, values] : wires) {
      auto& idx = _wire_prices[line]; idx.prefix.push_back(0);
      for (const auto& [offset, price] : values) { idx.offsets.push_back(offset); idx.prefix.push_back(idx.prefix.back() + price); }
    }
  }
};
}  // namespace irt
