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
#include "TimingRCGradient.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace irt::timing_rc {

namespace {

inline void requireNonNegativeFinite(double value, const char* message)
{
  if (!std::isfinite(value) || value < 0.0) {
    throw std::invalid_argument(message);
  }
}

inline double checkedFinite(double value)
{
  if (!std::isfinite(value)) {
    throw std::overflow_error("timing_rc: nonfinite arithmetic result");
  }
  return value;
}

std::pair<size_t, double> bracketAxis(const std::vector<double>& axis, double x)
{
  if (axis.size() <= 1) {
    return {0, 0.0};
  }
  if (x <= axis.front()) {
    const double dx = axis[1] - axis[0];
    const double t = (std::abs(dx) > 1e-18) ? ((x - axis[0]) / dx) : 0.0;
    return {0, std::clamp(t, -1.0, 1.0)};
  }
  if (x >= axis.back()) {
    const size_t i = axis.size() - 2;
    const double dx = axis[i + 1] - axis[i];
    const double t = (std::abs(dx) > 1e-18) ? ((x - axis[i]) / dx) : 1.0;
    return {i, std::clamp(t, 0.0, 2.0)};
  }
  auto it = std::upper_bound(axis.begin(), axis.end(), x);
  size_t hi = static_cast<size_t>(it - axis.begin());
  size_t lo = (hi > 0) ? (hi - 1) : 0;
  if (lo + 1 >= axis.size()) {
    lo = axis.size() - 2;
  }
  const double dx = axis[lo + 1] - axis[lo];
  const double t = (std::abs(dx) > 1e-18) ? ((x - axis[lo]) / dx) : 0.0;
  return {lo, t};
}

}  // namespace

double evalNLDMTable2D(const std::vector<std::vector<double>>& axes, const std::vector<double>& values,
                       double slew_val, double cap_val)
{
  if (values.empty()) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  if (axes.empty()) {
    return values.front();
  }
  if (axes.size() == 1) {
    const auto& a0 = axes[0];
    if (a0.empty() || values.size() < a0.size()) {
      return values.front();
    }
    if (a0.size() == 1) {
      return values.front();
    }
    auto [i, t] = bracketAxis(a0, slew_val);
    return values[i] + t * (values[i + 1] - values[i]);
  }
  const auto& a0 = axes[0];
  const auto& a1 = axes[1];
  if (a0.empty() && !a1.empty()) {
    if (values.size() < a1.size()) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    if (a1.size() == 1) {
      return values.front();
    }
    auto [j, u] = bracketAxis(a1, cap_val);
    return values[j] + u * (values[j + 1] - values[j]);
  }
  if (!a0.empty() && a1.empty()) {
    if (values.size() < a0.size()) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    if (a0.size() == 1) {
      return values.front();
    }
    auto [i, t] = bracketAxis(a0, slew_val);
    return values[i] + t * (values[i + 1] - values[i]);
  }
  const size_t rows = a0.size();
  const size_t cols = a1.size();
  if (rows == 0 || cols == 0 || values.size() < rows * cols) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  if (rows == 1 && cols == 1) {
    return values.front();
  }
  if (rows == 1) {
    auto [j, u] = bracketAxis(a1, cap_val);
    return values[j] + u * (values[j + 1] - values[j]);
  }
  if (cols == 1) {
    auto [i, t] = bracketAxis(a0, slew_val);
    return values[i] + t * (values[i + 1] - values[i]);
  }
  auto [i, t] = bracketAxis(a0, slew_val);
  auto [j, u] = bracketAxis(a1, cap_val);
  const double v00 = values[i * cols + j];
  const double v01 = values[i * cols + (j + 1)];
  const double v10 = values[(i + 1) * cols + j];
  const double v11 = values[(i + 1) * cols + (j + 1)];
  const double r0 = v00 + u * (v01 - v00);
  const double r1 = v10 + u * (v11 - v10);
  return r0 + t * (r1 - r0);
}

InterNetGradientResult computeInterNetGradients(const TimingGraphInput& graph, const TimingRCConfig& cfg)
{
  InterNetGradientResult res;
  res.total_vertices = graph.vertices.size();
  res.alpha = cfg.alpha;

  if (!std::isfinite(cfg.tau_ns) || cfg.tau_ns <= 0.0 || !std::isfinite(cfg.alpha) || cfg.alpha < 0.0
      || !std::isfinite(cfg.beta_scale) || cfg.beta_scale < 0.0
      || !std::isfinite(cfg.tau_gate_ns) || cfg.tau_gate_ns < 0.0
      || !std::isfinite(cfg.broad_weight) || cfg.broad_weight < 0.0 || cfg.broad_weight > 1.0
      || (cfg.broad_weight > 0.0 && (!std::isfinite(cfg.tau_broad_ns) || cfg.tau_broad_ns <= 0.0))) {
    res.message = "invalid timing_rc hyperparameters (tau_ns > 0, tau_gate_ns >= 0, broad_weight in [0,1], alpha/beta_scale >= 0)";
    return res;
  }
  const double gate_tau = (cfg.tau_gate_ns > 0.0) ? cfg.tau_gate_ns : cfg.tau_ns;

  const size_t n = graph.vertices.size();
  if (n == 0) {
    res.message = "empty timing graph";
    return res;
  }

  std::vector<std::vector<int32_t>> children(n);
  std::vector<uint32_t> indeg(n, 0);
  for (size_t v = 0; v < n; ++v) {
    const auto& parents = graph.vertices[v].parents;
    indeg[v] = static_cast<uint32_t>(parents.size());
    for (int32_t u : parents) {
      if (u < 0 || static_cast<size_t>(u) >= n) {
        res.message = "out-of-range parent vertex index";
        return res;
      }
      children[static_cast<size_t>(u)].push_back(static_cast<int32_t>(v));
    }
  }

  std::vector<int32_t> topo_order;
  topo_order.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    if (indeg[i] == 0) {
      topo_order.push_back(static_cast<int32_t>(i));
    }
  }
  for (size_t head = 0; head < topo_order.size(); ++head) {
    int32_t u = topo_order[head];
    for (int32_t v : children[static_cast<size_t>(u)]) {
      if (--indeg[static_cast<size_t>(v)] == 0) {
        topo_order.push_back(v);
      }
    }
  }
  res.skipped_cycle_vertices = n - topo_order.size();

  std::vector<size_t> finite_end_indices;
  std::vector<size_t> neg_end_indices;
  double worst_slack = std::numeric_limits<double>::infinity();
  double tns_sum = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const auto& v = graph.vertices[i];
    if (v.is_end && !v.is_clock && !v.is_const && std::isfinite(v.slack_ns)) {
      finite_end_indices.push_back(i);
      if (v.slack_ns < worst_slack) {
        worst_slack = v.slack_ns;
      }
      if (v.slack_ns < 0.0) {
        neg_end_indices.push_back(i);
        tns_sum += v.slack_ns;
      }
    }
  }

  res.finite_endpoints = finite_end_indices.size();
  res.negative_endpoints = neg_end_indices.size();
  if (finite_end_indices.empty()) {
    res.message = "no finite constrained timing endpoints";
    return res;
  }

  res.worst_slack_ns = worst_slack;
  res.wns_ns = std::min(0.0, worst_slack);
  res.tns_ns = tns_sum;
  res.beta = cfg.beta_scale / static_cast<double>(finite_end_indices.size());

  res.wns_grad.assign(n, 0.0);
  res.tns_grad.assign(n, 0.0);
  if (cfg.enable_slew_adjoint) {
    res.wns_slew_grad.assign(n, 0.0);
    res.tns_slew_grad.assign(n, 0.0);
  }

  const std::vector<size_t>& wns_pool = cfg.negative_only_endpoints ? neg_end_indices : finite_end_indices;
  res.wns_seed_endpoints = wns_pool.size();

  if (!wns_pool.empty()) {
    double peak = -std::numeric_limits<double>::infinity();
    for (size_t idx : wns_pool) {
      peak = std::max(peak, -graph.vertices[idx].slack_ns);
    }
    std::vector<double> exp_fine;
    exp_fine.reserve(wns_pool.size());
    double denom_fine = 0.0;
    for (size_t idx : wns_pool) {
      double e = std::exp((-graph.vertices[idx].slack_ns - peak) / cfg.tau_ns);
      exp_fine.push_back(e);
      denom_fine += e;
    }
    if (cfg.broad_weight > 0.0) {
      std::vector<double> exp_broad;
      exp_broad.reserve(wns_pool.size());
      double denom_broad = 0.0;
      for (size_t idx : wns_pool) {
        double e = std::exp((-graph.vertices[idx].slack_ns - peak) / cfg.tau_broad_ns);
        exp_broad.push_back(e);
        denom_broad += e;
      }
      if (denom_fine > 0.0 && std::isfinite(denom_fine) && denom_broad > 0.0 && std::isfinite(denom_broad)) {
        const double w_b = cfg.broad_weight;
        const double w_f = 1.0 - w_b;
        for (size_t k = 0; k < wns_pool.size(); ++k) {
          res.wns_grad[wns_pool[k]] = w_f * (exp_fine[k] / denom_fine) + w_b * (exp_broad[k] / denom_broad);
        }
      }
    } else if (denom_fine > 0.0 && std::isfinite(denom_fine)) {
      for (size_t k = 0; k < wns_pool.size(); ++k) {
        res.wns_grad[wns_pool[k]] = exp_fine[k] / denom_fine;
      }
    }
  }

  for (size_t idx : neg_end_indices) {
    res.tns_grad[idx] = 1.0;
  }

  const bool use_slew = cfg.enable_slew_adjoint;
  for (auto it = topo_order.rbegin(); it != topo_order.rend(); ++it) {
    const size_t v = static_cast<size_t>(*it);
    const auto& vert = graph.vertices[v];
    if (vert.parents.empty()) {
      continue;
    }
    const double wv = res.wns_grad[v];
    const double tv = res.tns_grad[v];
    const double wsv = use_slew ? res.wns_slew_grad[v] : 0.0;
    const double tsv = use_slew ? res.tns_slew_grad[v] : 0.0;
    if (wv == 0.0 && tv == 0.0 && wsv == 0.0 && tsv == 0.0) {
      continue;
    }
    if (vert.incoming_kind == VertexEdgeKind::kNet) {
      const size_t u = static_cast<size_t>(vert.parents[0]);
      res.wns_grad[u] += wv;
      res.tns_grad[u] += tv;
      if (use_slew) {
        res.wns_slew_grad[u] += wsv;
        res.tns_slew_grad[u] += tsv;
      }
    } else if (vert.incoming_kind == VertexEdgeKind::kLatchTransparent) {
      const size_t u = static_cast<size_t>(vert.parents[0]);
      res.wns_grad[u] += wv;
      res.tns_grad[u] += tv;
      if (use_slew) {
        const double eta = (!vert.parent_eta_s.empty() && std::isfinite(vert.parent_eta_s[0]) && vert.parent_eta_s[0] > 0.0)
                               ? vert.parent_eta_s[0]
                               : 0.0;
        const double gam = (!vert.parent_gamma_s.empty() && std::isfinite(vert.parent_gamma_s[0]) && vert.parent_gamma_s[0] >= 0.0)
                               ? std::min(1.0, vert.parent_gamma_s[0])
                               : 1.0;
        res.wns_slew_grad[u] += wv * eta + wsv * gam;
        res.tns_slew_grad[u] += tv * eta + tsv * gam;
      }
    } else if (vert.incoming_kind == VertexEdgeKind::kCell) {
      double peak = -std::numeric_limits<double>::infinity();
      size_t finite_cnt = 0;
      for (int32_t p_id : vert.parents) {
        double s = graph.vertices[static_cast<size_t>(p_id)].slack_ns;
        if (std::isfinite(s)) {
          peak = std::max(peak, -s);
          ++finite_cnt;
        }
      }
      if (finite_cnt == 0) {
        continue;
      }
      std::vector<double> terms(vert.parents.size(), 0.0);
      double denom = 0.0;
      for (size_t k = 0; k < vert.parents.size(); ++k) {
        double s = graph.vertices[static_cast<size_t>(vert.parents[k])].slack_ns;
        if (std::isfinite(s)) {
          double e = std::exp((-s - peak) / gate_tau);
          terms[k] = e;
          denom += e;
        }
      }
      if (denom > 0.0 && std::isfinite(denom)) {
        for (size_t k = 0; k < vert.parents.size(); ++k) {
          if (terms[k] > 0.0) {
            const size_t u = static_cast<size_t>(vert.parents[k]);
            const double frac = terms[k] / denom;
            res.wns_grad[u] += wv * frac;
            res.tns_grad[u] += tv * frac;
            if (use_slew) {
              const double eta = (k < vert.parent_eta_s.size() && std::isfinite(vert.parent_eta_s[k]) && vert.parent_eta_s[k] > 0.0)
                                     ? vert.parent_eta_s[k]
                                     : 0.0;
              const double gam
                  = (k < vert.parent_gamma_s.size() && std::isfinite(vert.parent_gamma_s[k]) && vert.parent_gamma_s[k] > 0.0)
                        ? std::min(1.0, vert.parent_gamma_s[k])
                        : 0.0;
              res.wns_slew_grad[u] += frac * (wv * eta + wsv * gam);
              res.tns_slew_grad[u] += frac * (tv * eta + tsv * gam);
            }
          }
        }
      }
    }
  }

  double bw = 0.0;
  double bt = 0.0;
  for (int32_t vid : topo_order) {
    const size_t i = static_cast<size_t>(vid);
    if (graph.vertices[i].parents.empty()) {
      bw += res.wns_grad[i];
      bt += res.tns_grad[i];
    }
  }
  res.wns_boundary_mass = bw;
  res.tns_boundary_mass = bt;

  for (size_t i = 0; i < n; ++i) {
    const auto& v = graph.vertices[i];
    if (v.net_idx < 0 || v.is_clock) {
      continue;
    }
    if (v.is_driver) {
      if (use_slew) {
        const double combined_slew = cfg.alpha * res.wns_slew_grad[i] + res.beta * res.tns_slew_grad[i];
        if (combined_slew > 0.0 && std::isfinite(combined_slew)) {
          res.net_slew_weight[v.net_idx] += combined_slew;
        }
      }
      continue;
    }
    if (v.pin_idx < 0) {
      continue;
    }
    const double combined = cfg.alpha * res.wns_grad[i] + res.beta * res.tns_grad[i];
    if (combined > 0.0 && std::isfinite(combined)) {
      res.net_pin_weight[v.net_idx][v.pin_idx] += combined;
    }
  }

  res.nonzero_nets = res.net_pin_weight.size();
  for (const auto& [net_idx, pin_map] : res.net_pin_weight) {
    res.nonzero_pins += pin_map.size();
  }
  res.slew_nonzero_nets = res.net_slew_weight.size();
  res.valid = true;
  res.message = "ok";
  return res;
}

RCTreeResult computeTreeGradients(int32_t node_count, const std::vector<RCTreeEdge>& edges, int32_t root,
                                  const std::vector<double>& pin_caps_pf, const std::vector<double>& sink_weights,
                                  double driver_rd_ohm, double power_gc_per_pf, double extra_root_gc_ohm)
{
  if (node_count <= 0 || root < 0 || root >= node_count) {
    throw std::invalid_argument("timing_rc: invalid node_count or driver root");
  }
  const size_t count = static_cast<size_t>(node_count);
  if (pin_caps_pf.size() != count || sink_weights.size() != count) {
    throw std::invalid_argument("timing_rc: pin cap/weight dimension mismatch");
  }
  if (edges.size() != count - 1) {
    throw std::invalid_argument("timing_rc: a tree must have node_count - 1 edges");
  }
  requireNonNegativeFinite(driver_rd_ohm, "timing_rc: invalid driver_rd_ohm");
  requireNonNegativeFinite(power_gc_per_pf, "timing_rc: invalid power_gc_per_pf");
  requireNonNegativeFinite(extra_root_gc_ohm, "timing_rc: invalid extra_root_gc_ohm");
  for (size_t v = 0; v < count; ++v) {
    requireNonNegativeFinite(pin_caps_pf[v], "timing_rc: invalid pin cap");
    requireNonNegativeFinite(sink_weights[v], "timing_rc: invalid sink weight");
  }

  using Adjacent = std::pair<int32_t, size_t>;
  std::vector<std::vector<Adjacent>> adjacency(count);
  for (size_t i = 0; i < edges.size(); ++i) {
    const auto& e = edges[i];
    if (e.a < 0 || e.a >= node_count || e.b < 0 || e.b >= node_count || e.a == e.b) {
      throw std::invalid_argument("timing_rc: invalid edge endpoint or self-loop");
    }
    requireNonNegativeFinite(e.r_ohm, "timing_rc: invalid edge R");
    requireNonNegativeFinite(e.c_pf, "timing_rc: invalid edge C");
    adjacency[static_cast<size_t>(e.a)].emplace_back(e.b, i);
    adjacency[static_cast<size_t>(e.b)].emplace_back(e.a, i);
  }

  RCTreeResult result;
  result.incoming.resize(count);
  result.down_cap_pf = pin_caps_pf;
  result.down_weight = sink_weights;
  result.prefix_ohm_w.assign(count, 0.0);
  result.parent.assign(count, -1);

  const size_t no_edge = edges.size();
  std::vector<size_t> incoming_edge(count, no_edge);
  std::vector<int32_t> order;
  order.reserve(count);
  order.push_back(root);
  for (size_t i = 0; i < order.size(); ++i) {
    const int32_t u = order[i];
    for (const auto& [v, edge_idx] : adjacency[static_cast<size_t>(u)]) {
      if (edge_idx == incoming_edge[static_cast<size_t>(u)]) {
        continue;
      }
      if (v == root || result.parent[static_cast<size_t>(v)] != -1) {
        throw std::invalid_argument("timing_rc: cycle or parallel edge in RC tree");
      }
      result.parent[static_cast<size_t>(v)] = u;
      incoming_edge[static_cast<size_t>(v)] = edge_idx;
      order.push_back(v);
    }
  }
  if (order.size() != count) {
    throw std::invalid_argument("timing_rc: disconnected RC tree");
  }

  for (size_t i = count; i-- > 1;) {
    const size_t v = static_cast<size_t>(order[i]);
    const size_t u = static_cast<size_t>(result.parent[v]);
    const auto& e = edges[incoming_edge[v]];
    result.down_cap_pf[u] = checkedFinite(result.down_cap_pf[u] + result.down_cap_pf[v] + e.c_pf);
    result.down_weight[u] = checkedFinite(result.down_weight[u] + result.down_weight[v]);
  }

  const double root_outside_w = std::max(0.0, result.down_weight[static_cast<size_t>(root)] - sink_weights[static_cast<size_t>(root)]);
  const double root_outside_c = std::max(0.0, result.down_cap_pf[static_cast<size_t>(root)] - pin_caps_pf[static_cast<size_t>(root)]);
  result.prefix_ohm_w[static_cast<size_t>(root)] = checkedFinite(driver_rd_ohm * root_outside_w + extra_root_gc_ohm);

  double sum_edge_r = 0.0;
  for (size_t i = 1; i < count; ++i) {
    const size_t v = static_cast<size_t>(order[i]);
    const size_t u = static_cast<size_t>(result.parent[v]);
    const auto& e = edges[incoming_edge[v]];
    sum_edge_r += e.r_ohm;
    const double dw = result.down_weight[v];
    result.incoming[v].r = checkedFinite(dw * (result.down_cap_pf[v] + 0.5 * e.c_pf));
    result.incoming[v].c = checkedFinite(result.prefix_ohm_w[u] + 0.5 * e.r_ohm * dw + power_gc_per_pf);
    result.prefix_ohm_w[v] = checkedFinite(result.prefix_ohm_w[u] + e.r_ohm * dw);
  }

  const double avg_r = edges.empty() ? 0.0 : (sum_edge_r / static_cast<double>(edges.size()));
  result.driver_gr = checkedFinite(root_outside_w * root_outside_c);
  result.driver_gc = checkedFinite(root_outside_w * (driver_rd_ohm + avg_r) + extra_root_gc_ohm + power_gc_per_pf);
  return result;
}

std::pair<double, double> computeAverageLayerRC(const std::vector<std::pair<double, double>>& layer_rc,
                                                int32_t bottom_layer_idx, int32_t top_layer_idx)
{
  if (layer_rc.empty()) {
    return {0.0, 0.0};
  }
  const int32_t lo = std::max<int32_t>(0, bottom_layer_idx);
  const int32_t hi = std::min<int32_t>(static_cast<int32_t>(layer_rc.size()) - 1, top_layer_idx);
  double sum_r = 0.0;
  double sum_c = 0.0;
  int32_t cnt = 0;
  for (int32_t l = lo; l <= hi; ++l) {
    const auto [r, c] = layer_rc[static_cast<size_t>(l)];
    if (std::isfinite(r) && std::isfinite(c) && r > 0.0 && c > 0.0) {
      sum_r += r;
      sum_c += c;
      ++cnt;
    }
  }
  if (cnt == 0) {
    return {0.0, 0.0};
  }
  return {sum_r / cnt, sum_c / cnt};
}

double computePowerGC(double w_p_w_per_pf, double power_weight, double gamma)
{
  if (!std::isfinite(w_p_w_per_pf) || w_p_w_per_pf <= 0.0 || !std::isfinite(power_weight) || power_weight <= 0.0
      || !std::isfinite(gamma) || gamma <= 0.0) {
    return 0.0;
  }
  double val = (power_weight / gamma) * w_p_w_per_pf;
  return std::isfinite(val) ? val : 0.0;
}

double computeLayerAssignerTimingCost(double length_um, double r_layer_ohm_per_um, double c_layer_pf_per_um,
                                      double g_r, double g_c, double gamma, double power_gc_direct_cost_per_pf)
{
  if (!std::isfinite(length_um) || length_um <= 0.0 || !std::isfinite(r_layer_ohm_per_um) || r_layer_ohm_per_um < 0.0
      || !std::isfinite(c_layer_pf_per_um) || c_layer_pf_per_um < 0.0) {
    return 0.0;
  }
  double cost = 0.0;
  if (std::isfinite(gamma) && gamma > 0.0) {
    const double gr = (std::isfinite(g_r) && g_r > 0.0) ? g_r : 0.0;
    const double gc = (std::isfinite(g_c) && g_c > 0.0) ? g_c : 0.0;
    cost += gamma * length_um * (gr * r_layer_ohm_per_um + gc * c_layer_pf_per_um);
  }
  if (std::isfinite(power_gc_direct_cost_per_pf) && power_gc_direct_cost_per_pf > 0.0) {
    cost += power_gc_direct_cost_per_pf * length_um * c_layer_pf_per_um;
  }
  return (std::isfinite(cost) && cost > 0.0) ? cost : 0.0;
}

double computeSpaceRouterWireCost(double base_wire_cost, double length_um, double r_layer_ohm_per_um,
                                  double c_layer_pf_per_um, double r0_ohm_per_um, double c0_pf_per_um,
                                  double g_r_net, double g_c_net, double gamma, bool eq27_mode,
                                  double power_gc_direct_cost_per_pf, bool gradient_gated_eq27)
{
  const bool timing_active = std::isfinite(gamma) && gamma > 0.0
                             && ((std::isfinite(g_r_net) && g_r_net > 0.0) || (std::isfinite(g_c_net) && g_c_net > 0.0));
  const bool power_active = std::isfinite(power_gc_direct_cost_per_pf) && power_gc_direct_cost_per_pf > 0.0;
  if (!timing_active && !power_active) {
    return base_wire_cost;
  }
  if (!std::isfinite(length_um) || length_um <= 0.0 || !std::isfinite(r_layer_ohm_per_um) || r_layer_ohm_per_um < 0.0
      || !std::isfinite(c_layer_pf_per_um) || c_layer_pf_per_um < 0.0) {
    return base_wire_cost;
  }

  const double gr = (std::isfinite(g_r_net) && g_r_net > 0.0) ? g_r_net : 0.0;
  const double gc = (std::isfinite(g_c_net) && g_c_net > 0.0) ? g_c_net : 0.0;
  const double timing_term = timing_active ? (gamma * length_um * (gr * r_layer_ohm_per_um + gc * c_layer_pf_per_um)) : 0.0;
  const double power_term = power_active ? (power_gc_direct_cost_per_pf * length_um * c_layer_pf_per_um) : 0.0;

  if (eq27_mode && std::isfinite(r0_ohm_per_um) && r0_ohm_per_um > 0.0 && std::isfinite(c0_pf_per_um) && c0_pf_per_um > 0.0) {
    const double num = (timing_active ? gamma * (gr * r_layer_ohm_per_um + gc * c_layer_pf_per_um) : 0.0)
                       + (power_active ? power_gc_direct_cost_per_pf * c_layer_pf_per_um : 0.0);
    const double den = (timing_active ? gamma * (gr * r0_ohm_per_um + gc * c0_pf_per_um) : 0.0)
                       + (power_active ? power_gc_direct_cost_per_pf * c0_pf_per_um : 0.0);
    const double rc_ratio = (den > 0.0 && std::isfinite(num / den)) ? (num / den) : 1.0;
    double rc_ratio_eff = rc_ratio;
    if (gradient_gated_eq27) {
      const double timing_r0 = den * length_um;
      const double denom_gate = timing_r0 + 0.005 * std::max(1e-6, base_wire_cost);
      const double gate = (std::isfinite(timing_r0) && timing_r0 > 0.0 && denom_gate > 0.0)
                              ? std::clamp(timing_r0 / denom_gate, 0.0, 1.0)
                              : 0.0;
      rc_ratio_eff = (1.0 - gate) * 1.0 + gate * rc_ratio;
    }
    const double total = base_wire_cost * rc_ratio_eff + timing_term + power_term;
    return (std::isfinite(total) && total >= 0.0) ? total : base_wire_cost;
  }

  const double total = base_wire_cost + timing_term + power_term;
  return (std::isfinite(total) && total >= 0.0) ? total : base_wire_cost;
}

double computeSpaceRouterMinLayerFactor(const std::vector<std::pair<double, double>>& layer_rc,
                                        int32_t bottom_layer_idx, int32_t top_layer_idx,
                                        double r0_ohm_per_um, double c0_pf_per_um, bool eq27_mode)
{
  if (!eq27_mode || layer_rc.empty() || !std::isfinite(r0_ohm_per_um) || r0_ohm_per_um <= 0.0
      || !std::isfinite(c0_pf_per_um) || c0_pf_per_um <= 0.0) {
    return 1.0;
  }
  const int32_t lo = std::max<int32_t>(0, bottom_layer_idx);
  const int32_t hi = std::min<int32_t>(static_cast<int32_t>(layer_rc.size()) - 1, top_layer_idx);
  double min_factor = 1.0;
  for (int32_t l = lo; l <= hi; ++l) {
    const auto [r, c] = layer_rc[static_cast<size_t>(l)];
    if (std::isfinite(r) && r > 0.0) {
      min_factor = std::min(min_factor, r / r0_ohm_per_um);
    }
    if (std::isfinite(c) && c > 0.0) {
      min_factor = std::min(min_factor, c / c0_pf_per_um);
    }
  }
  return std::clamp(min_factor, 1e-6, 1.0);
}

SurrogatePropagationResult propagateSurrogateGraphSlacks(const SurrogateTimingData& surrogate,
                                                         const std::unordered_map<int32_t, NetRoutedElmore>& net_elmore_map,
                                                         bool include_slew_coupling)
{
  SurrogatePropagationResult res;
  res.updated_graph = surrogate.base_graph;
  auto& verts = res.updated_graph.vertices;
  const size_t n = verts.size();
  if (n == 0 || surrogate.topo_order.empty()) {
    return res;
  }

  std::vector<double> at_new(n, std::numeric_limits<double>::quiet_NaN());
  std::vector<double> dslew_new(n, 0.0);
  std::vector<double> net_edge_extra_ns(n, 0.0);
  for (size_t i = 0; i < n; ++i) {
    at_new[i] = verts[i].base_at_ns;
  }

  // Forward topological propagation of routed Elmore + NLDM load/slew incremental delays.
  for (int32_t vid : surrogate.topo_order) {
    const size_t v = static_cast<size_t>(vid);
    const auto& vert = verts[v];
    if (vert.is_clock || vert.is_const || vert.parents.empty()) {
      continue;
    }

    if (vert.incoming_kind == VertexEdgeKind::kNet) {
      const size_t u = static_cast<size_t>(vert.parents[0]);
      double drv_delay_ns = 0.0;
      double drv_slew_ns = 0.0;
      double wire_elmore_ns = 0.0;
      if (vert.net_idx >= 0) {
        if (auto eit = net_elmore_map.find(vert.net_idx); eit != net_elmore_map.end()) {
          const auto& el = eit->second;
          if (auto mit = surrogate.net_meta.find(vert.net_idx); mit != surrogate.net_meta.end()) {
            const auto& meta = mit->second;
            if (el.total_wire_cap_pf > 0.0) {
              drv_delay_ns = std::clamp(meta.driver_rd_ohm * el.total_wire_cap_pf * 1e-3, 0.0, 2.5);
              if (include_slew_coupling && meta.driver_kappa_s_ohm > 0.0) {
                drv_slew_ns = std::clamp(meta.driver_kappa_s_ohm * el.total_wire_cap_pf * 1e-3, 0.0, 2.5);
              }
            }
          }
          for (const auto& [pid, ens] : el.sink_elmore_ns) {
            if (pid == vert.pin_idx) {
              wire_elmore_ns = std::clamp(ens, 0.0, 2.5);
              break;
            }
          }
        }
      }
      const double extra_ns = drv_delay_ns + wire_elmore_ns;
      net_edge_extra_ns[v] = extra_ns;
      const double d0 = (!vert.parent_base_delay_ns.empty() && std::isfinite(vert.parent_base_delay_ns[0]))
                            ? vert.parent_base_delay_ns[0]
                            : 0.0;
      if (std::isfinite(at_new[u])) {
        const double cand = at_new[u] + d0 + extra_ns;
        at_new[v] = std::isfinite(at_new[v]) ? std::max(at_new[v], cand) : cand;
      }
      const double wire_slew_ns = include_slew_coupling ? (1.5 * wire_elmore_ns) : 0.0;
      dslew_new[v] = std::clamp(dslew_new[u] + drv_slew_ns + wire_slew_ns, 0.0, 10.0);
    } else if (vert.incoming_kind == VertexEdgeKind::kLatchTransparent) {
      const size_t u = static_cast<size_t>(vert.parents[0]);
      const double d0 = (!vert.parent_base_delay_ns.empty() && std::isfinite(vert.parent_base_delay_ns[0]))
                            ? vert.parent_base_delay_ns[0]
                            : 0.0;
      const double eta = (include_slew_coupling && !vert.parent_eta_s.empty() && std::isfinite(vert.parent_eta_s[0]))
                             ? std::clamp(vert.parent_eta_s[0], 0.0, 2.0)
                             : 0.0;
      const double gam = (include_slew_coupling && !vert.parent_gamma_s.empty() && std::isfinite(vert.parent_gamma_s[0]))
                             ? std::clamp(vert.parent_gamma_s[0], 0.0, 1.0)
                             : 1.0;
      if (std::isfinite(at_new[u])) {
        const double cand = at_new[u] + d0 + eta * dslew_new[u];
        at_new[v] = std::isfinite(at_new[v]) ? std::max(at_new[v], cand) : cand;
      }
      dslew_new[v] = std::clamp(gam * dslew_new[u], 0.0, 10.0);
    } else if (vert.incoming_kind == VertexEdgeKind::kCell) {
      double best_at = at_new[v];
      double best_dslew = 0.0;
      for (size_t k = 0; k < vert.parents.size(); ++k) {
        const size_t u = static_cast<size_t>(vert.parents[k]);
        if (!std::isfinite(at_new[u])) {
          continue;
        }
        const double d0 = (k < vert.parent_base_delay_ns.size() && std::isfinite(vert.parent_base_delay_ns[k]))
                              ? vert.parent_base_delay_ns[k]
                              : 0.0;
        const double eta = (include_slew_coupling && k < vert.parent_eta_s.size() && std::isfinite(vert.parent_eta_s[k]))
                               ? std::clamp(vert.parent_eta_s[k], 0.0, 2.0)
                               : 0.0;
        const double gam = (include_slew_coupling && k < vert.parent_gamma_s.size() && std::isfinite(vert.parent_gamma_s[k]))
                               ? std::clamp(vert.parent_gamma_s[k], 0.0, 1.0)
                               : 0.0;
        const double cand = at_new[u] + d0 + eta * dslew_new[u];
        if (!std::isfinite(best_at) || cand > best_at) {
          best_at = cand;
          best_dslew = gam * dslew_new[u];
        }
      }
      at_new[v] = best_at;
      dslew_new[v] = std::clamp(best_dslew, 0.0, 10.0);
    }
  }

  // Backward topological propagation of required arrival times (RAT) so internal cell gates
  // also get exact post-route slacks for softmax path-switching in computeInterNetGradients().
  std::vector<double> rat_new(n, std::numeric_limits<double>::infinity());
  for (size_t i = 0; i < n; ++i) {
    if (verts[i].is_end && !verts[i].is_clock && !verts[i].is_const && std::isfinite(verts[i].base_rat_ns)) {
      rat_new[i] = verts[i].base_rat_ns;
    }
  }
  for (auto it = surrogate.topo_order.rbegin(); it != surrogate.topo_order.rend(); ++it) {
    const size_t v = static_cast<size_t>(*it);
    if (!std::isfinite(rat_new[v])) {
      continue;
    }
    const auto& vert = verts[v];
    if (vert.parents.empty()) {
      continue;
    }
    if (vert.incoming_kind == VertexEdgeKind::kNet) {
      const size_t u = static_cast<size_t>(vert.parents[0]);
      const double d0 = (!vert.parent_base_delay_ns.empty() && std::isfinite(vert.parent_base_delay_ns[0]))
                            ? vert.parent_base_delay_ns[0]
                            : 0.0;
      rat_new[u] = std::min(rat_new[u], rat_new[v] - (d0 + net_edge_extra_ns[v]));
    } else if (vert.incoming_kind == VertexEdgeKind::kLatchTransparent || vert.incoming_kind == VertexEdgeKind::kCell) {
      for (size_t k = 0; k < vert.parents.size(); ++k) {
        const size_t u = static_cast<size_t>(vert.parents[k]);
        const double d0 = (k < vert.parent_base_delay_ns.size() && std::isfinite(vert.parent_base_delay_ns[k]))
                              ? vert.parent_base_delay_ns[k]
                              : 0.0;
        const double eta = (include_slew_coupling && k < vert.parent_eta_s.size() && std::isfinite(vert.parent_eta_s[k]))
                               ? std::clamp(vert.parent_eta_s[k], 0.0, 2.0)
                               : 0.0;
        rat_new[u] = std::min(rat_new[u], rat_new[v] - (d0 + eta * dslew_new[u]));
      }
    }
  }

  double worst_slack = std::numeric_limits<double>::infinity();
  double tns_sum = 0.0;
  for (size_t i = 0; i < n; ++i) {
    if (std::isfinite(rat_new[i]) && std::isfinite(at_new[i])) {
      verts[i].slack_ns = rat_new[i] - at_new[i];
    }
    if (verts[i].is_end && !verts[i].is_clock && !verts[i].is_const && std::isfinite(verts[i].slack_ns)) {
      ++res.finite_endpoints;
      if (verts[i].slack_ns < worst_slack) {
        worst_slack = verts[i].slack_ns;
      }
      if (verts[i].slack_ns < 0.0) {
        ++res.negative_endpoints;
        tns_sum += verts[i].slack_ns;
      }
    }
  }
  res.propagated_nets = net_elmore_map.size();
  res.worst_slack_ns = std::isfinite(worst_slack) ? worst_slack : 0.0;
  res.wns_ns = std::min(0.0, res.worst_slack_ns);
  res.tns_ns = tns_sum;
  return res;
}

void blendTimingRCContext(const TimingRCContext& prev, TimingRCContext& curr, double mu)
{
  if (!prev.ready || !curr.ready || !std::isfinite(mu)) {
    return;
  }
  const double alpha = std::clamp(mu, 0.0, 1.0);
  if (alpha >= 1.0 - 1e-12) {
    return;
  }
  if (alpha <= 1e-12) {
    curr = prev;
    return;
  }
  const double keep = 1.0 - alpha;

  for (auto& [net_idx, c_nd] : curr.net_data_map) {
    auto p_it = prev.net_data_map.find(net_idx);
    if (p_it != prev.net_data_map.end()) {
      const NetTimingRCData& p_nd = p_it->second;
      std::map<int32_t, double> merged_pw;
      for (const auto& [pin_idx, pw] : p_nd.pin_weight) {
        merged_pw[pin_idx] += keep * pw;
      }
      for (const auto& [pin_idx, cw] : c_nd.pin_weight) {
        merged_pw[pin_idx] += alpha * cw;
      }
      c_nd.pin_weight = std::move(merged_pw);
      double total_w = 0.0;
      for (const auto& [_, w] : c_nd.pin_weight) {
        total_w += w;
      }
      c_nd.total_weight = total_w;
      c_nd.slew_weight = keep * p_nd.slew_weight + alpha * c_nd.slew_weight;
      c_nd.extra_slew_gc_ohm = keep * p_nd.extra_slew_gc_ohm + alpha * c_nd.extra_slew_gc_ohm;
      c_nd.sr_driver_gr = keep * p_nd.sr_driver_gr + alpha * c_nd.sr_driver_gr;
      c_nd.sr_driver_gc = keep * p_nd.sr_driver_gc + alpha * c_nd.sr_driver_gc;
      c_nd.power_gc = keep * p_nd.power_gc + alpha * c_nd.power_gc;
      c_nd.power_gc_direct = keep * p_nd.power_gc_direct + alpha * c_nd.power_gc_direct;
    } else {
      for (auto& [_, cw] : c_nd.pin_weight) {
        cw *= alpha;
      }
      c_nd.total_weight *= alpha;
      c_nd.slew_weight *= alpha;
      c_nd.extra_slew_gc_ohm *= alpha;
      c_nd.sr_driver_gr *= alpha;
      c_nd.sr_driver_gc *= alpha;
      c_nd.power_gc *= alpha;
      c_nd.power_gc_direct *= alpha;
    }
  }

  for (const auto& [net_idx, p_nd] : prev.net_data_map) {
    if (curr.net_data_map.find(net_idx) != curr.net_data_map.end()) {
      continue;
    }
    NetTimingRCData decayed = p_nd;
    for (auto& [_, w] : decayed.pin_weight) {
      w *= keep;
    }
    decayed.total_weight *= keep;
    decayed.slew_weight *= keep;
    decayed.extra_slew_gc_ohm *= keep;
    decayed.sr_driver_gr *= keep;
    decayed.sr_driver_gc *= keep;
    decayed.power_gc *= keep;
    decayed.power_gc_direct *= keep;
    if (decayed.total_weight > 1e-15 || decayed.sr_driver_gr > 1e-15 || decayed.sr_driver_gc > 1e-15
        || decayed.power_gc_direct > 1e-15 || decayed.extra_slew_gc_ohm > 1e-15) {
      curr.net_data_map.emplace(net_idx, std::move(decayed));
    }
  }
  curr.ready = !curr.net_data_map.empty() || (curr.config.sr_refresh && curr.surrogate != nullptr);
}

}  // namespace irt::timing_rc
