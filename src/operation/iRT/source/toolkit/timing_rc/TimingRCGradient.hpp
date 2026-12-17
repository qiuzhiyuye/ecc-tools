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

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace irt::timing_rc {

// Configuration for Gradient-Guided RC Weighting + Switching-Power Co-Optimization.
// Includes:
//   - Scheme S1: dual-temperature anti-vanishing LSE inter-net adjoint
//   - Scheme S2: coupled NLDM delay+slew 2D Jacobian reverse-mode adjoint
//   - Scheme S3: zero-extra-STA online Elmore RC-tree sensitivity refresh with proximal EMA
//   - Scheme D: DRC-safe dual-bounded full-flow DetailedRouter gradient preservation
struct TimingRCConfig
{
  // Inter-net objective weights: Phi = alpha * WNS_soft + (beta_scale / N_ep) * TNS
  double alpha = 10.0;
  double beta_scale = 100.0;
  double tau_ns = 0.020;  // fine log-sum-exp smoothing temperature (ns)

  // Multi-scale anti-vanishing inter-net adjoint parameters (Scheme S1).
  double tau_gate_ns = 0.0;
  double tau_broad_ns = 0.150;
  double broad_weight = 0.0;

  // Global timing-to-routing-cost scale gamma (routing cost units per ps).
  // Strictly gamma == 0.0 disables timing cost perturbation (exact zero-ablation invariant).
  double gamma = 3000.0;

  // Switching-power capacitance scale (routing cost units per W).
  double power_weight = 0.0;

  // true = negative-slack endpoints only; false = all finite constrained endpoints.
  bool negative_only_endpoints = true;

  // true = normalized Eq. (27) wire cost when gamma > 0; false = additive RC penalty.
  bool eq27_wire_cost = true;

  // Stage enables.
  bool apply_la = true;
  bool apply_sr = true;
  bool sr_priority = false;

  // Coupled NLDM delay+slew reverse-mode adjoint (Scheme S2) & proximal EMA refresh (Scheme S3).
  bool enable_slew_adjoint = false;
  double cell_slew_scale = 0.0;
  double ema_mu = 1.0;
  bool sr_refresh = false;

  // Full-flow DetailedRouter gradient preservation (Scheme D).
  bool apply_dr = false;
  double dr_gamma_scale = 5.0;
  bool dr_eq27_wire_cost = false;
  bool dr_priority = false;
  bool dr_refresh = false;
  double dr_step_cap = 0.0;
  double dr_anneal = 1.0;
};

// ------------------------- NLDM 2D Bilinear Lookup Helper -------------------------

// Evaluates a 1D or 2D NLDM LUT (axes[0] = input slew, axes[1] = output load) using
// bilinear interpolation with linear boundary extrapolation. Returns NaN on empty/malformed table.
double evalNLDMTable2D(const std::vector<std::vector<double>>& axes, const std::vector<double>& values,
                       double slew_val, double cap_val);

// ------------------------- Level 1: Inter-Net Timing DAG -------------------------

enum class VertexEdgeKind : uint8_t
{
  kNone = 0,
  kNet = 1,
  kCell = 2,
  kLatchTransparent = 3,
};

struct TimingVertexInput
{
  int32_t id = -1;
  double slack_ns = 0.0;  // +inf for unconstrained
  double base_at_ns = std::numeric_limits<double>::quiet_NaN();
  double base_rat_ns = std::numeric_limits<double>::infinity();
  bool is_end = false;
  bool is_clock = false;
  bool is_const = false;
  int32_t net_idx = -1;  // iRT net index (-1 if unmapped)
  int32_t pin_idx = -1;  // iRT pin index (-1 if unmapped)
  bool is_driver = false;
  VertexEdgeKind incoming_kind = VertexEdgeKind::kNone;
  std::vector<int32_t> parents;
  // Effective baseline arc delays aligned with `parents` (ns), clamped so zero-wire-RC is an exact identity.
  std::vector<double> parent_base_delay_ns;
  // Optional coupled NLDM cell-arc Jacobians aligned with `parents` (Scheme S2):
  //   parent_eta_s[k]   = d(delay_cell) / d(slew_in)  >= 0 (dimensionless)
  //   parent_gamma_s[k] = d(slew_out)   / d(slew_in)  in [0, 1] (dimensionless)
  std::vector<double> parent_eta_s;
  std::vector<double> parent_gamma_s;
};

struct TimingGraphInput
{
  std::vector<TimingVertexInput> vertices;
};

struct InterNetGradientResult
{
  std::vector<double> wns_grad;
  std::vector<double> tns_grad;
  std::vector<double> wns_slew_grad;
  std::vector<double> tns_slew_grad;

  // Per-net, per-pin combined arc gradient: alpha * wns_grad + beta * tns_grad.
  std::map<int32_t, std::map<int32_t, double>> net_pin_weight;

  // Per-net driver combined slew adjoint: alpha * wns_slew_grad[drv] + beta * tns_slew_grad[drv].
  std::map<int32_t, double> net_slew_weight;

  size_t total_vertices = 0;
  size_t finite_endpoints = 0;
  size_t negative_endpoints = 0;
  size_t wns_seed_endpoints = 0;
  size_t skipped_cycle_vertices = 0;
  size_t nonzero_nets = 0;
  size_t nonzero_pins = 0;
  size_t slew_nonzero_nets = 0;
  double alpha = 0.0;
  double beta = 0.0;
  double worst_slack_ns = 0.0;
  double wns_ns = 0.0;
  double tns_ns = 0.0;
  double wns_boundary_mass = 0.0;
  double tns_boundary_mass = 0.0;
  bool valid = false;
  std::string message;
};

InterNetGradientResult computeInterNetGradients(const TimingGraphInput& graph, const TimingRCConfig& cfg);

// ------------------------- Level 2: Intra-Net Elmore RC Tree -------------------------

struct Sens
{
  double r = 0.0;  // dL / dR_e (pF * weight)
  double c = 0.0;  // dL / dC_e (ohm * weight)
};

struct RCTreeEdge
{
  int32_t a = -1;
  int32_t b = -1;
  double r_ohm = 0.0;
  double c_pf = 0.0;
};

struct RCTreeResult
{
  std::vector<Sens> incoming;
  std::vector<double> down_cap_pf;
  std::vector<double> down_weight;
  std::vector<double> prefix_ohm_w;
  std::vector<int32_t> parent;

  double driver_gr = 0.0;
  double driver_gc = 0.0;
};

RCTreeResult computeTreeGradients(int32_t node_count, const std::vector<RCTreeEdge>& edges, int32_t root,
                                  const std::vector<double>& pin_caps_pf, const std::vector<double>& sink_weights,
                                  double driver_rd_ohm = 0.0, double power_gc_per_pf = 0.0,
                                  double extra_root_gc_ohm = 0.0);

// ------------------------- Level 3: GR & DR RC Cost Evaluators -------------------------

std::pair<double, double> computeAverageLayerRC(const std::vector<std::pair<double, double>>& layer_rc,
                                                int32_t bottom_layer_idx, int32_t top_layer_idx);

double computePowerGC(double w_p_w_per_pf, double power_weight, double gamma);

double computeLayerAssignerTimingCost(double length_um, double r_layer_ohm_per_um, double c_layer_pf_per_um,
                                      double g_r, double g_c, double gamma, double power_gc_direct_cost_per_pf = 0.0);

double computeSpaceRouterWireCost(double base_wire_cost, double length_um, double r_layer_ohm_per_um,
                                  double c_layer_pf_per_um, double r0_ohm_per_um, double c0_pf_per_um,
                                  double g_r_net, double g_c_net, double gamma, bool eq27_mode,
                                  double power_gc_direct_cost_per_pf = 0.0,
                                  bool gradient_gated_eq27 = false);

double computeSpaceRouterMinLayerFactor(const std::vector<std::pair<double, double>>& layer_rc,
                                        int32_t bottom_layer_idx, int32_t top_layer_idx,
                                        double r0_ohm_per_um, double c0_pf_per_um, bool eq27_mode);

// ------------------------- STA-Free S3 Surrogate Timing Propagation -------------------------

struct SurrogateNetMeta
{
  int32_t driver_pin_idx = -1;
  double driver_rd_ohm = 0.0;
  double driver_kappa_s_ohm = 0.0;
  std::vector<std::pair<int32_t, double>> pin_caps_pf;  // (pin_idx, cap_pf)
};

struct SurrogateTimingData
{
  TimingGraphInput base_graph;
  std::vector<int32_t> topo_order;
  std::unordered_map<int32_t, SurrogateNetMeta> net_meta;
};

struct NetRoutedElmore
{
  double total_wire_cap_pf = 0.0;
  std::vector<std::pair<int32_t, double>> sink_elmore_ns;  // (pin_idx, elmore_ns)
};

struct SurrogatePropagationResult
{
  TimingGraphInput updated_graph;
  size_t propagated_nets = 0;
  size_t finite_endpoints = 0;
  size_t negative_endpoints = 0;
  double worst_slack_ns = 0.0;
  double wns_ns = 0.0;
  double tns_ns = 0.0;
};

SurrogatePropagationResult propagateSurrogateGraphSlacks(const SurrogateTimingData& surrogate,
                                                         const std::unordered_map<int32_t, NetRoutedElmore>& net_elmore_map,
                                                         bool include_slew_coupling);

// ------------------------- Frozen Context Shared Across RT Stages -------------------------

struct NetTimingRCData
{
  int32_t net_idx = -1;
  int32_t driver_pin_idx = -1;
  double driver_rd_ohm = 0.0;
  double driver_kappa_s_ohm = 0.0;
  double slew_weight = 0.0;
  double extra_slew_gc_ohm = 0.0;
  double power_w_per_pf = 0.0;
  double power_gc = 0.0;
  double power_gc_direct = 0.0;
  std::map<int32_t, double> pin_cap_pf;
  std::map<int32_t, double> pin_weight;

  double sr_driver_gr = 0.0;
  double sr_driver_gc = 0.0;
  double total_weight = 0.0;
};

struct TimingRCContext
{
  TimingRCConfig config;
  std::vector<std::pair<double, double>> layer_rc;  // [layer_idx] -> {r_ohm_per_um, c_pf_per_um}
  double r0_ohm_per_um = 0.0;
  double c0_pf_per_um = 0.0;
  double r_min_ohm_per_um = 0.0;
  double c_min_pf_per_um = 0.0;
  double sr_min_layer_factor = 1.0;
  InterNetGradientResult inter_net_audit;
  std::map<int32_t, NetTimingRCData> net_data_map;
  std::shared_ptr<const SurrogateTimingData> surrogate;
  size_t power_nonzero_nets = 0;
  bool ready = false;
};

void blendTimingRCContext(const TimingRCContext& prev, TimingRCContext& curr, double mu);

}  // namespace irt::timing_rc
