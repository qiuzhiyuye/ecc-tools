// ***************************************************************************************
// Copyright (c) 2023-2025 Peng Cheng Laboratory
// Copyright (c) 2023-2025 Institute of Computing Technology, Chinese Academy of Sciences
// Copyright (c) 2023-2025 Beijing Institute of Open Source Chip
//
// iEDA is licensed under Mulan PSL v2.
// You can use this software according to the terms and conditions of the Mulan PSL v2.
// You may obtain a copy of Mulan PSL v2 at:
// http://license.coscl.org.cn/MulanPSL2
//
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
// EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
// MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
//
// See the Mulan PSL v2 for more details.
// ***************************************************************************************
#pragma once

#include "RTHeader.hpp"

namespace irt {

class Config
{
 public:
  Config() = default;
  ~Config() = default;
  /////////////////////////////////////////////
  // **********        RT         ********** //
  std::string temp_directory_path;   // required
  int32_t thread_number;             // optional
  std::string bottom_routing_layer;  // optional
  std::string top_routing_layer;     // optional
  int32_t output_inter_result;       // optional
  std::string stop_after_stage;      // optional: "pa", "basegr", "gr", "ta", or "dr" (empty = full flow)
  int32_t enable_timing = 0;         // optional
  int32_t gr_only = 0;               // optional (maps to stop_after_stage = "gr")
  int32_t enable_power = 0;          // optional
  // Module 1: Timing-Driven GR (ISPD26 base + S1 dual-temp LSE + S2 NLDM slew Jacobian + S3 EMA refresh)
  std::string timing_rc_preset;
  int32_t enable_timing_rc_gr = 0;
  double timing_rc_gamma = 3000.0;
  double timing_rc_tau_ns = 0.020;
  double timing_rc_alpha = 10.0;
  double timing_rc_beta_scale = 100.0;
  double timing_rc_power_weight = 0.0;
  int32_t timing_rc_eq27 = 1;
  int32_t timing_rc_negative_only = 1;
  int32_t timing_rc_apply_la = 1;
  int32_t timing_rc_apply_sr = 1;
  int32_t timing_rc_sr_priority = 0;
  int32_t timing_rc_driver_rd = 1;
  double timing_rc_tau_gate_ns = 0.0;
  double timing_rc_tau_broad_ns = 0.150;
  double timing_rc_broad_weight = 0.0;
  int32_t timing_rc_slew_adjoint = 0;
  double timing_rc_cell_slew_scale = 0.0;
  double timing_rc_ema_mu = 1.0;
  int32_t timing_rc_sr_refresh = 0;
  // Module 2: DR Local Conflict Cost Feedback + Adaptive Routing-State Parameters + Auto Box Size
  int32_t enable_dr_final_opt = 0;
  int32_t enable_dr_auto_box_size = 0;
  int32_t dr_box_size = 0;
  int32_t dr_max_iters = 0;
  int32_t dr_skip_post_refine = 0;
  int32_t enable_dr_typed_feedback = 0;
  double dr_typed_route_step_ratio = 0.35;
  double dr_typed_route_cap_ratio = 2.0;
  double dr_typed_repair_step_ratio = 0.25;
  double dr_typed_repair_cap_ratio = 1.5;
  int32_t dr_typed_min_obs = 1;
  // Module 3: GR + DR Timing-Aware Fusion (Scheme D)
  int32_t timing_rc_apply_dr = 0;
  double timing_rc_dr_gamma_scale = 5.0;
  int32_t timing_rc_dr_eq27 = 0;
  int32_t timing_rc_dr_priority = 0;
  int32_t timing_rc_dr_refresh = 0;
  double timing_rc_dr_step_cap = 0.0;
  double timing_rc_dr_anneal = 1.0;
  /////////////////////////////////////////////
  // **********        RT         ********** //
  std::string log_file_path;         // building
  int32_t bottom_routing_layer_idx;  // building
  int32_t top_routing_layer_idx;     // building
  // **********    DataManager    ********** //
  std::string dm_temp_directory_path;  // building
  // **********     DRCEngine     ********** //
  std::string de_temp_directory_path;  // building
  // **********     GDSPlotter    ********** //
  std::string gp_temp_directory_path;  // building
  // **********    PinAccessor    ********** //
  std::string pa_temp_directory_path;  // building
  // ********     SupplyAnalyzer    ******** //
  std::string sa_temp_directory_path;  // building
  // ********     PlanarRouter     ******** //
  std::string pr_temp_directory_path;  // building
  // **********   LayerAssigner   ********** //
  std::string la_temp_directory_path;  // building
  // **********    SpaceRouter    ********** //
  std::string sr_temp_directory_path;  // building
  // **********   TrackAssigner   ********** //
  std::string ta_temp_directory_path;  // building
  // **********   DetailedRouter  ********** //
  std::string dr_temp_directory_path;  // building
  // ********** ViolationReporter ********** //
  std::string vr_temp_directory_path;  // building
  // **********    EarlyRouter    ********** //
  std::string er_temp_directory_path;  // building
  /////////////////////////////////////////////
};

}  // namespace irt
