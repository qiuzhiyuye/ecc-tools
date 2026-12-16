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
#include "RTInterface.hpp"
#include "tcl_rt.h"
#include "tcl_util.h"

namespace tcl {

// public

TclInitRT::TclInitRT(const char* cmd_name) : TclCmd(cmd_name)
{
  // std::string temp_directory_path;       // required
  _config_list.push_back(std::make_pair("-temp_directory_path", ValueType::kString));
  // int32_t thread_number;                 // optional
  _config_list.push_back(std::make_pair("-thread_number", ValueType::kInt));
  // std::string bottom_routing_layer;      // optional
  _config_list.push_back(std::make_pair("-bottom_routing_layer", ValueType::kString));
  // std::string top_routing_layer;         // optional
  _config_list.push_back(std::make_pair("-top_routing_layer", ValueType::kString));
  // int32_t output_inter_result;           // optional
  _config_list.push_back(std::make_pair("-output_inter_result", ValueType::kInt));
  // Master's Thesis Unified Engine: Timing-Driven GR (S1/S2/S3) + DR Cost/Adaptive Params + GR/DR Fusion
  _config_list.push_back(std::make_pair("-enable_timing", ValueType::kInt));
  _config_list.push_back(std::make_pair("-gr_only", ValueType::kInt));
  _config_list.push_back(std::make_pair("-enable_power", ValueType::kInt));
  _config_list.push_back(std::make_pair("-enable_dr_final_opt", ValueType::kInt));
  _config_list.push_back(std::make_pair("-enable_dr_auto_box_size", ValueType::kInt));
  _config_list.push_back(std::make_pair("-dr_box_size", ValueType::kInt));
  _config_list.push_back(std::make_pair("-dr_max_iters", ValueType::kInt));
  _config_list.push_back(std::make_pair("-dr_skip_post_refine", ValueType::kInt));
  _config_list.push_back(std::make_pair("-enable_dr_typed_feedback", ValueType::kInt));
  _config_list.push_back(std::make_pair("-dr_typed_route_step_ratio", ValueType::kDouble));
  _config_list.push_back(std::make_pair("-dr_typed_route_cap_ratio", ValueType::kDouble));
  _config_list.push_back(std::make_pair("-dr_typed_repair_step_ratio", ValueType::kDouble));
  _config_list.push_back(std::make_pair("-dr_typed_repair_cap_ratio", ValueType::kDouble));
  _config_list.push_back(std::make_pair("-dr_typed_min_obs", ValueType::kInt));
  _config_list.push_back(std::make_pair("-timing_rc_preset", ValueType::kString));
  _config_list.push_back(std::make_pair("-enable_timing_rc_gr", ValueType::kInt));
  _config_list.push_back(std::make_pair("-timing_rc_gamma", ValueType::kDouble));
  _config_list.push_back(std::make_pair("-timing_rc_tau_ns", ValueType::kDouble));
  _config_list.push_back(std::make_pair("-timing_rc_alpha", ValueType::kDouble));
  _config_list.push_back(std::make_pair("-timing_rc_beta_scale", ValueType::kDouble));
  _config_list.push_back(std::make_pair("-timing_rc_power_weight", ValueType::kDouble));
  _config_list.push_back(std::make_pair("-timing_rc_eq27", ValueType::kInt));
  _config_list.push_back(std::make_pair("-timing_rc_negative_only", ValueType::kInt));
  _config_list.push_back(std::make_pair("-timing_rc_apply_la", ValueType::kInt));
  _config_list.push_back(std::make_pair("-timing_rc_apply_sr", ValueType::kInt));
  _config_list.push_back(std::make_pair("-timing_rc_sr_priority", ValueType::kInt));
  _config_list.push_back(std::make_pair("-timing_rc_driver_rd", ValueType::kInt));
  _config_list.push_back(std::make_pair("-timing_rc_tau_gate_ns", ValueType::kDouble));
  _config_list.push_back(std::make_pair("-timing_rc_tau_broad_ns", ValueType::kDouble));
  _config_list.push_back(std::make_pair("-timing_rc_broad_weight", ValueType::kDouble));
  _config_list.push_back(std::make_pair("-timing_rc_slew_adjoint", ValueType::kInt));
  _config_list.push_back(std::make_pair("-timing_rc_cell_slew_scale", ValueType::kDouble));
  _config_list.push_back(std::make_pair("-timing_rc_ema_mu", ValueType::kDouble));
  _config_list.push_back(std::make_pair("-timing_rc_sr_refresh", ValueType::kInt));
  _config_list.push_back(std::make_pair("-timing_rc_apply_dr", ValueType::kInt));
  _config_list.push_back(std::make_pair("-timing_rc_dr_gamma_scale", ValueType::kDouble));
  _config_list.push_back(std::make_pair("-timing_rc_dr_eq27", ValueType::kInt));
  _config_list.push_back(std::make_pair("-timing_rc_dr_priority", ValueType::kInt));
  _config_list.push_back(std::make_pair("-timing_rc_dr_refresh", ValueType::kInt));
  _config_list.push_back(std::make_pair("-timing_rc_dr_step_cap", ValueType::kDouble));
  _config_list.push_back(std::make_pair("-timing_rc_dr_anneal", ValueType::kDouble));

  TclUtil::addOption(this, _config_list);
}

unsigned TclInitRT::exec()
{
  if (!check()) {
    return 0;
  }
  std::map<std::string, std::any> config_map = TclUtil::getConfigMap(this, _config_list);
  RTI.initRT(config_map);
  return 1;
}

// private

}  // namespace tcl
