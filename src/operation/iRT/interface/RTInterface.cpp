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

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>

#include "DRCEngine.hpp"
#include "DRCInterface.hpp"
#include "DetailedRouter.hpp"
#include "EarlyRouter.hpp"
#include "FastEgr.hpp"
#include "FixedRouting.h"
#include "GDSPlotter.hpp"
#include "GlobalRouter.hpp"
#include "Monitor.hpp"
#include "PinAccessor.hpp"
#include "PlanarRect.hpp"
#include "RTHeader.hpp"
#include "ReplayCapture.h"
#include "SpacingOptimizer.hpp"
#include "STAInterface.hpp"
#include "TARouter.hpp"
#include "TimingRCGradient.hpp"
#include "TOPOBuilder.hpp"
#include "ViolationReporter.hpp"
#include "feature_irt.h"
#include "feature_manager.h"
#include "idm.h"
#include "refinement/DRRefinement.hpp"

namespace irt {
namespace {
enum
{
  kPinAccess,
  kBaseGR,
  kGlobalRoute,
  kTrackAssign,
  kDRIter1,
  kDRMiddleCleanBefore,
  kDRMiddleCleanAfter,
  kDRIter,
  kDRPreRepair,
  kDRFinalClean,
  kDRResidual,
  kDRDone,
  kSpacingOpt,
  kEnd
};

struct RoutingStage
{
  std::string_view stop_after;
  std::string_view resume_from;
  std::string_view diagnostic_name;
  DRCheckpointStage dr_checkpoint = DRCheckpointStage::kNone;
};

constexpr std::array<RoutingStage, kEnd> kRoutingStages{{
    {"pa", "", "PinAccessor"},
    {"basegr", "gr", "Base GR"},
    {"gr", "gr_refine", "GlobalRouter"},
    {"ta", "ta", "TARouter"},
    {"dr_iter1", "dr", "dr_iter1", DRCheckpointStage::kIter1},
    {"dr_middleclean_before", "dr_iter2", "dr_middleclean_before", DRCheckpointStage::kMiddleCleanBefore},
    {"dr_middleclean_after", "dr_middleclean", "dr_middleclean_after", DRCheckpointStage::kMiddleCleanAfter},
    {"dr_iter", "dr_middleclean_after", "dr_iter", DRCheckpointStage::kIter},
    {"dr_prerepair", "dr_prerepair", "dr_prerepair", DRCheckpointStage::kPreRepair},
    {"dr_finalclean", "dr_finalclean", "dr_finalclean", DRCheckpointStage::kFinalClean},
    {"dr_residual", "dr_residual", "dr_residual", DRCheckpointStage::kResidual},
    {"dr", "dr_postclean", "DetailedRouter"},
    {"", "so", ""},
}};

std::string readRoutingStageStop()
{
  const char* value = std::getenv("ECC_RT_STOP_AFTER");
  if (value == nullptr || *value == '\0') {
    return {};
  }
  std::string stage(value);
  std::ranges::transform(stage, stage.begin(), [](unsigned char ch) { return std::tolower(ch); });
  if (std::ranges::find(kRoutingStages, stage, &RoutingStage::stop_after) != kRoutingStages.end()) {
    return stage;
  }
  throw std::invalid_argument("ECC_RT_STOP_AFTER must be pa, basegr, gr, ta, dr_iter1, dr_middleclean_before, dr_middleclean_after, "
                              "dr_iter, dr_prerepair, dr_finalclean, dr_residual, or dr");
}

bool readDRCheckpointEnabled()
{
  const char* value = std::getenv("ECC_RT_DR_CHECKPOINT");
  if (value == nullptr || *value == '\0') {
    return false;
  }
  std::string flag(value);
  std::ranges::transform(flag, flag.begin(), [](unsigned char c) { return std::tolower(c); });
  if (flag == "1" || flag == "true" || flag == "on" || flag == "yes") {
    return true;
  }
  if (flag == "0" || flag == "false" || flag == "off" || flag == "no") {
    return false;
  }
  throw std::invalid_argument("ECC_RT_DR_CHECKPOINT must be 1, true, on, yes, 0, false, off, or no");
}

using CheckpointStage = RTInterface::CheckpointStage;
constexpr uint32_t kBaseGRCheckpointStage = 5;
constexpr auto kBaseGRCheckpointName = "basegr.ckpt";

const char* checkpointName(CheckpointStage stage)
{
  switch (stage) {
    case CheckpointStage::kPA: return "pa.ckpt";
    case CheckpointStage::kGR: return "gr.ckpt";
    case CheckpointStage::kTA: return "ta.ckpt";
    case CheckpointStage::kDR: return "dr.ckpt";
  }
  throw std::invalid_argument("Invalid routing checkpoint stage");
}

std::string checkpointName(DRCheckpointStage stage)
{
  const auto it = std::ranges::find(kRoutingStages, stage, &RoutingStage::dr_checkpoint);
  if (stage == DRCheckpointStage::kNone || it == kRoutingStages.end()) {
    throw std::invalid_argument("Invalid mid-DR checkpoint stage");
  }
  return std::string(it->stop_after) + ".ckpt";
}

template <bool Reading>
class CheckpointIO
{
 public:
  using Stream = std::conditional_t<Reading, std::ifstream, std::ofstream>;
  static constexpr bool reading = Reading;

  explicit CheckpointIO(const std::filesystem::path& path)
      : _path(path), _stream(path, std::ios::binary), _buffer(1 << 20)
  {
    if (!_stream) {
      fail("cannot open file");
    }
    if constexpr (Reading) {
      _remaining = std::filesystem::file_size(path);
    }
  }

  template <typename T>
  T value(T data = {})
  {
    static_assert(std::endian::native == std::endian::little);
    static_assert(std::is_same_v<T, int32_t> || std::is_same_v<T, uint32_t> || std::is_same_v<T, uint64_t> || std::is_same_v<T, uint8_t>);
    if constexpr (Reading) {
      if (_end - _pos < sizeof(T)) {
        refill();
      }
      if (_end - _pos < sizeof(T)) {
        fail("truncated file");
      }
      std::memcpy(&data, _buffer.data() + _pos, sizeof(T));
      _remaining -= sizeof(T);
    } else {
      if (_buffer.size() - _pos < sizeof(T)) {
        flush();
      }
      std::memcpy(_buffer.data() + _pos, &data, sizeof(T));
    }
    _pos += sizeof(T);
    return data;
  }

  uint64_t count(size_t size, size_t minimum_bytes)
  {
    const auto count = value<uint64_t>(size);
    if constexpr (Reading) {
      if (count > _remaining / minimum_bytes || count > std::numeric_limits<size_t>::max()) {
        fail("invalid item count");
      }
    }
    return count;
  }

  void finish()
  {
    if constexpr (Reading) {
      if (_remaining != 0) {
        fail("trailing data");
      }
    } else {
      flush();
      _stream.close();
      if (!_stream) {
        fail("close failed");
      }
    }
  }

  [[noreturn]] void fail(const char* reason) const
  {
    throw std::runtime_error("Routing checkpoint " + _path.string() + ": " + reason);
  }

 private:
  std::filesystem::path _path;
  Stream _stream;
  std::vector<char> _buffer;
  size_t _pos = 0;
  size_t _end = 0;
  uint64_t _remaining = 0;

  void refill()
  {
    const size_t tail = _end - _pos;
    std::memmove(_buffer.data(), _buffer.data() + _pos, tail);
    _stream.read(_buffer.data() + tail, std::min<uint64_t>(_remaining - tail, _buffer.size() - tail));
    _end = tail + _stream.gcount();
    _pos = 0;
  }

  void flush()
  {
    _stream.write(_buffer.data(), _pos);
    if (!_stream) {
      fail("write failed");
    }
    _pos = 0;
  }
};

template <typename IO>
void checkpointHeader(IO& io, uint32_t stage, Database& db, const Config& config)
{
  uint64_t pin_count = 0;
  for (auto& net : db.get_net_list()) {
    pin_count += net.get_pin_list().size();
  }
  constexpr uint64_t magic = 0x54504b4354524345;
  constexpr uint32_t version = 1;
  constexpr int32_t kCheckpointMultiAPMode = 2;
  const auto& die = db.get_die().get_real_rect();
  if (io.value(magic) != magic || io.value(version) != version || io.value(stage) != stage
      || io.value(static_cast<uint64_t>(db.get_net_list().size())) != db.get_net_list().size() || io.value(pin_count) != pin_count
      || io.value(die.get_ll_x()) != die.get_ll_x() || io.value(die.get_ll_y()) != die.get_ll_y()
      || io.value(die.get_ur_x()) != die.get_ur_x() || io.value(die.get_ur_y()) != die.get_ur_y()
      || io.value(config.bottom_routing_layer_idx) != config.bottom_routing_layer_idx
      || io.value(config.top_routing_layer_idx) != config.top_routing_layer_idx
      || io.value(kCheckpointMultiAPMode) != kCheckpointMultiAPMode) {
    io.fail("stage, version, or design fingerprint mismatch");
  }
}

template <typename IO>
void checkpointRect(IO& io, PlanarRect& rect)
{
  const auto ll_x = io.value(rect.get_ll_x());
  const auto ll_y = io.value(rect.get_ll_y());
  const auto ur_x = io.value(rect.get_ur_x());
  const auto ur_y = io.value(rect.get_ur_y());
  if constexpr (IO::reading) {
    rect = PlanarRect(ll_x, ll_y, ur_x, ur_y);
  }
}

template <typename IO>
void checkpointCoord(IO& io, auto& coord)
{
  const auto x = io.value(coord.get_x());
  const auto y = io.value(coord.get_y());
  if constexpr (IO::reading) {
    coord.set_coord(x, y);
  }
}

template <typename IO, typename Vector, typename Record>
void checkpointVector(IO& io, Vector& values, size_t minimum_bytes, Record record)
{
  const auto count = io.count(values.size(), minimum_bytes);
  if constexpr (IO::reading) {
    values.resize(count);
  }
  for (auto& value : values) {
    record(io, value);
  }
}

template <typename IO, typename T, typename Record>
void checkpointMap(IO& io, std::map<int32_t, T>& map, Record record)
{
  const auto count = io.count(map.size(), sizeof(int32_t));
  if constexpr (IO::reading) {
    map.clear();
    for (uint64_t i = 0; i < count; ++i) {
      const auto key = io.template value<int32_t>();
      if (!map.empty() && key <= map.rbegin()->first) {
        io.fail("unordered map keys");
      }
      auto it = map.emplace_hint(map.end(), key, T{});
      record(io, it->second);
    }
  } else {
    for (auto& [key, value] : map) {
      io.value(key);
      record(io, value);
    }
  }
}

template <typename IO>
void checkpointScalar(IO& io, auto& value)
{
  using T = std::remove_reference_t<decltype(value)>;
  if constexpr (std::is_same_v<T, double>) {
    value = std::bit_cast<double>(io.value(std::bit_cast<uint64_t>(value)));
  } else {
    value = io.value(value);
  }
}

template <typename IO, typename T>
void checkpointScalarMap(IO& io, std::map<int32_t, T>& map)
{
  checkpointMap(io, map, [](auto& stream, T& value) { checkpointScalar(stream, value); });
}

template <typename IO>
void checkpointVia(IO& io, ViaMasterIdx& via)
{
  const auto below = io.value(via.get_below_layer_idx());
  const auto idx = io.value(via.get_via_idx());
  if constexpr (IO::reading) {
    via = ViaMasterIdx(below, idx);
  }
}

template <typename IO>
void checkpointLayerCoord(IO& io, auto& coord)
{
  checkpointCoord(io, coord);
  const auto layer = io.value(coord.get_layer_idx());
  if constexpr (IO::reading) {
    coord.set_layer_idx(layer);
  }
}

template <typename IO>
void checkpointAccessPoint(IO& io, AccessPoint& ap)
{
  checkpointCoord(io, ap.get_real_coord());
  checkpointCoord(io, ap.get_grid_coord());
  const auto layer = io.value(ap.get_layer_idx());
  const auto pin = io.value(ap.get_pin_idx());
  double cost = ap.get_init_cost();
  checkpointScalar(io, cost);
  checkpointVector(io, ap.get_candidate_via_list(), 8, checkpointVia<IO>);
  if constexpr (IO::reading) {
    ap.set_layer_idx(layer);
    ap.set_pin_idx(pin);
    ap.set_init_cost(cost);
  }
}

template <typename IO>
void checkpointPatch(IO& io, EXTLayerRect& rect)
{
  checkpointRect(io, rect.get_real_rect());
  checkpointRect(io, rect.get_grid_rect());
  const auto layer = io.value(rect.get_layer_idx());
  if constexpr (IO::reading) {
    rect.set_layer_idx(layer);
  }
}

template <typename IO>
void checkpointRoutes(IO& io, std::map<int32_t, std::vector<Segment<LayerCoord>>>& routes)
{
  checkpointMap(io, routes, [](IO& stream, auto& segments) {
    checkpointVector(stream, segments, 32, [](IO& in, auto& segment) {
      checkpointLayerCoord(in, segment.get_first());
      checkpointLayerCoord(in, segment.get_second());
      checkpointVia(in, segment.get_via_master_idx());
    });
  });
}

template <typename IO>
void checkpointPatches(IO& io, std::map<int32_t, std::vector<EXTLayerRect>>& patches)
{
  checkpointMap(io, patches, [](IO& stream, auto& list) { checkpointVector(stream, list, 36, checkpointPatch<IO>); });
}

template <typename IO>
void checkpointViolation(IO& io, Violation& violation)
{
  const auto type = io.value(static_cast<int32_t>(violation.get_violation_type()));
  checkpointPatch(io, violation.get_violation_shape());
  const auto routing = io.value(static_cast<uint8_t>(violation.get_is_routing()));
  const auto size = io.value(violation.get_required_size());
  int32_t origin_layer = -1;
  bool origin_is_routing = true;
  if constexpr (!IO::reading) {
    auto& shape = violation.get_violation_shape();
    const auto layer = shape.get_layer_idx();
    shape.set_layer_idx(-1);
    origin_layer = violation.get_origin_layer_idx();
    shape.set_layer_idx(layer);
    origin_is_routing = origin_layer < 0 || violation.get_origin_is_routing();
  }
  const auto origin = io.value(origin_layer);
  const auto origin_routing = io.value(static_cast<uint8_t>(origin_is_routing));
  auto& nets = violation.get_violation_net_set();
  const auto count = io.count(nets.size(), sizeof(int32_t));
  if constexpr (IO::reading) {
    violation.set_violation_type(static_cast<ViolationType>(type));
    violation.set_is_routing(routing);
    violation.set_required_size(size);
    violation.set_origin_layer(origin, origin_routing);
    for (uint64_t i = 0; i < count; ++i) {
      nets.emplace_hint(nets.end(), io.template value<int32_t>());
    }
  } else {
    for (int32_t net : nets) {
      io.value(net);
    }
  }
}

template <typename IO>
void checkpointDetailedState(IO& io, Database& db)
{
  checkpointRoutes(io, db.get_net_detailed_result_map());
  checkpointPatches(io, db.get_net_detailed_patch_map());
  auto& tree = db.get_violation_rtree();
  const auto count = io.count(tree.size(), 42);
  if constexpr (IO::reading) {
    tree.clear();
    std::vector<Database::ViolationRTree::value_type> values;
    values.reserve(count);
    for (uint64_t i = 0; i < count; ++i) {
      auto& [box, violation] = values.emplace_back();
      checkpointViolation(io, violation);
      box = RTUTIL.convertToBGRectInt(violation.get_violation_shape().get_real_rect());
    }
    tree = Database::ViolationRTree(values.begin(), values.end());
  } else {
    for (const auto& [box, value] : tree) {
      auto violation = value;
      checkpointViolation(io, violation);
    }
  }
}

template <typename IO>
void checkpointSummary(IO& io, auto& summary)
{
  checkpointScalarMap(io, summary.routing_wire_length_map);
  checkpointScalar(io, summary.total_wire_length);
  checkpointScalarMap(io, summary.cut_via_num_map);
  checkpointScalar(io, summary.total_via_num);
  if constexpr (requires { summary.total_patch_num; }) {
    checkpointScalarMap(io, summary.routing_patch_num_map);
    checkpointScalar(io, summary.total_patch_num);
  }
  checkpointScalarMap(io, summary.routing_violation_num_map);
  checkpointScalar(io, summary.total_violation_num);
}

template <typename IO>
void checkpointDRSummaries(IO& io, Summary& summary)
{
  checkpointSummary(io, summary.ta_summary);
  checkpointMap(io, summary.iter_dr_summary_map, [](IO& in, auto& dr) { checkpointSummary(in, dr); });
}

template <typename IO, typename Set, typename Record>
void checkpointSet(IO& io, Set& values, size_t minimum_bytes, Record record)
{
  const auto count = io.count(values.size(), minimum_bytes);
  if constexpr (IO::reading) {
    values.clear();
    for (uint64_t i = 0; i < count; ++i) {
      typename Set::value_type value{};
      record(value);
      if (!values.empty() && !values.key_comp()(*values.rbegin(), value)) {
        io.fail("unordered set entries");
      }
      values.emplace_hint(values.end(), std::move(value));
    }
  } else {
    for (auto value : values) {
      record(value);
    }
  }
}

template <typename IO>
void checkpointMiddleClean(IO& io, DRCheckpointStage stage, DRMiddleCheckpoint& middle)
{
  const auto problem = [&](DRMiddleProblem& value) {
    auto& [rule, layer, routing, x, y, nets] = value;
    checkpointScalar(io, rule);
    checkpointScalar(io, layer);
    const auto is_routing = io.value(static_cast<uint8_t>(routing));
    if (is_routing > 1) {
      io.fail("invalid MiddleClean layer type");
    }
    routing = is_routing != 0;
    checkpointScalar(io, x);
    checkpointScalar(io, y);
    checkpointVector(io, nets, sizeof(int32_t), [](IO& stream, int32_t& net) { checkpointScalar(stream, net); });
  };
  constexpr size_t kProblemBytes = 4 * sizeof(int32_t) + sizeof(uint8_t) + sizeof(uint64_t);
  checkpointSet(io, middle.active, kProblemBytes, problem);
  if (stage == DRCheckpointStage::kMiddleCleanBefore) {
    checkpointSet(io, middle.stalled, kProblemBytes, problem);
    checkpointSet(io, middle.yielded_ids, 8, [&](DRBoxId& id) {
      const auto x = io.value(id.get_x());
      const auto y = io.value(id.get_y());
      id = DRBoxId(x, y);
    });
  } else {
    checkpointScalar(io, middle.cooldown);
    if (middle.cooldown < 0) {
      io.fail("invalid MiddleClean cooldown");
    }
  }
}

template <typename IO>
void checkpointDRPayload(IO& io, DRCheckpointStage stage, DRModelResult& result, Summary& summary, DRCheckpointMetadata& metadata,
                         DRMiddleCheckpoint* middle)
{
  checkpointScalar(io, metadata.iter);
  const auto flag = [&](bool& field) {
    const auto value = io.value(static_cast<uint8_t>(field));
    if constexpr (IO::reading) {
      if (value > 1) {
        io.fail("invalid DR phase flag");
      }
      field = value != 0;
    }
  };
  flag(metadata.initial_routing);
  flag(metadata.clean_multi_ap_active);
  flag(metadata.pre_cleaned);
  flag(metadata.clean_verified_connectivity);
  flag(metadata.residual_verified_connectivity);
  flag(metadata.full_route_violations_valid);
  const bool middle_clean = stage == DRCheckpointStage::kMiddleCleanBefore || stage == DRCheckpointStage::kMiddleCleanAfter;
  if constexpr (IO::reading) {
    if (metadata.iter < (middle_clean ? 2 : 1) || metadata.initial_routing || (stage == DRCheckpointStage::kIter1 && metadata.iter != 1)) {
      io.fail("invalid DR iteration");
    }
  }
  checkpointRoutes(io, result.get_net_detailed_result_map());
  checkpointPatches(io, result.get_net_detailed_patch_map());
  checkpointVector(io, result.get_route_violation_list(), 58, checkpointViolation<IO>);
  checkpointDRSummaries(io, summary);
  if (middle_clean) {
    DRMiddleCheckpoint empty;
    checkpointMiddleClean(io, stage, middle ? *middle : empty);
  }
}

template <typename IO>
void checkpointPayload(IO& io, CheckpointStage stage, Database& db)
{
  auto& summary = db.get_summary();
  if (stage == CheckpointStage::kGR) {
    checkpointRoutes(io, db.get_net_global_result_map());
    return;
  }
  if (stage == CheckpointStage::kPA) {
    for (auto& net : db.get_net_list()) {
      auto& pin_list = net.get_pin_list();
      if (io.value(net.get_net_idx()) != net.get_net_idx() || io.value(static_cast<uint64_t>(pin_list.size())) != pin_list.size()) {
        io.fail("net or pin layout mismatch");
      }
      auto& bbox = net.get_bounding_box();
      checkpointRect(io, bbox.get_real_rect());
      checkpointRect(io, bbox.get_grid_rect());
      for (auto& pin : pin_list) {
        if (io.value(pin.get_pin_idx()) != pin.get_pin_idx()) {
          io.fail("pin index mismatch");
        }
        checkpointAccessPoint(io, pin.get_access_point());
        auto& candidates = pin.get_candidate_access_point_list();
        checkpointVector(io, candidates, 40, checkpointAccessPoint<IO>);
        const auto early = io.value(static_cast<uint64_t>(pin.get_early_candidate_access_point_count()));
        if constexpr (IO::reading) {
          if (early > candidates.size()) {
            io.fail("invalid early access point count");
          }
          pin.set_early_candidate_access_point_count(early);
        }
      }
    }
    checkpointScalarMap(io, db.get_net_steiner_length_map());
    checkpointMap(io, summary.iter_pa_summary_map, [](IO& in, auto& pa) { checkpointSummary(in, pa); });
  } else if (stage == CheckpointStage::kDR) {
    checkpointDRSummaries(io, summary);
  } else {
    checkpointSummary(io, summary.ta_summary);
  }
  checkpointDetailedState(io, db);
}

template <typename IO>
void checkpointBaseGRPayload(IO& io, auto& grid, auto& nets, const GRParams& params)
{
  const auto bottom = grid.getBottomLayerIdx(), top = grid.getTopLayerIdx();
  const auto x_size = grid.getXSize(), y_size = grid.getYSize();
  const auto net_count = static_cast<uint64_t>(nets.size());
  constexpr uint8_t tiered_reserve = 1;
  const auto layer_balance = static_cast<uint8_t>(params.enable_layer_balance);
  if (io.value(x_size) != x_size || io.value(y_size) != y_size || io.value(net_count) != net_count
      || io.value(tiered_reserve) != tiered_reserve || io.value(layer_balance) != layer_balance) {
    io.fail("base GR grid, net count, or routing flags mismatch");
  }

  const auto visit_edges = [&](auto&& visit) {
    for (int32_t layer = bottom; layer <= top; ++layer) {
      const auto& edges = grid.getEdgeMap(layer);
      for (int32_t x = 0; x < edges.get_x_size(); ++x) {
        for (int32_t y = 0; y < edges.get_y_size(); ++y) {
          const GRWireEdgeId id{x, y, layer};
          visit(id, grid.getWireEdge(id));
        }
      }
    }
  };
  constexpr size_t edge_bytes = 3 * sizeof(int32_t) + 2 * sizeof(uint64_t);
  if constexpr (IO::reading) {
    const auto edge_count = io.count(0, edge_bytes);
    // Supply analysis can populate reserved supply before the checkpoint is loaded.
    visit_edges([](const auto&, GRWireEdge& edge) { edge.reserved_supply = edge.routing_demand = 0.0; });
    GRWireEdgeId previous;
    for (uint64_t i = 0; i < edge_count; ++i) {
      const auto layer = io.template value<int32_t>();
      const auto x = io.template value<int32_t>(), y = io.template value<int32_t>();
      const GRWireEdgeId id{x, y, layer};
      if (layer < bottom || layer > top || !grid.hasWireEdge(id) || !(previous < id)) {
        io.fail("invalid or unordered base GR edge");
      }
      auto& edge = grid.getWireEdge(id);
      checkpointScalar(io, edge.reserved_supply);
      checkpointScalar(io, edge.routing_demand);
      previous = id;
    }
  } else {
    const auto has_state = [](const GRWireEdge& edge) {
      return std::bit_cast<uint64_t>(edge.reserved_supply) != 0 || std::bit_cast<uint64_t>(edge.routing_demand) != 0;
    };
    size_t edge_count = 0;
    visit_edges([&](const auto&, const auto& edge) { edge_count += has_state(edge); });
    io.count(edge_count, edge_bytes);
    visit_edges([&](const auto& id, const auto& edge) {
      if (has_state(edge)) {
        io.value(id.layer_idx);
        io.value(id.x);
        io.value(id.y);
        io.value(std::bit_cast<uint64_t>(edge.reserved_supply));
        io.value(std::bit_cast<uint64_t>(edge.routing_demand));
      }
    });
  }

  const auto has_coord = [&](const PlanarCoord& coord) {
    return coord.get_x() >= 0 && coord.get_x() < x_size && coord.get_y() >= 0 && coord.get_y() < y_size;
  };
  const auto has_layer = [&](int32_t layer) { return bottom <= layer && layer <= top; };
  const auto checkpoint_tree = [&](auto& tree) {
    checkpointVector(io, tree.wire_list, 6 * sizeof(int32_t), [&](IO& stream, auto& wire) {
      checkpointLayerCoord(stream, wire.first);
      checkpointLayerCoord(stream, wire.second);
      if constexpr (IO::reading) {
        if (!has_coord(wire.first) || !has_coord(wire.second) || !has_layer(wire.first.get_layer_idx())
            || !GRWireEdgeIter(grid, wire.first, wire.second).isLegal()) {
          io.fail("invalid base GR wire segment");
        }
      }
    });
    checkpointVector(io, tree.via_list, 4 * sizeof(int32_t), [&](IO& stream, auto& via) {
      checkpointCoord(stream, via.coord);
      const auto lower = stream.value(via.bottom_layer_idx), upper = stream.value(via.top_layer_idx);
      if constexpr (IO::reading) {
        if (!has_coord(via.coord) || !has_layer(lower) || !has_layer(upper) || lower >= upper) {
          io.fail("invalid base GR via stack");
        }
        via.bottom_layer_idx = lower;
        via.top_layer_idx = upper;
      }
    });
  };
  for (auto& net : nets) {
    const auto net_idx = net.get_origin_net()->get_net_idx();
    if (io.value(net_idx) != net_idx) {
      io.fail("base GR net index mismatch");
    }
    if constexpr (IO::reading) {
      GRTree tree;
      checkpoint_tree(tree);
      net.set_tree(std::move(tree));
    } else {
      checkpoint_tree(net.get_tree());
    }
  }
}

void saveCheckpoint(const std::filesystem::path& path, auto payload)
{
  std::filesystem::create_directories(path.parent_path());
  auto temp = path;
  temp += ".tmp";
  try {
    CheckpointIO<false> io(temp);
    payload(io);
    io.finish();
    std::filesystem::rename(temp, path);
  } catch (...) {
    std::error_code error;
    std::filesystem::remove(temp, error);
    throw;
  }
}

}

// public

RTInterface& RTInterface::getInst()
{
  if (_rt_interface_instance == nullptr) {
    _rt_interface_instance = new RTInterface();
  }
  return *_rt_interface_instance;
}

void RTInterface::destroyInst()
{
  if (_rt_interface_instance != nullptr) {
    delete _rt_interface_instance;
    _rt_interface_instance = nullptr;
  }
}

#if 1  // 外部调用RT的API

#if 1  // iRT

void RTInterface::initRT(std::map<std::string, std::any> config_map)
{
  Logger::initInst();
  // clang-format off
  RTLOG.info(Loc::current(), ">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>");
  RTLOG.info(Loc::current(), "_____ ________ ________     _______________________ ________ ________  ");
  RTLOG.info(Loc::current(), "___(_)___  __ \\___  __/     __  ___/___  __/___    |___  __ \\___  __/");
  RTLOG.info(Loc::current(), "__  / __  /_/ /__  /        _____ \\ __  /   __  /| |__  /_/ /__  /    ");
  RTLOG.info(Loc::current(), "_  /  _  _, _/ _  /         ____/ / _  /    _  ___ |_  _, _/ _  /      ");
  RTLOG.info(Loc::current(), "/_/   /_/ |_|  /_/          /____/  /_/     /_/  |_|/_/ |_|  /_/       ");
  RTLOG.info(Loc::current(), ">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>");
  // clang-format on
  RTLOG.printLogFilePath();
  //////////////////////////////////////////////////////
  //////////////////////////////////////////////////////
  //////////////////////////////////////////////////////
  Monitor monitor;
  RTLOG.info(Loc::current(), "Starting...");

  DataManager::initInst();
  RTDM.input(config_map);
  TOPOBuilder::initInst();
  DRCEngine::initInst();
  GDSPlotter::initInst();

  RTLOG.info(Loc::current(), "Completed", monitor.getStatsInfo());
}

void RTInterface::runERT(std::map<std::string, std::any> config_map)
{
  for (const auto* name : {"-stage", "stage"}) {
    const auto option = config_map.find(name);
    if (option == config_map.end()) {
      continue;
    }
    std::string_view stage;
    if (auto value = std::any_cast<std::string>(&option->second)) {
      stage = *value;
    } else if (auto value = std::any_cast<const char*>(&option->second); value && *value) {
      stage = *value;
    }
    if (stage == "fast_egr") {
      auto session = FastEgrSession::initFromIdb(fastEgrInitOptions(config_map));
      auto result = session->refresh(nullptr, nullptr, 0, nullptr, fastEgrRefreshOptions(config_map));
      RTLOG.info(Loc::current(), "FastEGR overflow nets=", result.num_overflow_nets, " max H/V utilization=", result.h_util_max, "/", result.v_util_max,
                 " elapsed_ms=", result.elapsed_ms);
      return;
    }
  }
  Monitor monitor;
  RTLOG.info(Loc::current(), "Starting...");

  RTTB.init();
  RTGP.init();

  EarlyRouter::initInst();
  RTER.route(std::move(config_map));
  EarlyRouter::destroyInst();

  RTTB.destroy();
  RTGP.destroy();

  RTLOG.info(Loc::current(), "Completed", monitor.getStatsInfo());
}

void RTInterface::saveStageCheckpoint(const std::filesystem::path& directory, CheckpointStage stage, Database& db, const Config& config)
{
  saveCheckpoint(directory / checkpointName(stage), [&](auto& io) {
    checkpointHeader(io, static_cast<uint32_t>(stage), db, config);
    checkpointPayload(io, stage, db);
  });
}

void RTInterface::loadStageCheckpoint(const std::filesystem::path& directory, CheckpointStage stage, Database& db, const Config& config)
{
  CheckpointIO<true> io(directory / checkpointName(stage));
  checkpointHeader(io, static_cast<uint32_t>(stage), db, config);
  checkpointPayload(io, stage, db);
  io.finish();
}

void RTInterface::saveBaseGRCheckpoint(const std::filesystem::path& directory, const GlobalRouter& router)
{
  saveCheckpoint(directory / kBaseGRCheckpointName, [&](auto& io) {
    checkpointHeader(io, kBaseGRCheckpointStage, RTDM.getDatabase(), RTDM.getConfig());
    checkpointBaseGRPayload(io, router.grid_graph_, router.net_list_, router.params_);
  });
}

void RTInterface::loadBaseGRCheckpoint(const std::filesystem::path& directory, GlobalRouter& router)
{
  CheckpointIO<true> io(directory / kBaseGRCheckpointName);
  checkpointHeader(io, kBaseGRCheckpointStage, RTDM.getDatabase(), RTDM.getConfig());
  checkpointBaseGRPayload(io, router.grid_graph_, router.net_list_, router.params_);
  io.finish();
}

void RTInterface::saveDRCheckpoint(const std::filesystem::path& directory, DRCheckpointStage stage, DRModelResult& result,
                                   DRCheckpointMetadata metadata, DRMiddleCheckpoint* middle)
{
  auto& db = RTDM.getDatabase();
  saveCheckpoint(directory / checkpointName(stage), [&](auto& io) {
    checkpointHeader(io, static_cast<uint32_t>(stage), db, RTDM.getConfig());
    checkpointDRPayload(io, stage, result, db.get_summary(), metadata, middle);
  });
}

DRCheckpointMetadata RTInterface::loadDRCheckpoint(const std::filesystem::path& directory, DRCheckpointStage stage, DRModelResult& result,
                                                     DRMiddleCheckpoint* middle)
{
  auto& db = RTDM.getDatabase();
  CheckpointIO<true> io(directory / checkpointName(stage));
  checkpointHeader(io, static_cast<uint32_t>(stage), db, RTDM.getConfig());
  DRCheckpointMetadata metadata;
  checkpointDRPayload(io, stage, result, db.get_summary(), metadata, middle);
  io.finish();
  result.bumpGeometryVersion();
  if (metadata.full_route_violations_valid) {
    result.set_full_route_violation_list(std::move(result.get_route_violation_list()));
  } else {
    result.invalidateFullRouteViolations();
  }
  return metadata;
}

bool RTInterface::runRT()
{
  if (ecc::replay::enabled()) {
    ecc::replay::sample("routing_start", "run routing", nlohmann::json::object(), "patch", "analysis_state");
  }
  Config& config = RTDM.getConfig();
  config.stop_after_stage = readRoutingStageStop();
  if (config.stop_after_stage.empty() && config.gr_only != 0) {
    config.stop_after_stage = "gr";
  }
  const char* directory = std::getenv("ECC_RT_CHECKPOINT_DIR");
  const std::filesystem::path checkpoint_dir(directory ? directory : "");
  const char* resume_env = std::getenv("ECC_RT_RESUME_FROM");
  std::string resume = resume_env ? resume_env : "";
  std::ranges::transform(resume, resume.begin(), [](unsigned char c) { return std::tolower(c); });
  const auto start = std::ranges::find(kRoutingStages, resume, &RoutingStage::resume_from) - kRoutingStages.begin();
  const auto stop = config.stop_after_stage.empty()
                        ? kEnd
                        : std::ranges::find(kRoutingStages, config.stop_after_stage, &RoutingStage::stop_after) - kRoutingStages.begin();
  const bool resume_refinement = start == kGlobalRoute;
  const bool stop_after_basegr = stop == kBaseGR;
  const bool stop_mid_dr = kDRIter1 <= stop && stop < kDRDone;
  const bool resume_mid_dr = kDRIter1 < start && start <= kDRDone;
  const bool save_mid_dr = readDRCheckpointEnabled();
  if (!resume.empty() && (checkpoint_dir.empty() || start == kEnd)) {
    throw std::invalid_argument(
        "ECC_RT_RESUME_FROM requires ECC_RT_CHECKPOINT_DIR and a stage of gr, gr_refine, ta, dr, dr_iter2, dr_middleclean, "
        "dr_middleclean_after, dr_prerepair, dr_finalclean, dr_residual, dr_postclean, or so");
  }
  if ((stop_after_basegr || stop_mid_dr) && checkpoint_dir.empty()) {
    throw std::invalid_argument("ECC_RT_STOP_AFTER=" + config.stop_after_stage + " requires ECC_RT_CHECKPOINT_DIR");
  }
  if (stop < start) {
    throw std::invalid_argument("ECC_RT_STOP_AFTER precedes ECC_RT_RESUME_FROM");
  }
  if (!checkpoint_dir.empty()) {
    std::filesystem::create_directories(checkpoint_dir);
  }
  const bool needs_topology = start != kSpacingOpt;
  auto& db = RTDM.getDatabase();
  const auto save = [&](CheckpointStage stage) {
    if (!checkpoint_dir.empty()) {
      saveStageCheckpoint(checkpoint_dir, stage, db, config);
    }
  };
  const auto load = [&](CheckpointStage stage) { loadStageCheckpoint(checkpoint_dir, stage, db, config); };
  Monitor monitor;
  RTLOG.info(Loc::current(), "Starting...");
  if (needs_topology) {
    RTTB.init();
  }
  RTGP.init();
  RTDE.init();
  const auto destroy_stage_services = [&] {
    if (needs_topology) {
      RTTB.destroy();
    }
    RTGP.destroy();
    RTDE.destroy();
  };

  // Restore checkpoint violations after DRC initialization clears the violation tree.
  try {
    if (start != kPinAccess) {
      load(CheckpointStage::kPA);
      if (kTrackAssign <= start && start <= kDRDone) {
        load(CheckpointStage::kGR);
        RTDM.rebuildGlobalResultRTree();
      }
      if (start == kDRIter1) {
        load(CheckpointStage::kTA);
      } else if (start == kSpacingOpt) {
        load(CheckpointStage::kDR);
      }
      RTDM.rebuildAccessPointRTree();
    }
  } catch (...) {
    destroy_stage_services();
    throw;
  }

  bool completed = true;
  if (start == kPinAccess) {
    PinAccessor::initInst();
    RTPA.access();
    PinAccessor::destroyInst();
    RTUTIL.releaseMemory("PinAccessor");
    initNetSteinerLengthMap();
    save(CheckpointStage::kPA);
  }
  if (needs_topology && stop > kPinAccess) {
    initRegionRoute();
  }
  if (start <= kGlobalRoute && stop >= kBaseGR) {
    GlobalRouter::initInst();
    try {
      completed = RTGR.route(checkpoint_dir, resume_refinement, stop_after_basegr);
    } catch (...) {
      GlobalRouter::destroyInst();
      destroy_stage_services();
      throw;
    }
    GlobalRouter::destroyInst();
    RTUTIL.releaseMemory("GlobalRouter");
    if (completed && !stop_after_basegr) {
      save(CheckpointStage::kGR);
    }
  }
  if (completed && start <= kTrackAssign && stop >= kTrackAssign) {
    TARouter::initInst();
    RTTR.route();
    TARouter::destroyInst();
    RTUTIL.releaseMemory("TARouter");
    save(CheckpointStage::kTA);
  }
  if (completed && start <= kDRDone && stop >= kDRIter1) {
    DetailedRouter::initInst();
    try {
      completed = RTDR.route({checkpoint_dir, resume_mid_dr ? kRoutingStages[start - 1].dr_checkpoint : DRCheckpointStage::kNone,
                              stop_mid_dr ? kRoutingStages[stop].dr_checkpoint : DRCheckpointStage::kNone, save_mid_dr});
    } catch (...) {
      DetailedRouter::destroyInst();
      destroy_stage_services();
      throw;
    }
    DetailedRouter::destroyInst();
    RTUTIL.releaseMemory("DetailedRouter");
    if (completed && !stop_mid_dr) {
      save(CheckpointStage::kDR);
    }
  }
  if (completed && stop >= kDRDone) {
    RTDM.releaseAfterDR();
  }
  if (completed && stop != kEnd) {
    RTLOG.info(Loc::current(), "Diagnostic stop after ", kRoutingStages[stop].diagnostic_name, " (ECC_RT_STOP_AFTER=", config.stop_after_stage, ")");
  }
  if (completed && stop == kEnd) {
    SpacingOptimizer::initInst();
    RTSO.optimize();
    SpacingOptimizer::destroyInst();
    RTUTIL.releaseMemory("SpacingOptimizer");
    ViolationReporter::initInst();
    RTVR.report();
    ViolationReporter::destroyInst();
  }

  destroy_stage_services();

  RTLOG.info(Loc::current(), completed ? "Completed" : "Stopped early", monitor.getStatsInfo());
  if (!completed) {
    destroyRT(false);
  }
  return completed;
}

void RTInterface::outputDef(const std::string& def_name)
{
  const std::string def_path = RTDM.getConfig().temp_directory_path + def_name;
  RTLOG.info(Loc::current(), "Save def to : ", def_path);

  output();
  if (!dmInst->saveDef(def_path)) {
    RTLOG.error(Loc::current(), "Failed to save DEF: ", def_path);
  }
}

void RTInterface::initRegionRoute()
{
  RegionRoute& region_route = RTDM.getDatabase().get_region_route();
  region_route = RegionRoute();

  const std::optional<PlanarRect> region_rect;
  if (!region_rect.has_value()) {
    return;
  }

  PlanarRect real_rect = region_rect.value();
  Die& die = RTDM.getDatabase().get_die();
  if (real_rect.isIncorrect() || !RTUTIL.isInside(die.get_real_rect(), real_rect)) {
    RTLOG.error(Loc::current(), "The regional routing rectangle is invalid or outside the die!");
  }

  std::vector<Net>& net_list = RTDM.getDatabase().get_net_list();
  for (Net& net : net_list) {
    if (net.get_pin_list().size() < 2) {
      continue;
    }
    for (Pin& pin : net.get_pin_list()) {
      if (RTUTIL.isInside(real_rect, pin.get_access_point().get_real_coord())) {
        region_route.get_net_idx_set().insert(net.get_net_idx());
        break;
      }
    }
  }
  if (region_route.get_net_idx_set().empty()) {
    RTLOG.error(Loc::current(), "The regional routing rectangle has no net with at least two pins!");
  }
  region_route.set_enable(true);
  RTLOG.info(Loc::current(), "Enabled regional routing in rect ", real_rect.get_ll_x(), ",", real_rect.get_ll_y(), "-", real_rect.get_ur_x(), ",",
             real_rect.get_ur_y(), " for ", region_route.get_net_idx_set().size(), " complete nets across the die");
}

void RTInterface::initNetSteinerLengthMap()
{
  Monitor monitor;
  RTLOG.info(Loc::current(), "Starting...");

  int32_t micron_dbu = RTDM.getDatabase().get_micron_dbu();
  std::vector<Net>& net_list = RTDM.getDatabase().get_net_list();
  std::map<int32_t, double>& net_steiner_length_map = RTDM.getDatabase().get_net_steiner_length_map();
  net_steiner_length_map.clear();

  std::vector<double> steiner_length_list(net_list.size(), 0.0);
#pragma omp parallel for schedule(dynamic, 256)
  for (int32_t net_idx = 0; net_idx < static_cast<int32_t>(net_list.size()); net_idx++) {
    Net& net = net_list[net_idx];
    if (net.get_pin_list().size() < 2) {
      continue;
    }
    std::vector<PlanarCoord> coord_list;
    coord_list.reserve(net.get_pin_list().size());
    for (Pin& pin : net.get_pin_list()) {
      coord_list.push_back(pin.get_access_point().get_real_coord());
    }
    std::ranges::sort(coord_list, CmpPlanarCoordByXASC());
    coord_list.erase(std::unique(coord_list.begin(), coord_list.end()), coord_list.end());
    if (coord_list.size() < 2) {
      continue;
    }
    TBTask tb_task;
    tb_task.set_topo_mode(TBTopoMode::kGeometry);
    tb_task.set_planar_coord_list(coord_list);
    double steiner_length = 0;
    for (Segment<PlanarCoord>& segment : RTTB.getPlanarTopoList(tb_task)) {
      steiner_length += RTUTIL.getManhattanDistance(segment);
    }
    steiner_length_list[net_idx] = steiner_length / micron_dbu;
  }
  for (int32_t net_idx = 0; net_idx < static_cast<int32_t>(net_list.size()); net_idx++) {
    if (steiner_length_list[net_idx] > 0) {
      net_steiner_length_map.emplace_hint(net_steiner_length_map.end(), net_idx, steiner_length_list[net_idx]);
    }
  }
  RTLOG.info(Loc::current(), "Net steiner length num: ", net_steiner_length_map.size());
  RTLOG.info(Loc::current(), "Completed", monitor.getStatsInfo());
}

void RTInterface::destroyRT()
{
  destroyRT(true);
}

void RTInterface::destroyRT(bool write_result)
{
  if (!DataManager::hasInst()) {
    return;
  }
  Monitor monitor;
  RTLOG.info(Loc::current(), "Starting...");

  GDSPlotter::destroyInst();
  DRCEngine::destroyInst();
  TOPOBuilder::destroyInst();
  if (write_result) {
    RTDM.output();
  }
  DataManager::destroyInst();
  RTUTIL.releaseMemory("DataManager");

  RTLOG.info(Loc::current(), "Completed", monitor.getStatsInfo());

  RTLOG.printLogFilePath();
  // clang-format off
  RTLOG.info(Loc::current(), ">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>");
  RTLOG.info(Loc::current(), "_____ ________ ________     _______________________   ________________________  __  ");
  RTLOG.info(Loc::current(), "___(_)___  __ \\___  __/     ___  ____/____  _/___  | / /____  _/__  ___/___  / / / ");
  RTLOG.info(Loc::current(), "__  / __  /_/ /__  /        __  /_     __  /  __   |/ /  __  /  _____ \\ __  /_/ /  ");
  RTLOG.info(Loc::current(), "_  /  _  _, _/ _  /         _  __/    __/ /   _  /|  /  __/ /   ____/ / _  __  /    ");
  RTLOG.info(Loc::current(), "/_/   /_/ |_|  /_/          /_/       /___/   /_/ |_/   /___/   /____/  /_/ /_/     ");
  RTLOG.info(Loc::current(), ">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>");
  // clang-format on
  Logger::destroyInst();
}

#endif

#endif

#if 1  // RT调用外部的API

#if 1  // TopData

#if 1  // input

void RTInterface::input(std::map<std::string, std::any>& config_map)
{
  wrapConfig(config_map);
  wrapDatabase();
}

void RTInterface::wrapConfig(std::map<std::string, std::any>& config_map)
{
  /////////////////////////////////////////////
  RTDM.getConfig().temp_directory_path = RTUTIL.getConfigValue<std::string>(config_map, "-temp_directory_path", "./rt_temp_directory");
  RTDM.getConfig().thread_number = RTUTIL.getConfigValue<int32_t>(config_map, "-thread_number", 128);
  omp_set_num_threads(std::max(RTDM.getConfig().thread_number, 1));
  RTDM.getConfig().bottom_routing_layer = RTUTIL.getConfigValue<std::string>(config_map, "-bottom_routing_layer", "");
  RTDM.getConfig().top_routing_layer = RTUTIL.getConfigValue<std::string>(config_map, "-top_routing_layer", "");
  RTDM.getConfig().output_inter_result = RTUTIL.getConfigValue<int32_t>(config_map, "-output_inter_result", 0);
  Config& cfg = RTDM.getConfig();
  cfg.enable_timing = RTUTIL.getConfigValue<int32_t>(config_map, "-enable_timing", 0);
  cfg.timing_rc_preset = RTUTIL.getConfigValue<std::string>(config_map, "-timing_rc_preset", "");
  if (cfg.timing_rc_preset == "ispd26") {
    cfg.enable_timing_rc_gr = 1;
    cfg.timing_rc_gamma = 3000.0;
    cfg.timing_rc_tau_ns = 0.020;
    cfg.timing_rc_alpha = 10.0;
    cfg.timing_rc_beta_scale = 100.0;
    cfg.timing_rc_eq27 = 1;
    cfg.timing_rc_negative_only = 1;
    cfg.timing_rc_apply_la = 1;
    cfg.timing_rc_apply_sr = 1;
    cfg.timing_rc_sr_priority = 0;
    cfg.timing_rc_driver_rd = 1;
    cfg.timing_rc_tau_gate_ns = 0.0;
    cfg.timing_rc_broad_weight = 0.0;
    cfg.timing_rc_slew_adjoint = 0;
    cfg.timing_rc_cell_slew_scale = 0.0;
    cfg.timing_rc_ema_mu = 1.0;
    cfg.timing_rc_sr_refresh = 0;
    cfg.timing_rc_apply_dr = 0;
  } else if (cfg.timing_rc_preset == "full_thesis" || cfg.timing_rc_preset == "full_thesis_drc"
             || cfg.timing_rc_preset == "master_thesis") {
    const bool strict_drc = (cfg.timing_rc_preset == "full_thesis_drc");
    if (cfg.timing_rc_preset == "master_thesis") {
      cfg.enable_dr_final_opt = 1;
      cfg.enable_dr_typed_feedback = 1;
    }
    cfg.enable_timing_rc_gr = 1;
    cfg.timing_rc_gamma = 3000.0;
    cfg.timing_rc_tau_ns = 0.020;
    cfg.timing_rc_alpha = 10.0;
    cfg.timing_rc_beta_scale = 100.0;
    cfg.timing_rc_eq27 = 1;
    cfg.timing_rc_negative_only = 1;
    cfg.timing_rc_apply_la = 1;
    cfg.timing_rc_apply_sr = 1;
    cfg.timing_rc_sr_priority = 1;
    cfg.timing_rc_driver_rd = 1;
    // Scheme S1: dual-temperature anti-vanishing LSE adjoint
    cfg.timing_rc_tau_gate_ns = 0.100;
    cfg.timing_rc_tau_broad_ns = 0.150;
    cfg.timing_rc_broad_weight = 0.35;
    // Scheme S2: coupled NLDM delay+slew 2D Jacobian reverse-mode adjoint
    cfg.timing_rc_slew_adjoint = 1;
    cfg.timing_rc_cell_slew_scale = 0.35;
    // Scheme S3: zero-extra-STA proximal EMA momentum refresh
    cfg.timing_rc_ema_mu = 0.50;
    cfg.timing_rc_sr_refresh = 1;
    // Scheme D: DRC-safe dual-bounded full-flow DetailedRouter preservation
    cfg.timing_rc_apply_dr = 1;
    cfg.timing_rc_dr_gamma_scale = 2.0;
    cfg.timing_rc_dr_eq27 = 0;
    cfg.timing_rc_dr_priority = 1;
    cfg.timing_rc_dr_refresh = 1;
    cfg.timing_rc_dr_step_cap = strict_drc ? 1.0 : 2.0;
    cfg.timing_rc_dr_anneal = strict_drc ? 0.65 : 0.70;
  } else if (!cfg.timing_rc_preset.empty()) {
    RTLOG.warn(Loc::current(), "Unknown -timing_rc_preset '", cfg.timing_rc_preset,
               "'; valid options: ispd26, full_thesis, full_thesis_drc, master_thesis.");
  }

  cfg.gr_only = RTUTIL.getConfigValue<int32_t>(config_map, "-gr_only", cfg.gr_only);
  cfg.enable_power = RTUTIL.getConfigValue<int32_t>(config_map, "-enable_power", cfg.enable_power);
  cfg.enable_dr_final_opt = RTUTIL.getConfigValue<int32_t>(config_map, "-enable_dr_final_opt", cfg.enable_dr_final_opt);
  cfg.enable_dr_auto_box_size = RTUTIL.getConfigValue<int32_t>(config_map, "-enable_dr_auto_box_size", cfg.enable_dr_auto_box_size);
  cfg.dr_box_size = RTUTIL.getConfigValue<int32_t>(config_map, "-dr_box_size", cfg.dr_box_size);
  cfg.dr_max_iters = RTUTIL.getConfigValue<int32_t>(config_map, "-dr_max_iters", cfg.dr_max_iters);
  cfg.dr_skip_post_refine = RTUTIL.getConfigValue<int32_t>(config_map, "-dr_skip_post_refine", cfg.dr_skip_post_refine);
  cfg.enable_dr_typed_feedback = RTUTIL.getConfigValue<int32_t>(config_map, "-enable_dr_typed_feedback", cfg.enable_dr_typed_feedback);
  cfg.dr_typed_route_step_ratio = RTUTIL.getConfigValue<double>(config_map, "-dr_typed_route_step_ratio", cfg.dr_typed_route_step_ratio);
  cfg.dr_typed_route_cap_ratio = RTUTIL.getConfigValue<double>(config_map, "-dr_typed_route_cap_ratio", cfg.dr_typed_route_cap_ratio);
  cfg.dr_typed_repair_step_ratio = RTUTIL.getConfigValue<double>(config_map, "-dr_typed_repair_step_ratio", cfg.dr_typed_repair_step_ratio);
  cfg.dr_typed_repair_cap_ratio = RTUTIL.getConfigValue<double>(config_map, "-dr_typed_repair_cap_ratio", cfg.dr_typed_repair_cap_ratio);
  cfg.dr_typed_min_obs = RTUTIL.getConfigValue<int32_t>(config_map, "-dr_typed_min_obs", cfg.dr_typed_min_obs);
  cfg.enable_timing_rc_gr = RTUTIL.getConfigValue<int32_t>(config_map, "-enable_timing_rc_gr", cfg.enable_timing_rc_gr);
  cfg.timing_rc_gamma = RTUTIL.getConfigValue<double>(config_map, "-timing_rc_gamma", cfg.timing_rc_gamma);
  cfg.timing_rc_tau_ns = RTUTIL.getConfigValue<double>(config_map, "-timing_rc_tau_ns", cfg.timing_rc_tau_ns);
  cfg.timing_rc_alpha = RTUTIL.getConfigValue<double>(config_map, "-timing_rc_alpha", cfg.timing_rc_alpha);
  cfg.timing_rc_beta_scale = RTUTIL.getConfigValue<double>(config_map, "-timing_rc_beta_scale", cfg.timing_rc_beta_scale);
  cfg.timing_rc_power_weight = RTUTIL.getConfigValue<double>(config_map, "-timing_rc_power_weight", cfg.timing_rc_power_weight);
  cfg.timing_rc_eq27 = RTUTIL.getConfigValue<int32_t>(config_map, "-timing_rc_eq27", cfg.timing_rc_eq27);
  cfg.timing_rc_negative_only = RTUTIL.getConfigValue<int32_t>(config_map, "-timing_rc_negative_only", cfg.timing_rc_negative_only);
  cfg.timing_rc_apply_la = RTUTIL.getConfigValue<int32_t>(config_map, "-timing_rc_apply_la", cfg.timing_rc_apply_la);
  cfg.timing_rc_apply_sr = RTUTIL.getConfigValue<int32_t>(config_map, "-timing_rc_apply_sr", cfg.timing_rc_apply_sr);
  cfg.timing_rc_sr_priority = RTUTIL.getConfigValue<int32_t>(config_map, "-timing_rc_sr_priority", cfg.timing_rc_sr_priority);
  cfg.timing_rc_driver_rd = RTUTIL.getConfigValue<int32_t>(config_map, "-timing_rc_driver_rd", cfg.timing_rc_driver_rd);
  cfg.timing_rc_tau_gate_ns = RTUTIL.getConfigValue<double>(config_map, "-timing_rc_tau_gate_ns", cfg.timing_rc_tau_gate_ns);
  cfg.timing_rc_tau_broad_ns = RTUTIL.getConfigValue<double>(config_map, "-timing_rc_tau_broad_ns", cfg.timing_rc_tau_broad_ns);
  cfg.timing_rc_broad_weight = RTUTIL.getConfigValue<double>(config_map, "-timing_rc_broad_weight", cfg.timing_rc_broad_weight);
  cfg.timing_rc_slew_adjoint = RTUTIL.getConfigValue<int32_t>(config_map, "-timing_rc_slew_adjoint", cfg.timing_rc_slew_adjoint);
  cfg.timing_rc_cell_slew_scale = RTUTIL.getConfigValue<double>(config_map, "-timing_rc_cell_slew_scale", cfg.timing_rc_cell_slew_scale);
  cfg.timing_rc_ema_mu = RTUTIL.getConfigValue<double>(config_map, "-timing_rc_ema_mu", cfg.timing_rc_ema_mu);
  cfg.timing_rc_sr_refresh = RTUTIL.getConfigValue<int32_t>(config_map, "-timing_rc_sr_refresh", cfg.timing_rc_sr_refresh);
  cfg.timing_rc_apply_dr = RTUTIL.getConfigValue<int32_t>(config_map, "-timing_rc_apply_dr", cfg.timing_rc_apply_dr);
  cfg.timing_rc_dr_gamma_scale = RTUTIL.getConfigValue<double>(config_map, "-timing_rc_dr_gamma_scale", cfg.timing_rc_dr_gamma_scale);
  cfg.timing_rc_dr_eq27 = RTUTIL.getConfigValue<int32_t>(config_map, "-timing_rc_dr_eq27", cfg.timing_rc_dr_eq27);
  cfg.timing_rc_dr_priority = RTUTIL.getConfigValue<int32_t>(config_map, "-timing_rc_dr_priority", cfg.timing_rc_dr_priority);
  cfg.timing_rc_dr_refresh = RTUTIL.getConfigValue<int32_t>(config_map, "-timing_rc_dr_refresh", cfg.timing_rc_dr_refresh);
  cfg.timing_rc_dr_step_cap = RTUTIL.getConfigValue<double>(config_map, "-timing_rc_dr_step_cap", cfg.timing_rc_dr_step_cap);
  cfg.timing_rc_dr_anneal = RTUTIL.getConfigValue<double>(config_map, "-timing_rc_dr_anneal", cfg.timing_rc_dr_anneal);
  /////////////////////////////////////////////
}

void RTInterface::wrapDatabase()
{
  wrapDBInfo();
  wrapMicronDBU();
  wrapManufactureGrid();
  wrapDie();
  wrapRow();
  wrapLayerList();
  wrapLayerInfo();
  wrapLayerViaMasterList();
  wrapMacroList();
  wrapMacroObsList();
  wrapNetList();
  wrapObstacleList();
}

void RTInterface::wrapDBInfo()
{
  RTDM.getDatabase().set_design_name(dmInst->get_idb_def_service()->get_design()->get_design_name());
  RTDM.getDatabase().set_lef_file_path_list(dmInst->get_idb_lef_service()->get_lef_files());
  RTDM.getDatabase().set_def_file_path(dmInst->get_idb_def_service()->get_def_file());
}

void RTInterface::wrapMicronDBU()
{
  RTDM.getDatabase().set_micron_dbu(dmInst->get_idb_def_service()->get_design()->get_units()->get_micron_dbu());
}

void RTInterface::wrapManufactureGrid()
{
  RTDM.getDatabase().set_manufacture_grid(dmInst->get_idb_lef_service()->get_layout()->get_munufacture_grid());
}

void RTInterface::wrapDie()
{
  idb::IdbDie* idb_die = dmInst->get_idb_lef_service()->get_layout()->get_die();

  EXTPlanarRect& die = RTDM.getDatabase().get_die();
  die.set_real_ll(idb_die->get_llx(), idb_die->get_lly());
  die.set_real_ur(idb_die->get_urx(), idb_die->get_ury());
}

void RTInterface::wrapRow()
{
  int32_t start_x = INT32_MAX;
  int32_t start_y = INT32_MAX;
  for (idb::IdbRow* idb_row : dmInst->get_idb_def_service()->get_layout()->get_rows()->get_row_list()) {
    start_x = std::min(start_x, idb_row->get_original_coordinate()->get_x());
    start_y = std::min(start_y, idb_row->get_original_coordinate()->get_y());
  }
  Row& row = RTDM.getDatabase().get_row();
  row.set_start_x(start_x);
  row.set_start_y(start_y);
  row.set_height(dmInst->get_idb_def_service()->get_layout()->get_rows()->get_row_height());
}

void RTInterface::wrapLayerList()
{
  std::vector<RoutingLayer>& routing_layer_list = RTDM.getDatabase().get_routing_layer_list();
  std::vector<CutLayer>& cut_layer_list = RTDM.getDatabase().get_cut_layer_list();

  std::vector<idb::IdbLayer*>& idb_layers = dmInst->get_idb_lef_service()->get_layout()->get_layers()->get_layers();
  for (idb::IdbLayer* idb_layer : idb_layers) {
    if (idb_layer->is_routing()) {
      idb::IdbLayerRouting* idb_routing_layer = dynamic_cast<idb::IdbLayerRouting*>(idb_layer);
      RoutingLayer routing_layer;
      routing_layer.set_layer_idx(idb_routing_layer->get_id());
      routing_layer.set_layer_order(idb_routing_layer->get_order());
      routing_layer.set_layer_name(idb_routing_layer->get_name());
      routing_layer.set_prefer_direction(getRTDirectionByDB(idb_routing_layer->get_direction()));
      wrapTrackAxis(routing_layer, idb_routing_layer);
      wrapRoutingDesignRule(routing_layer, idb_routing_layer);
      routing_layer_list.push_back(std::move(routing_layer));
    } else if (idb_layer->is_cut()) {
      idb::IdbLayerCut* idb_cut_layer = dynamic_cast<idb::IdbLayerCut*>(idb_layer);
      CutLayer cut_layer;
      cut_layer.set_layer_idx(idb_cut_layer->get_id());
      cut_layer.set_layer_order(idb_cut_layer->get_order());
      cut_layer.set_layer_name(idb_cut_layer->get_name());
      wrapCutDesignRule(cut_layer, idb_cut_layer);
      cut_layer_list.push_back(std::move(cut_layer));
    }
  }
}

void RTInterface::wrapTrackAxis(RoutingLayer& routing_layer, idb::IdbLayerRouting* idb_layer)
{
  ScaleAxis& track_axis = routing_layer.get_track_axis();

  ScaleGrid x_track_grid;
  x_track_grid.set_start_line(idb_layer->get_offset_x());
  x_track_grid.set_step_length(idb_layer->get_pitch_x());
  track_axis.set_x_grid_list({x_track_grid});

  ScaleGrid y_track_grid;
  y_track_grid.set_start_line(idb_layer->get_offset_y());
  y_track_grid.set_step_length(idb_layer->get_pitch_y());
  track_axis.set_y_grid_list({y_track_grid});
}

void RTInterface::wrapRoutingDesignRule(RoutingLayer& routing_layer, idb::IdbLayerRouting* idb_layer)
{
  // min width
  {
    routing_layer.set_min_width(idb_layer->get_min_width());
  }
  // min area
  {
    routing_layer.set_min_area(idb_layer->get_area());
  }
  // notch
  {
    IdbLayerSpacingNotchLength& idb_notch = idb_layer->get_spacing_notchlength();
    idb::routinglayer::Lef58SpacingNotchlength* idb_lef58_notch = idb_layer->get_lef58_spacing_notchlength().get();
    if (idb_notch.exist()) {
      routing_layer.set_notch_spacing(idb_notch.get_min_spacing());
    } else if (idb_lef58_notch != nullptr) {
      routing_layer.set_notch_spacing(idb_lef58_notch->get_min_spacing());
    } else {
      RTLOG.warn(Loc::current(), "The idb layer ", idb_layer->get_name(), " notch spacing is empty!");
      routing_layer.set_notch_spacing(0);
    }
  }
  // prl
  {
    std::shared_ptr<idb::IdbParallelSpacingTable> idb_spacing_table;
    if (idb_layer->get_spacing_table().get()->get_parallel() != nullptr && idb_layer->get_spacing_table().get()->is_parallel()) {
      idb_spacing_table = idb_layer->get_spacing_table()->get_parallel();
    } else if (idb_layer->get_spacing_list() != nullptr && !idb_layer->get_spacing_table().get()->is_parallel()) {
      idb_spacing_table = idb_layer->get_spacing_table_from_spacing_list()->get_parallel();
    } else {
      RTLOG.warn(Loc::current(), "The idb layer ", idb_layer->get_name(), " spacing table is empty!");
      idb_spacing_table = std::make_shared<idb::IdbParallelSpacingTable>(1, 1);
      idb_spacing_table.get()->set_parallel_length(0, 0);
      idb_spacing_table.get()->set_width(0, 0);
      idb_spacing_table.get()->set_spacing(0, 0, 0);
    }

    SpacingTable& prl_spacing_table = routing_layer.get_prl_spacing_table();
    std::vector<int32_t>& width_list = prl_spacing_table.get_width_list();
    std::vector<int32_t>& parallel_length_list = prl_spacing_table.get_parallel_length_list();
    GridMap<int32_t>& width_parallel_length_map = prl_spacing_table.get_width_parallel_length_map();

    width_list = idb_spacing_table->get_width_list();
    parallel_length_list = idb_spacing_table->get_parallel_length_list();
    width_parallel_length_map.init(width_list.size(), parallel_length_list.size());
    for (int32_t x = 0; x < width_parallel_length_map.get_x_size(); x++) {
      for (int32_t y = 0; y < width_parallel_length_map.get_y_size(); y++) {
        width_parallel_length_map[x][y] = idb_spacing_table->get_spacing_table()[x][y];
      }
    }
  }
  // eol
  {
    if (!idb_layer->get_lef58_spacing_eol_list().empty()) {
      routinglayer::Lef58SpacingEol* idb_spacing_eol = idb_layer->get_lef58_spacing_eol_list().front().get();

      int32_t eol_spacing = idb_spacing_eol->get_eol_space();
      int32_t eol_ete = 0;
      if (idb_spacing_eol->get_end_to_end().has_value()) {
        eol_ete = idb_spacing_eol->get_end_to_end().value().get_end_to_end_space();
      }
      int32_t eol_within = idb_spacing_eol->get_eol_within().value();
      routing_layer.set_eol_spacing(eol_spacing);
      routing_layer.set_eol_ete(eol_ete);
      routing_layer.set_eol_within(eol_within);
    } else {
      RTLOG.warn(Loc::current(), "The idb layer ", idb_layer->get_name(), " eol_spacing is empty!");
      routing_layer.set_eol_spacing(0);
      routing_layer.set_eol_ete(0);
      routing_layer.set_eol_within(0);
    }
  }
}

void RTInterface::wrapCutDesignRule(CutLayer& cut_layer, idb::IdbLayerCut* idb_layer)
{
  // curr layer
  {
    // prl
    std::optional<int32_t> spacing;
    for (const auto* rule : idb_layer->get_spacings()) {
      if (!rule->get_adjacent_cuts().has_value() && !rule->get_has_same_net()) {
        spacing = rule->get_spacing();
      }
    }
    if (spacing.has_value()) {
      cut_layer.set_curr_spacing(*spacing);
      cut_layer.set_curr_prl(0);
      cut_layer.set_curr_prl_spacing(*spacing);
    } else if (!idb_layer->get_lef58_spacing_table().empty()) {
      idb::cutlayer::Lef58SpacingTable* spacing_table = nullptr;
      for (std::shared_ptr<idb::cutlayer::Lef58SpacingTable>& spacing_table_ptr : idb_layer->get_lef58_spacing_table()) {
        if (spacing_table_ptr.get()->get_second_layer().has_value()) {
          continue;
        }
        spacing_table = spacing_table_ptr.get();
      }
      if (spacing_table != nullptr) {
        idb::cutlayer::Lef58SpacingTable::CutSpacing cut_spacing = spacing_table->get_cutclass().get_cut_spacing(0, 0);

        int32_t curr_spacing = cut_spacing.get_cut_spacing1().value();
        int32_t curr_prl = -1 * spacing_table->get_prl().value().get_prl();
        int32_t curr_prl_spacing = cut_spacing.get_cut_spacing2().value();
        cut_layer.set_curr_spacing(curr_spacing);
        cut_layer.set_curr_prl(curr_prl);
        cut_layer.set_curr_prl_spacing(curr_prl_spacing);
      } else {
        RTLOG.warn(Loc::current(), "The idb layer ", idb_layer->get_name(), " curr layer spacing is empty!");
        cut_layer.set_curr_spacing(0);
        cut_layer.set_curr_prl(0);
        cut_layer.set_curr_prl_spacing(0);
      }
    } else {
      RTLOG.warn(Loc::current(), "The idb layer ", idb_layer->get_name(), " curr layer spacing is empty!");
      cut_layer.set_curr_spacing(0);
      cut_layer.set_curr_prl(0);
      cut_layer.set_curr_prl_spacing(0);
    }
    // eol
    if (idb_layer->get_lef58_eol_spacing() != nullptr) {
      idb::cutlayer::Lef58EolSpacing* idb_eol_spacing = idb_layer->get_lef58_eol_spacing().get();

      int32_t curr_eol_spacing = idb_eol_spacing->get_cut_spacing1();
      int32_t curr_eol_prl = -1 * idb_eol_spacing->get_prl();
      int32_t curr_eol_prl_spacing = idb_eol_spacing->get_cut_spacing2();
      cut_layer.set_curr_eol_spacing(curr_eol_spacing);
      cut_layer.set_curr_eol_prl(curr_eol_prl);
      cut_layer.set_curr_eol_prl_spacing(curr_eol_prl_spacing);
    } else {
      RTLOG.warn(Loc::current(), "The idb layer ", idb_layer->get_name(), " eol_spacing is empty!");
      cut_layer.set_curr_eol_spacing(0);
      cut_layer.set_curr_eol_prl(0);
      cut_layer.set_curr_eol_prl_spacing(0);
    }
  }
  cut_layer.set_has_enclosure_edge(!idb_layer->get_lef58_enclosure_edge_list().empty());
  cut_layer.set_has_enclosure_parallel(idb_layer->get_lef58_eol_enclosure() != nullptr);
  // below layer
  {
    // prl
    if (!idb_layer->get_lef58_spacing_table().empty()) {
      idb::cutlayer::Lef58SpacingTable* spacing_table = nullptr;
      for (std::shared_ptr<idb::cutlayer::Lef58SpacingTable>& spacing_table_ptr : idb_layer->get_lef58_spacing_table()) {
        if (!spacing_table_ptr.get()->get_second_layer().has_value()) {
          continue;
        }
        spacing_table = spacing_table_ptr.get();
      }
      if (spacing_table != nullptr) {
        idb::cutlayer::Lef58SpacingTable::CutSpacing cut_spacing = spacing_table->get_cutclass().get_cut_spacing(0, 0);

        int32_t below_spacing = cut_spacing.get_cut_spacing1().value();
        int32_t below_prl = -1 * spacing_table->get_prl().value().get_prl();
        int32_t below_prl_spacing = cut_spacing.get_cut_spacing2().value();
        cut_layer.set_below_spacing(below_spacing);
        cut_layer.set_below_prl(below_prl);
        cut_layer.set_below_prl_spacing(below_prl_spacing);
      } else {
        cut_layer.set_below_spacing(0);
        cut_layer.set_below_prl(0);
        cut_layer.set_below_prl_spacing(0);
        RTLOG.warn(Loc::current(), "The idb layer ", idb_layer->get_name(), " below layer spacing is empty!");
      }
    } else {
      cut_layer.set_below_spacing(0);
      cut_layer.set_below_prl(0);
      cut_layer.set_below_prl_spacing(0);
      RTLOG.warn(Loc::current(), "The idb layer ", idb_layer->get_name(), " below layer spacing is empty!");
    }
  }
}

void RTInterface::wrapLayerInfo()
{
  std::map<int32_t, int32_t>& routing_idb_layer_id_to_idx_map = RTDM.getDatabase().get_routing_idb_layer_id_to_idx_map();
  std::map<int32_t, int32_t>& cut_idb_layer_id_to_idx_map = RTDM.getDatabase().get_cut_idb_layer_id_to_idx_map();
  std::map<std::string, int32_t>& routing_layer_name_to_idx_map = RTDM.getDatabase().get_routing_layer_name_to_idx_map();
  std::map<std::string, int32_t>& cut_layer_name_to_idx_map = RTDM.getDatabase().get_cut_layer_name_to_idx_map();

  std::vector<RoutingLayer>& routing_layer_list = RTDM.getDatabase().get_routing_layer_list();
  for (size_t i = 0; i < routing_layer_list.size(); i++) {
    routing_idb_layer_id_to_idx_map[routing_layer_list[i].get_layer_idx()] = static_cast<int32_t>(i);
    routing_layer_name_to_idx_map[routing_layer_list[i].get_layer_name()] = static_cast<int32_t>(i);
  }
  std::vector<CutLayer>& cut_layer_list = RTDM.getDatabase().get_cut_layer_list();
  for (size_t i = 0; i < cut_layer_list.size(); i++) {
    cut_idb_layer_id_to_idx_map[cut_layer_list[i].get_layer_idx()] = static_cast<int32_t>(i);
    cut_layer_name_to_idx_map[cut_layer_list[i].get_layer_name()] = static_cast<int32_t>(i);
  }

  auto* stack = dmInst->get_idb_lef_service()->get_layout()->get_max_via_stack();
  auto& range = RTDM.getDatabase().get_max_via_stack_routing_range();
  range.reset();
  if (stack != nullptr && !routing_layer_list.empty()) {
    if (stack->is_range()) {
      auto bot_it = routing_layer_name_to_idx_map.find(stack->get_layer_bottom());
      auto top_it = routing_layer_name_to_idx_map.find(stack->get_layer_top());
      if (bot_it != routing_layer_name_to_idx_map.end() && top_it != routing_layer_name_to_idx_map.end()) {
        auto [lo, hi] = std::minmax(bot_it->second, top_it->second);
        range.emplace(lo, hi);
      } else {
        range.emplace(0, static_cast<int32_t>(routing_layer_list.size()) - 1);
      }
    } else {
      range.emplace(0, static_cast<int32_t>(routing_layer_list.size()) - 1);
    }
  }
}

void RTInterface::wrapLayerViaMasterList()
{
  idb::IdbVias* idb_via_list_lib = dmInst->get_idb_lef_service()->get_layout()->get_via_list();
  if (idb_via_list_lib == nullptr) {
    RTLOG.error(Loc::current(), "Via list in tech lef is empty!");
  }

  std::vector<std::vector<ViaMaster>>& layer_via_master_list = RTDM.getDatabase().get_layer_via_master_list();
  std::vector<idb::IdbLayer*> idb_routing_layers = dmInst->get_idb_lef_service()->get_layout()->get_layers()->get_routing_layers();
  layer_via_master_list.resize(idb_routing_layers.size());

  std::vector<idb::IdbVia*>& idb_via_list = idb_via_list_lib->get_via_list();
  for (idb::IdbVia* idb_via : idb_via_list) {
    if (idb_via == nullptr) {
      RTLOG.error(Loc::current(), "The via is empty!");
    }
    if (!idb_via->get_instance()->is_default()) {
      continue;
    }
    ViaMaster via_master;
    via_master.set_via_name(idb_via->get_name());
    idb::IdbViaMaster* idb_via_master = idb_via->get_instance();
    // top enclosure
    idb::IdbLayerShape* idb_shape_top = idb_via_master->get_top_layer_shape();
    idb::IdbLayerRouting* idb_layer_top = dynamic_cast<idb::IdbLayerRouting*>(idb_shape_top->get_layer());
    idb::IdbRect idb_box_top = idb_shape_top->get_bounding_box();
    LayerRect above_enclosure(idb_box_top.get_low_x(), idb_box_top.get_low_y(), idb_box_top.get_high_x(), idb_box_top.get_high_y(), idb_layer_top->get_id());
    via_master.set_above_enclosure(above_enclosure);
    via_master.set_above_direction(getRTDirectionByDB(idb_layer_top->get_direction()));
    // bottom enclosure
    idb::IdbLayerShape* idb_shape_bottom = idb_via_master->get_bottom_layer_shape();
    idb::IdbLayerRouting* idb_layer_bottom = dynamic_cast<idb::IdbLayerRouting*>(idb_shape_bottom->get_layer());
    idb::IdbRect idb_box_bottom = idb_shape_bottom->get_bounding_box();
    LayerRect below_enclosure(idb_box_bottom.get_low_x(), idb_box_bottom.get_low_y(), idb_box_bottom.get_high_x(), idb_box_bottom.get_high_y(),
                              idb_layer_bottom->get_id());
    via_master.set_below_enclosure(below_enclosure);
    via_master.set_below_direction(getRTDirectionByDB(idb_layer_bottom->get_direction()));
    // cut shape
    idb::IdbLayerShape idb_shape_cut = idb_via->get_cut_layer_shape();
    std::vector<PlanarRect>& cut_shape_list = via_master.get_cut_shape_list();
    for (idb::IdbRect* idb_rect : idb_shape_cut.get_rect_list()) {
      PlanarRect cut_shape;
      cut_shape.set_ll(idb_rect->get_low_x(), idb_rect->get_low_y());
      cut_shape.set_ur(idb_rect->get_high_x(), idb_rect->get_high_y());
      cut_shape_list.push_back(cut_shape);
    }
    via_master.set_cut_layer_idx(idb_shape_cut.get_layer()->get_id());
    layer_via_master_list.front().push_back(std::move(via_master));
  }
}

namespace {
// Move only electrically reachable metal into a pin's access shapes. The fixed
// index includes pin shapes, so other nets still see each rectangle exactly once.
void extendPinAccess(Net& net, std::vector<Obstacle>& metal, size_t first, const std::vector<std::pair<size_t, size_t>>& via_landings)
{
  using MetalIndex = bgi::rtree<std::pair<BGRectInt, size_t>, bgi::quadratic<16>>;
  std::map<int32_t, MetalIndex> layers;
  for (size_t i = first; i < metal.size(); ++i) {
    layers[metal[i].get_layer_idx()].insert({RTUTIL.convertToBGRectInt(metal[i].get_real_rect()), i});
  }
  std::unordered_map<size_t, std::pair<size_t, size_t>> vias;
  for (const auto& range : via_landings) {
    for (size_t i = range.first; i < range.second; ++i) {
      vias.emplace(i, range);
    }
  }
  std::vector<bool> reached(metal.size() - first);
  for (auto& pin : net.get_pin_list()) {
    auto& shapes = pin.get_routing_shape_list();
    const auto attach = [&](size_t index) {
      if (!reached[index - first]) {
        reached[index - first] = true;
        shapes.push_back(metal[index]);
      }
    };
    // Newly reached shapes can lead to another leg or a via, in either DEF order.
    for (size_t i = 0; i < shapes.size(); ++i) {
      const auto layer = layers.find(shapes[i].get_layer_idx());
      if (layer == layers.end()) {
        continue;
      }
      const auto box = RTUTIL.convertToBGRectInt(shapes[i].get_real_rect());
      for (auto it = layer->second.qbegin(bgi::intersects(box)); it != layer->second.qend(); ++it) {
        const auto index = it->second;
        if (reached[index - first]) {
          continue;
        }
        attach(index);
        if (auto via = vias.find(index); via != vias.end()) {
          for (size_t j = via->second.first; j < via->second.second; ++j) {
            attach(j);
          }
        }
      }
    }
  }
  size_t next = first;
  for (size_t i = first; i < metal.size(); ++i) {
    if (!reached[i - first]) {
      metal[next++] = metal[i];
    }
  }
  metal.resize(next);
}
}  // namespace

void RTInterface::wrapObstacleList()
{
  Monitor monitor;
  RTLOG.info(Loc::current(), "Starting...");

  std::vector<Obstacle>& routing_obstacle_list = RTDM.getDatabase().get_routing_obstacle_list();
  std::vector<Obstacle>& cut_obstacle_list = RTDM.getDatabase().get_cut_obstacle_list();
  auto* idb_design = dmInst->get_idb_def_service()->get_design();
  std::vector<idb::IdbInstance*>& idb_instance_list = idb_design->get_instance_list()->get_instance_list();
  std::vector<idb::IdbSpecialNet*>& idb_special_net_list = idb_design->get_special_net_list()->get_net_list();
  std::vector<idb::IdbPin*>& idb_io_pin_list = idb_design->get_io_pin_list()->get_pin_list();
  std::unordered_map<idb::IdbNet*, bool> is_skipping_map;
  is_skipping_map.reserve(idb_design->get_net_list()->get_num() + 1);
  auto should_skip = [&](idb::IdbNet* idb_net) {
    auto [iter, inserted] = is_skipping_map.try_emplace(idb_net);
    if (inserted) {
      iter->second = isSkipping(idb_net, false);
    }
    return iter->second;
  };
  std::vector<idb::IdbLayer*> idb_routing_layer_list = dmInst->get_idb_lef_service()->get_layout()->get_layers()->get_routing_layers();
  std::vector<int32_t> active_routing_layer_id_list;
  if (!idb_routing_layer_list.empty()) {
    int32_t bottom_layer_idx = 0;
    int32_t top_layer_idx = static_cast<int32_t>(idb_routing_layer_list.size()) - 1;
    std::string& bottom_routing_layer = RTDM.getConfig().bottom_routing_layer;
    std::string& top_routing_layer = RTDM.getConfig().top_routing_layer;
    for (int32_t layer_idx = 0; layer_idx < static_cast<int32_t>(idb_routing_layer_list.size()); layer_idx++) {
      if (!bottom_routing_layer.empty() && idb_routing_layer_list[layer_idx]->get_name() == bottom_routing_layer) {
        bottom_layer_idx = layer_idx;
      }
      if (!top_routing_layer.empty() && idb_routing_layer_list[layer_idx]->get_name() == top_routing_layer) {
        top_layer_idx = layer_idx;
      }
    }
    for (int32_t layer_idx = bottom_layer_idx; layer_idx <= top_layer_idx; layer_idx++) {
      active_routing_layer_id_list.push_back(idb_routing_layer_list[layer_idx]->get_id());
    }
  }

  size_t total_routing_obstacle_num = 0;
  size_t total_cut_obstacle_num = 0;
  {
    // instance
    for (idb::IdbInstance* idb_instance : idb_instance_list) {
      // instance obs
      for (idb::IdbLayerShape* obs_box : idb_instance->get_obs_box_list()) {
        if (obs_box->get_layer() == nullptr) {
          // RTLOG.warn(Loc::current(), "The obs box layer is empty for instance ", idb_instance->get_name());
          continue;
        }
        if (obs_box->get_layer()->is_routing()) {
          total_routing_obstacle_num += obs_box->get_rect_list().size();
        } else if (obs_box->get_layer()->is_cut()) {
          total_cut_obstacle_num += obs_box->get_rect_list().size();
        }
      }
      // instance pin without net
      for (idb::IdbPin* idb_pin : idb_instance->get_pin_list()->get_pin_list()) {
        if (!should_skip(idb_pin->get_net())) {
          continue;
        }
        for (idb::IdbLayerShape* port_box : idb_pin->get_port_box_list()) {
          if (port_box->get_layer()->is_routing()) {
            total_routing_obstacle_num += port_box->get_rect_list().size();
          } else if (port_box->get_layer()->is_cut()) {
            total_cut_obstacle_num += port_box->get_rect_list().size();
          }
        }
        for (idb::IdbVia* idb_via : idb_pin->get_via_list()) {
          total_routing_obstacle_num += 2;
          total_cut_obstacle_num += idb_via->get_cut_layer_shape().get_rect_list().size();
        }
      }
    }
    // special net
    for (idb::IdbSpecialNet* idb_net : idb_special_net_list) {
      for (idb::IdbSpecialWire* idb_wire : idb_net->get_wire_list()->get_wire_list()) {
        for (idb::IdbSpecialWireSegment* idb_segment : idb_wire->get_segment_list()) {
          total_routing_obstacle_num += idb_segment->get_metal_rects().size();
          for (auto* via : idb_segment->get_via_list()) {
            idb::IdbViaMaster* via_master = via->get_instance();
            total_routing_obstacle_num += via_master->get_top_layer_shape()->get_rect_list().size();
            total_routing_obstacle_num += via_master->get_bottom_layer_shape()->get_rect_list().size();
            total_cut_obstacle_num += via_master->get_cut_layer_shape()->get_rect_list().size();
          }
        }
      }
    }
    // io pin without net
    for (idb::IdbPin* idb_io_pin : idb_io_pin_list) {
      if (!should_skip(idb_io_pin->get_net())) {
        continue;
      }
      for (idb::IdbLayerShape* port_box : idb_io_pin->get_port_box_list()) {
        if (port_box->get_layer()->is_routing()) {
          total_routing_obstacle_num += port_box->get_rect_list().size();
        } else if (port_box->get_layer()->is_cut()) {
          total_cut_obstacle_num += port_box->get_rect_list().size();
        }
      }
    }
    // def routing blockage
    for (idb::IdbBlockage* idb_blockage : idb_design->get_blockage_list()->get_blockage_list()) {
      if (idb_blockage == nullptr || !idb_blockage->is_routing_blockage()) {
        continue;
      }
      auto* idb_routing_blockage = dynamic_cast<idb::IdbRoutingBlockage*>(idb_blockage);
      if (idb_routing_blockage == nullptr || idb_routing_blockage->get_layer() == nullptr || !idb_routing_blockage->get_layer()->is_routing()) {
        continue;
      }
      total_routing_obstacle_num += idb_routing_blockage->get_rect_list().size();
    }
  }
  routing_obstacle_list.reserve(total_routing_obstacle_num);
  cut_obstacle_list.reserve(total_cut_obstacle_num);
  {
    // instance
    std::map<int32_t, std::vector<PlanarRect>> macro_routing_obs;
    for (idb::IdbInstance* idb_instance : idb_instance_list) {
      // instance obs
      idb::IdbCellMaster* cell_master = idb_instance->get_cell_master();
      const bool is_block = cell_master != nullptr && cell_master->is_block();
      const bool normalize_obs = cell_master != nullptr && (is_block || cell_master->is_pad() || cell_master->is_ring() || cell_master->is_cover());
      for (idb::IdbLayerShape* obs_box : idb_instance->get_obs_box_list()) {
        auto* layer = obs_box->get_layer();
        if (layer == nullptr) {
          continue;
        }
        if (normalize_obs && layer->is_routing()) {
          auto& raw_rects = macro_routing_obs[layer->get_id()];
          for (idb::IdbRect* rect : obs_box->get_rect_list()) {
            raw_rects.emplace_back(rect->get_low_x(), rect->get_low_y(), rect->get_high_x(), rect->get_high_y());
          }
          continue;
        }
        for (idb::IdbRect* rect : obs_box->get_rect_list()) {
          Obstacle obstacle;
          obstacle.set_real_ll(rect->get_low_x(), rect->get_low_y());
          obstacle.set_real_ur(rect->get_high_x(), rect->get_high_y());
          obstacle.set_layer_idx(layer->get_id());
          if (layer->is_routing()) {
            routing_obstacle_list.push_back(obstacle);
          } else if (layer->is_cut()) {
            cut_obstacle_list.push_back(obstacle);
          }
        }
      }
      if (normalize_obs) {
        for (const auto& [layer_id, raw_rects] : macro_routing_obs) {
          bool fell_back = false;
          const auto normalized = RTUTIL.normalizeMacroRoutingObstacles(raw_rects, &fell_back);
          if (fell_back) {
            RTLOG.warn(Loc::current(), "Routing OBS component fallback for instance ", idb_instance->get_name(), " on layer ", layer_id);
          }
          for (const PlanarRect& rect : normalized) {
            Obstacle& obstacle = routing_obstacle_list.emplace_back();
            obstacle.set_real_rect(rect);
            obstacle.set_layer_idx(layer_id);
          }
        }
        macro_routing_obs.clear();
      }
      // instance pin without net
      for (idb::IdbPin* idb_pin : idb_instance->get_pin_list()->get_pin_list()) {
        if (!should_skip(idb_pin->get_net())) {
          continue;
        }
        for (idb::IdbLayerShape* port_box : idb_pin->get_port_box_list()) {
          for (idb::IdbRect* rect : port_box->get_rect_list()) {
            Obstacle obstacle;
            obstacle.set_real_ll(rect->get_low_x(), rect->get_low_y());
            obstacle.set_real_ur(rect->get_high_x(), rect->get_high_y());
            obstacle.set_layer_idx(port_box->get_layer()->get_id());
            if (port_box->get_layer()->is_routing()) {
              routing_obstacle_list.push_back(obstacle);
            } else if (port_box->get_layer()->is_cut()) {
              cut_obstacle_list.push_back(obstacle);
            }
          }
        }
        for (idb::IdbVia* idb_via : idb_pin->get_via_list()) {
          {
            idb::IdbLayerShape idb_shape_top = idb_via->get_top_layer_shape();
            idb::IdbRect idb_box_top = idb_shape_top.get_bounding_box();
            Obstacle obstacle;
            obstacle.set_real_ll(idb_box_top.get_low_x(), idb_box_top.get_low_y());
            obstacle.set_real_ur(idb_box_top.get_high_x(), idb_box_top.get_high_y());
            obstacle.set_layer_idx(idb_shape_top.get_layer()->get_id());
            routing_obstacle_list.push_back(obstacle);
          }
          {
            idb::IdbLayerShape idb_shape_bottom = idb_via->get_bottom_layer_shape();
            idb::IdbRect idb_box_bottom = idb_shape_bottom.get_bounding_box();
            Obstacle obstacle;
            obstacle.set_real_ll(idb_box_bottom.get_low_x(), idb_box_bottom.get_low_y());
            obstacle.set_real_ur(idb_box_bottom.get_high_x(), idb_box_bottom.get_high_y());
            obstacle.set_layer_idx(idb_shape_bottom.get_layer()->get_id());
            routing_obstacle_list.push_back(obstacle);
          }
          idb::IdbLayerShape idb_shape_cut = idb_via->get_cut_layer_shape();
          for (idb::IdbRect* idb_rect : idb_shape_cut.get_rect_list()) {
            Obstacle obstacle;
            obstacle.set_real_ll(idb_rect->get_low_x(), idb_rect->get_low_y());
            obstacle.set_real_ur(idb_rect->get_high_x(), idb_rect->get_high_y());
            obstacle.set_layer_idx(idb_shape_cut.get_layer()->get_id());
            cut_obstacle_list.push_back(obstacle);
          }
        }
      }
      // 按照macro的obs边界切块，如果某个块只有一层可用，也设置为obs
      if (!is_block || active_routing_layer_id_list.empty()) {
        continue;
      }
      idb_instance->set_bounding_box();
      idb::IdbRect* idb_bbox = idb_instance->get_bounding_box();
      if (idb_bbox == nullptr) {
        continue;
      }
      PlanarRect body_rect(idb_bbox->get_low_x(), idb_bbox->get_low_y(), idb_bbox->get_high_x(), idb_bbox->get_high_y());
      std::map<int32_t, std::vector<PlanarRect>> routing_obs_rect_list_map;
      std::vector<int32_t> x_coord_list = {body_rect.get_ll_x(), body_rect.get_ur_x()};
      std::vector<int32_t> y_coord_list = {body_rect.get_ll_y(), body_rect.get_ur_y()};
      for (idb::IdbLayerShape* obs_box : idb_instance->get_obs_box_list()) {
        int32_t layer_id = obs_box == nullptr || obs_box->get_layer() == nullptr ? -1 : static_cast<int32_t>(obs_box->get_layer()->get_id());
        if (layer_id == -1 || !obs_box->get_layer()->is_routing() || !RTUTIL.exist(active_routing_layer_id_list, layer_id)) {
          continue;
        }
        for (idb::IdbRect* idb_rect : obs_box->get_rect_list()) {
          PlanarRect obs_rect(idb_rect->get_low_x(), idb_rect->get_low_y(), idb_rect->get_high_x(), idb_rect->get_high_y());
          if (!RTUTIL.isOpenOverlap(body_rect, obs_rect)) {
            continue;
          }
          PlanarRect overlap_rect = RTUTIL.getOverlap(body_rect, obs_rect);
          routing_obs_rect_list_map[layer_id].push_back(overlap_rect);
          x_coord_list.push_back(overlap_rect.get_ll_x());
          x_coord_list.push_back(overlap_rect.get_ur_x());
          y_coord_list.push_back(overlap_rect.get_ll_y());
          y_coord_list.push_back(overlap_rect.get_ur_y());
        }
      }
      std::ranges::sort(x_coord_list);
      x_coord_list.erase(std::ranges::unique(x_coord_list).begin(), x_coord_list.end());
      std::ranges::sort(y_coord_list);
      y_coord_list.erase(std::ranges::unique(y_coord_list).begin(), y_coord_list.end());
      for (int32_t x_idx = 0; x_idx + 1 < static_cast<int32_t>(x_coord_list.size()); x_idx++) {
        for (int32_t y_idx = 0; y_idx + 1 < static_cast<int32_t>(y_coord_list.size()); y_idx++) {
          PlanarRect grid_rect(x_coord_list[x_idx], y_coord_list[y_idx], x_coord_list[x_idx + 1], y_coord_list[y_idx + 1]);
          std::vector<int32_t> available_layer_id_list;
          for (int32_t layer_id : active_routing_layer_id_list) {
            bool is_blocked = false;
            for (PlanarRect& obs_rect : routing_obs_rect_list_map[layer_id]) {
              if (RTUTIL.isOpenOverlap(grid_rect, obs_rect)) {
                is_blocked = true;
                break;
              }
            }
            if (!is_blocked) {
              available_layer_id_list.push_back(layer_id);
            }
          }
          if (available_layer_id_list.size() != 1) {
            continue;
          }
          Obstacle obstacle;
          obstacle.set_real_rect(grid_rect);
          obstacle.set_layer_idx(available_layer_id_list.front());
          routing_obstacle_list.push_back(obstacle);
        }
      }
    }
    auto& nets = RTDM.getDatabase().get_net_list();
    const auto add_fixed = [&](auto* wires, int32_t owner) {
      const auto first = routing_obstacle_list.size();
      std::vector<std::pair<size_t, size_t>> via_landings;
      const auto append = [&](idb::IdbLayer* layer, const idb::IdbRect& rect) {
        if (!layer || (!layer->is_routing() && !layer->is_cut())) {
          return;
        }
        auto& obstacle = (layer->is_routing() ? routing_obstacle_list : cut_obstacle_list).emplace_back();
        obstacle.set_net_idx(owner);
        obstacle.set_layer_idx(layer->get_id());
        obstacle.set_real_ll(rect.get_low_x(), rect.get_low_y());
        obstacle.set_real_ur(rect.get_high_x(), rect.get_high_y());
      };
      for (auto* wire : wires->get_wire_list()) {
        if (!wire)
          continue;
        visitWireShapes(*wire, append, [&](idb::IdbVia& via) {
          const auto start = routing_obstacle_list.size();
          visitViaShapes(via, append);
          if (owner >= 0 && start < routing_obstacle_list.size()) {
            via_landings.emplace_back(start, routing_obstacle_list.size());
          }
        });
      }
      if (owner >= 0) {
        extendPinAccess(nets[owner], routing_obstacle_list, first, via_landings);
      }
    };
    for (auto* net : idb_special_net_list) {
      add_fixed(net->get_wire_list(), -1);
    }
    // Use the same dense indices as buildNetList, including when DEF nets were skipped.
    for (size_t idx = 0; idx < nets.size(); ++idx) {
      auto* net = nets[idx].get_idb_net();
      if (net->get_wire_list()->has_fixed_wire()) {
        add_fixed(net->get_wire_list(), static_cast<int32_t>(idx));
      }
      if (net->has_special_wires()) {
        add_fixed(net->get_special_wire_list(), static_cast<int32_t>(idx));
      }
    }
    for (auto* net : idb_design->get_net_list()->get_net_list()) {
      if ((net->has_special_wires() || net->get_wire_list()->get_num()) && should_skip(net)) {
        // Skipped nets receive no replacement. Both sections remain fixed.
        add_fixed(net->get_wire_list(), -1);
        add_fixed(net->get_special_wire_list(), -1);
      }
    }
    // io pin without net
    for (idb::IdbPin* idb_io_pin : idb_io_pin_list) {
      if (!should_skip(idb_io_pin->get_net())) {
        continue;
      }
      for (idb::IdbLayerShape* port_box : idb_io_pin->get_port_box_list()) {
        for (idb::IdbRect* rect : port_box->get_rect_list()) {
          Obstacle obstacle;
          obstacle.set_real_ll(rect->get_low_x(), rect->get_low_y());
          obstacle.set_real_ur(rect->get_high_x(), rect->get_high_y());
          obstacle.set_layer_idx(port_box->get_layer()->get_id());
          if (port_box->get_layer()->is_routing()) {
            routing_obstacle_list.push_back(obstacle);
          } else if (port_box->get_layer()->is_cut()) {
            cut_obstacle_list.push_back(obstacle);
          }
        }
      }
    }
    // def routing blockage
    for (idb::IdbBlockage* idb_blockage : idb_design->get_blockage_list()->get_blockage_list()) {
      if (idb_blockage == nullptr || !idb_blockage->is_routing_blockage()) {
        continue;
      }
      auto* idb_routing_blockage = dynamic_cast<idb::IdbRoutingBlockage*>(idb_blockage);
      if (idb_routing_blockage == nullptr || idb_routing_blockage->get_layer() == nullptr || !idb_routing_blockage->get_layer()->is_routing()) {
        continue;
      }
      GTLPolySetInt blockage_polyset;
      for (idb::IdbRect* rect : idb_routing_blockage->get_rect_list()) {
        blockage_polyset += GTLRectInt(rect->get_low_x(), rect->get_low_y(), rect->get_high_x(), rect->get_high_y());
      }
      idb::IdbInstance* idb_instance = idb_routing_blockage->get_instance();
      if (idb_instance != nullptr) {
        GTLPolySetInt pin_polyset;
        for (idb::IdbPin* idb_pin : idb_instance->get_pin_list()->get_pin_list()) {
          for (idb::IdbLayerShape* port_box : idb_pin->get_port_box_list()) {
            if (port_box->get_layer() != idb_routing_blockage->get_layer()) {
              continue;
            }
            for (idb::IdbRect* rect : port_box->get_rect_list()) {
              pin_polyset += GTLRectInt(rect->get_low_x(), rect->get_low_y(), rect->get_high_x(), rect->get_high_y());
            }
          }
          for (idb::IdbVia* idb_via : idb_pin->get_via_list()) {
            for (idb::IdbLayerShape via_shape : {idb_via->get_top_layer_shape(), idb_via->get_bottom_layer_shape()}) {
              if (via_shape.get_layer() != idb_routing_blockage->get_layer()) {
                continue;
              }
              idb::IdbRect via_box = via_shape.get_bounding_box();
              pin_polyset += GTLRectInt(via_box.get_low_x(), via_box.get_low_y(), via_box.get_high_x(), via_box.get_high_y());
            }
          }
        }
        blockage_polyset -= pin_polyset;
      }
      std::vector<GTLRectInt> blockage_rect_list;
      gtl::get_max_rectangles(blockage_rect_list, blockage_polyset);
      for (GTLRectInt& rect : blockage_rect_list) {
        Obstacle obstacle;
        obstacle.set_real_ll(gtl::xl(rect), gtl::yl(rect));
        obstacle.set_real_ur(gtl::xh(rect), gtl::yh(rect));
        obstacle.set_layer_idx(idb_routing_blockage->get_layer()->get_id());
        routing_obstacle_list.push_back(obstacle);
      }
    }
  }
  RTLOG.info(Loc::current(), "Completed", monitor.getStatsInfo());
}

void RTInterface::wrapMacroList()
{
  Monitor monitor;
  RTLOG.info(Loc::current(), "Starting...");

  std::vector<Macro>& macro_list = RTDM.getDatabase().get_macro_list();
  auto* idb_design = dmInst->get_idb_def_service()->get_design();
  std::vector<idb::IdbInstance*>& idb_instance_list = idb_design->get_instance_list()->get_instance_list();

  size_t total_macro_num = 0;
  for (idb::IdbInstance* idb_instance : idb_instance_list) {
    if (idb_instance != nullptr && idb_instance->get_cell_master() != nullptr && idb_instance->get_cell_master()->is_block()) {
      total_macro_num++;
    }
  }
  macro_list.reserve(total_macro_num);

  for (idb::IdbInstance* idb_instance : idb_instance_list) {
    if (idb_instance == nullptr || idb_instance->get_cell_master() == nullptr || !idb_instance->get_cell_master()->is_block()) {
      continue;
    }
    idb::IdbCellMaster* idb_cell_master = idb_instance->get_cell_master();
    if (idb_cell_master->has_macro_property()) {
      for (idb::macro::ObsSpacing& obs_spacing : idb_cell_master->get_macro_property()->get_obs_spacing_list()) {
        RTLOG.info(Loc::current(), "macro ", idb_cell_master->get_name(), " obs spacing ", obs_spacing.get_layer()->get_name(),
                   " = ", obs_spacing.get_min_spacing());
      }
    } else {
      RTLOG.info(Loc::current(), "macro ", idb_cell_master->get_name(), " obs spacing is empty!");
    }
    idb_instance->set_bounding_box();
    idb::IdbRect* idb_bbox = idb_instance->get_bounding_box();
    if (idb_bbox == nullptr) {
      continue;
    }

    PlanarRect body_rect(idb_bbox->get_low_x(), idb_bbox->get_low_y(), idb_bbox->get_high_x(), idb_bbox->get_high_y());

    Macro macro;
    macro.set_inst_name(idb_instance->get_name());
    macro.set_body_rect(body_rect);
    macro.set_is_placed(idb_instance->is_fixed() || idb_instance->is_cover() || idb_instance->is_placed());
    macro.set_placement_body_rect(body_rect);
    macro_list.push_back(std::move(macro));
  }

  RTLOG.info(Loc::current(), "Completed", monitor.getStatsInfo());
}

void RTInterface::wrapMacroObsList()
{
  Monitor monitor;
  RTLOG.info(Loc::current(), "Starting...");

  std::vector<MacroObs>& macro_obs_list = RTDM.getDatabase().get_macro_obs_list();
  auto* idb_design = dmInst->get_idb_def_service()->get_design();
  std::vector<idb::IdbInstance*>& idb_instance_list = idb_design->get_instance_list()->get_instance_list();

  for (idb::IdbInstance* idb_instance : idb_instance_list) {
    if (idb_instance == nullptr || idb_instance->get_cell_master() == nullptr || !idb_instance->get_cell_master()->is_block()) {
      continue;
    }
    idb::IdbCellMaster* idb_cell_master = idb_instance->get_cell_master();
    if (!idb_cell_master->has_macro_property()) {
      continue;
    }
    idb::macro::MacroProperty* macro_property = idb_cell_master->get_macro_property();
    MacroObs macro_obs;
    for (idb::IdbLayerShape* obs_box : idb_instance->get_obs_box_list()) {
      if (obs_box->get_layer() == nullptr) {
        continue;
      }
      if (!obs_box->get_layer()->is_routing() && !obs_box->get_layer()->is_cut()) {
        continue;
      }
      idb::macro::ObsSpacing* obs_spacing = macro_property->find_obs_spacing(obs_box->get_layer());
      if (obs_spacing == nullptr || obs_spacing->get_min_spacing() <= 0) {
        continue;
      }
      MacroObsLayer macro_obs_layer;
      macro_obs_layer.layer_idx = obs_box->get_layer()->get_id();
      macro_obs_layer.is_routing = obs_box->get_layer()->is_routing();
      macro_obs_layer.min_spacing = obs_spacing->get_min_spacing();
      idb::IdbRect bounding_box = obs_box->get_bounding_box();
      macro_obs_layer.bounding_box
          = PlanarRect(bounding_box.get_low_x(), bounding_box.get_low_y(), bounding_box.get_high_x(), bounding_box.get_high_y());
      for (idb::IdbRect* rect : obs_box->get_rect_list()) {
        macro_obs_layer.obs_rect_list.emplace_back(rect->get_low_x(), rect->get_low_y(), rect->get_high_x(), rect->get_high_y());
      }
      macro_obs.obs_layer_list.push_back(std::move(macro_obs_layer));
    }
    if (macro_obs.obs_layer_list.empty()) {
      continue;
    }
    macro_obs_list.push_back(std::move(macro_obs));
  }

  RTLOG.info(Loc::current(), "Completed", monitor.getStatsInfo());
}

void RTInterface::wrapNetList()
{
  Monitor monitor;
  RTLOG.info(Loc::current(), "Starting...");

  std::vector<Net>& net_list = RTDM.getDatabase().get_net_list();
  std::vector<idb::IdbNet*>& idb_net_list = dmInst->get_idb_def_service()->get_design()->get_net_list()->get_net_list();

  std::vector<idb::IdbNet*> valid_idb_net_list;
  {
    valid_idb_net_list.reserve(idb_net_list.size());
    for (idb::IdbNet* idb_net : idb_net_list) {
      if (isSkipping(idb_net, true)) {
        continue;
      }
      valid_idb_net_list.push_back(idb_net);
    }
  }
  net_list.resize(valid_idb_net_list.size());
#pragma omp parallel for
  for (size_t i = 0; i < valid_idb_net_list.size(); i++) {
    idb::IdbNet* valid_idb_net = valid_idb_net_list[i];
    Net& net = net_list[i];
    net.set_idb_net(valid_idb_net);
    net.set_net_name(valid_idb_net->get_net_name());
    net.set_connect_type(getRTConnectTypeByDB(valid_idb_net->get_connect_type()));
    wrapPinList(net, valid_idb_net);
    wrapDrivenPin(net, valid_idb_net);
  }
  RTLOG.info(Loc::current(), "Completed", monitor.getStatsInfo());
}

bool RTInterface::isSkipping(idb::IdbNet* idb_net, bool with_log)
{
  if (idb_net == nullptr) {
    return true;
  }
  bool has_io_pin = false;
  if (idb_net->has_io_pins() && idb_net->get_io_pins()->get_pin_num() == 1) {
    has_io_pin = true;
  }
  bool has_io_cell = false;
  if (idb_net->get_instance_list() != nullptr) {
    std::vector<idb::IdbInstance*>& idb_instance_list = idb_net->get_instance_list()->get_instance_list();
    if (idb_instance_list.size() == 1) {
      auto* instance = idb_instance_list.front();
      auto* cell_master = instance == nullptr ? nullptr : instance->get_cell_master();
      has_io_cell = cell_master != nullptr && cell_master->is_pad();
    }
  }
  if (has_io_pin && has_io_cell) {
    return true;
  }

  int32_t pin_num = 0;
  for (idb::IdbPin* idb_pin : idb_net->get_instance_pin_list()->get_pin_list()) {
    if (idb_pin == nullptr || idb_pin->get_term() == nullptr || idb_pin->get_term()->get_port_number() <= 0) {
      continue;
    }
    pin_num++;
  }
  for (idb::IdbPin* idb_pin : idb_net->get_io_pins()->get_pin_list()) {
    if (idb_pin == nullptr || idb_pin->get_term() == nullptr || idb_pin->get_term()->get_port_number() <= 0) {
      continue;
    }
    pin_num++;
  }
  if (pin_num <= 1) {
    return true;
  } else if (pin_num >= 500) {
    if (with_log) {
      RTLOG.warn(Loc::current(), "The ultra large net: ", idb_net->get_net_name(), " has ", pin_num, " pins!");
    }
  }
  return preserveFixedRouting(*idb_net);
}

void RTInterface::wrapPinList(Net& net, idb::IdbNet* idb_net)
{
  std::vector<Pin>& pin_list = net.get_pin_list();

  for (idb::IdbPin* idb_pin : idb_net->get_instance_pin_list()->get_pin_list()) {
    if (idb_pin->get_term()->get_port_number() <= 0) {
      continue;
    }
    Pin pin;
    idb::IdbInstance* idb_inst = idb_pin->get_instance();
    idb::IdbCellMaster* cell_master = idb_inst->get_cell_master();
    pin.set_pin_name(idb_inst->get_name() + ":" + idb_pin->get_pin_name());
    pin.set_inst_name(idb_inst->get_name());
    pin.set_cell_master_name(cell_master->get_name());
    pin.set_orient(static_cast<int32_t>(idb_inst->get_orient()));
    pin.set_inst_origin(PlanarCoord(idb_inst->get_coordinate()->get_x(), idb_inst->get_coordinate()->get_y()));
    pin.set_local_pin_name(idb_pin->get_pin_name());
    pin.set_is_core(cell_master->is_core());
    wrapPinShapeList(pin, idb_pin);
    pin.set_is_macro(cell_master->is_block());
    pin.set_is_pad(cell_master->is_pad());
    if (pin.get_is_macro() || pin.get_is_pad()) {
      idb_inst->set_bounding_box();
      idb::IdbRect* inst_bbox = idb_inst->get_bounding_box();
      if (inst_bbox != nullptr) {
        pin.set_inst_bbox(PlanarRect(inst_bbox->get_low_x(), inst_bbox->get_low_y(), inst_bbox->get_high_x(), inst_bbox->get_high_y()));
        MacroPinEdge macro_pin_edge = getMacroPinEdge(pin);
        pin.set_macro_pin_edge(macro_pin_edge);
        if (macro_pin_edge == MacroPinEdge::kNorth || macro_pin_edge == MacroPinEdge::kSouth) {
          pin.set_preferred_escape_direction(Direction::kVertical);
        } else if (macro_pin_edge == MacroPinEdge::kEast || macro_pin_edge == MacroPinEdge::kWest) {
          pin.set_preferred_escape_direction(Direction::kHorizontal);
        }
        pin.set_preferred_conn_layer_idx(getPreferredConnLayerIdx(pin));
      }
    }
    pin_list.push_back(std::move(pin));
  }
  for (idb::IdbPin* idb_pin : idb_net->get_io_pins()->get_pin_list()) {
    if (idb_pin->get_term()->get_port_number() <= 0) {
      continue;
    }
    Pin pin;
    pin.set_pin_name(idb_pin->get_pin_name());
    pin.set_is_core(false);
    wrapPinShapeList(pin, idb_pin);
    pin_list.push_back(std::move(pin));
  }
}

void RTInterface::wrapPinShapeList(Pin& pin, idb::IdbPin* idb_pin)
{
  std::vector<EXTLayerRect>& routing_shape_list = pin.get_routing_shape_list();
  std::vector<EXTLayerRect>& cut_shape_list = pin.get_cut_shape_list();

  const auto append = [&](idb::IdbLayerShape& shape) {
    auto* layer = shape.get_layer();
    if (!layer || (!layer->is_routing() && !layer->is_cut())) {
      return;
    }
    for (auto* rect : shape.get_rect_list()) {
      auto& pin_shape = (layer->is_routing() ? routing_shape_list : cut_shape_list).emplace_back();
      pin_shape.set_real_ll(rect->get_low_x(), rect->get_low_y());
      pin_shape.set_real_ur(rect->get_high_x(), rect->get_high_y());
      pin_shape.set_layer_idx(layer->get_id());
    }
  };
  for (auto* shape : idb_pin->get_port_box_list()) {
    append(*shape);
  }
  for (auto* via : idb_pin->get_via_list()) {
    // The gap between separate via enclosures cannot seed access to a trunk.
    auto top = via->get_top_layer_shape();
    auto bottom = via->get_bottom_layer_shape();
    auto cut = via->get_cut_layer_shape();
    append(top);
    append(bottom);
    append(cut);
  }
}

MacroPinEdge RTInterface::getMacroPinEdge(Pin& pin)
{
  PlanarRect& inst_bbox = pin.get_inst_bbox();
  int32_t north_count = 0;
  int32_t south_count = 0;
  int32_t east_count = 0;
  int32_t west_count = 0;

  for (EXTLayerRect& pin_shape : pin.get_routing_shape_list()) {
    int32_t north_dist = inst_bbox.get_ur_y() - pin_shape.get_real_ur_y();
    int32_t south_dist = pin_shape.get_real_ll_y() - inst_bbox.get_ll_y();
    int32_t east_dist = inst_bbox.get_ur_x() - pin_shape.get_real_ur_x();
    int32_t west_dist = pin_shape.get_real_ll_x() - inst_bbox.get_ll_x();
    int32_t min_dist = std::min({north_dist, south_dist, east_dist, west_dist});
    if (north_dist == min_dist) {
      north_count++;
    } else if (south_dist == min_dist) {
      south_count++;
    } else if (east_dist == min_dist) {
      east_count++;
    } else {
      west_count++;
    }
  }

  int32_t max_count = std::max({north_count, south_count, east_count, west_count});
  if (max_count == 0) {
    return MacroPinEdge::kNone;
  }
  if (north_count == max_count) {
    return MacroPinEdge::kNorth;
  }
  if (south_count == max_count) {
    return MacroPinEdge::kSouth;
  }
  if (east_count == max_count) {
    return MacroPinEdge::kEast;
  }
  return MacroPinEdge::kWest;
}

int32_t RTInterface::getPreferredConnLayerIdx(Pin& pin)
{
  std::vector<RoutingLayer>& routing_layer_list = RTDM.getDatabase().get_routing_layer_list();
  Direction preferred_direction = pin.get_preferred_escape_direction();
  int32_t best_layer_idx = -1;
  int32_t best_layer_order = -1;
  int32_t fallback_layer_idx = -1;
  int32_t fallback_layer_order = -1;

  for (EXTLayerRect& pin_shape : pin.get_routing_shape_list()) {
    for (RoutingLayer& routing_layer : routing_layer_list) {
      if (routing_layer.get_layer_idx() != pin_shape.get_layer_idx()) {
        continue;
      }
      if (routing_layer.get_layer_order() > fallback_layer_order) {
        fallback_layer_order = routing_layer.get_layer_order();
        fallback_layer_idx = routing_layer.get_layer_idx();
      }
      if (routing_layer.get_prefer_direction() == preferred_direction && routing_layer.get_layer_order() > best_layer_order) {
        best_layer_order = routing_layer.get_layer_order();
        best_layer_idx = routing_layer.get_layer_idx();
      }
    }
  }
  return best_layer_idx == -1 ? fallback_layer_idx : best_layer_idx;
}

void RTInterface::wrapDrivenPin(Net& net, idb::IdbNet* idb_net)
{
  idb::IdbPin* idb_driving_pin = idb_net->get_driving_pin();
  if (idb_driving_pin == nullptr) {
    return;
  }
  std::string driven_pin_name = idb_driving_pin->get_pin_name();
  if (!idb_driving_pin->is_io_pin()) {
    driven_pin_name = idb_driving_pin->get_instance()->get_name() + ":" + driven_pin_name;
  }
  for (Pin& pin : net.get_pin_list()) {
    if (pin.get_pin_name() == driven_pin_name) {
      pin.set_is_driven(true);
    }
  }
}

Direction RTInterface::getRTDirectionByDB(idb::IdbLayerDirection idb_direction)
{
  if (idb_direction == idb::IdbLayerDirection::kHorizontal) {
    return Direction::kHorizontal;
  } else if (idb_direction == idb::IdbLayerDirection::kVertical) {
    return Direction::kVertical;
  } else {
    return Direction::kOblique;
  }
}

ConnectType RTInterface::getRTConnectTypeByDB(idb::IdbConnectType idb_connect_type)
{
  ConnectType connect_type;
  switch (idb_connect_type) {
    case idb::IdbConnectType::kClock:
      connect_type = ConnectType::kClock;
      break;
    default:
      connect_type = ConnectType::kSignal;
      break;
  }
  return connect_type;
}

#endif

#if 1  // output

void RTInterface::output(bool release_routes)
{
  outputTrackGrid();
  outputGCellGrid();
  outputNetList(release_routes);
  outputSummary();
}

void RTInterface::outputTrackGrid()
{
  idb::IdbLayers* idb_layer_list = dmInst->get_idb_def_service()->get_layout()->get_layers();
  idb::IdbTrackGridList* idb_track_grid_list = dmInst->get_idb_def_service()->get_layout()->get_track_grid_list();
  std::vector<RoutingLayer>& routing_layer_list = RTDM.getDatabase().get_routing_layer_list();

  if (idb_layer_list == nullptr || idb_track_grid_list == nullptr) {
    RTLOG.error(Loc::current(), "Missing iDB layer or track grid list!");
  }

  for (int32_t i = static_cast<int32_t>(routing_layer_list.size()) - 1; i >= 0; --i) {
    RoutingLayer& routing_layer = routing_layer_list[i];

    std::string layer_name = routing_layer.get_layer_name();
    idb::IdbLayer* idb_layer = idb_layer_list->find_layer(layer_name);
    idb::IdbLayerRouting* idb_routing_layer = dynamic_cast<idb::IdbLayerRouting*>(idb_layer);
    if (idb_routing_layer == nullptr) {
      RTLOG.error(Loc::current(), "Can not find idb routing layer ", layer_name);
    }

    const auto backfill = [&](idb::IdbTrackDirection direction, const std::vector<ScaleGrid>& scale_grid_list) {
      const auto matches = [&](idb::IdbTrackGrid* grid) {
        if (grid == nullptr || grid->get_track() == nullptr || grid->get_track()->get_direction() != direction) {
          return false;
        }
        const auto layers = grid->get_layer_list();
        return std::ranges::find(layers, idb_layer) != layers.end();
      };
      if (std::ranges::any_of(idb_routing_layer->get_track_grid_list(), matches)
          || std::ranges::any_of(idb_track_grid_list->get_track_grid_list(), matches)) {
        return;
      }
      for (const ScaleGrid& scale_grid : scale_grid_list) {
        idb::IdbTrackGrid* idb_track_grid = idb_track_grid_list->add_track_grid();
        idb::IdbTrack* idb_track = idb_track_grid->get_track();
        idb_track->set_direction(direction);
        idb_track->set_start(scale_grid.get_start_line());
        idb_track->set_pitch(scale_grid.get_step_length());
        idb_track_grid->set_track_number(scale_grid.get_step_num() + 1);
        idb_track_grid->add_layer_list(idb_layer);
        idb_routing_layer->add_track_grid(idb_track_grid);
      }
    };
    backfill(idb::IdbTrackDirection::kDirectionY, routing_layer.get_track_axis().get_y_grid_list());
    backfill(idb::IdbTrackDirection::kDirectionX, routing_layer.get_track_axis().get_x_grid_list());
  }
}

void RTInterface::outputGCellGrid()
{
  idb::IdbGCellGridList* idb_gcell_grid_list = dmInst->get_idb_lef_service()->get_layout()->get_gcell_grid_list();
  ScaleAxis& gcell_axis = RTDM.getDatabase().get_gcell_axis();

  idb_gcell_grid_list->clear();

  for (idb::IdbTrackDirection idb_track_direction : {idb::IdbTrackDirection::kDirectionX, idb::IdbTrackDirection::kDirectionY}) {
    std::vector<ScaleGrid> gcell_grid_list;
    if (idb_track_direction == idb::IdbTrackDirection::kDirectionX) {
      gcell_grid_list = gcell_axis.get_x_grid_list();
    } else {
      gcell_grid_list = gcell_axis.get_y_grid_list();
    }
    for (ScaleGrid& gcell_grid : gcell_grid_list) {
      idb::IdbGCellGrid* idb_gcell_grid = new idb::IdbGCellGrid();
      idb_gcell_grid->set_start(gcell_grid.get_start_line());
      idb_gcell_grid->set_space(gcell_grid.get_step_length());
      idb_gcell_grid->set_num(gcell_grid.get_step_num() + 1);
      idb_gcell_grid->set_direction(idb_track_direction);
      idb_gcell_grid_list->add_gcell_grid(idb_gcell_grid);
    }
  }
}

void RTInterface::outputNetList(bool release_routes)
{
  auto& database = RTDM.getDatabase();
  auto* def_service = dmInst->get_idb_def_service();
  auto* idb_layers = def_service->get_layout()->get_layers();
  auto* lef_vias = dmInst->get_idb_lef_service()->get_layout()->get_via_list();
  auto* def_vias = def_service->get_design()->get_via_list();
  auto* idb_net_list = def_service->get_design()->get_net_list();
  if (idb_net_list == nullptr) {
    RTLOG.error(Loc::current(), "The idb net list is empty!");
  }

  auto& routing_layers = database.get_routing_layer_list();
  std::vector<idb::IdbLayer*> layers(routing_layers.size());
  for (auto& layer : routing_layers) {
    layers.at(layer.get_layer_idx()) = idb_layers->find_layer(layer.get_layer_name());
  }
  auto& via_masters = database.get_layer_via_master_list();
  struct OutputVia
  {
    idb::IdbVia* via;
    idb::IdbLayer* top_layer;
  };
  std::vector<std::vector<OutputVia>> vias(via_masters.size());
  for (size_t below = 0; below < via_masters.size(); ++below) {
    for (auto& master : via_masters[below]) {
      const auto& name = master.get_via_name();
      auto* via = lef_vias->find_via(name);
      if (!via) {
        via = def_vias->find_via(name);
      }
      // Resolve the shared via before worker threads start because initialization is lazy.
      auto* top_shape = via ? via->get_instance()->get_top_layer_shape() : nullptr;
      vias[below].push_back({via, top_shape ? top_shape->get_layer() : nullptr});
    }
  }

  auto& nets = database.get_net_list();
  auto& routes = database.get_net_detailed_result_map();
  auto& patches = database.get_net_detailed_patch_map();
  struct NetOutput
  {
    std::vector<Segment<LayerCoord>>* segments;
    std::vector<EXTLayerRect>* rectangles;
    idb::IdbNet* idb_net;
  };
  std::vector<NetOutput> work;
  work.reserve(std::max(routes.size(), patches.size()));
  auto route = routes.begin();
  auto patch = patches.begin();
  while (route != routes.end() || patch != patches.end()) {
    const int32_t net_idx = patch == patches.end() || (route != routes.end() && route->first < patch->first) ? route->first : patch->first;
    auto* segments = route != routes.end() && route->first == net_idx ? &(route++)->second : nullptr;
    auto* rectangles = patch != patches.end() && patch->first == net_idx ? &(patch++)->second : nullptr;
    if ((!segments || segments->empty()) && (!rectangles || rectangles->empty())) {
      continue;
    }
    Net& net = nets.at(net_idx);
    auto* idb_net = net.get_idb_net();
    if (!idb_net) {
      RTLOG.info(Loc::current(), "The idb net named ", net.get_net_name(), " cannot be found!");
      continue;
    }
    work.push_back({segments, rectangles, idb_net});
  }

  // Each net owns its wire list, and workers share the resolved via master read-only.
#pragma omp parallel for schedule(dynamic, 256)
  for (const NetOutput& output : work) {
    const auto& [segments, rectangles, idb_net] = output;
    auto* idb_wire_list = idb_net->get_wire_list();
    if (!idb_wire_list) {
      RTLOG.error(Loc::current(), "The idb wire list is empty!");
    }
    clearRoutedWires(*idb_wire_list);
    auto* idb_wire = idb_wire_list->add_wire();
    idb_wire->set_wire_state(idb::IdbWiringStatement::kRouted);
    bool first = true;
    const auto add = [&](idb::IdbRegularWireSegment* segment) {
      idb_wire->add_segment(segment);
      if (first) {
        segment->set_layer_as_new();
        first = false;
      }
    };
    const auto get_layer = [&](int32_t idx) {
      auto* layer = layers.at(idx);
      if (!layer) {
        RTLOG.error(Loc::current(), "Can not find idb layer ", database.get_routing_layer_list()[idx].get_layer_name());
      }
      return layer;
    };
    if (segments) {
      for (const auto& segment : *segments) {
        const auto begin_layer = segment.get_first().get_layer_idx();
        const auto end_layer = segment.get_second().get_layer_idx();
        if (begin_layer == end_layer) {
          add(getIDBWire(segment, get_layer(begin_layer)));
        } else {
          const auto below = std::min(begin_layer, end_layer);
          const auto& layer_vias = vias.at(below);
          const auto& master = segment.get_via_master_idx();
          const auto via_idx = master.get_via_idx();
          const auto selected = master.get_below_layer_idx() == below && via_idx >= 0 && size_t(via_idx) < layer_vias.size() ? via_idx : 0;
          const auto& [via, top_layer] = layer_vias.at(selected);
          if (!via) {
            RTLOG.error(Loc::current(), "Can not find idb via ", database.get_layer_via_master_list()[below][selected].get_via_name());
          }
          add(getIDBVia(segment, via, top_layer));
        }
      }
      if (release_routes) {
        std::vector<Segment<LayerCoord>>().swap(*segments);
      }
    }
    if (rectangles) {
      for (const auto& rectangle : *rectangles) {
        add(getIDBSegmentByNetPatch(rectangle, get_layer(rectangle.get_layer_idx())));
      }
      if (release_routes) {
        std::vector<EXTLayerRect>().swap(*rectangles);
      }
    }
  }
}

void RTInterface::outputSummary()
{
  ecc_feature::RTSummary& top_rt_summary = featureInst->get_summary()->get_summary_irt();

  Summary& rt_summary = RTDM.getDatabase().get_summary();

  // pa_summary
  {
    for (auto& [iter, pa_summary] : rt_summary.iter_pa_summary_map) {
      ecc_feature::PASummary& top_pa_summary = top_rt_summary.iter_pa_summary_map[iter];
      top_pa_summary.routing_wire_length_map = pa_summary.routing_wire_length_map;
      top_pa_summary.total_wire_length = pa_summary.total_wire_length;
      top_pa_summary.cut_via_num_map = pa_summary.cut_via_num_map;
      top_pa_summary.total_via_num = pa_summary.total_via_num;
      top_pa_summary.routing_patch_num_map = pa_summary.routing_patch_num_map;
      top_pa_summary.total_patch_num = pa_summary.total_patch_num;
      top_pa_summary.routing_violation_num_map = pa_summary.routing_violation_num_map;
      top_pa_summary.total_violation_num = pa_summary.total_violation_num;
    }
  }
  // sa_summary
  {
    top_rt_summary.sa_summary.routing_supply_map = rt_summary.sa_summary.routing_supply_map;
    top_rt_summary.sa_summary.total_supply = rt_summary.sa_summary.total_supply;
  }
  // pr_summary
  {
    top_rt_summary.pr_summary.total_demand = rt_summary.pr_summary.total_demand;
    top_rt_summary.pr_summary.total_overflow = rt_summary.pr_summary.total_overflow;
    top_rt_summary.pr_summary.total_wire_length = rt_summary.pr_summary.total_wire_length;
  }
  // la_summary
  {
    top_rt_summary.la_summary.routing_demand_map = rt_summary.la_summary.routing_demand_map;
    top_rt_summary.la_summary.total_demand = rt_summary.la_summary.total_demand;
    top_rt_summary.la_summary.routing_overflow_map = rt_summary.la_summary.routing_overflow_map;
    top_rt_summary.la_summary.total_overflow = rt_summary.la_summary.total_overflow;
    top_rt_summary.la_summary.routing_wire_length_map = rt_summary.la_summary.routing_wire_length_map;
    top_rt_summary.la_summary.total_wire_length = rt_summary.la_summary.total_wire_length;
    top_rt_summary.la_summary.cut_via_num_map = rt_summary.la_summary.cut_via_num_map;
    top_rt_summary.la_summary.total_via_num = rt_summary.la_summary.total_via_num;
  }
  // sr_summary
  {
    for (auto& [iter, sr_summary] : rt_summary.iter_sr_summary_map) {
      ecc_feature::SRSummary& top_sr_summary = top_rt_summary.iter_sr_summary_map[iter];
      top_sr_summary.routing_demand_map = sr_summary.routing_demand_map;
      top_sr_summary.total_demand = sr_summary.total_demand;
      top_sr_summary.routing_overflow_map = sr_summary.routing_overflow_map;
      top_sr_summary.total_overflow = sr_summary.total_overflow;
      top_sr_summary.routing_wire_length_map = sr_summary.routing_wire_length_map;
      top_sr_summary.total_wire_length = sr_summary.total_wire_length;
      top_sr_summary.cut_via_num_map = sr_summary.cut_via_num_map;
      top_sr_summary.total_via_num = sr_summary.total_via_num;
    }
  }
  // ta_summary
  {
    top_rt_summary.ta_summary.routing_wire_length_map = rt_summary.ta_summary.routing_wire_length_map;
    top_rt_summary.ta_summary.total_wire_length = rt_summary.ta_summary.total_wire_length;
    top_rt_summary.ta_summary.routing_violation_num_map = rt_summary.ta_summary.routing_violation_num_map;
    top_rt_summary.ta_summary.total_violation_num = rt_summary.ta_summary.total_violation_num;
  }
  // dr_summary
  {
    for (auto& [iter, dr_summary] : rt_summary.iter_dr_summary_map) {
      ecc_feature::DRSummary& top_dr_summary = top_rt_summary.iter_dr_summary_map[iter];
      top_dr_summary.routing_wire_length_map = dr_summary.routing_wire_length_map;
      top_dr_summary.total_wire_length = dr_summary.total_wire_length;
      top_dr_summary.cut_via_num_map = dr_summary.cut_via_num_map;
      top_dr_summary.total_via_num = dr_summary.total_via_num;
      top_dr_summary.routing_patch_num_map = dr_summary.routing_patch_num_map;
      top_dr_summary.total_patch_num = dr_summary.total_patch_num;
      top_dr_summary.routing_violation_num_map = dr_summary.routing_violation_num_map;
      top_dr_summary.total_violation_num = dr_summary.total_violation_num;
    }
  }
  // vr_summary
  {
    top_rt_summary.vr_summary.routing_wire_length_map = rt_summary.vr_summary.routing_wire_length_map;
    top_rt_summary.vr_summary.total_wire_length = rt_summary.vr_summary.total_wire_length;
    top_rt_summary.vr_summary.cut_via_num_map = rt_summary.vr_summary.cut_via_num_map;
    top_rt_summary.vr_summary.total_via_num = rt_summary.vr_summary.total_via_num;
    top_rt_summary.vr_summary.routing_patch_num_map = rt_summary.vr_summary.routing_patch_num_map;
    top_rt_summary.vr_summary.total_patch_num = rt_summary.vr_summary.total_patch_num;
    top_rt_summary.vr_summary.within_net_routing_violation_type_num_map = rt_summary.vr_summary.within_net_routing_violation_type_num_map;
    top_rt_summary.vr_summary.within_net_violation_type_num_map = rt_summary.vr_summary.within_net_violation_type_num_map;
    top_rt_summary.vr_summary.within_net_routing_violation_num_map = rt_summary.vr_summary.within_net_routing_violation_num_map;
    top_rt_summary.vr_summary.within_net_total_violation_num = rt_summary.vr_summary.within_net_total_violation_num;
    top_rt_summary.vr_summary.among_net_routing_violation_type_num_map = rt_summary.vr_summary.among_net_routing_violation_type_num_map;
    top_rt_summary.vr_summary.among_net_violation_type_num_map = rt_summary.vr_summary.among_net_violation_type_num_map;
    top_rt_summary.vr_summary.among_net_routing_violation_num_map = rt_summary.vr_summary.among_net_routing_violation_num_map;
    top_rt_summary.vr_summary.among_net_total_violation_num = rt_summary.vr_summary.among_net_total_violation_num;
  }
}

#endif

#if 1  // convert idb

idb::IdbRegularWireSegment* RTInterface::getIDBSegmentByNetPatch(const EXTLayerRect& patch, idb::IdbLayer* layer)
{
  const auto& rect = patch.get_real_rect();
  auto* segment = new idb::IdbRegularWireSegment();
  segment->set_layer(layer);
  segment->set_is_rect(true);
  segment->add_point(rect.get_ll_x(), rect.get_ll_y());
  segment->set_delta_rect(0, 0, rect.get_ur_x() - rect.get_ll_x(), rect.get_ur_y() - rect.get_ll_y());
  return segment;
}

idb::IdbRegularWireSegment* RTInterface::getIDBWire(const Segment<LayerCoord>& segment, idb::IdbLayer* layer)
{
  const auto& first = segment.get_first();
  const auto& second = segment.get_second();
  if (first.get_x() != second.get_x() && first.get_y() != second.get_y()) {
    RTLOG.error(Loc::current(), "The wire is oblique!");
  }
  auto* wire = new idb::IdbRegularWireSegment();
  wire->set_layer(layer);
  wire->add_point(first.get_x(), first.get_y());
  wire->add_point(second.get_x(), second.get_y());
  return wire;
}

idb::IdbRegularWireSegment* RTInterface::getIDBVia(const Segment<LayerCoord>& segment, idb::IdbVia* via, idb::IdbLayer* top_layer)
{
  if (!top_layer) {
    RTLOG.error(Loc::current(), "Can not find layer from idb via ", via->get_name());
  }
  const auto& first = segment.get_first();
  auto* wire = new idb::IdbRegularWireSegment();
  wire->set_layer(top_layer);
  wire->set_is_via(true);
  wire->add_point(first.get_x(), first.get_y());
  wire->copy_via(via)->set_coordinate(first.get_x(), first.get_y());
  return wire;
}

#endif

#endif

#if 1  // iDRC

void RTInterface::initIDRC()
{
  std::string temp_directory_path = RTDM.getConfig().temp_directory_path;
  int32_t thread_number = RTDM.getConfig().thread_number;

  std::map<std::string, std::any> config_map;
  config_map.insert({"-temp_directory_path", RTUTIL.getString(temp_directory_path, "other_tools/idrc/")});
  config_map.insert({"-thread_number", thread_number});
  DRCI.initDRC(config_map, true);
}

void RTInterface::destroyIDRC()
{
  DRCI.destroyDRC();
}

int32_t RTInterface::getDRCClusterPitch()
{
  return DRCI.getClusterPitch();
}

std::vector<int32_t> RTInterface::getDRCEnvOnlyRoutingLayers()
{
  return DRCI.getEnvOnlyRoutingLayers();
}

std::vector<Violation> RTInterface::getViolationList(std::vector<std::pair<EXTLayerRect*, bool>>& env_shape_list,
                                                     std::map<int32_t, std::vector<std::pair<EXTLayerRect*, bool>>>& net_pin_shape_map,
                                                     std::map<int32_t, std::vector<Segment<LayerCoord>*>>& net_result_map,
                                                     std::map<int32_t, std::vector<EXTLayerRect*>>& net_patch_map,
                                                     const std::set<ViolationType>& check_type_set, std::vector<LayerRect>& check_region_list,
                                                     const ids::VerificationOptions* options, bool check_default_macro)
{
  std::vector<ids::Shape> ids_env_shape_list;
  std::vector<ids::Shape> ids_result_shape_list;
  flattenDRCEnvironment(env_shape_list, net_pin_shape_map, ids_env_shape_list);
  for (const auto& [net_idx, segments] : net_result_map) {
    for (Segment<LayerCoord>* segment : segments) {
      appendIDSShapes(net_idx, *segment, ids_result_shape_list);
    }
  }
  for (const auto& [net_idx, patches] : net_patch_map) {
    for (EXTLayerRect* patch : patches) {
      ids_result_shape_list.emplace_back(getIDSShape(net_idx, patch->getRealLayerRect(), true));
    }
  }
  return getViolationList(ids_env_shape_list, ids_result_shape_list, check_type_set, check_region_list, options, check_default_macro);
}

std::vector<Violation> RTInterface::getViolationList(const std::vector<ids::Shape>& ids_env_shape_list, const std::vector<ids::Shape>& ids_result_shape_list,
                                                     const std::set<ViolationType>& check_type_set, const std::vector<LayerRect>& check_region_list,
                                                     const ids::VerificationOptions* options, bool check_default_macro)
{
  std::set<std::string> ids_check_type_set;
  for (const ViolationType& check_type : check_type_set) {
    ids_check_type_set.insert(GetViolationTypeName()(check_type));
  }
  std::vector<ids::Shape> ids_check_region_list;
  ids_check_region_list.reserve(check_region_list.size());
  for (const LayerRect& check_region : check_region_list) {
    ids_check_region_list.emplace_back(getIDSShape(-1, check_region, true));
  }
  std::vector<ids::Violation> ids_violation_list;
  {
    ids_violation_list
        = DRCI.getViolationList(ids_env_shape_list, ids_result_shape_list, ids_check_type_set, ids_check_region_list, options, check_default_macro);
  }
  std::vector<Violation> violation_list;
  for (ids::Violation& ids_violation : ids_violation_list) {
    EXTLayerRect ext_layer_rect;
    ext_layer_rect.set_real_ll(ids_violation.ll_x, ids_violation.ll_y);
    ext_layer_rect.set_real_ur(ids_violation.ur_x, ids_violation.ur_y);
    ext_layer_rect.set_layer_idx(ids_violation.layer_idx);
    Violation violation;
    violation.set_violation_type(GetViolationTypeByName()(ids_violation.violation_type));
    violation.set_violation_shape(ext_layer_rect);
    violation.set_is_routing(ids_violation.is_routing);
    violation.set_violation_net_set(ids_violation.violation_net_set);
    violation.set_required_size(ids_violation.required_size);
    violation_list.push_back(violation);
  }
  return violation_list;
}

void RTInterface::flattenDRCEnvironment(const std::vector<std::pair<EXTLayerRect*, bool>>& env_shape_list,
                                        const std::map<int32_t, std::vector<std::pair<EXTLayerRect*, bool>>>& net_pin_shape_map,
                                        std::vector<ids::Shape>& ids_env_shape_list)
{
  ids_env_shape_list.clear();
  ids_env_shape_list.reserve(env_shape_list.size());
  for (const std::pair<EXTLayerRect*, bool>& env_shape : env_shape_list) {
    ids_env_shape_list.emplace_back(getIDSShape(-1, env_shape.first->getRealLayerRect(), env_shape.second));
  }
  for (auto& [net_idx, pin_shape_list] : net_pin_shape_map) {
    for (const std::pair<EXTLayerRect*, bool>& pin_shape : pin_shape_list) {
      ids_env_shape_list.emplace_back(getIDSShape(net_idx, pin_shape.first->getRealLayerRect(), pin_shape.second));
    }
  }
}

void RTInterface::appendIDSShapes(int32_t net_idx, Segment<LayerCoord>& segment, std::vector<ids::Shape>& shape_list)
{
  for (NetShape& net_shape : RTDM.getNetDetailedShapeList(net_idx, segment)) {
    shape_list.emplace_back(getIDSShape(net_idx, LayerRect(net_shape), net_shape.get_is_routing()));
  }
}

ids::Shape RTInterface::getIDSShape(int32_t net_idx, LayerRect layer_rect, bool is_routing)
{
  ids::Shape ids_shape;
  ids_shape.net_idx = net_idx;
  ids_shape.ll_x = layer_rect.get_ll_x();
  ids_shape.ll_y = layer_rect.get_ll_y();
  ids_shape.ur_x = layer_rect.get_ur_x();
  ids_shape.ur_y = layer_rect.get_ur_y();
  ids_shape.layer_idx = layer_rect.get_layer_idx();
  ids_shape.is_routing = is_routing;
  return ids_shape;
}

#endif

#if 1  // TimingRC (iSTA + Tech LEF RC Bridge)

std::optional<std::pair<double, double>> RTInterface::getLayerWireUnitRC(int32_t layer_idx)
{
  auto& routing_layer_list = RTDM.getDatabase().get_routing_layer_list();
  if (layer_idx < 0 || layer_idx >= static_cast<int32_t>(routing_layer_list.size())) {
    return std::nullopt;
  }
  auto* lef_service = dmInst->get_idb_lef_service();
  if (lef_service == nullptr || lef_service->get_layout() == nullptr || lef_service->get_layout()->get_layers() == nullptr) {
    return std::nullopt;
  }
  const int32_t micron_dbu = std::max<int32_t>(1, RTDM.getDatabase().get_micron_dbu());
  const std::string& target_name = routing_layer_list[static_cast<size_t>(layer_idx)].get_layer_name();
  idb::IdbLayerRouting* idb_routing = nullptr;
  for (idb::IdbLayer* layer : lef_service->get_layout()->get_layers()->get_routing_layers()) {
    auto* rl = dynamic_cast<idb::IdbLayerRouting*>(layer);
    if (rl != nullptr && rl->get_name() == target_name) {
      idb_routing = rl;
      break;
    }
  }
  if (idb_routing == nullptr) {
    return std::nullopt;
  }
  const double width_um = static_cast<double>(idb_routing->get_width()) / static_cast<double>(micron_dbu);
  if (!std::isfinite(width_um) || width_um <= 0.0) {
    return std::nullopt;
  }
  const double lef_r = idb_routing->get_resistance();
  const double lef_c = idb_routing->get_capacitance();
  const double lef_edge_c = idb_routing->get_edge_capacitance();
  const double r_ohm_per_um = (std::isfinite(lef_r) && lef_r > 0.0) ? (lef_r / width_um) : 0.0;
  // Unit-length capacitance (segment-end term removed so unit cap is invariant to edge splitting).
  const double c_pf_per_um = ((std::isfinite(lef_c) && lef_c > 0.0) ? (lef_c * width_um) : 0.0)
                             + ((std::isfinite(lef_edge_c) && lef_edge_c > 0.0) ? (2.0 * lef_edge_c) : 0.0);
  if (!std::isfinite(r_ohm_per_um) || !std::isfinite(c_pf_per_um) || r_ohm_per_um <= 0.0 || c_pf_per_um <= 0.0) {
    return std::nullopt;
  }
  return std::make_pair(r_ohm_per_um, c_pf_per_um);
}

timing_rc::TimingRCConfig RTInterface::buildTimingRCConfig() const
{
  const Config& cfg = RTDM.getConfig();
  timing_rc::TimingRCConfig rc;
  rc.alpha = cfg.timing_rc_alpha;
  rc.beta_scale = cfg.timing_rc_beta_scale;
  rc.tau_ns = cfg.timing_rc_tau_ns;
  rc.tau_gate_ns = cfg.timing_rc_tau_gate_ns;
  rc.tau_broad_ns = cfg.timing_rc_tau_broad_ns;
  rc.broad_weight = cfg.timing_rc_broad_weight;
  rc.gamma = cfg.timing_rc_gamma;
  rc.power_weight = cfg.timing_rc_power_weight;
  rc.negative_only_endpoints = (cfg.timing_rc_negative_only != 0);
  rc.eq27_wire_cost = (cfg.timing_rc_eq27 != 0);
  rc.apply_la = (cfg.timing_rc_apply_la != 0);
  rc.apply_sr = (cfg.timing_rc_apply_sr != 0);
  rc.sr_priority = (cfg.timing_rc_sr_priority != 0);
  rc.enable_slew_adjoint = (cfg.timing_rc_slew_adjoint != 0);
  rc.cell_slew_scale = cfg.timing_rc_cell_slew_scale;
  rc.ema_mu = cfg.timing_rc_ema_mu;
  rc.sr_refresh = (cfg.timing_rc_sr_refresh != 0);
  rc.apply_dr = (cfg.timing_rc_apply_dr != 0);
  rc.dr_gamma_scale = cfg.timing_rc_dr_gamma_scale;
  rc.dr_eq27_wire_cost = (cfg.timing_rc_dr_eq27 != 0);
  rc.dr_priority = (cfg.timing_rc_dr_priority != 0);
  rc.dr_refresh = (cfg.timing_rc_dr_refresh != 0);
  rc.dr_step_cap = cfg.timing_rc_dr_step_cap;
  rc.dr_anneal = cfg.timing_rc_dr_anneal;
  return rc;
}

timing_rc::TimingRCContext RTInterface::buildTimingRCContext(const timing_rc::TimingRCConfig& rc_config, bool include_driver_rd)
{
  timing_rc::TimingRCContext ctx;
  ctx.config = rc_config;

  const bool timing_enabled = std::isfinite(rc_config.gamma) && rc_config.gamma > 0.0;
  const bool power_enabled = std::isfinite(rc_config.power_weight) && rc_config.power_weight > 0.0;
  if (!timing_enabled && !power_enabled) {
    RTLOG.info(Loc::current(), "TimingRC: gamma=0 and power_weight=0 -> strict zero-ablation mode (no routing perturbation).");
    return ctx;
  }

  // Ensure native iSTA timing data is available.
  if (!STAI.isTimingReady()) {
    if (RTDM.getConfig().enable_timing != 0) {
      try {
        std::map<std::string, std::any> sta_cfg;
        sta_cfg["-temp_directory_path"] = RTDM.getConfig().temp_directory_path + "sta/";
        sta_cfg["-thread_number"] = std::max(1, RTDM.getConfig().thread_number);
        sta_cfg["-output_timing_reports"] = int32_t{0};
        if (STAI.initSTA(sta_cfg)) {
          STAI.runSTA();
        }
      } catch (const std::exception& e) {
        RTLOG.warn(Loc::current(), "TimingRC: automatic iSTA initialization failed (", e.what(), "); skipping timing RC.");
      }
    }
    if (!STAI.isTimingReady()) {
      RTLOG.warn(Loc::current(), "TimingRC requested before iSTA timing is ready (run init_sta/run_sta first or pass -enable_timing 1); skipping.");
      return ctx;
    }
  }

  // 1. Query per-layer unit wire RC (ohm/um, pF/um) from tech LEF via iDB.
  auto& routing_layers = RTDM.getDatabase().get_routing_layer_list();
  ctx.layer_rc.resize(routing_layers.size(), {0.0, 0.0});
  for (int32_t l = 0; l < static_cast<int32_t>(routing_layers.size()); ++l) {
    auto rc = getLayerWireUnitRC(l);
    if (rc && rc->first > 0.0 && rc->second > 0.0) {
      ctx.layer_rc[static_cast<size_t>(l)] = *rc;
    } else if (l >= RTDM.getConfig().bottom_routing_layer_idx && l <= RTDM.getConfig().top_routing_layer_idx) {
      RTLOG.warn(Loc::current(), "TimingRC: missing valid LEF wire unit RC on routing layer ", routing_layers[static_cast<size_t>(l)].get_layer_name(),
                 "; disabling.");
      return ctx;
    }
  }
  auto [r0, c0] = timing_rc::computeAverageLayerRC(ctx.layer_rc, RTDM.getConfig().bottom_routing_layer_idx,
                                                   RTDM.getConfig().top_routing_layer_idx);
  if (r0 <= 0.0 || c0 <= 0.0) {
    RTLOG.warn(Loc::current(), "TimingRC: invalid average routing-layer RC; disabling.");
    return ctx;
  }
  ctx.r0_ohm_per_um = r0;
  ctx.c0_pf_per_um = c0;
  double r_min = std::numeric_limits<double>::infinity();
  double c_min = std::numeric_limits<double>::infinity();
  for (const auto& [r_l, c_l] : ctx.layer_rc) {
    if (std::isfinite(r_l) && r_l > 0.0) {
      r_min = std::min(r_min, r_l);
    }
    if (std::isfinite(c_l) && c_l > 0.0) {
      c_min = std::min(c_min, c_l);
    }
  }
  ctx.r_min_ohm_per_um = std::isfinite(r_min) ? r_min : 0.0;
  ctx.c_min_pf_per_um = std::isfinite(c_min) ? c_min : 0.0;
  ctx.sr_min_layer_factor = timing_rc::computeSpaceRouterMinLayerFactor(
      ctx.layer_rc, RTDM.getConfig().bottom_routing_layer_idx, RTDM.getConfig().top_routing_layer_idx,
      r0, c0, rc_config.eq27_wire_cost);

  // 2. Export self-contained timing snapshot from native iSTA.
  ista::TimingData td;
  try {
    td = STAI.exportTimingData();
  } catch (const std::exception& e) {
    RTLOG.warn(Loc::current(), "TimingRC: STAI.exportTimingData() failed: ", e.what());
    return ctx;
  }

  // 3. Build pin/net name lookup tables (supporting raw, escaped, and ':'/'/' variants).
  auto normalizePinVariants = [](const std::string& name) {
    std::vector<std::string> out;
    out.push_back(name);
    std::string unesc;
    unesc.reserve(name.size());
    for (char c : name) {
      if (c != '\\') {
        unesc.push_back(c);
      }
    }
    if (unesc != name) {
      out.push_back(unesc);
    }
    std::string slash = unesc;
    std::replace(slash.begin(), slash.end(), ':', '/');
    if (slash != unesc) {
      out.push_back(slash);
    }
    return out;
  };

  auto& rt_net_list = RTDM.getDatabase().get_net_list();
  std::unordered_map<std::string, std::pair<int32_t, int32_t>> pin_name_to_net_pin;
  pin_name_to_net_pin.reserve(rt_net_list.size() * 6 + 16);
  for (Net& net : rt_net_list) {
    const int32_t net_idx = net.get_net_idx();
    for (Pin& pin : net.get_pin_list()) {
      for (const auto& variant : normalizePinVariants(pin.get_pin_name())) {
        pin_name_to_net_pin.emplace(variant, std::make_pair(net_idx, pin.get_pin_idx()));
      }
    }
  }

  std::unordered_map<std::string, int32_t> sta_pin_to_vid;
  sta_pin_to_vid.reserve(td.pins.size() * 2 + 16);
  std::unordered_set<std::string> end_point_set(td.end_points.begin(), td.end_points.end());
  std::unordered_set<std::string> clock_pin_set(td.clock_pins.begin(), td.clock_pins.end());
  std::unordered_map<std::string, const ista::LibertyCellData*> lib_cell_map;
  lib_cell_map.reserve(td.lib_cells.size() * 2 + 16);
  for (const auto& lc : td.lib_cells) {
    lib_cell_map.emplace(lc.name, &lc);
  }

  // Per-net total load capacitance & driver/load tracking from exported STA pins.
  std::unordered_map<std::string, double> sta_net_load_pf;
  std::unordered_map<int32_t, std::vector<int32_t>> net_idx_to_sta_loads;
  std::unordered_map<int32_t, int32_t> net_idx_to_sta_driver;

  constexpr double kValidRatLimitPs = 8.0e7;
  constexpr double kValidAatLimitPs = -8.0e7;

  timing_rc::TimingGraphInput graph_in;
  graph_in.vertices.resize(td.pins.size());
  for (size_t i = 0; i < td.pins.size(); ++i) {
    const auto& p = td.pins[i];
    sta_pin_to_vid.emplace(p.name, static_cast<int32_t>(i));
    auto& out = graph_in.vertices[i];
    out.id = static_cast<int32_t>(i);
    out.is_clock = p.is_clock || (clock_pin_set.find(p.name) != clock_pin_set.end());
    out.is_end = (end_point_set.find(p.name) != end_point_set.end()) && !p.is_unconstrained_output;
    out.is_const = false;

    double slack_ns = std::numeric_limits<double>::infinity();
    double base_at_ns = std::numeric_limits<double>::quiet_NaN();
    if (std::isfinite(p.max_rise_rat_ps) && std::isfinite(p.max_rise_aat_ps)
        && p.max_rise_rat_ps < kValidRatLimitPs && p.max_rise_aat_ps > kValidAatLimitPs) {
      const double s = (p.max_rise_rat_ps - p.max_rise_aat_ps) * 1e-3;
      if (s < slack_ns) {
        slack_ns = s;
        base_at_ns = p.max_rise_aat_ps * 1e-3;
      }
    }
    if (std::isfinite(p.max_fall_rat_ps) && std::isfinite(p.max_fall_aat_ps)
        && p.max_fall_rat_ps < kValidRatLimitPs && p.max_fall_aat_ps > kValidAatLimitPs) {
      const double s = (p.max_fall_rat_ps - p.max_fall_aat_ps) * 1e-3;
      if (s < slack_ns) {
        slack_ns = s;
        base_at_ns = p.max_fall_aat_ps * 1e-3;
      }
    }
    if (!std::isfinite(base_at_ns)) {
      double max_aat = -std::numeric_limits<double>::infinity();
      if (std::isfinite(p.max_rise_aat_ps) && p.max_rise_aat_ps > kValidAatLimitPs) {
        max_aat = std::max(max_aat, p.max_rise_aat_ps * 1e-3);
      }
      if (std::isfinite(p.max_fall_aat_ps) && p.max_fall_aat_ps > kValidAatLimitPs) {
        max_aat = std::max(max_aat, p.max_fall_aat_ps * 1e-3);
      }
      if (std::isfinite(max_aat)) {
        base_at_ns = max_aat;
      }
    }
    out.slack_ns = slack_ns;
    out.base_at_ns = base_at_ns;
    out.base_rat_ns = (std::isfinite(base_at_ns) && std::isfinite(slack_ns))
                          ? (base_at_ns + slack_ns)
                          : std::numeric_limits<double>::infinity();

    for (const auto& variant : normalizePinVariants(p.name)) {
      if (auto it = pin_name_to_net_pin.find(variant); it != pin_name_to_net_pin.end()) {
        out.net_idx = it->second.first;
        out.pin_idx = it->second.second;
        if (out.net_idx >= 0 && out.net_idx < static_cast<int32_t>(rt_net_list.size())) {
          Net& rt_net = rt_net_list[static_cast<size_t>(out.net_idx)];
          if (rt_net.get_connect_type() == ConnectType::kClock) {
            out.is_clock = true;
          }
          if (out.pin_idx >= 0 && out.pin_idx < static_cast<int32_t>(rt_net.get_pin_list().size())) {
            out.is_driver = rt_net.get_pin_list()[static_cast<size_t>(out.pin_idx)].get_is_driven();
          }
        }
        break;
      }
    }

    if (!p.net_name.empty()) {
      const double cap = std::max({p.capacitance_pf, p.rise_capacitance_pf, p.fall_capacitance_pf});
      if (std::isfinite(cap) && cap > 0.0 && !out.is_driver) {
        sta_net_load_pf[p.net_name] += cap;
      }
    }
    if (out.net_idx >= 0) {
      if (out.is_driver) {
        net_idx_to_sta_driver[out.net_idx] = static_cast<int32_t>(i);
      } else {
        net_idx_to_sta_loads[out.net_idx].push_back(static_cast<int32_t>(i));
      }
    }
  }

  // Helper: evaluate NLDM 2D Jacobian finite differences from exported LibertyArcData (ps, pF).
  auto queryNLDMSlewJacobian = [&](const ista::TimingGraphArcData& arc, int32_t src_vid, double out_load_pf) -> std::pair<double, double> {
    if (arc.library_cell.empty() || arc.library_arc_id < 0) {
      return {0.0, 0.0};
    }
    auto cit = lib_cell_map.find(arc.library_cell);
    if (cit == lib_cell_map.end() || static_cast<size_t>(arc.library_arc_id) >= cit->second->arcs.size()) {
      return {0.0, 0.0};
    }
    const auto& lib_arc = cit->second->arcs[static_cast<size_t>(arc.library_arc_id)];
    const auto& sp = td.pins[static_cast<size_t>(src_vid)];
    const double slew_ps = std::max(0.1, std::max(sp.max_rise_slew_ps, sp.max_fall_slew_ps));
    const double ds_ps = std::max(5.0, 0.05 * slew_ps);
    const double load_pf = std::max(1e-4, out_load_pf);
    double max_eta = 0.0;
    double max_gamma = 0.0;
    const std::array<std::pair<const ista::LibertyTableData*, const ista::LibertyTableData*>, 2> pairs{
        {{&lib_arc.rise_delay, &lib_arc.rise_slew}, {&lib_arc.fall_delay, &lib_arc.fall_slew}}};
    for (const auto& [d_tbl, s_tbl] : pairs) {
      auto evalSlewSlope = [&](const ista::LibertyTableData* tbl, double hi_cap) -> double {
        if (tbl == nullptr || tbl->values.empty()) {
          return 0.0;
        }
        double q_slew = slew_ps;
        double dq = ds_ps;
        double q_load = load_pf;
        if (tbl->axes.size() >= 2 && !tbl->axes[1].empty()) {
          q_load = std::clamp(q_load, tbl->axes[1].front(), tbl->axes[1].back());
        }
        if (tbl->axes.size() >= 1 && tbl->axes[0].size() >= 2) {
          const auto& s_ax = tbl->axes[0];
          const double s_hi = s_ax.back();
          const double s_lo = s_ax.front();
          const double last_span = std::max(1e-3, s_ax[s_ax.size() - 1] - s_ax[s_ax.size() - 2]);
          if (q_slew >= s_hi) {
            dq = std::min(ds_ps, 0.5 * last_span);
            q_slew = s_hi - dq;
          } else if (q_slew < s_lo) {
            dq = std::min(ds_ps, 0.5 * std::max(1e-3, s_ax[1] - s_lo));
            q_slew = s_lo;
          } else if (q_slew + dq > s_hi) {
            dq = std::max(1e-3, s_hi - q_slew);
          }
        }
        const double v0 = timing_rc::evalNLDMTable2D(tbl->axes, tbl->values, q_slew, q_load);
        const double v1 = timing_rc::evalNLDMTable2D(tbl->axes, tbl->values, q_slew + dq, q_load);
        if (std::isfinite(v0) && std::isfinite(v1) && dq > 0.0) {
          return std::clamp((v1 - v0) / dq, 0.0, hi_cap);
        }
        return 0.0;
      };
      max_eta = std::max(max_eta, evalSlewSlope(d_tbl, 2.0));
      max_gamma = std::max(max_gamma, evalSlewSlope(s_tbl, 1.0));
    }
    return {max_eta, max_gamma};
  };

  // Group incoming arcs per sink vertex (also record incoming cell arcs for driver Rd/kappa_s queries).
  std::vector<std::vector<size_t>> incoming_arcs(td.pins.size());
  for (size_t ai = 0; ai < td.graph_arcs.size(); ++ai) {
    const auto& arc = td.graph_arcs[ai];
    auto snk_it = sta_pin_to_vid.find(arc.sink_pin);
    if (snk_it != sta_pin_to_vid.end()) {
      incoming_arcs[static_cast<size_t>(snk_it->second)].push_back(ai);
    }
  }

  const bool extract_slew_jac = rc_config.enable_slew_adjoint;
  size_t latch_transparent_cnt = 0;
  for (size_t v = 0; v < td.pins.size(); ++v) {
    auto& out = graph_in.vertices[v];
    if (out.is_clock || out.is_const) {
      continue;
    }
    const auto& vp = td.pins[v];
    double v_load_pf = 1e-4;
    if (!vp.net_name.empty()) {
      if (auto lit = sta_net_load_pf.find(vp.net_name); lit != sta_net_load_pf.end() && lit->second > 1e-4) {
        v_load_pf = lit->second;
      }
    }

    struct ParentArcInfo
    {
      double eta = 0.0;
      double gam = 0.0;
      double base_delay_ns = 0.0;
    };
    auto computeEffectiveArcDelayNs = [&](int32_t src_vid, double delay_max_ps) -> double {
      const double raw_ns = (std::isfinite(delay_max_ps) && delay_max_ps > 0.0) ? (delay_max_ps * 1e-3) : 0.0;
      const double at_u = graph_in.vertices[static_cast<size_t>(src_vid)].base_at_ns;
      const double at_v = out.base_at_ns;
      if (std::isfinite(at_u) && std::isfinite(at_v)) {
        const double diff = at_v - at_u;
        return (diff >= 0.0) ? std::min(raw_ns, diff) : 0.0;
      }
      return raw_ns;
    };

    int32_t net_parent = -1;
    double net_base_delay_ns = 0.0;
    int32_t latch_parent = -1;
    ParentArcInfo latch_info{0.0, 1.0, 0.0};
    std::map<int32_t, ParentArcInfo> cell_parent_info;

    for (size_t ai : incoming_arcs[v]) {
      const auto& arc = td.graph_arcs[ai];
      if (arc.is_clock_arc) {
        continue;
      }
      auto src_it = sta_pin_to_vid.find(arc.source_pin);
      if (src_it == sta_pin_to_vid.end()) {
        continue;
      }
      const int32_t src_vid = src_it->second;
      if (graph_in.vertices[static_cast<size_t>(src_vid)].is_clock || graph_in.vertices[static_cast<size_t>(src_vid)].is_const) {
        continue;
      }
      if (arc.arc_type == 2) {  // ArcType::kNet
        net_parent = src_vid;
        net_base_delay_ns = computeEffectiveArcDelayNs(src_vid, arc.delay_max_ps);
        break;
      }
      if (arc.arc_type == 1) {  // ArcType::kCell
        bool is_latch_data = false;
        if (auto cit = lib_cell_map.find(arc.library_cell);
            cit != lib_cell_map.end() && arc.library_arc_id >= 0
            && static_cast<size_t>(arc.library_arc_id) < cit->second->arcs.size()) {
          is_latch_data = cit->second->arcs[static_cast<size_t>(arc.library_arc_id)].is_latch_data_arc;
          if (cit->second->is_sequential && !is_latch_data) {
            continue;
          }
        }
        if (is_latch_data) {
          const double arr_d = std::max(td.pins[static_cast<size_t>(src_vid)].max_rise_aat_ps,
                                        td.pins[static_cast<size_t>(src_vid)].max_fall_aat_ps);
          const double arr_q = std::max(vp.max_rise_aat_ps, vp.max_fall_aat_ps);
          if (std::isfinite(arr_d) && std::isfinite(arr_q) && arr_q <= arr_d + arc.delay_max_ps + 1e-2) {
            latch_parent = src_vid;
            latch_info.base_delay_ns = computeEffectiveArcDelayNs(src_vid, arc.delay_max_ps);
            if (extract_slew_jac) {
              auto [eta, gam] = queryNLDMSlewJacobian(arc, src_vid, v_load_pf);
              latch_info.eta = eta;
              latch_info.gam = gam;
            }
            ++latch_transparent_cnt;
          }
          continue;
        }
        auto& slot = cell_parent_info[src_vid];
        slot.base_delay_ns = std::max(slot.base_delay_ns, computeEffectiveArcDelayNs(src_vid, arc.delay_max_ps));
        if (extract_slew_jac) {
          auto [eta, gam] = queryNLDMSlewJacobian(arc, src_vid, v_load_pf);
          slot.eta = std::max(slot.eta, eta);
          slot.gam = std::max(slot.gam, gam);
        }
      }
    }

    if (net_parent >= 0) {
      out.incoming_kind = timing_rc::VertexEdgeKind::kNet;
      out.parents = {net_parent};
      out.parent_base_delay_ns = {net_base_delay_ns};
    } else if (latch_parent >= 0) {
      out.incoming_kind = timing_rc::VertexEdgeKind::kLatchTransparent;
      out.parents = {latch_parent};
      out.parent_base_delay_ns = {latch_info.base_delay_ns};
      if (extract_slew_jac) {
        out.parent_eta_s = {latch_info.eta};
        out.parent_gamma_s = {latch_info.gam};
      }
    } else if (!cell_parent_info.empty()) {
      out.incoming_kind = timing_rc::VertexEdgeKind::kCell;
      out.parents.reserve(cell_parent_info.size());
      out.parent_base_delay_ns.reserve(cell_parent_info.size());
      if (extract_slew_jac) {
        out.parent_eta_s.reserve(cell_parent_info.size());
        out.parent_gamma_s.reserve(cell_parent_info.size());
      }
      for (const auto& [pid, info] : cell_parent_info) {
        out.parents.push_back(pid);
        out.parent_base_delay_ns.push_back(info.base_delay_ns);
        if (extract_slew_jac) {
          out.parent_eta_s.push_back(info.eta);
          out.parent_gamma_s.push_back(info.gam);
        }
      }
    }
  }

  // 4. Level 1: Inter-net timing DAG reverse-mode gradient (S1 + S2).
  if (timing_enabled) {
    ctx.inter_net_audit = timing_rc::computeInterNetGradients(graph_in, rc_config);
    if (ctx.inter_net_audit.valid && rc_config.negative_only_endpoints
        && RTDM.getConfig().timing_rc_preset == "master_thesis") {
      if (ctx.inter_net_audit.negative_endpoints == 0 && ctx.inter_net_audit.finite_endpoints > 0) {
        timing_rc::TimingRCConfig fallback_cfg = rc_config;
        fallback_cfg.negative_only_endpoints = false;
        if (fallback_cfg.gamma >= 1000.0) {
          fallback_cfg.gamma = 50.0;
        }
        ctx.config = fallback_cfg;
        ctx.inter_net_audit = timing_rc::computeInterNetGradients(graph_in, fallback_cfg);
        RTLOG.info(Loc::current(), "TimingRC Auto-Fallback (positive-slack design, neg_ep=0): switched to all finite endpoints with gamma=",
                   fallback_cfg.gamma, ".");
      } else if (ctx.inter_net_audit.negative_endpoints > 0 && rc_config.gamma >= 1000.0) {
        const double abs_wns = std::abs(std::min(0.0, ctx.inter_net_audit.worst_slack_ns));
        const double ramp = std::clamp((abs_wns - 0.50) / 0.50, 0.0, 1.0);
        const double auto_gamma = 50.0 + (rc_config.gamma - 50.0) * ramp;
        if (auto_gamma < rc_config.gamma - 1e-6) {
          timing_rc::TimingRCConfig scaled_cfg = rc_config;
          scaled_cfg.gamma = auto_gamma;
          ctx.config = scaled_cfg;
          RTLOG.info(Loc::current(), "TimingRC Slack-Proportional Auto-Gamma (|WNS|=", abs_wns,
                     " ns, neg_ep=", ctx.inter_net_audit.negative_endpoints, "): scaled gamma ",
                     rc_config.gamma, " -> ", auto_gamma, ".");
        }
      }
    }
    if (!ctx.inter_net_audit.valid) {
      RTLOG.warn(Loc::current(), "TimingRC inter-net DAG gradient failed: ", ctx.inter_net_audit.message);
      return ctx;
    }
    RTLOG.info(Loc::current(), "TimingRC DAG: vertices=", ctx.inter_net_audit.total_vertices,
               ", finite_ep=", ctx.inter_net_audit.finite_endpoints,
               ", neg_ep=", ctx.inter_net_audit.negative_endpoints,
               ", WNS=", ctx.inter_net_audit.wns_ns, " ns, TNS=", ctx.inter_net_audit.tns_ns,
               " ns, nonzero_nets=", ctx.inter_net_audit.nonzero_nets,
               ", nonzero_pins=", ctx.inter_net_audit.nonzero_pins,
               ", slew_nets=", ctx.inter_net_audit.slew_nonzero_nets,
               ", latch_borrow=", latch_transparent_cnt,
               ", skipped_cycles=", ctx.inter_net_audit.skipped_cycle_vertices, ".");
  }

  // Helper: evaluate driver Rd (dDelay/dC_load) and S2 kappa_s (dSlew/dC_load) from NLDM tables.
  auto queryDriverNLDM = [&](int32_t net_idx, double total_pin_cap_pf, bool need_rd, bool need_kappa_s) -> std::pair<double, double> {
    if (!need_rd && !need_kappa_s) {
      return {0.0, 0.0};
    }
    auto dit = net_idx_to_sta_driver.find(net_idx);
    if (dit == net_idx_to_sta_driver.end()) {
      return {0.0, 0.0};
    }
    const int32_t drv_vid = dit->second;
    const double load_pf = std::max(1e-4, total_pin_cap_pf);
    const double step_pf = std::max(1e-4, 0.05 * load_pf);
    double max_rd = 0.0;
    double max_kappa_s = 0.0;
    for (size_t ai : incoming_arcs[static_cast<size_t>(drv_vid)]) {
      const auto& arc = td.graph_arcs[ai];
      if (arc.arc_type != 1 || arc.library_cell.empty() || arc.library_arc_id < 0) {
        continue;
      }
      auto cit = lib_cell_map.find(arc.library_cell);
      if (cit == lib_cell_map.end() || static_cast<size_t>(arc.library_arc_id) >= cit->second->arcs.size()) {
        continue;
      }
      auto src_it = sta_pin_to_vid.find(arc.source_pin);
      if (src_it == sta_pin_to_vid.end()) {
        continue;
      }
      const auto& lib_arc = cit->second->arcs[static_cast<size_t>(arc.library_arc_id)];
      const auto& sp = td.pins[static_cast<size_t>(src_it->second)];
      const double slew_ps = std::max(0.1, std::max(sp.max_rise_slew_ps, sp.max_fall_slew_ps));
      const std::array<std::pair<const ista::LibertyTableData*, const ista::LibertyTableData*>, 2> pairs{
          {{&lib_arc.rise_delay, &lib_arc.rise_slew}, {&lib_arc.fall_delay, &lib_arc.fall_slew}}};
      for (const auto& [d_tbl, s_tbl] : pairs) {
        auto evalCapSlope = [&](const ista::LibertyTableData* tbl) -> double {
          if (tbl == nullptr || tbl->values.empty()) {
            return 0.0;
          }
          double q_slew = slew_ps;
          double q_load = load_pf;
          double dq = step_pf;
          if (tbl->axes.size() >= 1 && !tbl->axes[0].empty()) {
            q_slew = std::clamp(q_slew, tbl->axes[0].front(), tbl->axes[0].back());
          }
          if (tbl->axes.size() >= 2 && tbl->axes[1].size() >= 2) {
            const auto& c_ax = tbl->axes[1];
            const double c_hi = c_ax.back();
            const double c_lo = c_ax.front();
            const double last_span = std::max(1e-6, c_ax[c_ax.size() - 1] - c_ax[c_ax.size() - 2]);
            if (q_load >= c_hi) {
              // Beyond table upper bound: use exact linear-extrapolation slope on the top interval.
              dq = std::min(step_pf, 0.5 * last_span);
              q_load = c_hi - dq;
            } else if (q_load < c_lo) {
              dq = std::min(step_pf, 0.5 * std::max(1e-6, c_ax[1] - c_lo));
              q_load = c_lo;
            } else if (q_load + dq > c_hi) {
              dq = std::max(1e-6, c_hi - q_load);
            }
          }
          const double v0 = timing_rc::evalNLDMTable2D(tbl->axes, tbl->values, q_slew, q_load);
          const double v1 = timing_rc::evalNLDMTable2D(tbl->axes, tbl->values, q_slew, q_load + dq);
          if (std::isfinite(v0) && std::isfinite(v1) && dq > 0.0) {
            const double slope = (v1 - v0) / dq;
            if (std::isfinite(slope) && slope > 0.0) {
              return std::min(slope, 50000.0);
            }
          }
          return 0.0;
        };
        if (need_rd) {
          max_rd = std::max(max_rd, evalCapSlope(d_tbl));
        }
        if (need_kappa_s) {
          max_kappa_s = std::max(max_kappa_s, evalCapSlope(s_tbl));
        }
      }
    }
    return {need_rd ? max_rd : 0.0, need_kappa_s ? max_kappa_s : 0.0};
  };

  // 5. Assemble per-net pin caps, driver Rd (dDelay/dC_load), Scheme S2 kappa_s (dSlew/dC_load),
  //    and initial Elmore RC-tree driver-scaled sensitivities (sr_driver_gr, sr_driver_gc).
  std::set<int32_t> active_net_indices;
  for (const auto& [net_idx, _] : ctx.inter_net_audit.net_pin_weight) {
    active_net_indices.insert(net_idx);
  }
  for (const auto& [net_idx, _] : ctx.inter_net_audit.net_slew_weight) {
    active_net_indices.insert(net_idx);
  }

  const int32_t micron_dbu = std::max<int32_t>(1, RTDM.getDatabase().get_micron_dbu());
  for (int32_t net_idx : active_net_indices) {
    if (net_idx < 0 || net_idx >= static_cast<int32_t>(rt_net_list.size())) {
      continue;
    }
    Net& rt_net = rt_net_list[static_cast<size_t>(net_idx)];
    if (rt_net.get_connect_type() == ConnectType::kClock) {
      continue;
    }

    timing_rc::NetTimingRCData nd;
    nd.net_idx = net_idx;
    for (Pin& pin : rt_net.get_pin_list()) {
      if (pin.get_is_driven()) {
        nd.driver_pin_idx = pin.get_pin_idx();
        break;
      }
    }
    if (auto w_it = ctx.inter_net_audit.net_pin_weight.find(net_idx); w_it != ctx.inter_net_audit.net_pin_weight.end()) {
      nd.pin_weight = w_it->second;
      for (const auto& [_, w] : nd.pin_weight) {
        nd.total_weight += w;
      }
    }
    if (auto sw_it = ctx.inter_net_audit.net_slew_weight.find(net_idx); sw_it != ctx.inter_net_audit.net_slew_weight.end()) {
      nd.slew_weight = sw_it->second;
    }

    double total_pin_cap_pf = 0.0;
    if (auto lit = net_idx_to_sta_loads.find(net_idx); lit != net_idx_to_sta_loads.end()) {
      for (int32_t vid : lit->second) {
        const auto& lp = td.pins[static_cast<size_t>(vid)];
        const double cap = std::max({lp.capacitance_pf, lp.rise_capacitance_pf, lp.fall_capacitance_pf});
        if (std::isfinite(cap) && cap > 0.0) {
          total_pin_cap_pf += cap;
          const int32_t pin_idx = graph_in.vertices[static_cast<size_t>(vid)].pin_idx;
          if (pin_idx >= 0) {
            nd.pin_cap_pf[pin_idx] = cap;
          }
        }
      }
    }

    // Driver cell-delay Rd = dDelay/dC_load [ps/pF = ohm] and S2 kappa_s = dSlew/dC_load [ps/pF = ohm].
    const bool need_rd = include_driver_rd && nd.total_weight > 0.0;
    const bool need_kappa_s = rc_config.enable_slew_adjoint && rc_config.cell_slew_scale > 0.0 && nd.slew_weight > 0.0;
    auto [max_rd, max_kappa_s] = queryDriverNLDM(net_idx, total_pin_cap_pf, need_rd, need_kappa_s);
    nd.driver_rd_ohm = max_rd;
    nd.driver_kappa_s_ohm = max_kappa_s;
    nd.extra_slew_gc_ohm = need_kappa_s ? (rc_config.cell_slew_scale * nd.slew_weight * nd.driver_kappa_s_ohm) : 0.0;

    // Seed initial net-level (sr_driver_gr, sr_driver_gc) via star RC tree over pin access points.
    auto& pins = rt_net.get_pin_list();
    if (pins.size() >= 2) {
      int32_t root_i = 0;
      for (size_t pi = 0; pi < pins.size(); ++pi) {
        if (pins[pi].get_pin_idx() == nd.driver_pin_idx) {
          root_i = static_cast<int32_t>(pi);
          break;
        }
      }
      std::vector<timing_rc::RCTreeEdge> edges;
      edges.reserve(pins.size() - 1);
      std::vector<double> caps(pins.size(), 0.0);
      std::vector<double> weights(pins.size(), 0.0);
      const PlanarCoord root_coord = pins[static_cast<size_t>(root_i)].get_access_point().get_real_coord();
      for (size_t pi = 0; pi < pins.size(); ++pi) {
        const int32_t pid = pins[pi].get_pin_idx();
        if (auto cit = nd.pin_cap_pf.find(pid); cit != nd.pin_cap_pf.end()) {
          caps[pi] = cit->second;
        }
        if (auto wit = nd.pin_weight.find(pid); wit != nd.pin_weight.end()) {
          weights[pi] = wit->second;
        }
        if (static_cast<int32_t>(pi) != root_i) {
          const PlanarCoord sc = pins[pi].get_access_point().get_real_coord();
          const double len_um = static_cast<double>(RTUTIL.getManhattanDistance(root_coord, sc)) / static_cast<double>(micron_dbu);
          edges.push_back({root_i, static_cast<int32_t>(pi), len_um * ctx.r0_ohm_per_um, len_um * ctx.c0_pf_per_um});
        }
      }
      try {
        auto tr = timing_rc::computeTreeGradients(static_cast<int32_t>(pins.size()), edges, root_i, caps, weights,
                                                  nd.driver_rd_ohm, nd.power_gc, nd.extra_slew_gc_ohm);
        nd.sr_driver_gr = tr.driver_gr;
        nd.sr_driver_gc = tr.driver_gc;
      } catch (const std::exception&) {
        nd.sr_driver_gr = nd.total_weight * total_pin_cap_pf;
        nd.sr_driver_gc = nd.total_weight * nd.driver_rd_ohm + nd.extra_slew_gc_ohm + nd.power_gc;
      }
    }

    ctx.net_data_map.emplace(net_idx, std::move(nd));
  }

  // 6. Save compact STA-free surrogate timing DAG + per-net NLDM metadata when Scheme S3 refresh is enabled.
  if (timing_enabled && rc_config.sr_refresh && !graph_in.vertices.empty()) {
    auto surrogate = std::make_shared<timing_rc::SurrogateTimingData>();
    const size_t n_verts = graph_in.vertices.size();
    std::vector<std::vector<int32_t>> children(n_verts);
    std::vector<uint32_t> indeg(n_verts, 0);
    for (size_t v = 0; v < n_verts; ++v) {
      indeg[v] = static_cast<uint32_t>(graph_in.vertices[v].parents.size());
      for (int32_t u : graph_in.vertices[v].parents) {
        if (u >= 0 && static_cast<size_t>(u) < n_verts) {
          children[static_cast<size_t>(u)].push_back(static_cast<int32_t>(v));
        }
      }
    }
    surrogate->topo_order.reserve(n_verts);
    for (size_t i = 0; i < n_verts; ++i) {
      if (indeg[i] == 0) {
        surrogate->topo_order.push_back(static_cast<int32_t>(i));
      }
    }
    for (size_t head = 0; head < surrogate->topo_order.size(); ++head) {
      const int32_t u = surrogate->topo_order[head];
      for (int32_t v : children[static_cast<size_t>(u)]) {
        if (--indeg[static_cast<size_t>(v)] == 0) {
          surrogate->topo_order.push_back(v);
        }
      }
    }

    surrogate->net_meta.reserve(rt_net_list.size());
    const bool want_kappa = rc_config.enable_slew_adjoint;
    for (Net& rt_net : rt_net_list) {
      if (rt_net.get_connect_type() == ConnectType::kClock || rt_net.get_pin_list().size() < 2) {
        continue;
      }
      const int32_t net_idx = rt_net.get_net_idx();
      timing_rc::SurrogateNetMeta meta;
      for (Pin& pin : rt_net.get_pin_list()) {
        if (pin.get_is_driven()) {
          meta.driver_pin_idx = pin.get_pin_idx();
          break;
        }
      }
      double total_pin_cap_pf = 0.0;
      if (auto lit = net_idx_to_sta_loads.find(net_idx); lit != net_idx_to_sta_loads.end()) {
        meta.pin_caps_pf.reserve(lit->second.size());
        for (int32_t vid : lit->second) {
          const auto& lp = td.pins[static_cast<size_t>(vid)];
          const double cap = std::max({lp.capacitance_pf, lp.rise_capacitance_pf, lp.fall_capacitance_pf});
          if (std::isfinite(cap) && cap > 0.0) {
            total_pin_cap_pf += cap;
            const int32_t pin_idx = graph_in.vertices[static_cast<size_t>(vid)].pin_idx;
            if (pin_idx >= 0) {
              meta.pin_caps_pf.emplace_back(pin_idx, cap);
            }
          }
        }
      }
      auto [rd, ks] = queryDriverNLDM(net_idx, total_pin_cap_pf, include_driver_rd, want_kappa);
      meta.driver_rd_ohm = rd;
      meta.driver_kappa_s_ohm = ks;
      surrogate->net_meta.emplace(net_idx, std::move(meta));
    }
    surrogate->base_graph = std::move(graph_in);
    ctx.surrogate = std::move(surrogate);
  }

  ctx.ready = !ctx.net_data_map.empty()
              || (timing_enabled && rc_config.sr_refresh && ctx.surrogate != nullptr && !ctx.surrogate->base_graph.vertices.empty());
  RTLOG.info(Loc::current(), "TimingRC context ready: active_nets=", ctx.net_data_map.size(),
             ", surrogate_nets=", (ctx.surrogate ? ctx.surrogate->net_meta.size() : 0),
             ", r0=", ctx.r0_ohm_per_um, " ohm/um, c0=", ctx.c0_pf_per_um,
             " pF/um, sr_min_layer_factor=", ctx.sr_min_layer_factor, ".");
  return ctx;
}

void RTInterface::refreshTimingRCContextFromSegments(const std::map<int32_t, std::vector<Segment<LayerCoord>>>& net_segments,
                                                     bool coords_in_gcell, double ema_mu)
{
  auto& ctx = RTDM.getDatabase().get_timing_rc_context();
  if (!ctx.ready) {
    return;
  }
  const bool has_surrogate = ctx.config.sr_refresh && ctx.surrogate != nullptr && !ctx.surrogate->base_graph.vertices.empty();
  if (!has_surrogate && ctx.net_data_map.empty()) {
    return;
  }

  const timing_rc::TimingRCContext prev = ctx;
  const bool prev_had_nets = !prev.net_data_map.empty();
  auto& rt_net_list = RTDM.getDatabase().get_net_list();
  const int32_t micron_dbu = std::max<int32_t>(1, RTDM.getDatabase().get_micron_dbu());
  auto& gcell_map = RTDM.getDatabase().get_gcell_map();
  const int32_t gx_max = std::max<int32_t>(0, gcell_map.get_x_size() - 1);
  const int32_t gy_max = std::max<int32_t>(0, gcell_map.get_y_size() - 1);
  constexpr double kDefaultViaROhm = 2.0;

  auto segmentLengthUm = [&](const LayerCoord& a, const LayerCoord& b) -> double {
    if (a.get_layer_idx() != b.get_layer_idx()) {
      return 0.0;
    }
    if (coords_in_gcell && gcell_map.get_x_size() > 0 && gcell_map.get_y_size() > 0) {
      const PlanarCoord pa = gcell_map[std::clamp(a.get_x(), 0, gx_max)][std::clamp(a.get_y(), 0, gy_max)].getMidPoint();
      const PlanarCoord pb = gcell_map[std::clamp(b.get_x(), 0, gx_max)][std::clamp(b.get_y(), 0, gy_max)].getMidPoint();
      return static_cast<double>(RTUTIL.getManhattanDistance(pa, pb)) / static_cast<double>(micron_dbu);
    }
    return static_cast<double>(RTUTIL.getManhattanDistance(a.get_planar_coord(), b.get_planar_coord())) / static_cast<double>(micron_dbu);
  };

  struct SpanningRCTree
  {
    int32_t n_nodes = 0;
    int32_t root_id = 0;
    std::vector<std::pair<int32_t, int32_t>> pin_node_ids;  // (node_id, pin_idx)
    std::vector<timing_rc::RCTreeEdge> tree_edges;
    double total_wire_cap_pf = 0.0;
    bool valid = false;
  };

  auto buildSpanningTree = [&](Net& rt_net, int32_t driver_pin_idx, const std::vector<Segment<LayerCoord>>& segs) -> SpanningRCTree {
    SpanningRCTree out;
    std::map<LayerCoord, int32_t, CmpLayerCoordByXASC> coord_to_id;
    std::vector<LayerCoord> id_to_coord;
    auto getId = [&](const LayerCoord& c) -> int32_t {
      auto [it, ins] = coord_to_id.emplace(c, static_cast<int32_t>(id_to_coord.size()));
      if (ins) {
        id_to_coord.push_back(c);
      }
      return it->second;
    };

    // 1. Build nodes & edges from routed segments FIRST (matching exportGlobalRouteOutputs topology).
    struct RawEdge
    {
      int32_t a;
      int32_t b;
      double r;
      double c;
    };
    std::vector<RawEdge> raw_edges;
    raw_edges.reserve(segs.size());
    for (const auto& seg : segs) {
      const int32_t l1 = seg.get_first().get_layer_idx();
      const int32_t l2 = seg.get_second().get_layer_idx();
      if (l1 != l2 && seg.get_first().get_planar_coord() == seg.get_second().get_planar_coord()) {
        // Expand multi-layer via stacks into unit-layer hops so intermediate metal junctions connect.
        const int32_t lo = std::min(l1, l2);
        const int32_t hi = std::max(l1, l2);
        const PlanarCoord pc = seg.get_first().get_planar_coord();
        for (int32_t l = lo; l < hi; ++l) {
          int32_t u = getId(LayerCoord(pc, l));
          int32_t v = getId(LayerCoord(pc, l + 1));
          if (u != v) {
            raw_edges.push_back({u, v, kDefaultViaROhm, 0.0});
          }
        }
        continue;
      }
      int32_t u = getId(seg.get_first());
      int32_t v = getId(seg.get_second());
      if (u == v) {
        continue;
      }
      double r_ohm = 0.0;
      double c_pf = 0.0;
      if (l1 == l2 && l1 >= 0 && static_cast<size_t>(l1) < ctx.layer_rc.size()) {
        const double len_um = segmentLengthUm(seg.get_first(), seg.get_second());
        const auto [rl, cl] = ctx.layer_rc[static_cast<size_t>(l1)];
        r_ohm = len_um * (rl > 0.0 ? rl : ctx.r0_ohm_per_um);
        c_pf = len_um * (cl > 0.0 ? cl : ctx.c0_pf_per_um);
      } else if (l1 != l2) {
        r_ohm = static_cast<double>(std::abs(l2 - l1)) * kDefaultViaROhm;
      }
      raw_edges.push_back({u, v, r_ohm, c_pf});
    }

    const size_t routed_node_count = id_to_coord.size();
    if (routed_node_count == 0) {
      return out;
    }

    // 2. Attach each pin to its exact routed node if present, else its nearest routed node
    //    (handles pins on metal1 below bottom_routing_layer metal2, or pins along merged GR segments).
    int32_t root_id = -1;
    out.pin_node_ids.reserve(rt_net.get_pin_list().size());
    for (Pin& pin : rt_net.get_pin_list()) {
      LayerCoord pc = coords_in_gcell ? pin.get_access_point().getGridLayerCoord() : pin.get_access_point().getRealLayerCoord();
      int32_t nid = -1;
      if (auto it = coord_to_id.find(pc); it != coord_to_id.end()) {
        nid = it->second;
      } else {
        int32_t best_id = 0;
        int64_t best_d = std::numeric_limits<int64_t>::max();
        for (size_t i = 0; i < routed_node_count; ++i) {
          const auto& c = id_to_coord[i];
          const int64_t xy_d = std::abs(static_cast<int64_t>(c.get_x()) - static_cast<int64_t>(pc.get_x()))
                               + std::abs(static_cast<int64_t>(c.get_y()) - static_cast<int64_t>(pc.get_y()));
          const int64_t l_d = std::abs(static_cast<int64_t>(c.get_layer_idx()) - static_cast<int64_t>(pc.get_layer_idx()));
          const int64_t d = xy_d * 100 + l_d;
          if (d < best_d) {
            best_d = d;
            best_id = static_cast<int32_t>(i);
          }
        }
        nid = best_id;
      }
      out.pin_node_ids.emplace_back(nid, pin.get_pin_idx());
      if (pin.get_pin_idx() == driver_pin_idx || (root_id < 0 && pin.get_is_driven())) {
        root_id = nid;
      }
    }
    if (root_id < 0) {
      root_id = 0;
    }

    const int32_t n_nodes = static_cast<int32_t>(id_to_coord.size());
    if (n_nodes < 2) {
      return out;
    }

    std::vector<int32_t> dsu(static_cast<size_t>(n_nodes));
    std::iota(dsu.begin(), dsu.end(), 0);
    auto findRoot = [&](auto&& self, int32_t x) -> int32_t {
      return dsu[static_cast<size_t>(x)] == x ? x : (dsu[static_cast<size_t>(x)] = self(self, dsu[static_cast<size_t>(x)]));
    };
    out.tree_edges.reserve(static_cast<size_t>(n_nodes - 1));
    for (const auto& re : raw_edges) {
      int32_t ra = findRoot(findRoot, re.a);
      int32_t rb = findRoot(findRoot, re.b);
      if (ra != rb) {
        dsu[static_cast<size_t>(ra)] = rb;
        out.tree_edges.push_back({re.a, re.b, re.r, re.c});
        out.total_wire_cap_pf += re.c;
      }
    }
    for (int32_t v = 0; v < n_nodes; ++v) {
      int32_t rv = findRoot(findRoot, v);
      int32_t rr = findRoot(findRoot, root_id);
      if (rv != rr) {
        dsu[static_cast<size_t>(rv)] = rr;
        out.tree_edges.push_back({root_id, v, 0.0, 0.0});
      }
    }
    if (static_cast<int32_t>(out.tree_edges.size()) != n_nodes - 1) {
      return out;
    }
    out.n_nodes = n_nodes;
    out.root_id = root_id;
    out.valid = true;
    return out;
  };

  if (has_surrogate) {
    // True Scheme S3: zero-extra-STA full-DAG forward Elmore+NLDM surrogate slack propagation + adjoint refresh.
    const auto& surrogate = *ctx.surrogate;
    std::vector<int32_t> seg_net_ids;
    seg_net_ids.reserve(net_segments.size());
    for (const auto& [net_idx, segs] : net_segments) {
      if (!segs.empty() && net_idx >= 0 && net_idx < static_cast<int32_t>(rt_net_list.size())
          && surrogate.net_meta.find(net_idx) != surrogate.net_meta.end()) {
        seg_net_ids.push_back(net_idx);
      }
    }

    std::vector<timing_rc::NetRoutedElmore> elmore_results(seg_net_ids.size());
    std::vector<uint8_t> elmore_ok(seg_net_ids.size(), 0);
    const int num_threads = std::max(1, RTDM.getConfig().thread_number);

#pragma omp parallel for schedule(dynamic, 256) num_threads(num_threads) if (num_threads > 1 && seg_net_ids.size() >= 256)
    for (size_t idx = 0; idx < seg_net_ids.size(); ++idx) {
      const int32_t net_idx = seg_net_ids[idx];
      const auto mit = surrogate.net_meta.find(net_idx);
      const auto sit = net_segments.find(net_idx);
      if (mit == surrogate.net_meta.end() || sit == net_segments.end()) {
        continue;
      }
      const auto& meta = mit->second;
      SpanningRCTree st = buildSpanningTree(rt_net_list[static_cast<size_t>(net_idx)], meta.driver_pin_idx, sit->second);
      if (!st.valid) {
        continue;
      }
      const size_t n = static_cast<size_t>(st.n_nodes);
      std::vector<std::vector<std::pair<int32_t, size_t>>> adj(n);
      for (size_t ei = 0; ei < st.tree_edges.size(); ++ei) {
        const auto& e = st.tree_edges[ei];
        adj[static_cast<size_t>(e.a)].emplace_back(e.b, ei);
        adj[static_cast<size_t>(e.b)].emplace_back(e.a, ei);
      }
      std::vector<int32_t> parent(n, -1);
      std::vector<size_t> in_edge(n, st.tree_edges.size());
      std::vector<int32_t> order;
      order.reserve(n);
      order.push_back(st.root_id);
      for (size_t h = 0; h < order.size(); ++h) {
        const int32_t u = order[h];
        for (const auto& [v, ei] : adj[static_cast<size_t>(u)]) {
          if (ei == in_edge[static_cast<size_t>(u)]) {
            continue;
          }
          if (v != st.root_id && parent[static_cast<size_t>(v)] == -1) {
            parent[static_cast<size_t>(v)] = u;
            in_edge[static_cast<size_t>(v)] = ei;
            order.push_back(v);
          }
        }
      }
      if (order.size() != n) {
        continue;
      }

      std::vector<double> down_cap(n, 0.0);
      for (const auto& [nid, pid] : st.pin_node_ids) {
        for (const auto& [mpid, cap] : meta.pin_caps_pf) {
          if (mpid == pid) {
            down_cap[static_cast<size_t>(nid)] += cap;
            break;
          }
        }
      }
      for (size_t i = n; i-- > 1;) {
        const size_t v = static_cast<size_t>(order[i]);
        const size_t u = static_cast<size_t>(parent[v]);
        const auto& e = st.tree_edges[in_edge[v]];
        down_cap[u] += down_cap[v] + e.c_pf;
      }
      std::vector<double> elmore_ps(n, 0.0);
      for (size_t i = 1; i < n; ++i) {
        const size_t v = static_cast<size_t>(order[i]);
        const size_t u = static_cast<size_t>(parent[v]);
        const auto& e = st.tree_edges[in_edge[v]];
        elmore_ps[v] = elmore_ps[u] + e.r_ohm * (down_cap[v] + 0.5 * e.c_pf);
      }

      auto& rec = elmore_results[idx];
      rec.total_wire_cap_pf = st.total_wire_cap_pf;
      rec.sink_elmore_ns.reserve(st.pin_node_ids.size());
      for (const auto& [nid, pid] : st.pin_node_ids) {
        if (pid != meta.driver_pin_idx) {
          rec.sink_elmore_ns.emplace_back(pid, elmore_ps[static_cast<size_t>(nid)] * 1e-3);
        }
      }
      elmore_ok[idx] = 1;
    }

    std::unordered_map<int32_t, timing_rc::NetRoutedElmore> net_elmore_map;
    net_elmore_map.reserve(seg_net_ids.size() * 2 + 16);
    for (size_t idx = 0; idx < seg_net_ids.size(); ++idx) {
      if (elmore_ok[idx]) {
        net_elmore_map.emplace(seg_net_ids[idx], std::move(elmore_results[idx]));
      }
    }

    auto prop = timing_rc::propagateSurrogateGraphSlacks(surrogate, net_elmore_map, ctx.config.enable_slew_adjoint);

    timing_rc::TimingRCConfig refresh_cfg = ctx.config;
    if (prop.negative_endpoints == 0 && prop.finite_endpoints > 0) {
      refresh_cfg.negative_only_endpoints = false;
    }
    auto new_audit = timing_rc::computeInterNetGradients(prop.updated_graph, refresh_cfg);
    if (!new_audit.valid) {
      RTLOG.warn(Loc::current(), "TimingRC S3 surrogate adjoint failed: ", new_audit.message);
      return;
    }

    std::vector<int32_t> active_ids;
    {
      std::set<int32_t> id_set;
      for (const auto& [nid, _] : new_audit.net_pin_weight) {
        id_set.insert(nid);
      }
      for (const auto& [nid, _] : new_audit.net_slew_weight) {
        id_set.insert(nid);
      }
      active_ids.assign(id_set.begin(), id_set.end());
    }

    std::vector<timing_rc::NetTimingRCData> rebuilt(active_ids.size());
    std::vector<uint8_t> rebuilt_ok(active_ids.size(), 0);
#pragma omp parallel for schedule(dynamic, 256) num_threads(num_threads) if (num_threads > 1 && active_ids.size() >= 256)
    for (size_t i = 0; i < active_ids.size(); ++i) {
      const int32_t net_idx = active_ids[i];
      if (net_idx < 0 || net_idx >= static_cast<int32_t>(rt_net_list.size())) {
        continue;
      }
      Net& rt_net = rt_net_list[static_cast<size_t>(net_idx)];
      if (rt_net.get_connect_type() == ConnectType::kClock) {
        continue;
      }

      timing_rc::NetTimingRCData nd;
      nd.net_idx = net_idx;
      double total_pin_cap_pf = 0.0;
      if (auto mit = surrogate.net_meta.find(net_idx); mit != surrogate.net_meta.end()) {
        const auto& meta = mit->second;
        nd.driver_pin_idx = meta.driver_pin_idx;
        nd.driver_rd_ohm = meta.driver_rd_ohm;
        nd.driver_kappa_s_ohm = meta.driver_kappa_s_ohm;
        for (const auto& [pid, cap] : meta.pin_caps_pf) {
          nd.pin_cap_pf[pid] = cap;
          total_pin_cap_pf += cap;
        }
      } else {
        for (Pin& pin : rt_net.get_pin_list()) {
          if (pin.get_is_driven()) {
            nd.driver_pin_idx = pin.get_pin_idx();
            break;
          }
        }
      }
      if (auto wit = new_audit.net_pin_weight.find(net_idx); wit != new_audit.net_pin_weight.end()) {
        nd.pin_weight = wit->second;
        for (const auto& [_, w] : nd.pin_weight) {
          nd.total_weight += w;
        }
      }
      if (auto swit = new_audit.net_slew_weight.find(net_idx); swit != new_audit.net_slew_weight.end()) {
        nd.slew_weight = swit->second;
      }
      if (ctx.config.enable_slew_adjoint && ctx.config.cell_slew_scale > 0.0 && nd.slew_weight > 0.0) {
        nd.extra_slew_gc_ohm = ctx.config.cell_slew_scale * nd.slew_weight * nd.driver_kappa_s_ohm;
      }

      bool tree_done = false;
      if (auto sit = net_segments.find(net_idx); sit != net_segments.end() && !sit->second.empty()) {
        SpanningRCTree st = buildSpanningTree(rt_net, nd.driver_pin_idx, sit->second);
        if (st.valid) {
          std::vector<double> caps(static_cast<size_t>(st.n_nodes), 0.0);
          std::vector<double> weights(static_cast<size_t>(st.n_nodes), 0.0);
          for (const auto& [nid, pid] : st.pin_node_ids) {
            if (auto cit = nd.pin_cap_pf.find(pid); cit != nd.pin_cap_pf.end()) {
              caps[static_cast<size_t>(nid)] += cit->second;
            }
            if (auto wit = nd.pin_weight.find(pid); wit != nd.pin_weight.end()) {
              weights[static_cast<size_t>(nid)] += wit->second;
            }
          }
          try {
            auto tr = timing_rc::computeTreeGradients(st.n_nodes, st.tree_edges, st.root_id, caps, weights,
                                                      nd.driver_rd_ohm, nd.power_gc, nd.extra_slew_gc_ohm);
            nd.sr_driver_gr = tr.driver_gr;
            nd.sr_driver_gc = tr.driver_gc;
            tree_done = true;
          } catch (const std::exception&) {
          }
        }
      }
      if (!tree_done) {
        nd.sr_driver_gr = nd.total_weight * total_pin_cap_pf;
        nd.sr_driver_gc = nd.total_weight * nd.driver_rd_ohm + nd.extra_slew_gc_ohm + nd.power_gc;
      }
      rebuilt[i] = std::move(nd);
      rebuilt_ok[i] = 1;
    }

    ctx.net_data_map.clear();
    for (size_t i = 0; i < active_ids.size(); ++i) {
      if (rebuilt_ok[i]) {
        ctx.net_data_map.emplace(active_ids[i], std::move(rebuilt[i]));
      }
    }
    ctx.inter_net_audit = std::move(new_audit);
    ctx.ready = !ctx.net_data_map.empty() || has_surrogate;

    const double eff_mu = prev_had_nets ? ema_mu : 1.0;
    if (prev_had_nets && eff_mu < 1.0 - 1e-12) {
      timing_rc::blendTimingRCContext(prev, ctx, eff_mu);
    }
    ctx.surrogate = prev.surrogate;
    RTLOG.info(Loc::current(), "TimingRC S3 surrogate refresh: propagated=", prop.propagated_nets,
               " nets, surr_WNS=", prop.wns_ns, " ns, surr_TNS=", prop.tns_ns,
               " ns, neg_ep=", prop.negative_endpoints, ", active_nets=", ctx.net_data_map.size(),
               ", ema_mu=", eff_mu, ".");
    return;
  }

  // Fallback path (DR-only refresh without surrogate graph): update per-net Elmore RC tree sensitivities.
  size_t refreshed_nets = 0;
  for (auto& [net_idx, nd] : ctx.net_data_map) {
    auto sit = net_segments.find(net_idx);
    if (sit == net_segments.end() || sit->second.empty() || net_idx < 0 || net_idx >= static_cast<int32_t>(rt_net_list.size())) {
      continue;
    }
    SpanningRCTree st = buildSpanningTree(rt_net_list[static_cast<size_t>(net_idx)], nd.driver_pin_idx, sit->second);
    if (!st.valid) {
      continue;
    }
    std::vector<double> caps(static_cast<size_t>(st.n_nodes), 0.0);
    std::vector<double> weights(static_cast<size_t>(st.n_nodes), 0.0);
    for (const auto& [nid, pid] : st.pin_node_ids) {
      if (auto cit = nd.pin_cap_pf.find(pid); cit != nd.pin_cap_pf.end()) {
        caps[static_cast<size_t>(nid)] += cit->second;
      }
      if (auto wit = nd.pin_weight.find(pid); wit != nd.pin_weight.end()) {
        weights[static_cast<size_t>(nid)] += wit->second;
      }
    }
    try {
      auto tr = timing_rc::computeTreeGradients(st.n_nodes, st.tree_edges, st.root_id, caps, weights,
                                                nd.driver_rd_ohm, nd.power_gc, nd.extra_slew_gc_ohm);
      nd.sr_driver_gr = tr.driver_gr;
      nd.sr_driver_gc = tr.driver_gc;
      ++refreshed_nets;
    } catch (const std::exception&) {
    }
  }

  if (refreshed_nets > 0 && ema_mu < 1.0 - 1e-12) {
    timing_rc::blendTimingRCContext(prev, ctx, ema_mu);
  }
  RTLOG.info(Loc::current(), "TimingRC S3 online refresh: updated ", refreshed_nets, " nets (ema_mu=", ema_mu, ").");
}

void RTInterface::exportGlobalRouteOutputs()
{
  Monitor monitor;
  const Config& cfg = RTDM.getConfig();
  Database& db = RTDM.getDatabase();
  auto& rt_net_list = db.get_net_list();
  auto& gr_map = db.get_net_global_result_map();
  auto& routing_layers = db.get_routing_layer_list();
  auto& gcell_map = db.get_gcell_map();
  if (rt_net_list.empty() || routing_layers.empty() || gcell_map.get_x_size() <= 0 || gcell_map.get_y_size() <= 0) {
    return;
  }

  const int32_t micron_dbu = std::max<int32_t>(1, db.get_micron_dbu());
  const int32_t gx_max = gcell_map.get_x_size() - 1;
  const int32_t gy_max = gcell_map.get_y_size() - 1;

  // Query per-layer Tech LEF wire RC (ohm/um, pF/um); compute fallback average RC.
  std::vector<std::pair<double, double>> layer_rc(routing_layers.size(), {0.0, 0.0});
  for (int32_t l = 0; l < static_cast<int32_t>(routing_layers.size()); ++l) {
    if (auto rc = getLayerWireUnitRC(l); rc && rc->first > 0.0 && rc->second > 0.0) {
      layer_rc[static_cast<size_t>(l)] = *rc;
    }
  }
  auto [r0, c0] = timing_rc::computeAverageLayerRC(layer_rc, cfg.bottom_routing_layer_idx, cfg.top_routing_layer_idx);
  if (r0 <= 0.0 || !std::isfinite(r0)) {
    r0 = 1.0;
  }
  if (c0 <= 0.0 || !std::isfinite(c0)) {
    c0 = 0.00015;
  }
  const double default_via_r_ohm = 2.0;

  auto escapeSpefName = [](const std::string& raw) -> std::string {
    std::string out;
    out.reserve(raw.size() + 8);
    for (char ch : raw) {
      if (ch == '\\' || ch == ':' || ch == '.' || ch == '$' || ch == '[' || ch == ']' || ch == ' ' || ch == '*' || ch == '(' || ch == ')' || ch == '|'
          || ch == '<' || ch == '>' || ch == '{' || ch == '}') {
        out.push_back('\\');
      }
      out.push_back(ch);
    }
    return out;
  };

  // Build *NAME_MAP table for compact, unambiguous IEEE-1481 SPEF binding in iSTA.
  std::unordered_map<std::string, uint32_t> name_to_id;
  std::vector<std::string> id_to_escaped;
  name_to_id.reserve(rt_net_list.size() * 2);
  id_to_escaped.reserve(rt_net_list.size() * 2);
  auto internName = [&](const std::string& raw) -> uint32_t {
    auto [it, inserted] = name_to_id.emplace(raw, static_cast<uint32_t>(id_to_escaped.size() + 1));
    if (inserted) {
      id_to_escaped.push_back(escapeSpefName(raw));
    }
    return it->second;
  };

  for (Net& net : rt_net_list) {
    if (net.get_pin_list().size() < 2) {
      continue;
    }
    internName(net.get_net_name());
    for (Pin& pin : net.get_pin_list()) {
      if (pin.get_inst_name().empty()) {
        internName(pin.get_pin_name());
      } else {
        internName(pin.get_inst_name());
      }
    }
  }

  const std::string design_name = (dmInst->get_idb_design() != nullptr && !dmInst->get_idb_design()->get_design_name().empty())
                                      ? dmInst->get_idb_design()->get_design_name()
                                      : "design";
  const std::string spef_path = cfg.temp_directory_path + "gr_routed.spef";
  std::ofstream spef(spef_path, std::ios::out | std::ios::trunc);
  if (!spef.is_open()) {
    RTLOG.warn(Loc::current(), "exportGlobalRouteOutputs: failed to open ", spef_path);
    return;
  }

  spef << "*SPEF \"IEEE 1481-1999\"\n"
       << "*DESIGN \"" << design_name << "\"\n"
       << "*DATE \"2026\"\n"
       << "*VENDOR \"ecc-tools\"\n"
       << "*PROGRAM \"iRT-GR\"\n"
       << "*VERSION \"1.0\"\n"
       << "*DESIGN_FLOW \"NETLIST_TYPE_VERILOG\"\n"
       << "*DIVIDER /\n"
       << "*DELIMITER :\n"
       << "*BUS_DELIMITER [ ]\n"
       << "*T_UNIT 1 NS\n"
       << "*C_UNIT 1 PF\n"
       << "*R_UNIT 1 OHM\n"
       << "*L_UNIT 1 HENRY\n"
       << "*NAME_MAP\n";
  for (size_t i = 0; i < id_to_escaped.size(); ++i) {
    spef << "*" << (i + 1) << " " << id_to_escaped[i] << "\n";
  }
  spef << "\n";

  auto gcellMid = [&](int32_t gx, int32_t gy) -> PlanarCoord {
    return gcell_map[std::clamp(gx, 0, gx_max)][std::clamp(gy, 0, gy_max)].getMidPoint();
  };

  size_t spef_nets_written = 0;
  double total_c_pf = 0.0;
  double total_r_ohm = 0.0;
  char num_buf[64];

  for (Net& net : rt_net_list) {
    auto& pins = net.get_pin_list();
    if (pins.size() < 2) {
      continue;
    }
    const uint32_t net_id = internName(net.get_net_name());
    std::map<LayerCoord, int32_t, CmpLayerCoordByXASC> coord_to_nid;
    std::vector<LayerCoord> nid_to_coord;
    auto getNid = [&](const LayerCoord& c) -> int32_t {
      auto [it, ins] = coord_to_nid.emplace(c, static_cast<int32_t>(nid_to_coord.size() + 1));
      if (ins) {
        nid_to_coord.push_back(c);
      }
      return it->second;
    };

    struct SpefPin
    {
      std::string token;
      bool is_port;
      char dir;
      LayerCoord grid_coord;
      PlanarCoord real_coord;
      int32_t nid;
    };
    std::vector<SpefPin> spef_pins;
    spef_pins.reserve(pins.size());
    for (Pin& pin : pins) {
      const bool is_port = pin.get_inst_name().empty();
      std::string tok;
      if (is_port) {
        tok = "*" + std::to_string(internName(pin.get_pin_name()));
      } else {
        tok = "*" + std::to_string(internName(pin.get_inst_name())) + ":" + escapeSpefName(pin.get_local_pin_name());
      }
      const LayerCoord gc = pin.get_access_point().getGridLayerCoord();
      const PlanarCoord rc = pin.get_access_point().getRealLayerCoord().get_planar_coord();
      spef_pins.push_back({std::move(tok), is_port, pin.get_is_driven() ? 'O' : 'I', gc, rc, 0});
    }

    struct ResEdge
    {
      int32_t u;
      int32_t v;
      double r_ohm;
      double c_pf;
    };
    std::vector<ResEdge> edges;
    auto git = gr_map.find(net.get_net_idx());
    const bool has_gr_segs = (git != gr_map.end() && !git->second.empty());

    if (has_gr_segs) {
      edges.reserve(git->second.size() + pins.size());
      std::set<std::pair<int32_t, int32_t>> seen_uv;
      for (const Segment<LayerCoord>& seg : git->second) {
        const LayerCoord& a = seg.get_first();
        const LayerCoord& b = seg.get_second();
        int32_t u = getNid(a);
        int32_t v = getNid(b);
        if (u == v) {
          continue;
        }
        auto ek = (u < v) ? std::make_pair(u, v) : std::make_pair(v, u);
        if (!seen_uv.insert(ek).second) {
          continue;
        }
        double r_ohm = 0.0;
        double c_pf = 0.0;
        if (a.get_layer_idx() == b.get_layer_idx()) {
          const int32_t l = a.get_layer_idx();
          const double len_um = static_cast<double>(RTUTIL.getManhattanDistance(gcellMid(a.get_x(), a.get_y()), gcellMid(b.get_x(), b.get_y())))
                                / static_cast<double>(micron_dbu);
          double rl = r0;
          double cl = c0;
          if (l >= 0 && static_cast<size_t>(l) < layer_rc.size() && layer_rc[static_cast<size_t>(l)].first > 0.0) {
            rl = layer_rc[static_cast<size_t>(l)].first;
            cl = layer_rc[static_cast<size_t>(l)].second;
          }
          r_ohm = std::max(1e-4, len_um * rl);
          c_pf = len_um * cl;
        } else {
          r_ohm = std::max(1e-4, static_cast<double>(std::abs(a.get_layer_idx() - b.get_layer_idx())) * default_via_r_ohm);
        }
        edges.push_back({u, v, r_ohm, c_pf});
      }
      // Attach each pin to its exact GCell node if routed, else nearest routed node.
      for (SpefPin& sp : spef_pins) {
        if (auto it = coord_to_nid.find(sp.grid_coord); it != coord_to_nid.end()) {
          sp.nid = it->second;
        } else {
          int32_t best_nid = 1;
          int64_t best_d = std::numeric_limits<int64_t>::max();
          for (size_t i = 0; i < nid_to_coord.size(); ++i) {
            const LayerCoord& nc = nid_to_coord[i];
            const int64_t d = static_cast<int64_t>(std::abs(nc.get_x() - sp.grid_coord.get_x())) * 100
                              + static_cast<int64_t>(std::abs(nc.get_y() - sp.grid_coord.get_y())) * 100
                              + static_cast<int64_t>(std::abs(nc.get_layer_idx() - sp.grid_coord.get_layer_idx()));
            if (d < best_d) {
              best_d = d;
              best_nid = static_cast<int32_t>(i + 1);
            }
          }
          sp.nid = best_nid;
        }
      }
    } else {
      // Local net (all pins in single GCell): connect pins using real Manhattan AP distances.
      for (size_t i = 0; i < spef_pins.size(); ++i) {
        spef_pins[i].nid = static_cast<int32_t>(i + 1);
        nid_to_coord.push_back(spef_pins[i].grid_coord);
      }
      size_t root_idx = 0;
      for (size_t i = 0; i < spef_pins.size(); ++i) {
        if (spef_pins[i].dir == 'O') {
          root_idx = i;
          break;
        }
      }
      const int32_t l_ref = std::clamp(cfg.bottom_routing_layer_idx, 0, static_cast<int32_t>(layer_rc.size()) - 1);
      const double rl = (layer_rc[static_cast<size_t>(l_ref)].first > 0.0) ? layer_rc[static_cast<size_t>(l_ref)].first : r0;
      const double cl = (layer_rc[static_cast<size_t>(l_ref)].second > 0.0) ? layer_rc[static_cast<size_t>(l_ref)].second : c0;
      for (size_t i = 0; i < spef_pins.size(); ++i) {
        if (i == root_idx) {
          continue;
        }
        const double d_um = static_cast<double>(RTUTIL.getManhattanDistance(spef_pins[root_idx].real_coord, spef_pins[i].real_coord))
                            / static_cast<double>(micron_dbu);
        edges.push_back({spef_pins[root_idx].nid, spef_pins[i].nid, std::max(1e-4, d_um * rl), d_um * cl});
      }
    }

    const int32_t n_nodes = static_cast<int32_t>(nid_to_coord.size());
    if (n_nodes <= 0) {
      continue;
    }

    // Ensure full single-component connectivity across all routed nodes via Union-Find.
    std::vector<int32_t> parent(static_cast<size_t>(n_nodes + 1));
    std::iota(parent.begin(), parent.end(), 0);
    auto findRoot = [&](int32_t x) -> int32_t {
      while (parent[static_cast<size_t>(x)] != x) {
        parent[static_cast<size_t>(x)] = parent[static_cast<size_t>(parent[static_cast<size_t>(x)])];
        x = parent[static_cast<size_t>(x)];
      }
      return x;
    };
    for (const ResEdge& e : edges) {
      int32_t ru = findRoot(e.u);
      int32_t rv = findRoot(e.v);
      if (ru != rv) {
        parent[static_cast<size_t>(ru)] = rv;
      }
    }
    const int32_t anchor = spef_pins.front().nid;
    const int32_t ra = findRoot(anchor);
    for (int32_t nid = 1; nid <= n_nodes; ++nid) {
      int32_t rn = findRoot(nid);
      if (rn != ra) {
        const LayerCoord& ca = nid_to_coord[static_cast<size_t>(anchor - 1)];
        const LayerCoord& cn = nid_to_coord[static_cast<size_t>(nid - 1)];
        const double d_um = static_cast<double>(RTUTIL.getManhattanDistance(gcellMid(ca.get_x(), ca.get_y()), gcellMid(cn.get_x(), cn.get_y())))
                            / static_cast<double>(micron_dbu);
        const double rb = std::max(0.01, d_um * r0);
        edges.push_back({anchor, nid, rb, 0.0});
        parent[static_cast<size_t>(rn)] = ra;
      }
    }

    std::vector<double> node_cap(static_cast<size_t>(n_nodes + 1), 0.0);
    double net_total_cap = 0.0;
    for (const ResEdge& e : edges) {
      if (e.c_pf > 0.0) {
        node_cap[static_cast<size_t>(e.u)] += 0.5 * e.c_pf;
        node_cap[static_cast<size_t>(e.v)] += 0.5 * e.c_pf;
        net_total_cap += e.c_pf;
      }
      total_r_ohm += e.r_ohm;
    }
    total_c_pf += net_total_cap;

    std::snprintf(num_buf, sizeof(num_buf), "%.6f", net_total_cap);
    spef << "*D_NET *" << net_id << " " << num_buf << "\n*CONN\n";
    for (const SpefPin& sp : spef_pins) {
      spef << (sp.is_port ? "*P " : "*I ") << sp.token << " " << sp.dir << "\n";
    }
    spef << "*CAP\n";
    uint32_t cap_idx = 1;
    for (int32_t nid = 1; nid <= n_nodes; ++nid) {
      const double cv = node_cap[static_cast<size_t>(nid)];
      if (cv > 0.0) {
        std::snprintf(num_buf, sizeof(num_buf), "%.6f", cv);
        spef << cap_idx++ << " *" << net_id << ":" << nid << " " << num_buf << "\n";
      }
    }
    spef << "*RES\n";
    uint32_t res_idx = 1;
    for (const ResEdge& e : edges) {
      std::snprintf(num_buf, sizeof(num_buf), "%.6f", e.r_ohm);
      spef << res_idx++ << " *" << net_id << ":" << e.u << " *" << net_id << ":" << e.v << " " << num_buf << "\n";
    }
    for (const SpefPin& sp : spef_pins) {
      spef << res_idx++ << " " << sp.token << " *" << net_id << ":" << sp.nid << " 0.001000\n";
    }
    spef << "*END\n\n";
    ++spef_nets_written;
  }
  spef.close();
  RTLOG.info(Loc::current(), "Exported GR SPEF: nets=", spef_nets_written, ", total_C=", total_c_pf, " pF, total_R=", total_r_ohm,
             " ohm -> ", spef_path, monitor.getStatsInfo());

  // When running GR-only (e.g. ISPD 2025 Exp-1.1), also emit standard ISPD .guide file for cross-tool verification.
  if (cfg.gr_only != 0) {
    const std::string guide_path = cfg.temp_directory_path + "gr_routed.guide";
    std::ofstream guide(guide_path, std::ios::out | std::ios::trunc);
    if (guide.is_open()) {
      auto& gcell_axis = db.get_gcell_axis();
      size_t guide_nets = 0;
      for (Net& net : rt_net_list) {
        auto git = gr_map.find(net.get_net_idx());
        if (git == gr_map.end() || git->second.empty()) {
          continue;
        }
        guide << net.get_net_name() << "\n(\n";
        for (const Segment<LayerCoord>& seg : git->second) {
          const LayerCoord& a = seg.get_first();
          const LayerCoord& b = seg.get_second();
          const int32_t lx = std::clamp(std::min(a.get_x(), b.get_x()), 0, gx_max);
          const int32_t ly = std::clamp(std::min(a.get_y(), b.get_y()), 0, gy_max);
          const int32_t ux = std::clamp(std::max(a.get_x(), b.get_x()), 0, gx_max);
          const int32_t uy = std::clamp(std::max(a.get_y(), b.get_y()), 0, gy_max);
          const PlanarRect rect = RTUTIL.getRealRectByGCell(PlanarCoord(lx, ly), PlanarCoord(ux, uy), gcell_axis);
          const int32_t l_lo = std::clamp(std::min(a.get_layer_idx(), b.get_layer_idx()), 0, static_cast<int32_t>(routing_layers.size()) - 1);
          const int32_t l_hi = std::clamp(std::max(a.get_layer_idx(), b.get_layer_idx()), 0, static_cast<int32_t>(routing_layers.size()) - 1);
          for (int32_t l = l_lo; l <= l_hi; ++l) {
            guide << rect.get_ll_x() << " " << rect.get_ll_y() << " " << rect.get_ur_x() << " " << rect.get_ur_y() << " "
                  << routing_layers[static_cast<size_t>(l)].get_layer_name() << "\n";
          }
        }
        guide << ")\n";
        ++guide_nets;
      }
      guide.close();
      RTLOG.info(Loc::current(), "Exported GR guide: nets=", guide_nets, " -> ", guide_path);
    }
  }
}

#endif

#endif

// private

RTInterface* RTInterface::_rt_interface_instance = nullptr;

}  // namespace irt
