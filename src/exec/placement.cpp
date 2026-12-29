// Cost-based CPU/GPU placement: estimates each stage's cardinalities, prices every stage on both devices with
// the calibrated cost model, adds the PCIe cost of columns that are not resident in VRAM, and picks the cheaper
// device. The reasoning is rendered as an EXPLAIN table so every decision can be audited.
#include <cmath>
#include <cstdio>
#include <set>

#include "exec/engine.h"

namespace warpdb {
namespace {

void collect_cols(const Expr& e, std::set<std::pair<int, int>>& out) {
  if (e.kind == Expr::Col) out.insert({e.tbl, e.col});
  for (auto& a : e.args) collect_cols(*a, out);
}

std::string group3(double v) {  // 1234567 -> "1,234,567"
  long long n = static_cast<long long>(std::llround(v));
  std::string s = std::to_string(n < 0 ? -n : n), out;
  for (size_t i = 0; i < s.size(); ++i) {
    if (i && (s.size() - i) % 3 == 0) out += ',';
    out += s[i];
  }
  return n < 0 ? "-" + out : out;
}

std::string fmt(const char* f, double a) {
  char b[64];
  std::snprintf(b, sizeof b, f, a);
  return b;
}

}  // namespace

PlacementEstimate Engine::estimate_placement(PlannedQuery& pq) {
  PlacementEstimate est;
  const int T = static_cast<int>(pq.tabs.size());
  const Select& s = pq.sel;

  auto add_stage = [&](StageStat st) {
    StageEstimate e;
    st.gpu = false;
    e.cpu_ms = cost.predict(st);
    st.gpu = true;
    e.gpu_ms = cost.predict(st);
    e.stat = st;
    est.stages.push_back(e);
  };

  // ---- scans: selectivity measured on a sample of each table ----
  std::vector<size_t> rel_n(T);
  for (int k = 0; k < T; ++k) {
    const double n = static_cast<double>(pq.tabs[k]->nrows);
    double sel = sample_selectivity(pq, k);
    double out = n == 0 ? 0 : std::max(1.0, std::round(n * sel));
    rel_n[k] = static_cast<size_t>(out);
    StageStat st;
    st.op = StageOp::Scan;
    st.label = pq.tabs[k]->name;
    st.rows_in = n;
    st.rows_out = out;
    st.k1 = distinct_columns(pq.push[k]);
    st.k2 = expr_nodes(pq.push[k]);
    add_stage(st);
  }

  // ---- joins: replay the greedy order the executors will use, with estimated sizes ----
  double cur_n = 0;
  {
    std::vector<bool> joined(T, false);
    int start = pick_start(pq, rel_n);
    joined[start] = true;
    cur_n = static_cast<double>(rel_n[start]);
    int ntab = 1;
    for (int remaining = T - 1; remaining > 0; --remaining) {
      int best = pick_next(pq, joined, static_cast<size_t>(cur_n), rel_n);
      if (best < 0) break;  // cross join: execution will report the error
      int nk = 0;
      double out = join_estimate(pq, joined, static_cast<size_t>(cur_n), best, rel_n, &nk);
      out = std::min(std::max(1.0, out), 4e9);
      StageStat st;
      st.op = StageOp::Join;
      st.label = pq.tabs[best]->name;
      st.rows_in = cur_n;
      st.rows_aux = static_cast<double>(rel_n[best]);
      st.rows_out = out;
      st.k1 = nk;
      st.k2 = ++ntab;
      add_stage(st);
      cur_n = out;
      joined[best] = true;
    }
  }
  if (!pq.residual.empty()) cur_n = std::max(1.0, cur_n * 0.3);

  // ---- aggregation ----
  double n_after = cur_n;
  if (pq.agg_mode) {
    double groups = 1;
    if (!s.group_by.empty()) {
      groups = 1;
      for (auto& g : s.group_by) groups *= key_ndv(pq, g, static_cast<size_t>(cur_n));
      groups = std::min(groups, cur_n);
    }
    StageStat st;
    st.op = StageOp::Aggregate;
    st.rows_in = cur_n;
    st.rows_out = groups;
    st.k1 = static_cast<int>(s.group_by.size());
    st.k2 = static_cast<int>(pq.aggs.size());
    st.k3 = agg_expr_nodes(pq);
    add_stage(st);
    n_after = s.having ? std::max(1.0, groups * 0.5) : groups;
  }

  // ---- sort / limit / projection ----
  if (!s.order_by.empty()) {
    StageStat st;
    st.op = StageOp::Sort;
    st.rows_in = n_after;
    st.rows_out = s.limit >= 0 ? std::min(n_after, static_cast<double>(s.limit)) : n_after;
    st.k1 = static_cast<int>(s.order_by.size());
    add_stage(st);
  }
  if (s.limit >= 0) n_after = std::min(n_after, static_cast<double>(s.limit));
  {
    StageStat st;
    st.op = StageOp::Project;
    st.rows_in = n_after;
    st.rows_out = n_after;
    st.k1 = static_cast<int>(s.items.size());
    add_stage(st);
  }

  // ---- residency: every referenced base column must be in VRAM for the GPU plan ----
  std::set<std::pair<int, int>> cols;
  for (auto& v : pq.push) for (auto& e : v) collect_cols(*e, cols);
  for (auto& e : pq.edges) { collect_cols(*e.ea, cols); collect_cols(*e.eb, cols); }
  for (auto& e : pq.residual) collect_cols(*e, cols);
  for (auto& e : s.group_by) collect_cols(*e, cols);
  for (auto& e : pq.aggs) collect_cols(*e, cols);
  for (auto& it : s.items) collect_cols(*it.e, cols);
  if (s.having) collect_cols(*s.having, cols);
  for (auto& o : s.order_by) collect_cols(*o.e, cols);

  double total_bytes = 0, cold_bytes = 0;
  est.cols_total = static_cast<int>(cols.size());
  for (auto& [t, c] : cols) {
    const Column& col = *pq.tabs[t]->cols[c];
    double bytes = static_cast<double>(col.size()) * ((col.type == Type::INT64 || col.type == Type::FLOAT64) ? 8 : 4);
    total_bytes += bytes;
    if (!gpu_ || !gpu_->column_resident(col)) {
      cold_bytes += bytes;
      ++est.cols_cold;
    }
  }
  est.upload_mb = cold_bytes / 1e6;
  if (est.cols_cold > 0) {
    StageStat up;
    up.op = StageOp::Upload;
    up.gpu = true;
    up.rows_in = est.upload_mb;
    est.upload_ms = cost.predict(up);
  }

  est.gpu_feasible = gpu_ != nullptr;
  if (!gpu_) est.gpu_reason = "no GPU backend";
  else if (total_bytes > static_cast<double>(gpu_->cache_budget_bytes())) {
    est.gpu_feasible = false;
    est.gpu_reason = "working set " + fmt("%.0f", total_bytes / 1e6) + " MB exceeds the VRAM column budget of " +
                     fmt("%.0f", static_cast<double>(gpu_->cache_budget_bytes()) / 1e6) + " MB";
  }

  for (auto& st : est.stages) {
    est.cpu_ms += st.cpu_ms;
    est.gpu_ms += st.gpu_ms;
  }
  est.gpu_ms += est.upload_ms;

  // ---- out-of-core: the working set exceeds VRAM, but the largest table can be streamed through it in chunks ----
  // Cost: the stage work is the same, every chunk pays the fixed per-stage overhead again, and the streamed table is
  // uploaded in full on every query (chunk columns are never cached) next to the other tables' cold columns.
  if (gpu_ && !est.gpu_feasible && ooc_mode != "off") {
    OocPlan op = plan_ooc(pq, true);
    if (op.ok) {
      double fixed = 0, work_ms = 0, groups = 1;
      for (auto& e : est.stages) {
        StageStat zero = e.stat;
        zero.rows_in = zero.rows_aux = zero.rows_out = 0;
        zero.gpu = true;
        fixed += cost.predict(zero);
        work_ms += e.gpu_ms;
        if (e.stat.op == StageOp::Aggregate) groups = std::max(1.0, e.stat.rows_out);
      }
      double cold_other = 0;
      for (int t = 0; t < T; ++t) {
        if (t == op.drive) continue;
        for (int c : op.cols[t]) {
          const Column& col = *pq.tabs[t]->cols[c];
          if (!gpu_->column_resident(col)) cold_other += static_cast<double>(device_bytes(col));
        }
      }
      StageStat up;
      up.op = StageOp::Upload;
      up.gpu = true;
      up.rows_in = (op.drive_bytes + cold_other) / 1e6;
      double merge_ms = 0;
      if (pq.agg_mode) {
        StageStat mg;
        mg.op = StageOp::Aggregate;
        mg.gpu = false;
        mg.rows_in = std::min(op.chunks * groups, static_cast<double>(op.drive_rows));
        mg.rows_out = groups;
        mg.k1 = static_cast<int>(s.group_by.size());
        mg.k2 = static_cast<int>(pq.aggs.size());
        merge_ms = cost.predict(mg);
      }
      est.ooc_chunks = op.chunks;
      est.ooc_ms = work_ms + fixed * (op.chunks - 1) + cost.predict(up) + merge_ms;
      est.upload_mb = up.rows_in;
      est.upload_ms = cost.predict(up);
      est.gpu_ms = est.ooc_ms;
      est.gpu_feasible = true;
      est.gpu_reason.clear();
    }
  }
  est.choice = (est.gpu_feasible && est.gpu_ms < est.cpu_ms) ? "gpu" : "cpu";

  // ---- hybrid: scan / join / tail may each run on a different device ----
  // Phases hand over row-id relations (4 bytes per row per table), which cross PCIe when the device changes. Every
  // phase on the GPU needs its own columns resident in VRAM (uploaded once, shared between GPU phases).
  double phase_ms[PH_COUNT][2] = {};  // [phase][0 = cpu, 1 = gpu]
  for (auto& e : est.stages) {
    int ph = e.stat.op == StageOp::Scan ? PH_SCAN : e.stat.op == StageOp::Join ? PH_JOIN : PH_TAIL;
    phase_ms[ph][0] += e.cpu_ms;
    phase_ms[ph][1] += e.gpu_ms;
  }
  std::set<std::pair<int, int>> pcols[PH_COUNT];
  for (auto& v : pq.push) for (auto& e : v) collect_cols(*e, pcols[PH_SCAN]);
  for (auto& e : pq.edges) { collect_cols(*e.ea, pcols[PH_JOIN]); collect_cols(*e.eb, pcols[PH_JOIN]); }
  for (auto& e : pq.residual) collect_cols(*e, pcols[PH_JOIN]);
  for (auto& e : s.group_by) collect_cols(*e, pcols[PH_TAIL]);
  for (auto& e : pq.aggs) collect_cols(*e, pcols[PH_TAIL]);
  for (auto& it : s.items) collect_cols(*it.e, pcols[PH_TAIL]);
  if (s.having) collect_cols(*s.having, pcols[PH_TAIL]);
  for (auto& o : s.order_by) collect_cols(*o.e, pcols[PH_TAIL]);

  double scan_rows = 0;
  for (size_t r : rel_n) scan_rows += static_cast<double>(r);
  const double mb_scan_join = scan_rows * 4 / 1e6;
  const double mb_join_tail = cur_n * static_cast<double>(T) * 4 / 1e6;
  auto xfer_ms = [&](double mb) {
    StageStat x;
    x.op = StageOp::Upload;
    x.gpu = true;
    x.rows_in = mb;
    return mb > 0 ? cost.predict(x) : 0.0;
  };

  double best_ms = 1e300, best_xfer = 0;
  if (gpu_) {
    for (int mask = 1; mask < (1 << PH_COUNT) - 1; ++mask) {  // 1..6: every mixed assignment (bit set = GPU)
      auto on_gpu = [&](int ph) { return (mask >> ph & 1) != 0; };
      // A single-table aggregate runs on the GPU as ONE fused scan+aggregate kernel; splitting it would break the
      // fusion that the per-stage cost model has learned, so such queries stay on one device.
      if (T == 1 && pq.agg_mode && on_gpu(PH_SCAN) != on_gpu(PH_TAIL)) continue;
      std::set<std::pair<int, int>> need;
      double ms = 0;
      for (int ph = 0; ph < PH_COUNT; ++ph) {
        ms += phase_ms[ph][on_gpu(ph) ? 1 : 0];
        if (on_gpu(ph)) need.insert(pcols[ph].begin(), pcols[ph].end());
      }
      double bytes = 0, cold = 0;
      for (auto& [t, c] : need) {
        const Column& col = *pq.tabs[t]->cols[c];
        double b = static_cast<double>(col.size()) * ((col.type == Type::INT64 || col.type == Type::FLOAT64) ? 8 : 4);
        bytes += b;
        if (!gpu_->column_resident(col)) cold += b;
      }
      if (bytes > static_cast<double>(gpu_->cache_budget_bytes())) continue;
      double x = 0;
      if (on_gpu(PH_SCAN) != on_gpu(PH_JOIN)) x += xfer_ms(mb_scan_join);
      if (on_gpu(PH_JOIN) != on_gpu(PH_TAIL)) x += xfer_ms(mb_join_tail);
      ms += x;
      if (cold > 0) {
        StageStat up;
        up.op = StageOp::Upload;
        up.gpu = true;
        up.rows_in = cold / 1e6;
        ms += cost.predict(up);
      }
      if (ms < best_ms) {
        best_ms = ms;
        best_xfer = x;
        for (int ph = 0; ph < PH_COUNT; ++ph) est.hybrid_dev[ph] = on_gpu(ph) ? "gpu" : "cpu";
      }
    }
    if (best_ms < 1e299) {
      est.has_hybrid = true;
      est.hybrid_ms = best_ms;
      est.handoff_ms = best_xfer;
      // A mixed plan must beat the best single-device plan by a margin: its transfer estimates are the least certain.
      const double single = est.gpu_feasible ? std::min(est.cpu_ms, est.gpu_ms) : est.cpu_ms;
      if (best_ms < 0.8 * single && single - best_ms > 0.5) est.choice = "hybrid";
    }
  }

  // ---- explanation ----
  auto& L = est.lines;
  char b[200];
  L.push_back(std::string("placement estimate (cost model ") + (cost.calibrated ? "calibrated" : "UNCALIBRATED priors") + ")");
  std::snprintf(b, sizeof b, "  %-22s %-28s %10s %10s", "stage", "rows in -> out", "CPU ms", "GPU ms");
  L.push_back(b);
  for (auto& e : est.stages) {
    std::string name = stage_op_name(e.stat.op);
    if (!e.stat.label.empty()) name += " " + e.stat.label;
    std::string rows = group3(e.stat.rows_in) + (e.stat.op == StageOp::Join ? " x " + group3(e.stat.rows_aux) : "") +
                       " -> " + group3(e.stat.rows_out);
    std::snprintf(b, sizeof b, "  %-22.22s %-28.28s %10.3f %10.3f", name.c_str(), rows.c_str(), e.cpu_ms, e.gpu_ms);
    L.push_back(b);
  }
  std::snprintf(b, sizeof b, "  %-22s %-28s %10s %10.3f", "upload (PCIe)",
                (std::to_string(est.cols_cold) + "/" + std::to_string(est.cols_total) + " cold cols, " +
                 fmt("%.1f", est.upload_mb) + " MB")
                    .c_str(),
                "-", est.upload_ms);
  L.push_back(b);
  std::snprintf(b, sizeof b, "  %-22s %-28s %10.3f %10.3f", "TOTAL", "", est.cpu_ms, est.gpu_ms);
  L.push_back(b);
  if (est.ooc_chunks > 0)
    L.push_back("    (out-of-core: the working set exceeds VRAM, so the GPU plan streams the largest table in " +
                std::to_string(est.ooc_chunks) + " chunks; GPU ms includes re-uploading it and merging the partials)");
  if (est.has_hybrid) {
    std::snprintf(b, sizeof b, "  %-22s %-28s %10s %10.3f", "HYBRID (best mix)",
                  ("scan=" + est.hybrid_dev[0] + " join=" + est.hybrid_dev[1] + " tail=" + est.hybrid_dev[2]).c_str(), "-",
                  est.hybrid_ms);
    L.push_back(b);
    L.push_back("    (includes " + fmt("%.3f", est.handoff_ms) + " ms of CPU<->GPU row-id hand-off; a mixed plan must beat the best single device by 20% and 0.5 ms)");
  }
  std::string why;
  if (est.choice == "hybrid") why = " (" + fmt("%.1f", std::min(est.cpu_ms, est.gpu_feasible ? est.gpu_ms : est.cpu_ms) / std::max(est.hybrid_ms, 1e-9)) + "x faster than the best single device)";
  else if (!est.gpu_feasible) why = " (GPU not feasible: " + est.gpu_reason + ")";
  else if (est.choice == "gpu" && est.ooc_chunks > 0) why = " (out-of-core, " + fmt("%.1f", est.cpu_ms / std::max(est.gpu_ms, 1e-9)) + "x faster than CPU)";
  else if (est.choice == "gpu") why = " (" + fmt("%.1f", est.cpu_ms / std::max(est.gpu_ms, 1e-9)) + "x faster than CPU)";
  else why = " (" + fmt("%.1f", est.gpu_ms / std::max(est.cpu_ms, 1e-9)) + "x faster than GPU" +
             (est.cols_cold ? ", including PCIe upload" : "") + ")";
  L.push_back("  decision: " + std::string(est.choice == "gpu" ? "GPU" : est.choice == "hybrid" ? "HYBRID" : "CPU") + why);
  return est;
}

QueryResult Engine::explain_only(PlannedQuery& pq) {
  ensure_calibrated();
  PlacementEstimate est = estimate_placement(pq);
  QueryResult r;
  r.explain = true;
  r.plan_lines = est.lines;
  r.device_used = device == "auto" ? est.choice : device;
  if (device == "auto" && est.choice == "hybrid") r.phase_devices = phase_devices_str(est.hybrid_dev);
  return r;
}

}  // namespace warpdb
