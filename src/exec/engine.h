#pragma once
#include <array>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "exec/plan.h"
#include "exec/value.h"
#include "optimizer/cost_model.h"
#include "storage/table.h"

namespace warpdb {

struct QueryResult {
  std::vector<std::string> names;
  std::vector<VP> cols;  // all materialized, each with nrows elements
  size_t nrows = 0;
  std::vector<std::string> trace;       // per-stage execution trace
  std::vector<std::string> plan_lines;  // placement estimate (EXPLAIN / auto mode)
  std::vector<StageStat> stages;        // structured per-stage measurements (feed the cost model)
  std::string device_used;              // "cpu" | "gpu" | "hybrid"
  std::string phase_devices;            // hybrid only: devices of the scan, join and tail phases, e.g. "gpu,gpu,cpu"
  int chunks = 0;                       // out-of-core only: number of row chunks the largest table was streamed in
  size_t chunk_rows = 0;                // out-of-core only: rows per chunk
  std::string chunk_table;              // out-of-core only: the streamed (largest) table
  double ms = 0;
  bool explain = false;                 // print plan_lines/trace instead of rows
};

// How a query would be streamed through VRAM in chunks (Engine::plan_ooc).
struct OocPlan {
  bool ok = false;           // the query can be chunked
  std::string why;           // when !ok: the reason
  int drive = -1;            // FROM index of the streamed table
  size_t drive_rows = 0;
  size_t chunk_rows = 0;     // rows per chunk
  int chunks = 0;
  double drive_bytes = 0;    // referenced columns of the streamed table, in VRAM bytes
  double resident_bytes = 0; // referenced columns of every other table (must stay resident)
  double total_bytes = 0;    // drive_bytes + resident_bytes
  bool needed = false;       // total_bytes exceeds the VRAM budget
  std::vector<std::vector<int>> cols;  // referenced columns per FROM table
};

// Device of each execution phase (scan, join, tail): "cpu" or "gpu".
using PhaseDevices = std::array<std::string, PH_COUNT>;
std::string phase_devices_str(const PhaseDevices& d);   // "gpu,cpu,cpu"
bool parse_phase_devices(const std::string& s, PhaseDevices& out);

// Predicted cost of one stage on both devices.
struct StageEstimate {
  StageStat stat;  // cardinalities are ESTIMATES; ms is unused
  double cpu_ms = 0, gpu_ms = 0;
};

struct PlacementEstimate {
  std::vector<StageEstimate> stages;
  int cols_total = 0, cols_cold = 0;  // referenced base columns / those not yet resident in VRAM
  double upload_mb = 0, upload_ms = 0;
  double cpu_ms = 0, gpu_ms = 0;      // gpu_ms includes upload_ms
  bool gpu_feasible = false;
  std::string gpu_reason;             // why the GPU is not feasible, if so
  int ooc_chunks = 0;                 // > 0: the GPU plan streams the largest table in this many chunks (out-of-core)
  double ooc_ms = 0;                  // its predicted cost (also stored in gpu_ms)
  std::string choice = "cpu";         // "cpu" | "gpu" | "hybrid"
  bool has_hybrid = false;            // a mixed CPU/GPU plan was priced (best one below)
  PhaseDevices hybrid_dev;            // best mixed plan: device per phase
  double hybrid_ms = 0;               // its predicted cost, including column uploads and hand-off transfers
  double handoff_ms = 0;              // the transfer share of hybrid_ms
  std::vector<std::string> lines;     // human-readable breakdown
};

// One automatic placement decision, kept so the optimizer can be audited and evaluated.
struct DecisionRecord {
  std::string sql;
  double est_cpu_ms = 0, est_gpu_ms = 0;
  std::string chosen;
  double actual_ms = 0;  // wall time of the executed query (excludes the optimizer itself)
  double decide_ms = 0;  // time spent estimating
  double est_hybrid_ms = 0;  // best mixed plan (0 = none priced)
  std::string phases;        // devices of the executed phases when chosen == "hybrid"
};

class Engine {
 public:
  Catalog catalog;

  // Parse + bind + classify, without executing.
  PlannedQuery plan(const std::string& sql);
  // plan() then run on `device`: "cpu", "gpu", or "auto" (cost-based placement).
  QueryResult execute(const std::string& sql);
  QueryResult execute_cpu(PlannedQuery& pq);
  QueryResult execute_cpu_slice(PlannedQuery& pq, int from, int to, std::vector<HostRel>& io);
  // Hybrid execution: each phase (scan, join, tail) on its own device, with row-id hand-offs in between.
  QueryResult execute_hybrid(PlannedQuery& pq, const PhaseDevices& dev);

  // Out-of-core execution: when the columns a query reads do not fit in VRAM, the largest table is streamed through
  // the GPU in row chunks and the partial results are merged exactly (see exec/ooc.cpp).
  std::string ooc_mode = "auto";   // "auto" = only when the working set exceeds VRAM | "off" | "force"
  size_t ooc_chunk_rows = 0;       // 0 = derive the chunk size from the VRAM budget
  OocPlan plan_ooc(const PlannedQuery& pq, bool for_gpu = true) const;
  QueryResult execute_chunked(PlannedQuery& pq, const std::string& chunk_device, const OocPlan& op);

  void set_gpu_backend(std::shared_ptr<Backend> b) { gpu_ = std::move(b); }
  bool has_gpu() const { return gpu_ != nullptr; }
  Backend* gpu_backend() const { return gpu_.get(); }
  std::string device = "cpu";  // "cpu" | "gpu" | "auto"

  // ---- statistics & shared planning helpers ----
  double column_ndv(const std::shared_ptr<Table>& t, int col);
  void seed_ndv(const std::shared_ptr<Table>& t, int col, double ndv);  // pre-fill the distinct-count estimate
  void forget_ndv(const std::shared_ptr<Table>& t);                      // drop a temporary table's estimates
  double key_ndv(const PlannedQuery& pq, const ExprP& e, size_t n);
  int pick_start(const PlannedQuery& pq, const std::vector<size_t>& rel_n) const;
  int pick_next(const PlannedQuery& pq, const std::vector<bool>& joined, size_t cur_n,
                const std::vector<size_t>& rel_n);
  // Estimated rows of (current result JOIN table k); sets *keys to the number of equality keys used.
  double join_estimate(const PlannedQuery& pq, const std::vector<bool>& joined, size_t cur_n, int k,
                       const std::vector<size_t>& rel_n, int* keys);
  // Fraction of table k's rows passing its pushed-down predicates, measured on a strided sample.
  double sample_selectivity(const PlannedQuery& pq, int k);

  // ---- placement optimizer ----
  CostModel cost;
  bool learn = true;  // refine the cost model from every executed query
  std::vector<DecisionRecord> decisions;
  std::function<void(const std::string&)> on_notice;  // progress messages (e.g. "calibrating...")
  std::string profile_path;                            // where the calibrated model is persisted ("" = nowhere)

  PlacementEstimate estimate_placement(PlannedQuery& pq);
  void ensure_calibrated();
  void calibrate();                  // measure hardware + fit the cost model with synthetic workloads
  void warm_up_gpu();                // pay one-off GPU start-up costs outside user queries
  bool load_profile();
  void save_profile() const;
  std::string hw_fingerprint() const;

 private:
  QueryResult explain_only(PlannedQuery& pq);
  std::unordered_map<uint64_t, double> ndv_cache_;
  std::unordered_map<std::string, double> sel_cache_;  // sampled selectivities, keyed by table + predicate text
  std::shared_ptr<Backend> gpu_;
};

}  // namespace warpdb
