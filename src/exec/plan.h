#pragma once
#include <memory>
#include <string>
#include <vector>

#include "common/util.h"
#include "optimizer/cost_model.h"
#include "sql/ast.h"
#include "storage/table.h"

namespace warpdb {

using TableVec = std::vector<std::shared_ptr<Table>>;

// Equality join condition between two different FROM tables: ea references only table ta, eb only tb.
struct Edge {
  int ta, tb;
  ExprP ea, eb;
};

// A bound, classified query: everything an execution backend (CPU or GPU) needs.
struct PlannedQuery {
  Select sel;  // select items / group_by / having / order_by / limit, all bound to (table, column)
  TableVec tabs;                          // FROM tables, by FROM index
  std::vector<ExprP> aggs;                // distinct aggregate calls appearing anywhere
  bool agg_mode = false;
  std::vector<std::vector<ExprP>> push;   // single-table predicates, per table (applied at the scan)
  std::vector<Edge> edges;                // equi-join conditions
  std::vector<ExprP> residual;            // everything else, applied after the joins
};

// A relation of row ids: rid[k][row] is the base-table row of FROM-table tbls[k]. This is the hand-off format
// between execution phases, so a phase can run on the CPU and the next one on the GPU.
struct HostRel {
  std::vector<int> tbls;                   // FROM-clause indexes present
  std::vector<std::vector<uint32_t>> rid;  // rid[k][row] = base-table row of tbls[k]
  size_t n = 0;
  int pos(int t) const {
    for (size_t i = 0; i < tbls.size(); ++i)
      if (tbls[i] == t) return static_cast<int>(i);
    return -1;
  }
};

// Execution phases. A query is scans -> joins (+ residual filters) -> tail (aggregate, sort, limit, projection).
enum Phase : int { PH_SCAN = 0, PH_JOIN = 1, PH_TAIL = 2, PH_COUNT = 3 };

struct QueryResult;
class Engine;

// An execution backend other than the built-in CPU executor (e.g. the CUDA backend).
class Backend {
 public:
  virtual ~Backend() = default;
  virtual const char* name() const = 0;
  virtual QueryResult execute(Engine& eng, PlannedQuery& pq) = 0;
  // Run phases [from, to] (inclusive) only. Input (from > PH_SCAN) is read from `io`, output (to < PH_TAIL) is written
  // to it: io holds one relation per FROM table after PH_SCAN, and a single relation after PH_JOIN.
  virtual QueryResult execute_slice(Engine& eng, PlannedQuery& pq, int from, int to, std::vector<HostRel>& io);

  // ---- hooks used by the placement optimizer (defaults describe "no device memory") ----
  virtual bool column_resident(const Column&) const { return false; }  // is the column already in VRAM?
  virtual size_t cache_budget_bytes() const { return 0; }              // VRAM available for resident columns
  virtual void set_cache_budget(size_t) {}                             // cap that budget (0 = restore the default)
  virtual void forget_columns(const std::vector<uint64_t>&) {}         // evict specific columns (by Column::uid)
  virtual void drop_cache() {}
  virtual std::string fingerprint() const { return ""; }                // identifies the device model
  virtual bool measure_hardware(HwProfile&) { return false; }          // PCIe / launch micro-benchmarks
};

// Columns a query reads, per FROM table: result[t] is the sorted list of column indexes of tabs[t].
std::vector<std::vector<int>> referenced_columns(const PlannedQuery& pq);
// Bytes a column occupies in VRAM (4 or 8 per row; VARCHAR is stored as 4-byte dictionary codes).
size_t device_bytes(const Column& c);

// Number of distinct (table, column) pairs referenced by the expressions.
int distinct_columns(const std::vector<ExprP>& exprs);
// Number of operator nodes (arithmetic, comparisons, CASE, ...) the expressions evaluate per row.
int expr_nodes(const std::vector<ExprP>& exprs);
// Operator nodes in the GROUP BY keys and aggregate arguments of a query.
int agg_expr_nodes(const PlannedQuery& pq);

}  // namespace warpdb
