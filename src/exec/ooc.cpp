// Out-of-core execution: queries whose columns do not fit in VRAM are run by streaming the largest table through the
// GPU in row chunks. Each chunk runs the ordinary GPU pipeline as a *partial* query; the partial results are then
// merged exactly (decomposable aggregates are re-aggregated, row sets are concatenated, sorts are redone).
#include <algorithm>
#include <cmath>
#include <set>

#include "exec/engine.h"

namespace warpdb {
namespace {

void collect_cols(const Expr& e, std::set<std::pair<int, int>>& out) {
  if (e.kind == Expr::Col) out.insert({e.tbl, e.col});
  for (auto& a : e.args) collect_cols(*a, out);
}

}  // namespace

size_t device_bytes(const Column& c) {
  return c.size() * ((c.type == Type::INT64 || c.type == Type::FLOAT64) ? 8 : 4);
}

std::vector<std::vector<int>> referenced_columns(const PlannedQuery& pq) {
  const Select& s = pq.sel;
  std::set<std::pair<int, int>> cols;
  for (auto& v : pq.push) for (auto& e : v) collect_cols(*e, cols);
  for (auto& e : pq.edges) { collect_cols(*e.ea, cols); collect_cols(*e.eb, cols); }
  for (auto& e : pq.residual) collect_cols(*e, cols);
  for (auto& e : s.group_by) collect_cols(*e, cols);
  for (auto& e : pq.aggs) collect_cols(*e, cols);
  for (auto& it : s.items) collect_cols(*it.e, cols);
  if (s.having) collect_cols(*s.having, cols);
  for (auto& o : s.order_by) collect_cols(*o.e, cols);
  std::vector<std::vector<int>> out(pq.tabs.size());
  for (auto& [t, c] : cols) out[t].push_back(c);  // std::set iterates in (table, column) order
  return out;
}

}  // namespace warpdb
