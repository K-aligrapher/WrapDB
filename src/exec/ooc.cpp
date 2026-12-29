// Out-of-core execution: queries whose columns do not fit in VRAM are run by streaming the largest table through the
// GPU in row chunks. Each chunk runs the ordinary GPU pipeline as a *partial* query; the partial results are then
// merged exactly (decomposable aggregates are re-aggregated, row sets are concatenated, sorts are redone).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <future>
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


// ---------------------------------------------------------------------------------------------------------------
// Planning: which table to stream, and how many rows fit per chunk
// ---------------------------------------------------------------------------------------------------------------
namespace {

// Share of the VRAM column budget one chunk may occupy. The rest of VRAM is working memory for the chunk's join
// outputs, hash tables, sort buffers and result columns, which are a multiple of the chunk's input size.
constexpr double kChunkShare = 0.4;
// The other tables stay resident for the whole query; if they need more than this share, chunking one table does
// not help and the query is left to the CPU.
constexpr double kResidentShare = 0.5;

}  // namespace

namespace {
std::string ooc_unsupported(const PlannedQuery& pq);  // defined below
}

OocPlan Engine::plan_ooc(const PlannedQuery& pq, bool for_gpu) const {
  OocPlan op;
  if (std::string why = ooc_unsupported(pq); !why.empty()) { op.why = why; return op; }
  op.cols = referenced_columns(pq);
  const int T = static_cast<int>(pq.tabs.size());
  std::vector<double> bytes(T, 0);
  for (int t = 0; t < T; ++t) {
    for (int c : op.cols[t]) bytes[t] += static_cast<double>(device_bytes(*pq.tabs[t]->cols[c]));
    op.total_bytes += bytes[t];
  }
  if (T == 0) { op.why = "no tables"; return op; }
  op.drive = static_cast<int>(std::max_element(bytes.begin(), bytes.end()) - bytes.begin());
  op.drive_bytes = bytes[op.drive];
  op.resident_bytes = op.total_bytes - op.drive_bytes;
  op.drive_rows = pq.tabs[op.drive]->nrows;

  const double budget = for_gpu && gpu_ ? static_cast<double>(gpu_->cache_budget_bytes()) : 0;  // 0 = unbounded (CPU)
  op.needed = budget > 0 && op.total_bytes > budget;
  if (for_gpu && !gpu_) { op.why = "no GPU backend"; return op; }
  if (op.drive_rows == 0) { op.why = "the streamed table is empty"; return op; }
  if (budget > 0 && op.resident_bytes > kResidentShare * budget) {
    op.why = "the tables other than " + pq.tabs[op.drive]->name + " need " +
             std::to_string(static_cast<long long>(op.resident_bytes / 1e6)) + " MB, over half of the " +
             std::to_string(static_cast<long long>(budget / 1e6)) + " MB VRAM budget";
    return op;
  }

  size_t rows = ooc_chunk_rows;
  if (rows == 0) {
    if (budget <= 0) { op.why = "no VRAM budget to derive a chunk size from"; return op; }
    const double per_row = std::max(op.drive_bytes / static_cast<double>(op.drive_rows), 1.0);
    rows = static_cast<size_t>(std::max(1.0, std::floor((budget - op.resident_bytes) * kChunkShare / per_row)));
  }
  op.chunk_rows = std::min(rows, op.drive_rows);
  op.chunks = static_cast<int>((op.drive_rows + op.chunk_rows - 1) / op.chunk_rows);
  op.ok = true;
  return op;
}

// ---------------------------------------------------------------------------------------------------------------
// Chunk construction
// ---------------------------------------------------------------------------------------------------------------
namespace {

// Rows [begin, end) of a column as a new column. VARCHAR codes keep their meaning: the dictionary is copied whole, so
// codes from different chunks of one column stay comparable (and mergeable).
std::shared_ptr<Column> slice_column(const Column& c, size_t begin, size_t end) {
  auto o = std::make_shared<Column>();
  o->type = c.type;
  switch (c.type) {
    case Type::INT64: o->i64.assign(c.i64.begin() + begin, c.i64.begin() + end); break;
    case Type::FLOAT64: o->f64.assign(c.f64.begin() + begin, c.f64.begin() + end); break;
    default: o->i32.assign(c.i32.begin() + begin, c.i32.begin() + end); break;
  }
  if (c.type == Type::VARCHAR) o->dict = c.dict;
  return o;
}

}  // namespace

namespace {

// A table with the same column layout (so bound expressions keep working) in which only the columns the query reads
// are filled with rows [begin, end); the other columns are empty placeholders.
std::shared_ptr<Table> slice_table(const Table& t, const std::vector<int>& used, size_t begin, size_t end) {
  auto o = std::make_shared<Table>();
  o->name = t.name;
  o->names = t.names;
  o->nrows = end - begin;
  o->cols.resize(t.cols.size());
  std::vector<bool> keep(t.cols.size(), false);
  for (int c : used) keep[c] = true;
  for (size_t c = 0; c < t.cols.size(); ++c) {
    if (keep[c]) {
      o->cols[c] = slice_column(*t.cols[c], begin, end);
    } else {
      o->cols[c] = std::make_shared<Column>();
      o->cols[c]->type = t.cols[c]->type;
    }
  }
  return o;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Partial / merge query construction
// ---------------------------------------------------------------------------------------------------------------
namespace {

// Expr caches its canonical text, so a modified copy must be built field by field rather than by copy-assignment.
ExprP rebuilt(const Expr& e, std::vector<ExprP> args) {
  ExprP o = make_expr(e.kind);
  o->name = e.name; o->table = e.table; o->ival = e.ival; o->fval = e.fval;
  o->negated = e.negated; o->has_else = e.has_else; o->tbl = e.tbl; o->col = e.col;
  o->args = std::move(args);
  return o;
}

ExprP col_ref(const std::string& name, int col) {  // column `col` of the (single) merge table
  ExprP e = make_expr(Expr::Col);
  e->name = name;
  e->tbl = 0;
  e->col = col;
  return e;
}

ExprP agg_of(const std::string& fn, std::vector<ExprP> args) {
  ExprP e = make_expr(Expr::Agg);
  e->name = fn;
  e->args = std::move(args);
  return e;
}

ExprP bin_of(const std::string& op, ExprP l, ExprP r) {
  ExprP e = make_expr(Expr::Bin);
  e->name = op;
  e->args = {std::move(l), std::move(r)};
  return e;
}

ExprP float_lit(double v) {
  ExprP e = make_expr(Expr::Float);
  e->fval = v;
  return e;
}

ExprP int_lit(int64_t v) {
  ExprP e = make_expr(Expr::Int);
  e->ival = v;
  return e;
}

void add_distinct(std::vector<ExprP>& list, const ExprP& e) {
  for (auto& o : list)
    if (o->str() == e->str()) return;
  list.push_back(e);
}

void gather_aggs(const ExprP& e, std::vector<ExprP>& out) {
  if (e->kind == Expr::Agg) { add_distinct(out, e); return; }
  for (auto& a : e->args) gather_aggs(a, out);
}

std::string output_name(const SelectItem& it) {
  return !it.alias.empty() ? it.alias : (it.e->kind == Expr::Col ? it.e->name : it.text);
}

}  // namespace

namespace {

// How the columns of a per-chunk result map back to the original query.
struct AggPart {
  std::string fn;  // sum | count | min | max | avg
  int a = -1;      // partial column (sum / count / min / max; the partial SUM for avg)
  int b = -1;      // avg only: the partial COUNT
};

struct PartialSpec {
  bool agg = false;
  PlannedQuery pq;                 // per-chunk query; tabs[drive] is swapped for each chunk
  int nkeys = 0;                   // agg: group keys occupy partial columns [0, nkeys)
  std::vector<ExprP> keys;         // agg: the group-by expressions of the original query
  std::vector<ExprP> orig_aggs;    // agg: the distinct aggregates of the original query ...
  std::vector<AggPart> parts;      // ... and where their partials live
  int n_col = -1;                  // agg: hidden count(*) column (rows that fed each group)
  int nitems = 0;                  // non-agg: number of original select items (partial columns [0, nitems))
  int norder = 0;                  // non-agg: hidden ORDER BY columns follow the items
  std::vector<std::string> names;  // output column names of the original query
};

}  // namespace

namespace {

// Returns an empty string when the query can be merged chunk by chunk, else the reason it cannot.
std::string ooc_unsupported(const PlannedQuery& pq) {
  for (auto& a : pq.aggs) {
    const std::string& f = a->name;
    if (f != "sum" && f != "count" && f != "min" && f != "max" && f != "avg") return "aggregate " + f + " cannot be merged";
    if (a->args.empty()) return "aggregate without an argument";
  }
  return "";
}

}  // namespace

namespace {

// Per-chunk query of an aggregate query: group keys, then one partial per aggregate (avg becomes sum + count) and a
// hidden count(*). HAVING, ORDER BY, LIMIT and DISTINCT are applied once, after the merge, never per chunk.
PartialSpec build_partial_agg(const PlannedQuery& pq) {
  PartialSpec sp;
  sp.agg = true;
  sp.pq = pq;
  Select& s = sp.pq.sel;
  sp.keys = pq.sel.group_by;
  sp.nkeys = static_cast<int>(sp.keys.size());
  for (auto& it : pq.sel.items) sp.names.push_back(output_name(it));

  std::vector<SelectItem> items;
  auto add_item = [&](const ExprP& e, const std::string& alias) {
    SelectItem it;
    it.e = e;
    it.alias = alias;
    it.text = e->str();
    items.push_back(it);
    return static_cast<int>(items.size()) - 1;
  };
  for (int i = 0; i < sp.nkeys; ++i) add_item(sp.keys[i], "__k" + std::to_string(i));

  int j = 0;
  for (auto& a : pq.aggs) {
    sp.orig_aggs.push_back(a);
    AggPart part;
    part.fn = a->name;
    if (a->name == "avg") {
      part.a = add_item(agg_of("sum", a->args), "__s" + std::to_string(j));
      part.b = add_item(agg_of("count", a->args), "__c" + std::to_string(j));
    } else {
      part.a = add_item(a, "__a" + std::to_string(j));
    }
    sp.parts.push_back(part);
    ++j;
  }
  sp.n_col = add_item(agg_of("count", {make_expr(Expr::Star)}), "__n");

  s.items = items;
  s.having = nullptr;
  s.order_by.clear();
  s.limit = -1;
  s.distinct = false;
  s.star = false;
  s.explain = false;
  s.analyze = false;
  sp.pq.aggs.clear();
  for (auto& it : items) gather_aggs(it.e, sp.pq.aggs);
  sp.pq.agg_mode = true;
  return sp;
}

}  // namespace

namespace {

// Per-chunk query of a non-aggregate query: the select items plus the ORDER BY expressions as hidden columns. A
// chunk's own top-`limit` rows always contain its share of the global top-`limit`, so ORDER BY / LIMIT stay in the
// per-chunk query and are applied again after the merge.
PartialSpec build_partial_rows(const PlannedQuery& pq) {
  PartialSpec sp;
  sp.agg = false;
  sp.pq = pq;
  Select& s = sp.pq.sel;
  sp.nitems = static_cast<int>(pq.sel.items.size());
  sp.norder = static_cast<int>(pq.sel.order_by.size());
  for (auto& it : pq.sel.items) sp.names.push_back(output_name(it));

  std::vector<SelectItem> items;
  for (int i = 0; i < sp.nitems; ++i) {
    SelectItem it = pq.sel.items[i];
    it.alias = "__c" + std::to_string(i);
    items.push_back(it);
  }
  for (int j = 0; j < sp.norder; ++j) {
    SelectItem it;
    it.e = pq.sel.order_by[j].e;
    it.alias = "__o" + std::to_string(j);
    it.text = it.e->str();
    items.push_back(it);
  }
  s.items = items;
  s.explain = false;
  s.analyze = false;
  s.distinct = false;
  return sp;
}

PartialSpec build_partial(const PlannedQuery& pq) { return pq.agg_mode ? build_partial_agg(pq) : build_partial_rows(pq); }

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Merge
// ---------------------------------------------------------------------------------------------------------------
namespace {

// Column j of every chunk result, stacked. Chunk results are tiny next to the data, so they are merged on the CPU.
std::shared_ptr<Column> concat_column(const std::vector<QueryResult>& parts, size_t j) {
  auto c = std::make_shared<Column>();
  const Value& first = *parts.front().cols[j];
  switch (first.kind) {
    case Value::F:
      c->type = Type::FLOAT64;
      for (auto& p : parts) c->f64.insert(c->f64.end(), p.cols[j]->f.begin(), p.cols[j]->f.begin() + p.nrows);
      break;
    case Value::I:
      if (first.is_date) {
        c->type = Type::DATE;
        for (auto& p : parts)
          for (size_t i = 0; i < p.nrows; ++i) c->i32.push_back(static_cast<int32_t>(p.cols[j]->i[i]));
      } else {
        c->type = Type::INT64;
        for (auto& p : parts) c->i64.insert(c->i64.end(), p.cols[j]->i.begin(), p.cols[j]->i.begin() + p.nrows);
      }
      break;
    case Value::B:
      c->type = Type::INT32;
      for (auto& p : parts)
        for (size_t i = 0; i < p.nrows; ++i) c->i32.push_back(p.cols[j]->b[i] ? 1 : 0);
      break;
    case Value::S: {
      // Every chunk's codes refer to copies of the same sorted dictionary, which can be far larger than the partial
      // result (150,000 customer comments for 45,000 rows). Keep only the entries in use, in their original order, so
      // code order still equals string order and the CPU merge does not copy the whole dictionary.
      const std::vector<std::string>& full = first.dict->dict;
      std::vector<int32_t> dense(full.size(), -1);
      for (auto& p : parts)
        for (size_t i = 0; i < p.nrows; ++i) dense[static_cast<size_t>(p.cols[j]->i[i])] = 0;
      int32_t next = 0;
      for (size_t code = 0; code < full.size(); ++code)
        if (dense[code] == 0) {
          dense[code] = next++;
          c->dict.push_back(full[code]);
        }
      c->type = Type::VARCHAR;
      for (auto& p : parts)
        for (size_t i = 0; i < p.nrows; ++i) c->i32.push_back(dense[static_cast<size_t>(p.cols[j]->i[i])]);
      break;
    }
    default: throw Error("out-of-core: a result column of this kind cannot be merged");
  }
  return c;
}

}  // namespace

namespace {

// One table holding every chunk's partial rows, with the partial columns named __k0.. / __a0.. / __n etc.
std::shared_ptr<Table> merge_table(const std::vector<QueryResult>& parts) {
  auto t = std::make_shared<Table>();
  t->name = "__partials";
  size_t ncols = parts.front().cols.size();
  for (size_t j = 0; j < ncols; ++j) {
    t->names.push_back(parts.front().names[j]);
    t->cols.push_back(concat_column(parts, j));
  }
  for (auto& p : parts) t->nrows += p.nrows;
  return t;
}

}  // namespace

namespace {

// The merge-side form of an aggregate: sums add, counts are summed, min/max re-apply, avg = total sum / total count.
ExprP merge_agg(const PartialSpec& sp, const Expr& a) {
  for (size_t j = 0; j < sp.orig_aggs.size(); ++j) {
    if (sp.orig_aggs[j]->str() != a.str()) continue;
    const AggPart& p = sp.parts[j];
    const std::string nm = std::to_string(j);
    if (p.fn == "avg") {
      ExprP s = agg_of("sum", {col_ref("__s" + nm, p.a)});
      ExprP c = agg_of("sum", {col_ref("__c" + nm, p.b)});
      return bin_of("/", bin_of("*", float_lit(1.0), s), c);  // 1.0 * forces floating-point division
    }
    ExprP c = col_ref("__a" + nm, p.a);
    return agg_of(p.fn == "count" ? "sum" : p.fn, {c});
  }
  throw Error("out-of-core: internal error, aggregate has no partial");
}

ExprP rewrite_for_merge(const ExprP& e, const PartialSpec& sp) {
  for (int i = 0; i < sp.nkeys; ++i)
    if (e->str() == sp.keys[i]->str()) return col_ref("__k" + std::to_string(i), i);
  if (e->kind == Expr::Agg) return merge_agg(sp, *e);
  if (e->kind == Expr::Col) throw Error("out-of-core: column " + e->name + " is neither grouped nor aggregated");
  if (e->args.empty()) return e;  // literals
  std::vector<ExprP> args;
  for (auto& a : e->args) args.push_back(rewrite_for_merge(a, sp));
  return rebuilt(*e, std::move(args));
}

}  // namespace

namespace {

// The query that turns the stacked partial rows into the final answer. Groups that no row fed (a chunk whose filter
// removed everything) are dropped through the hidden count(*), except when the whole input was empty.
PlannedQuery merge_query_agg(const PartialSpec& sp, const PlannedQuery& orig, const std::shared_ptr<Table>& m,
                             bool all_empty) {
  PlannedQuery f;
  f.tabs = {m};
  f.agg_mode = true;
  f.sel = orig.sel;
  Select& s = f.sel;
  s.explain = false;
  s.analyze = false;
  s.distinct = false;
  for (size_t i = 0; i < s.items.size(); ++i) {
    s.items[i].alias = sp.names[i];
    s.items[i].e = rewrite_for_merge(orig.sel.items[i].e, sp);
  }
  s.group_by.clear();
  for (int i = 0; i < sp.nkeys; ++i) s.group_by.push_back(col_ref("__k" + std::to_string(i), i));
  if (orig.sel.having) s.having = rewrite_for_merge(orig.sel.having, sp);
  for (size_t i = 0; i < s.order_by.size(); ++i) s.order_by[i].e = rewrite_for_merge(orig.sel.order_by[i].e, sp);
  for (auto& it : s.items) gather_aggs(it.e, f.aggs);
  if (s.having) gather_aggs(s.having, f.aggs);
  for (auto& o : s.order_by) gather_aggs(o.e, f.aggs);
  f.push.resize(1);
  if (sp.nkeys == 0 && !all_empty) f.push[0].push_back(bin_of(">", col_ref("__n", sp.n_col), int_lit(0)));
  return f;
}

}  // namespace

namespace {

PlannedQuery merge_query_rows(const PartialSpec& sp, const PlannedQuery& orig, const std::shared_ptr<Table>& m) {
  PlannedQuery f;
  f.tabs = {m};
  f.agg_mode = false;
  f.sel = orig.sel;
  Select& s = f.sel;
  s.explain = false;
  s.analyze = false;
  s.distinct = false;
  for (int i = 0; i < sp.nitems; ++i) {
    s.items[i].alias = sp.names[i];
    s.items[i].e = col_ref("__c" + std::to_string(i), i);
  }
  for (int j = 0; j < sp.norder; ++j) s.order_by[j].e = col_ref("__o" + std::to_string(j), sp.nitems + j);
  f.push.resize(1);
  return f;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------------------------------------------
namespace {

std::string mb(double bytes) {
  char b[32];
  std::snprintf(b, sizeof b, "%.0f MB", bytes / 1e6);
  return b;
}

std::string ms_str(double ms) {
  char b[32];
  std::snprintf(b, sizeof b, "%.2f ms", ms);
  return b;
}

}  // namespace

QueryResult Engine::execute_chunked(PlannedQuery& pq, const std::string& chunk_device, const OocPlan& op) {
  Timer total;
  if (!op.ok) throw Error("out-of-core execution is not possible: " + op.why);
  if (chunk_device == "gpu" && !gpu_) throw Error("no GPU backend available");
  if (std::string why = ooc_unsupported(pq); !why.empty()) throw Error("out-of-core execution is not possible: " + why);

  PartialSpec sp = build_partial(pq);
  const Table& big = *pq.tabs[op.drive];
  // A plain LIMIT (no ORDER BY) needs only the first `limit` rows, so streaming can stop early.
  const bool early_stop = !pq.agg_mode && pq.sel.order_by.empty() && pq.sel.limit >= 0;

  QueryResult out;
  out.chunks = 0;
  out.chunk_rows = op.chunk_rows;
  out.chunk_table = big.name;
  out.trace.push_back("out-of-core: streaming " + big.name + " (" + std::to_string(op.drive_rows) + " rows, " +
                      mb(op.drive_bytes) + " referenced) in " + std::to_string(op.chunks) + " chunks of " +
                      std::to_string(op.chunk_rows) + " rows on the " + chunk_device + "; " + mb(op.resident_bytes) +
                      " of other tables stay resident");

  auto make_chunk = [&](int k) {
    const size_t begin = static_cast<size_t>(k) * op.chunk_rows;
    const size_t end = std::min(begin + op.chunk_rows, op.drive_rows);
    return slice_table(big, op.cols[op.drive], begin, end);
  };

  std::vector<double> ndv_full(big.cols.size(), 1.0);
  for (int c : op.cols[op.drive]) ndv_full[c] = column_ndv(pq.tabs[op.drive], c);

  std::vector<QueryResult> parts;
  parts.reserve(op.chunks);
  size_t rows_so_far = 0;
  // The next chunk is copied out of the table on a worker thread while the current one is processed.
  std::future<std::shared_ptr<Table>> next = std::async(std::launch::async, make_chunk, 0);
  for (int k = 0; k < op.chunks; ++k) {
    Timer twait;
    std::shared_ptr<Table> chunk = next.get();
    const double wait_ms = twait.ms();
    if (k + 1 < op.chunks) next = std::async(std::launch::async, make_chunk, k + 1);

    // The chunk inherits the full column's distinct count (capped by its row count), so no chunk re-scans its columns
    // for statistics - and a freed chunk's address, reused by the next one, cannot return a stale estimate.
    for (int c : op.cols[op.drive])
      seed_ndv(chunk, c, std::min(ndv_full[c], static_cast<double>(chunk->nrows)));

    PlannedQuery cq = sp.pq;
    cq.tabs[op.drive] = chunk;
    Timer tc;
    // The chunk's columns are dead once it has run (or failed): release their VRAM before anything else happens.
    auto release = [&] {
      if (chunk_device != "gpu") return;
      std::vector<uint64_t> uids;
      for (int c : op.cols[op.drive]) uids.push_back(chunk->cols[c]->uid);
      gpu_->forget_columns(uids);
    };
    QueryResult r;
    try {
      r = chunk_device == "gpu" ? gpu_->execute(*this, cq) : execute_cpu(cq);
    } catch (...) {
      release();
      forget_ndv(chunk);
      throw;
    }
    release();
    forget_ndv(chunk);
    out.trace.push_back("chunk " + std::to_string(k + 1) + "/" + std::to_string(op.chunks) + ": " +
                        std::to_string(chunk->nrows) + " rows -> " + std::to_string(r.nrows) + " partial rows (" +
                        ms_str(tc.ms()) + " on the " + chunk_device + ", waited " + ms_str(wait_ms) + " for the copy)");
    for (auto& st : r.stages) out.stages.push_back(st);
    rows_so_far += r.nrows;
    parts.push_back(std::move(r));
    ++out.chunks;
    if (early_stop && rows_so_far >= static_cast<size_t>(pq.sel.limit)) {
      out.trace.push_back("LIMIT satisfied after " + std::to_string(out.chunks) + " chunks, the rest is skipped");
      break;
    }
  }

  // ---- merge ----
  Timer tm;
  bool all_empty = false;
  if (sp.agg && sp.nkeys == 0) {
    int64_t fed = 0;
    for (auto& p : parts)
      if (p.nrows) fed += p.cols[sp.n_col]->i[0];
    all_empty = fed == 0;
  }
  std::shared_ptr<Table> m = merge_table(parts);
  const double stack_ms = tm.ms();
  PlannedQuery fq = sp.agg ? merge_query_agg(sp, pq, m, all_empty) : merge_query_rows(sp, pq, m);
  QueryResult fr = execute_cpu(fq);
  out.trace.push_back("merge: " + std::to_string(m->nrows) + " partial rows -> " + std::to_string(fr.nrows) + " rows (" +
                      ms_str(tm.ms()) + ": " + ms_str(stack_ms) + " stacking the chunks, " + ms_str(tm.ms() - stack_ms) +
                      " in the final query)");
  out.names = std::move(fr.names);
  out.cols = std::move(fr.cols);
  out.nrows = fr.nrows;
  out.device_used = chunk_device;
  out.ms = total.ms();
  out.trace.push_back("total: " + std::to_string(out.nrows) + " rows in " + ms_str(out.ms));
  return out;
}

}  // namespace warpdb
