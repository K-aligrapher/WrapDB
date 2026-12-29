// Out-of-core execution: chunk planning, exact merging of partial results, and VRAM hygiene.
#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include "exec/engine.h"
#include "gpu/gpu_backend.h"

using namespace warpdb;

namespace {

std::shared_ptr<Table> make_fact(const std::string& name, size_t n, uint32_t seed) {
  std::mt19937 g(seed);
  auto t = std::make_shared<Table>();
  t->name = name;
  t->nrows = n;
  t->names = {"id", "k", "g", "x"};
  auto id = std::make_shared<Column>(), k = std::make_shared<Column>(), grp = std::make_shared<Column>(),
       x = std::make_shared<Column>();
  id->type = k->type = grp->type = Type::INT32;
  x->type = Type::FLOAT64;
  for (size_t i = 0; i < n; ++i) {
    id->i32.push_back(static_cast<int32_t>(i));
    k->i32.push_back(static_cast<int32_t>(g() % 50));
    grp->i32.push_back(static_cast<int32_t>(g() % 9));
    x->f64.push_back((g() % 100000) / 1e3);
  }
  t->cols = {id, k, grp, x};
  return t;
}

std::shared_ptr<Table> make_dim(size_t n) {
  auto t = std::make_shared<Table>();
  t->name = "dim";
  t->nrows = n;
  t->names = {"k", "w"};
  auto k = std::make_shared<Column>(), w = std::make_shared<Column>();
  k->type = Type::INT32;
  w->type = Type::FLOAT64;
  for (size_t i = 0; i < n; ++i) {
    k->i32.push_back(static_cast<int32_t>(i));
    w->f64.push_back(1.0 + static_cast<double>(i % 7));
  }
  t->cols = {k, w};
  return t;
}

// Row `i` of every column, as text (floats rounded so summation order cannot matter).
std::string cell(const QueryResult& r, size_t j, size_t i) {
  const Value& v = *r.cols[j];
  if (v.kind == Value::F) {
    char b[64];
    std::snprintf(b, sizeof b, "%.6g", v.f[i]);
    return b;
  }
  return format_cell(v, i);
}

void expect_same(const QueryResult& a, const QueryResult& b) {
  ASSERT_EQ(a.nrows, b.nrows);
  ASSERT_EQ(a.cols.size(), b.cols.size());
  EXPECT_EQ(a.names, b.names);
  for (size_t j = 0; j < a.cols.size(); ++j)
    for (size_t i = 0; i < a.nrows; ++i) ASSERT_EQ(cell(a, j, i), cell(b, j, i)) << "column " << j << " row " << i;
}

struct Ooc : ::testing::Test {
  static Engine& cpu() {
    static Engine e;
    static bool init = false;
    if (!init) {
      e.catalog.add(make_fact("fact", 120000, 3));
      e.catalog.add(make_dim(50));
      init = true;
    }
    return e;
  }
  QueryResult whole(Engine& e, const std::string& sql) {
    e.ooc_mode = "off";
    PlannedQuery pq = e.plan(sql);
    return e.execute_cpu(pq);
  }
  QueryResult chunked(Engine& e, const std::string& sql, size_t rows) {
    e.ooc_chunk_rows = rows;
    PlannedQuery pq = e.plan(sql);
    OocPlan op = e.plan_ooc(pq, false);
    EXPECT_TRUE(op.ok) << op.why;
    return e.execute_chunked(pq, "cpu", op);
  }
};

}  // namespace

// ------------------------------------------------------------------------------------------------ planning
TEST_F(Ooc, StreamsTheTableWithTheMostReferencedBytes) {
  Engine& e = cpu();
  e.ooc_chunk_rows = 10000;
  PlannedQuery pq = e.plan("select w, sum(x) from fact, dim where fact.k = dim.k group by w");
  OocPlan op = e.plan_ooc(pq, false);
  ASSERT_TRUE(op.ok) << op.why;
  EXPECT_EQ(pq.tabs[op.drive]->name, "fact");
  EXPECT_EQ(op.chunks, 12);
  EXPECT_EQ(op.chunk_rows, 10000u);
  // k (4 B) + x (8 B) are read from fact; the id and g columns are not referenced.
  EXPECT_DOUBLE_EQ(op.drive_bytes, 120000.0 * 12);
  EXPECT_EQ(op.cols[op.drive], (std::vector<int>{1, 3}));
}

TEST_F(Ooc, ChunkSizeIsClampedToTheTable) {
  Engine& e = cpu();
  e.ooc_chunk_rows = 10000000;
  PlannedQuery pq = e.plan("select sum(x) from fact");
  OocPlan op = e.plan_ooc(pq, false);
  ASSERT_TRUE(op.ok);
  EXPECT_EQ(op.chunks, 1);
  EXPECT_EQ(op.chunk_rows, 120000u);
}

TEST_F(Ooc, WithoutABudgetOrChunkSizeThereIsNothingToDeriveFrom) {
  Engine& e = cpu();
  e.ooc_chunk_rows = 0;
  PlannedQuery pq = e.plan("select sum(x) from fact");
  OocPlan op = e.plan_ooc(pq, false);
  EXPECT_FALSE(op.ok);
  EXPECT_FALSE(op.why.empty());
}

TEST_F(Ooc, ReferencedColumnsListsOnlyWhatTheQueryReads) {
  Engine& e = cpu();
  PlannedQuery pq = e.plan("select g, sum(x) from fact where k < 5 group by g");
  auto cols = referenced_columns(pq);
  ASSERT_EQ(cols.size(), 1u);
  EXPECT_EQ(cols[0], (std::vector<int>{1, 2, 3}));
}

// ------------------------------------------------------------------------------------------------ exact merging
TEST_F(Ooc, GroupedAggregatesMatchTheWholeQuery) {
  Engine& e = cpu();
  const std::string sql =
      "select g, count(*) as n, sum(x) as s, min(x) as lo, max(x) as hi, avg(x) as a from fact group by g order by g";
  QueryResult w = whole(e, sql);
  for (size_t rows : {1u << 8, 7001u, 50000u, 119999u}) expect_same(w, chunked(e, sql, rows));
}

TEST_F(Ooc, HavingOrderByAndLimitRunAfterTheMerge) {
  Engine& e = cpu();
  const std::string sql = "select g, sum(x) as s from fact group by g having count(*) > 100 order by sum(x) desc limit 4";
  expect_same(whole(e, sql), chunked(e, sql, 9000));
}

TEST_F(Ooc, JoinedAggregatesMatchTheWholeQuery) {
  Engine& e = cpu();
  const std::string sql = "select w, count(*) as n, sum(x * w) as s from fact, dim where fact.k = dim.k group by w order by w";
  expect_same(whole(e, sql), chunked(e, sql, 8000));
}

TEST_F(Ooc, EmptyInputKeepsTheEnginesAnswer) {
  Engine& e = cpu();
  const std::string sql = "select count(*) as n, sum(x) as s from fact where x > 1e9";
  expect_same(whole(e, sql), chunked(e, sql, 15000));
}

TEST_F(Ooc, TopKRowsKeepTheGlobalOrder) {
  Engine& e = cpu();
  const std::string sql = "select id, x from fact where g = 4 order by x desc, id limit 17";
  expect_same(whole(e, sql), chunked(e, sql, 6000));
}

TEST_F(Ooc, ChunkedQueryReportsItsChunks) {
  Engine& e = cpu();
  QueryResult r = chunked(e, "select g, count(*) as n from fact group by g", 20000);
  EXPECT_EQ(r.chunks, 6);
  EXPECT_EQ(r.chunk_rows, 20000u);
  EXPECT_EQ(r.chunk_table, "fact");
}

// ------------------------------------------------------------------------------------------------ GPU
namespace {
struct OocGpu : ::testing::Test {
  static Engine& eng() {
    static Engine e;
    static std::shared_ptr<gpu::GpuBackend> gpu;
    static bool init = false;
    if (!init) {
      gpu = gpu::make_gpu_backend();
      e.set_gpu_backend(gpu);
      e.catalog.add(make_fact("fact", 400000, 5));
      e.catalog.add(make_dim(50));
      init = true;
    }
    return e;
  }
  static gpu::GpuBackend& backend() { return *static_cast<gpu::GpuBackend*>(eng().gpu_backend()); }
};
}  // namespace

TEST_F(OocGpu, BudgetDerivesTheChunkSizeAndFlagsTheOverflow) {
  Engine& e = eng();
  e.ooc_chunk_rows = 0;
  backend().set_cache_budget(size_t(1) << 20);  // 1 MiB: fact's k and x columns need 4.8 MB
  PlannedQuery pq = e.plan("select k, sum(x) from fact group by k");
  OocPlan op = e.plan_ooc(pq, true);
  ASSERT_TRUE(op.ok) << op.why;
  EXPECT_TRUE(op.needed);
  EXPECT_GT(op.chunks, 1);
  // A chunk's referenced bytes stay within the share of the budget reserved for chunk columns.
  EXPECT_LE(op.chunk_rows * 12.0, 0.4 * (1 << 20) + 12);
  backend().set_cache_budget(0);
}

TEST_F(OocGpu, LargeResidentTablesMakeChunkingPointless) {
  Engine& e = eng();
  e.ooc_chunk_rows = 0;
  e.catalog.add(make_fact("other", 400000, 6));
  backend().set_cache_budget(size_t(3) << 20);
  PlannedQuery pq = e.plan("select count(*) from fact, other where fact.id = other.id and fact.k < 5");
  OocPlan op = e.plan_ooc(pq, true);
  EXPECT_FALSE(op.ok);
  EXPECT_NE(op.why.find("VRAM budget"), std::string::npos) << op.why;
  backend().set_cache_budget(0);
}

TEST_F(OocGpu, StreamedResultsMatchTheCpuAndReleaseVramAfterwards) {
  Engine& e = eng();
  backend().drop_cache();
  backend().set_cache_budget(size_t(2) << 20);
  e.ooc_chunk_rows = 0;
  e.ooc_mode = "auto";
  const std::string sql = "select g, count(*) as n, sum(x) as s, avg(x) as a from fact group by g order by g";
  PlannedQuery pq = e.plan(sql);
  OocPlan op = e.plan_ooc(pq, true);
  ASSERT_TRUE(op.ok && op.needed) << op.why;
  QueryResult streamed = e.execute_chunked(pq, "gpu", op);
  EXPECT_GT(streamed.chunks, 1);

  e.ooc_mode = "off";
  PlannedQuery pq2 = e.plan(sql);
  QueryResult ref = e.execute_cpu(pq2);
  expect_same(ref, streamed);

  // The chunks' columns were released: only the (tiny) result-side state may remain in the column cache.
  auto m = backend().mem_stats();
  EXPECT_LE(m.cache_bytes, m.cache_budget);
  EXPECT_LT(m.cache_bytes, size_t(1) << 20);
  backend().set_cache_budget(0);
  e.ooc_mode = "auto";
}
