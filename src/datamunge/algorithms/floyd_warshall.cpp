/// @file floyd_warshall.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/floyd_warshall.h).
#include <datamunge/algorithms/floyd_warshall.h>
#include <datamunge/algorithms/floyd_warshall.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
namespace b = datamunge::base;
using Edges = std::vector<std::tuple<std::size_t, std::size_t, double>>;

std::vector<datamunge_algorithms_FloydWarshallEdge> c_edges(const Edges& edges) {
  std::vector<datamunge_algorithms_FloydWarshallEdge> out;
  out.reserve(edges.size());
  for (const auto& [from, to, weight] : edges) out.push_back({from, to, weight});
  return out;
}

template <class T>
std::vector<std::vector<T>> nested(const T* data, std::size_t n) {
  std::vector<std::vector<T>> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) out.emplace_back(data + i * n, data + (i + 1) * n);
  return out;
}

AllPairsShortestPaths convert(const datamunge_algorithms_AllPairsShortestPaths& r) {
  AllPairsShortestPaths out;
  out.distance           = nested(r.distance, r.n);
  out.next               = nested(r.next, r.n);
  out.has_negative_cycle = r.has_negative_cycle;
  return out;
}

FloydWarshallWork convert(const datamunge_algorithms_FloydWarshallWork& w) {
  FloydWarshallWork out;
  out.vertices          = w.vertices;
  out.edges             = w.edges;
  out.matrix_cells      = w.matrix_cells;
  out.seed_improvements = w.seed_improvements;
  out.row_checks        = w.row_checks;
  out.skipped_rows      = w.skipped_rows;
  out.column_checks     = w.column_checks;
  out.skipped_columns   = w.skipped_columns;
  out.candidates        = w.candidates;
  out.relaxations       = w.relaxations;
  out.diagonal_checks   = w.diagonal_checks;
  return out;
}

/// @brief Borrowed row view of a C++ result for the C query functions.
struct View {
  std::vector<const double*>      distance;
  std::vector<std::size_t>        distance_widths;
  std::vector<const std::size_t*> next;
  std::vector<std::size_t>        next_widths;
  explicit View(const AllPairsShortestPaths& r) {
    for (const auto& row : r.distance) {
      distance.push_back(row.data());
      distance_widths.push_back(row.size());
    }
    for (const auto& row : r.next) {
      next.push_back(row.data());
      next_widths.push_back(row.size());
    }
  }
  datamunge_algorithms_FloydWarshallMatrices c() const {
    return {distance.data(), distance_widths.data(), distance.size(), next.data(), next_widths.data(), next.size()};
  }
};

/// @brief Owns a C result for the duration of the conversion.
struct ResultOwner {
  datamunge_algorithms_AllPairsShortestPaths r{};
  ~ResultOwner() { datamunge_algorithms_AllPairsShortestPaths_free(&r); }
};
/// @brief Owns a C trace for the duration of the conversion.
struct TraceOwner {
  datamunge_algorithms_FloydWarshallTrace t{};
  ~TraceOwner() { datamunge_algorithms_FloydWarshallTrace_free(&t); }
};
} // namespace

AllPairsShortestPaths floyd_warshall(std::size_t n, const Edges& edges) {
  return floyd_warshall_work(n, edges).result;
}

FloydWarshallOutcome floyd_warshall_work(std::size_t n, const Edges& edges) {
  const auto                             e = c_edges(edges);
  ResultOwner                            o;
  datamunge_algorithms_FloydWarshallWork w{};
  b::check(datamunge_algorithms_floyd_warshall_work(n, e.data(), e.size(), &o.r, &w));
  return {convert(o.r), convert(w)};
}

std::size_t floyd_warshall_trace_entries(std::size_t n, std::size_t edge_count) {
  std::size_t out = 0;
  b::check(datamunge_algorithms_floyd_warshall_trace_entries(n, edge_count, &out));
  return out;
}

FloydWarshallTrace floyd_warshall_trace(std::size_t n, const Edges& edges, std::size_t cap) {
  const auto e = c_edges(edges);
  TraceOwner o;
  b::check(datamunge_algorithms_floyd_warshall_trace(n, e.data(), e.size(), cap, &o.t));
  const auto&        t = o.t;
  FloydWarshallTrace out;
  out.edges.reserve(t.edge_count);
  for (std::size_t i = 0; i < t.edge_count; ++i) out.edges.emplace_back(t.edges[i].from, t.edges[i].to, t.edges[i].weight);
  out.result = convert(t.result);
  out.work   = convert(t.work);
  const auto square = t.result.n * t.result.n;
  out.stages.reserve(t.stage_count);
  for (std::size_t s = 0; s < t.stage_count; ++s)
    out.stages.push_back({s, nested(t.stage_distance + s * square, t.result.n), nested(t.stage_next + s * square, t.result.n)});
  out.relaxations.reserve(t.relaxation_count);
  for (std::size_t i = 0; i < t.relaxation_count; ++i) {
    const auto& x = t.relaxations[i];
    out.relaxations.push_back({x.k, x.from, x.to, x.previous, x.left, x.right, x.candidate, x.previous_next, x.next});
  }
  return out;
}

FloydWarshallPairStatus floyd_warshall_pair_status(const AllPairsShortestPaths& r, std::size_t i, std::size_t j) {
  const View                                   v(r);
  datamunge_algorithms_FloydWarshallPairStatus s{};
  b::check(datamunge_algorithms_floyd_warshall_pair_status(v.c(), i, j, &s));
  return static_cast<FloydWarshallPairStatus>(s);
}

std::vector<std::vector<bool>> floyd_warshall_unbounded_pairs(const AllPairsShortestPaths& r) {
  const View    v(r);
  std::uint8_t* mask = nullptr;
  std::size_t   n    = 0;
  b::check(datamunge_algorithms_floyd_warshall_unbounded_pairs(v.c(), &mask, &n));
  b::CBuffer<std::uint8_t>       owned(mask);
  std::vector<std::vector<bool>> out(n, std::vector<bool>(n));
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) out[i][j] = mask[i * n + j] != 0;
  return out;
}

std::vector<std::size_t> reconstruct_path(const AllPairsShortestPaths& r, std::size_t i, std::size_t j) {
  const View   v(r);
  std::size_t* path  = nullptr;
  std::size_t  count = 0;
  b::check(datamunge_algorithms_reconstruct_path(v.c(), i, j, &path, &count));
  b::CBuffer<std::size_t> owned(path);
  return std::vector<std::size_t>(path, path + count);
}

Edges floyd_warshall_example_edges() {
  datamunge_algorithms_FloydWarshallEdge e[DATAMUNGE_ALGORITHMS_FLOYD_WARSHALL_EXAMPLE_EDGES];
  datamunge_algorithms_floyd_warshall_example_edges(e);
  Edges out;
  out.reserve(DATAMUNGE_ALGORITHMS_FLOYD_WARSHALL_EXAMPLE_EDGES);
  for (const auto& x : e) out.emplace_back(x.from, x.to, x.weight);
  return out;
}
} // namespace datamunge::algorithms
