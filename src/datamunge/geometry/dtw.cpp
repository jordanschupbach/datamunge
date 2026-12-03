/// @file dtw.cpp
/// @brief C++ API over the C dynamic time warping (datamunge/geometry/dtw.h).
#include <datamunge/geometry/dtw.h>
#include <datamunge/geometry/dtw.hpp>

#include "../plot/detail/builder.hpp"
#include <datamunge/base/bridge.hpp>

namespace datamunge::geometry {
static_assert(static_cast<int>(DTWPredecessor::origin) == DATAMUNGE_GEOMETRY_DTW_ORIGIN);
static_assert(static_cast<int>(DTWPredecessor::diagonal) == DATAMUNGE_GEOMETRY_DTW_DIAGONAL);
static_assert(static_cast<int>(DTWPredecessor::advance_a) == DATAMUNGE_GEOMETRY_DTW_ADVANCE_A);
static_assert(static_cast<int>(DTWPredecessor::advance_b) == DATAMUNGE_GEOMETRY_DTW_ADVANCE_B);
static_assert(static_cast<int>(DTWPredecessor::unrepresentable) == DATAMUNGE_GEOMETRY_DTW_UNREPRESENTABLE);
static_assert(sizeof(DTWPredecessor) == sizeof(std::uint8_t));

namespace {
/// @brief C++ copy of a C result.
DTWResult convert(const datamunge_geometry_DTWResult& r) {
  DTWResult out;
  out.distance = r.distance;
  if (r.length) {
    out.path_a.assign(r.path_a, r.path_a + r.length);
    out.path_b.assign(r.path_b, r.path_b + r.length);
  }
  return out;
}
/// @brief C++ copy of C counters.
DTWWork convert(const datamunge_geometry_DTWWork& w) { return {w.cells, w.predecessor_reads, w.traceback_steps}; }
} // namespace

std::size_t dtw_trace_entries(std::size_t n, std::size_t m) {
  std::size_t out = 0;
  base::check(datamunge_geometry_dtw_trace_entries(n, m, &out));
  return out;
}

DTWComputation dynamic_time_warping_work(const std::vector<double>& a, const std::vector<double>& b) {
  datamunge_geometry_DTWComputation c{};
  base::check(datamunge_geometry_dynamic_time_warping_work(a.data(), a.size(), b.data(), b.size(), &c));
  struct Owner {
    datamunge_geometry_DTWComputation* p;
    ~Owner() { datamunge_geometry_DTWComputation_free(p); }
  } owner{&c};
  return {convert(c.result), convert(c.work)};
}

DTWTrace dynamic_time_warping_trace(const std::vector<double>& a, const std::vector<double>& b,
                                    std::size_t max_entries) {
  datamunge_geometry_DTWTrace t{};
  base::check(
      datamunge_geometry_dynamic_time_warping_trace(a.data(), a.size(), b.data(), b.size(), max_entries, &t));
  struct Owner {
    datamunge_geometry_DTWTrace* p;
    ~Owner() { datamunge_geometry_DTWTrace_free(p); }
  } owner{&t};
  DTWTrace trace;
  trace.a = a;
  trace.b = b;
  trace.captured_entries = t.captured_entries;
  trace.cumulative.assign(t.cumulative, t.cumulative + t.cells);
  const auto* first = reinterpret_cast<const DTWPredecessor*>(t.predecessors);
  trace.predecessors.assign(first, first + t.cells);
  trace.result = convert(t.result);
  trace.work = convert(t.work);
  return trace;
}

double dtw_path_cost(const std::vector<double>& a, const std::vector<double>& b, const std::vector<int>& pa,
                     const std::vector<int>& pb) {
  double cost = 0;
  base::check(datamunge_geometry_dtw_path_cost(a.data(), a.size(), b.data(), b.size(), pa.data(), pa.size(),
                                               pb.data(), pb.size(), &cost));
  return cost;
}

graphics::RPlot plot_dtw_alignment(const std::vector<double>& a, const std::vector<double>& b, const DTWResult& r,
                                   double offset, std::size_t max_pairs) {
  auto plot = graphics::RPlot::create();
  {
    graphics::detail::Builder builder(plot);
    base::check(datamunge_geometry_plot_dtw_alignment(builder.c(), a.data(), a.size(), b.data(), b.size(),
                                                      r.distance, r.path_a.data(), r.path_a.size(),
                                                      r.path_b.data(), r.path_b.size(), offset, max_pairs));
  }
  return plot;
}
} // namespace datamunge::geometry
