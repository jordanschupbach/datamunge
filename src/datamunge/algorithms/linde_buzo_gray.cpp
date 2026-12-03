/// @file linde_buzo_gray.cpp
/// @brief C++ wrapper over the C LBG producer (datamunge/algorithms/linde_buzo_gray.h).
#include <datamunge/algorithms/linde_buzo_gray.h>
#include <datamunge/algorithms/linde_buzo_gray.hpp>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>
namespace datamunge::algorithms {
namespace {
using Matrix = std::vector<std::vector<double>>;
/// @brief Row-major copy of a matrix.
struct Flat {
  std::vector<double> data;    ///< Values.
  std::size_t         rows{0}; ///< Rows.
  std::size_t         dim{0};  ///< Columns.
};
/// @brief Flattens @p m; a ragged matrix is reported after the C checks of the rows before it.
Flat flatten(const Matrix& m) {
  Flat f;
  f.rows = m.size();
  f.dim  = m.empty() ? 0 : m.front().size();
  for (std::size_t r = 0; r < m.size(); ++r) {
    if (m[r].size() != f.dim) {
      base::check(datamunge_algorithms_lbg_shape(f.data.data(), r, f.dim));
      throw std::invalid_argument("LBG complete rectangular data");
    }
    f.data.insert(f.data.end(), m[r].begin(), m[r].end());
  }
  return f;
}
/// @brief Rebuilds a nested matrix.
Matrix unflatten(const double* p, std::size_t rows, std::size_t dim) {
  Matrix out(rows);
  for (std::size_t r = 0; r < rows; ++r)
    out[r].assign(p + r * dim, p + (r + 1) * dim);
  return out;
}
/// @brief Copies a size_t array.
std::vector<std::size_t> sizes(const std::size_t* p, std::size_t n) {
  return n ? std::vector<std::size_t>(p, p + n) : std::vector<std::size_t>();
}
/// @brief Converts C work.
LBGWork from_c(const datamunge_algorithms_LBGWork& w) {
  return {w.assignment_passes, w.point_assignments, w.distance_evaluations, w.coordinate_squares,
          w.centroid_reads,    w.centroid_updates,  w.split_writes,         w.lloyd_iterations};
}
/// @brief Copies a C analysis.
LBGAnalysis from_c(const datamunge_algorithms_LBGAnalysis& a) {
  LBGAnalysis out;
  const auto& r              = a.result;
  out.result.codebook        = unflatten(r.codebook, r.codewords, r.dim);
  out.result.assignment      = sizes(r.assignment, r.point_count);
  out.result.distortion      = r.distortion;
  if (r.history_count)
    out.result.distortion_history.assign(r.distortion_history, r.distortion_history + r.history_count);
  out.requested_size = a.requested_size;
  out.rounded_size   = a.rounded_size;
  out.work           = from_c(a.work);
  return out;
}
} // namespace
LBGResult linde_buzo_gray(
    const std::vector<std::vector<double>>& data,
    std::size_t                             size,
    double                                  epsilon,
    std::size_t                             iterations,
    double                                  tol) {
  return linde_buzo_gray_analyze(data, size, epsilon, iterations, tol).result;
}
LBGAnalysis linde_buzo_gray_analyze(
    const std::vector<std::vector<double>>& data,
    std::size_t                             size,
    double                                  epsilon,
    std::size_t                             iterations,
    double                                  tol) {
  const auto f = flatten(data);
  struct Owner {
    datamunge_algorithms_LBGAnalysis a{};
    ~Owner() { datamunge_algorithms_LBGAnalysis_free(&a); }
  } o;
  base::check(datamunge_algorithms_linde_buzo_gray_analyze(
      f.data.data(), f.rows, f.dim, size, epsilon, iterations, tol, &o.a));
  return from_c(o.a);
}
LBGTrace linde_buzo_gray_trace(
    const std::vector<std::vector<double>>& data,
    std::size_t                             size,
    double                                  epsilon,
    std::size_t                             iterations,
    double                                  tol,
    std::size_t                             max_entries) {
  const auto f = flatten(data);
  struct Owner {
    datamunge_algorithms_LBGTrace t{};
    ~Owner() { datamunge_algorithms_LBGTrace_free(&t); }
  } o;
  base::check(datamunge_algorithms_linde_buzo_gray_trace(
      f.data.data(), f.rows, f.dim, size, epsilon, iterations, tol, max_entries, &o.t));
  const auto n = o.t.rows, d = o.t.dim;
  LBGTrace   out;
  out.data     = unflatten(o.t.data, n, d);
  out.analysis = from_c(o.t.analysis);
  out.stages.reserve(o.t.stage_count);
  for (std::size_t k = 0; k < o.t.stage_count; ++k) {
    const auto& s = o.t.stages[k];
    LBGStage    stage;
    stage.size           = s.size;
    stage.initial        = unflatten(s.initial, s.size, d);
    stage.final          = unflatten(s.final_codebook, s.size, d);
    stage.assignment     = sizes(s.assignment, n);
    stage.distortion     = s.distortion;
    stage.iterations     = s.iterations;
    stage.tolerance_stop = s.tolerance_stop;
    out.stages.push_back(std::move(stage));
  }
  out.iterations.reserve(o.t.iteration_count);
  for (std::size_t k = 0; k < o.t.iteration_count; ++k) {
    const auto&  it = o.t.iterations[k];
    LBGIteration rec;
    rec.stage             = it.stage;
    rec.iteration         = it.iteration;
    rec.before            = unflatten(it.before, it.codewords, d);
    rec.assignment        = sizes(it.assignment, n);
    rec.before_distortion = it.before_distortion;
    rec.counts            = sizes(it.counts, it.codewords);
    rec.after             = unflatten(it.after, it.codewords, d);
    rec.tolerance_stop    = it.tolerance_stop;
    out.iterations.push_back(std::move(rec));
  }
  out.captured_entries = o.t.captured_entries;
  return out;
}
LBGQuantization lbg_quantize(
    const std::vector<std::vector<double>>& data,
    const std::vector<std::vector<double>>& codebook) {
  const auto f = flatten(data);
  base::check(datamunge_algorithms_lbg_shape(f.data.data(), f.rows, f.dim));
  const auto c = flatten(codebook);
  struct Owner {
    datamunge_algorithms_LBGQuantization q{};
    ~Owner() { datamunge_algorithms_LBGQuantization_free(&q); }
  } o;
  base::check(datamunge_algorithms_lbg_quantize(f.data.data(), f.rows, f.dim, c.data.data(), c.rows, c.dim, &o.q));
  LBGQuantization out;
  out.assignment = sizes(o.q.assignment, o.q.point_count);
  out.distortion = o.q.distortion;
  out.work       = from_c(o.q.work);
  return out;
}
std::vector<std::vector<double>> lbg_demo_mixture() {
  std::vector<double> flat(1200);
  base::check(datamunge_algorithms_lbg_demo_mixture(flat.data()));
  return unflatten(flat.data(), 600, 2);
}
} // namespace datamunge::algorithms
