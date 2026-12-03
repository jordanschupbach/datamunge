/// @file conformal_calibration.cpp
/// @brief C++ wrapper over the C conformal calibration (conformal_calibration.c).

#include <datamunge/stats/conformal_calibration.hpp>

#include <datamunge/base/alloc.h>

#include <cstring>
#include <limits>
#include <stdexcept>

namespace datamunge::stats {

/// @brief Adapts the C learner callback to ConformalFoldPredict.
namespace {

/// @brief Copies @p v into memory owned by the C library.
/// @param v The values.
/// @return The copy, or nullptr when allocation fails (or @p v is empty).
double* c_copy(const std::vector<double>& v) {
  if (v.empty())
    return nullptr;
  auto* p = static_cast<double*>(datamunge_calloc(v.size(), sizeof(double)));
  if (p)
    std::memcpy(p, v.data(), v.size() * sizeof(double));
  return p;
}

/// @brief The C callback: runs the std::function and hands its predictions to the C code.
datamunge_status trampoline(datamunge_cvec_sz training, datamunge_cvec_sz held_out,
                            datamunge_stats_ConformalFoldPredictions* out, void* userdata) {
  return base::guard([&]() -> datamunge_status {
    const auto& fit = *static_cast<const ConformalFoldPredict*>(userdata);
    const std::vector<std::size_t> train(training.data, training.data + training.size);
    const std::vector<std::size_t> held(held_out.data, held_out.data + held_out.size);
    auto p = fit(train, held);
    out->held_out = c_copy(p.held_out);
    out->held_out_size = p.held_out.size();
    out->test_points = c_copy(p.test_points);
    out->test_points_size = p.test_points.size();
    if ((!p.held_out.empty() && !out->held_out) || (!p.test_points.empty() && !out->test_points))
      return datamunge_error(DATAMUNGE_NO_MEMORY, "CV+: cannot copy learner predictions");
    return DATAMUNGE_OK;
  });
}

/// @brief Converts C intervals to the C++ result, releasing them.
/// @param intervals The C intervals.
/// @param count Their number.
/// @return The intervals as pairs.
std::vector<std::pair<double, double>> take_intervals(datamunge_stats_PredictionInterval* intervals, std::size_t count) {
  const base::CBuffer<datamunge_stats_PredictionInterval> owner(intervals);
  std::vector<std::pair<double, double>> result;
  result.reserve(count);
  for (std::size_t i = 0; i < count; ++i)
    result.emplace_back(intervals[i].lower, intervals[i].upper);
  return result;
}

} // namespace

std::vector<std::pair<double, double>> cv_plus_intervals(const std::vector<double>& truth,
    const std::vector<std::size_t>& fold, const ConformalFoldPredict& fit_predict, double alpha) {
  datamunge_stats_PredictionInterval* intervals = nullptr;
  std::size_t count = 0;
  base::check(datamunge_stats_cv_plus_intervals(
      base::cview(truth), {fold.data(), fold.size(), 1}, fit_predict ? trampoline : nullptr,
      const_cast<ConformalFoldPredict*>(&fit_predict), alpha, &intervals, &count));
  return take_intervals(intervals, count);
}

std::vector<std::pair<double, double>> jackknife_plus_intervals(const std::vector<double>& truth,
    const ConformalFoldPredict& fit_predict, double alpha) {
  datamunge_stats_PredictionInterval* intervals = nullptr;
  std::size_t count = 0;
  base::check(datamunge_stats_jackknife_plus_intervals(base::cview(truth), fit_predict ? trampoline : nullptr,
                                                       const_cast<ConformalFoldPredict*>(&fit_predict), alpha,
                                                       &intervals, &count));
  return take_intervals(intervals, count);
}

WeightedConformalCalibration::WeightedConformalCalibration(const std::vector<double>& scores,
                                                           const std::vector<double>& calibration_weights) {
  datamunge_stats_WeightedConformalCalibration* c = nullptr;
  base::check(datamunge_stats_WeightedConformalCalibration_create(base::cview(scores),
                                                                  base::cview(calibration_weights), &c));
  handle_.reset(c);
}

WeightedConformalCalibration::WeightedConformalCalibration(const WeightedConformalCalibration& other) {
  if (!other.handle_)
    return;
  datamunge_stats_WeightedConformalCalibration* c = nullptr;
  base::check(datamunge_stats_WeightedConformalCalibration_clone(other.handle_.get(), &c));
  handle_.reset(c);
}

WeightedConformalCalibration& WeightedConformalCalibration::operator=(const WeightedConformalCalibration& other) {
  if (this != &other)
    *this = WeightedConformalCalibration(other);
  return *this;
}

double WeightedConformalCalibration::threshold(double test_weight, double alpha) const {
  if (!handle_)
    throw std::logic_error("weighted conformal: calibration was moved from");
  double t = std::numeric_limits<double>::infinity();
  base::check(datamunge_stats_WeightedConformalCalibration_threshold(handle_.get(), test_weight, alpha, &t));
  return t;
}

} // namespace datamunge::stats
