/// @file kalman_analysis.cpp
/// @brief Kalman-family study wrappers over the C implementation (kalman_analysis.h).
#include <datamunge/filter/kalman_analysis.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/filter/kalman_analysis.hpp>

namespace datamunge::filter {
/// @brief Views of the C++ study data and conversions of the C outputs.
namespace study_detail {

/// @brief Row pointers and lengths of nested measurements.
struct Rows {
  std::vector<const double*> data;  ///< Row pointers.
  std::vector<std::size_t>   sizes; ///< Row lengths.
  /// @brief Views @p rows (borrowed).
  explicit Rows(const std::vector<std::vector<double>>& rows) {
    data.reserve(rows.size());
    sizes.reserve(rows.size());
    for (const auto& r : rows) {
      data.push_back(r.data());
      sizes.push_back(r.size());
    }
  }
};

/// @brief A C view of study data with the row arrays it borrows.
struct DataView {
  Rows                                 linear;    ///< Linear measurement rows.
  Rows                                 nonlinear; ///< Nonlinear measurement rows.
  datamunge_filter_KalmanStudyDataView view{};    ///< The view.
  /// @brief Views @p d (borrowed).
  explicit DataView(const KalmanStudyData& d) : linear(d.linear_measurements), nonlinear(d.nonlinear_measurements) {
    view.linear_measurements            = linear.data.data();
    view.linear_measurement_sizes       = linear.sizes.data();
    view.linear_measurement_count       = linear.data.size();
    view.linear_truth                   = d.linear_truth.data();
    view.linear_truth_count             = d.linear_truth.size();
    view.nonlinear_measurements         = nonlinear.data.data();
    view.nonlinear_measurement_sizes    = nonlinear.sizes.data();
    view.nonlinear_measurement_count    = nonlinear.data.size();
    view.nonlinear_truth                = d.nonlinear_truth.data();
    view.nonlinear_truth_count          = d.nonlinear_truth.size();
    view.acceleration_measurements      = d.acceleration_measurements.data();
    view.acceleration_measurement_count = d.acceleration_measurements.size();
    view.acceleration_truth             = d.acceleration_truth.data();
    view.acceleration_truth_count       = d.acceleration_truth.size();
  }
};

/// @brief The posteriors of a C trajectory.
std::vector<KalmanState> states(const datamunge_filter_KalmanTrajectory& t) {
  std::vector<KalmanState> out;
  out.reserve(t.count);
  const std::size_t n = t.n;
  for (std::size_t k = 0; k < t.count; ++k) {
    KalmanState s;
    s.x.assign(t.x + k * n, t.x + (k + 1) * n);
    s.P.assign(n, std::vector<double>(n));
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) s.P[i][j] = t.P[(k * n + i) * n + j];
    out.push_back(std::move(s));
  }
  return out;
}

/// @brief State vector pointers and lengths of posteriors.
struct StateRows {
  std::vector<const double*> data;  ///< State pointers.
  std::vector<std::size_t>   sizes; ///< State lengths.
  /// @brief Views @p states (borrowed).
  explicit StateRows(const std::vector<KalmanState>& states) {
    data.reserve(states.size());
    sizes.reserve(states.size());
    for (const auto& s : states) {
      data.push_back(s.x.data());
      sizes.push_back(s.x.size());
    }
  }
};

} // namespace study_detail

KalmanStage kalman_capture_step(KalmanFilter& k, const std::vector<double>& z) {
  KalmanStage out;
  out.prior = {k.state(), k.covariance()};
  k.predict();
  out.predicted = {k.state(), k.covariance()};
  k.update(z);
  out.filtered = {k.state(), k.covariance()};
  return out;
}

KalmanStage kalman_tiny_step() {
  datamunge_filter_KalmanScalarStage s{};
  base::check(datamunge_filter_kalman_tiny_step(&s));
  KalmanStage out;
  out.prior     = {{s.prior_x}, {{s.prior_P}}};
  out.predicted = {{s.predicted_x}, {{s.predicted_P}}};
  out.filtered  = {{s.filtered_x}, {{s.filtered_P}}};
  return out;
}

KalmanStudyData kalman_demo_data() {
  constexpr std::size_t n = DATAMUNGE_FILTER_KALMAN_DEMO_STEPS, a = DATAMUNGE_FILTER_KALMAN_DEMO_ACCELERATION_STEPS;
  std::vector<double>   lz(n), lt(n), nz(n), nt(n);
  KalmanStudyData       d;
  d.acceleration_measurements.resize(a);
  d.acceleration_truth.resize(a);
  base::check(datamunge_filter_kalman_demo_data(lz.data(), lt.data(), nz.data(), nt.data(),
                                                d.acceleration_measurements.data(), d.acceleration_truth.data()));
  for (std::size_t i = 0; i < n; ++i) {
    d.linear_measurements.push_back({lz[i]});
    d.nonlinear_measurements.push_back({nz[i]});
  }
  d.linear_truth    = std::move(lt);
  d.nonlinear_truth = std::move(nt);
  return d;
}

std::vector<KalmanState> kalman_demo_ukf(const KalmanStudyData& d, double alpha, std::size_t cap) {
  const study_detail::DataView      view(d);
  datamunge_filter_KalmanTrajectory t{};
  struct Release {
    datamunge_filter_KalmanTrajectory* p; ///< Owned trajectory.
    ~Release() { datamunge_filter_KalmanTrajectory_free(p); }
  } release{&t};
  base::check(datamunge_filter_kalman_demo_ukf(&view.view, alpha, cap, &t));
  return study_detail::states(t);
}

KalmanFamilyStudy kalman_family_study(const KalmanStudyData& d, KalmanStudyOptions o) {
  const study_detail::DataView              view(d);
  const datamunge_filter_KalmanStudyOptions c{o.ensemble_size, o.particle_count, o.ukf_alpha, o.max_input_steps,
                                              o.max_population};
  datamunge_filter_KalmanFamilyStudy        s{};
  struct Release {
    datamunge_filter_KalmanFamilyStudy* p; ///< Owned outputs.
    ~Release() { datamunge_filter_KalmanFamilyStudy_free(p); }
  } release{&s};
  base::check(datamunge_filter_kalman_family_study(&view.view, &c, &s));
  KalmanFamilyStudy out;
  out.data            = d;
  out.linear.filtered = study_detail::states(s.filtered);
  out.linear.smoothed = study_detail::states(s.smoothed);
  out.ekf             = study_detail::states(s.ekf);
  out.ukf             = study_detail::states(s.ukf);
  out.information     = study_detail::states(s.information);
  out.ensemble        = study_detail::states(s.ensemble);
  out.particle        = study_detail::states(s.particle);
  out.alpha_beta.reserve(s.alpha_beta_count);
  for (std::size_t i = 0; i < s.alpha_beta_count; ++i)
    out.alpha_beta.push_back(AlphaBetaState{s.alpha_beta[i].position, s.alpha_beta[i].velocity});
  out.alpha_beta_gamma.reserve(s.alpha_beta_gamma_count);
  for (std::size_t i = 0; i < s.alpha_beta_gamma_count; ++i)
    out.alpha_beta_gamma.push_back(AlphaBetaGammaState{
        s.alpha_beta_gamma[i].position, s.alpha_beta_gamma[i].velocity, s.alpha_beta_gamma[i].acceleration});
  return out;
}

std::vector<double> kalman_state_column(
    const std::vector<KalmanState>& states,
    std::size_t                     coordinate) {
  const study_detail::StateRows rows(states);
  std::vector<double>           out(states.size());
  base::check(datamunge_filter_kalman_state_column(rows.data.data(), rows.sizes.data(), states.size(), coordinate,
                                                   out.data()));
  return out;
}

long double kalman_position_mse(
    const std::vector<KalmanState>& states,
    const std::vector<double>&      truth) {
  const study_detail::StateRows rows(states);
  long double                   mse = 0;
  base::check(datamunge_filter_kalman_position_mse(rows.data.data(), rows.sizes.data(), states.size(), truth.data(),
                                                   truth.size(), &mse));
  return mse;
}

long double kalman_min_eigenvalue2(const std::vector<std::vector<double>>& m) {
  const study_detail::Rows rows(m);
  long double              result = 0;
  base::check(datamunge_filter_kalman_min_eigenvalue2(rows.data.data(), rows.sizes.data(), m.size(), &result));
  return result;
}
} // namespace datamunge::filter
