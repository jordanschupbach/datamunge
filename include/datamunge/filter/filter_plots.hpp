#pragma once
/// @file filter_plots.hpp
/// @brief Model-agnostic figures for state estimators: tracks with uncertainty bands, innovation
///        diagnostics, covariance ellipses, and gain and variance traces.
#include <datamunge/filter/kalman_analysis.hpp>
#include <datamunge/filter/kalman_filter.hpp>
#include <datamunge/filter/particle_filter.hpp>
#include <datamunge/plot/plot.hpp>

#include <array>
#include <limits>
#include <string>
#include <vector>

namespace datamunge::filter {

/// @brief One estimate sequence of a single state coordinate, for plot_filter_track().
struct FilterTrack {
  std::string name;          ///< Legend name, e.g. "filtered", "predicted", "smoothed".
  std::vector<double> mean;  ///< Estimate at each time.
  std::vector<double> sd;    ///< Standard deviation at each time; empty draws no band.
};

/// @brief Copies one coordinate's mean and standard deviation out of a state trajectory.
/// @param name Legend name.
/// @param states Trajectory (e.g. SmoothResult::filtered).
/// @param coordinate State coordinate.
/// @return The track.
/// @throws std::invalid_argument If a state lacks the coordinate or has a negative variance.
/// @par Example
/// @code
/// const auto t = dm::filter::filter_track("f", {{{1, 2}, {{4, 0}, {0, 1}}}}, 0);
/// std::println("{} {}", t.mean[0], t.sd[0]); // 1 2
/// @endcode
[[nodiscard]] FilterTrack filter_track(const std::string& name, const std::vector<KalmanState>& states, std::size_t coordinate = 0);

/// @brief Options for plot_filter_track().
struct FilterTrackOptions {
  std::vector<double> time;          ///< Time of each step; empty uses 1, 2, ….
  std::vector<double> truth;         ///< Optional true values.
  std::vector<double> measurements;  ///< Optional measurements of this coordinate (NaN skips a step).
  double band_z{2.0};                ///< Band half-width in standard deviations.
  std::array<double, 2> y_range{std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()};  ///< Optional y window; drawn values are clamped to it (statistics are not).
  std::string y_label{"state"};      ///< y-axis label.
  std::string title{"Filter track"}; ///< Plot title.
};

/// @brief Draws estimate tracks of one state coordinate with ± band_z · sd bands, over the
///        measurements and the truth when given.
/// @param tracks One or more tracks of equal length.
/// @param options Time, truth, measurements, band width and labels.
/// @return The plot; with truth, the subtitle gives each track's RMSE and, in brackets, the share
///         of times the truth lies inside its band.
/// @throws std::invalid_argument For no tracks, unequal lengths, or a negative band_z.
/// @par Example
/// @code
/// const auto p = dm::filter::plot_filter_track({{"f", {0, 1}, {1, 1}}}, {.truth = {0, 4}});
/// std::println("{}", p.subtitle_text()); // RMSE (share inside ±2 sd): f 2.121 (50%)
/// @endcode
/// @par References
/// - Y. Bar-Shalom, X. R. Li and T. Kirubarajan (2001). Estimation with Applications to Tracking and Navigation. Wiley, §5.4.
[[nodiscard]] graphics::RPlot plot_filter_track(const std::vector<FilterTrack>& tracks, const FilterTrackOptions& options = {});

/// @brief Innovation sequence of a Kalman-type filter: ν_k = z_k − H x̂_k|k−1 and its covariance
///        S_k = H P_k|k−1 Hᵀ + R.
struct Innovations {
  std::vector<std::vector<double>> nu;               ///< Innovation vector at each step.
  std::vector<std::vector<std::vector<double>>> S;   ///< Innovation covariance at each step.
};

/// @brief Computes innovations from captured predicted states.
/// @param predicted Predicted (prior to update) states, one per measurement.
/// @param measurements Measurements z_k.
/// @param H Measurement matrix (m × n).
/// @param R Measurement noise covariance (m × m).
/// @return The innovations.
/// @throws std::invalid_argument For mismatched lengths or shapes.
/// @par Example
/// @code
/// const auto in = dm::filter::kalman_innovations({{{0}, {{5}}}}, {{2}}, {{1}}, {{3}});
/// std::println("{} {}", in.nu[0][0], in.S[0][0][0]); // 2 8
/// @endcode
[[nodiscard]] Innovations kalman_innovations(const std::vector<KalmanState>& predicted, const std::vector<std::vector<double>>& measurements,
                                             const std::vector<std::vector<double>>& H, const std::vector<std::vector<double>>& R);

/// @brief Normalized innovation squared ν_kᵀ S_k⁻¹ ν_k at each step.
/// @param innovations From kalman_innovations().
/// @return One value per step.
/// @throws std::invalid_argument For a singular or mismatched S_k.
/// @par Example
/// @code
/// std::println("{}", dm::filter::normalized_innovation_squared({{{2}}, {{{8}}}})[0]); // 0.5
/// @endcode
[[nodiscard]] std::vector<double> normalized_innovation_squared(const Innovations& innovations);

/// @brief Draws innovation diagnostics: the first innovation component with ±2√S bounds, its
///        autocorrelation with ±1.96/√N bounds, and the normalized innovation squared (NIS) with
///        per-step 95% chi-square limits and the 95% limits of its time average.
/// @param innovations From kalman_innovations().
/// @param max_lag Largest autocorrelation lag (at least 1).
/// @param title Layout title.
/// @return A 1 × 3 layout; subtitles give the share inside ±2√S, the lags outside the bounds and
///         the mean NIS against its limits.
/// @throws std::invalid_argument For fewer than three steps or a zero max_lag.
/// @par Example
/// @code
/// const dm::filter::Innovations in{{{1}, {-1}, {0.5}, {-0.5}}, {{{1}}, {{1}}, {{1}}, {{1}}}};
/// std::println("{}", dm::filter::plot_innovations(in, 2).panel(0).subtitle_text()); // 4 of 4 inside ±2√S (100%)
/// @endcode
/// @par References
/// - Y. Bar-Shalom, X. R. Li and T. Kirubarajan (2001). Estimation with Applications to Tracking and Navigation. Wiley, §5.4.2 (filter consistency tests).
/// - R. K. Mehra (1970). On the identification of variances and adaptive Kalman filtering. IEEE Transactions on Automatic Control 15, 175–184.
[[nodiscard]] graphics::RLayout plot_innovations(const Innovations& innovations, std::size_t max_lag = 15, const std::string& title = "Innovations");

/// @brief A Gaussian summarised by a two-dimensional mean and covariance, for plot_covariance_ellipses().
struct CovarianceEllipse {
  std::string name;                       ///< Legend name; ellipses sharing a name share a colour and legend entry.
  std::array<double, 2> mean;             ///< Centre.
  std::array<std::array<double, 2>, 2> cov;  ///< Symmetric positive semi-definite covariance.
};

/// @brief Takes two coordinates of a state as a CovarianceEllipse.
/// @param name Legend name.
/// @param state The state.
/// @param i First coordinate (x axis).
/// @param j Second coordinate (y axis).
/// @return The ellipse.
/// @throws std::invalid_argument If the state lacks a coordinate.
/// @par Example
/// @code
/// const auto e = dm::filter::state_ellipse("s", {{1, 2}, {{4, 1}, {1, 9}}});
/// std::println("{} {}", e.mean[1], e.cov[0][1]); // 2 1
/// @endcode
[[nodiscard]] CovarianceEllipse state_ellipse(const std::string& name, const KalmanState& state, std::size_t i = 0, std::size_t j = 1);

/// @brief Options for plot_covariance_ellipses().
struct CovarianceEllipseOptions {
  double level{0.95};  ///< Probability inside each ellipse (chi-square with 2 degrees of freedom).
  double band_center{std::numeric_limits<double>::quiet_NaN()};  ///< Optional vertical measurement band centre (x).
  double band_sd{std::numeric_limits<double>::quiet_NaN()};      ///< Its standard deviation; the band covers the same level in one dimension.
  std::string band_name{"measurement"};  ///< Legend name of the band.
  bool connect_means{false};  ///< Join consecutive ellipse centres with a line (for ellipses along a track).
  std::string x_label{"x"}, y_label{"y"};  ///< Axis labels.
  std::string title{"Covariance ellipses"};  ///< Plot title.
};

/// @brief Draws covariance ellipses at a stated probability level, optionally with a vertical band
///        for a measurement of the x coordinate alone and with the centres joined.
/// @param ellipses One or more ellipses.
/// @param options Level, band, joining and labels.
/// @return The plot; the subtitle gives the level and, per name, the area of the last ellipse
///         with that name.
/// @throws std::invalid_argument For no ellipses, a level outside (0, 1), a covariance that is not
///         positive semi-definite, or a non-positive band_sd.
/// @par Example
/// @code
/// const auto p = dm::filter::plot_covariance_ellipses({{"a", {0, 0}, {{{1, 0}, {0, 1}}}}}, {.level = 0.5});
/// std::println("{}", p.subtitle_text()); // 50% ellipses; area a 4.355
/// @endcode
/// @par References
/// - S. Thrun, W. Burgard and D. Fox (2005). Probabilistic Robotics. MIT Press, §3.2.
[[nodiscard]] graphics::RPlot plot_covariance_ellipses(const std::vector<CovarianceEllipse>& ellipses, const CovarianceEllipseOptions& options = {});

/// @brief Kalman gain K = P Hᵀ (H P Hᵀ + R)⁻¹ from a predicted covariance.
/// @param predicted_covariance P_k|k−1 (n × n).
/// @param H Measurement matrix (m × n).
/// @param R Measurement noise covariance (m × m).
/// @return The n × m gain.
/// @throws std::invalid_argument For mismatched shapes or a singular H P Hᵀ + R.
/// @par Example
/// @code
/// std::println("{}", dm::filter::kalman_gain({{5}}, {{1}}, {{3}})[0][0]); // 0.625
/// @endcode
[[nodiscard]] std::vector<std::vector<double>> kalman_gain(const std::vector<std::vector<double>>& predicted_covariance,
                                                           const std::vector<std::vector<double>>& H, const std::vector<std::vector<double>>& R);

/// @brief Draws gain entries and state variances against time: the left panel one line per gain
///        entry K[i][j], the right panel each state variance on a log scale (predicted drawn lighter when given).
/// @param gains Gain at each step (n × m, all the same shape).
/// @param filtered Filtered (posterior) states, same length.
/// @param predicted Optional predicted states, same length.
/// @param state_names Names of the state coordinates; empty uses x0, x1, ….
/// @param title Layout title.
/// @return A 1 × 2 layout; subtitles give the final gain entries and the final variances, and
///         the step after which every gain entry stays within 1% of its final value.
/// @throws std::invalid_argument For no steps, mismatched lengths or shapes, or non-positive variances.
/// @par Example
/// @code
/// const auto l = dm::filter::plot_gain_traces({{{0.5}}, {{0.4}}}, {{{0}, {{1}}}, {{0}, {{0.8}}}});
/// std::println("{}", l.panel(0).subtitle_text()); // final K[0][0] 0.4; within 1% of final from step 2
/// @endcode
/// @par References
/// - R. E. Kalman (1960). A new approach to linear filtering and prediction problems. Journal of Basic Engineering 82, 35–45.
[[nodiscard]] graphics::RLayout plot_gain_traces(const std::vector<std::vector<std::vector<double>>>& gains, const std::vector<KalmanState>& filtered,
                                                 const std::vector<KalmanState>& predicted = {}, const std::vector<std::string>& state_names = {},
                                                 const std::string& title = "Kalman gain and variance");

/// @brief Weighted particles of one coordinate at one step, for plot_particle_filter().
struct ParticleStep {
  std::vector<double> values;   ///< The coordinate of each particle.
  std::vector<double> weights;  ///< Normalized weights (any non-negative weights are normalized).
};

/// @brief Reads the last update's weighted particles (before resampling) of one coordinate.
/// @param filter A particle filter after at least one update().
/// @param coordinate State coordinate.
/// @return The step.
/// @throws std::invalid_argument Before the first update or for a missing coordinate.
/// @par Example
/// @code
/// struct Id : dm::filter::VectorFunction { std::vector<double> evaluate(const std::vector<double>& x) override { return x; } } f, h;
/// dm::filter::ParticleFilter pf(f, h, {{1}}, {{1}}, {0}, {{1}}, 50);
/// pf.predict(); pf.update({0.5});
/// std::println("{}", dm::filter::particle_step(pf).values.size()); // 50
/// @endcode
[[nodiscard]] ParticleStep particle_step(const ParticleFilter& filter, std::size_t coordinate = 0);

/// @brief Options for plot_particle_filter().
struct ParticlePlotOptions {
  std::vector<double> truth;           ///< Optional true value at each step.
  std::size_t max_drawn{100};          ///< Particles drawn per step in the cloud panel (all are used for statistics).
  std::array<double, 2> y_range{std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()};  ///< Optional cloud window; drawn particles are clamped to it.
  std::vector<std::size_t> histogram_steps;  ///< Zero-based steps whose weights are histogrammed; empty picks first, middle and last.
  std::string y_label{"state"};        ///< Name of the coordinate.
  std::string title{"Particle filter"};///< Layout title.
};

/// @brief Draws a particle filter run: the particle cloud of one coordinate at every step with the
///        weighted mean (and the truth), the effective sample size against the particle count,
///        and histograms of the scaled weights N·w at a few steps.
/// @param steps One ParticleStep per time step (same particle count throughout).
/// @param options Truth, thinning, histogram steps and labels.
/// @return A 1 × 3 layout; subtitles give the RMSE of the weighted mean (with truth), the ESS
///         range and the steps where ESS fell below N/10, and the largest weight at the chosen steps.
/// @throws std::invalid_argument For no steps, unequal particle counts, negative or all-zero
///         weights, a wrong-length truth, a decreasing y_range, or an out-of-range histogram step.
/// @par Example
/// @code
/// const auto l = dm::filter::plot_particle_filter({{{0, 1}, {0.5, 0.5}}, {{0, 2}, {0.9, 0.1}}});
/// std::println("{}", l.panel(1).subtitle_text()); // ESS 1.22 to 2 of 2; below N/10 at no step
/// @endcode
/// @par References
/// - N. J. Gordon, D. J. Salmond and A. F. M. Smith (1993). Novel approach to nonlinear/non-Gaussian Bayesian state estimation. IEE Proceedings F 140, 107–113.
/// - A. Doucet and A. M. Johansen (2011). A tutorial on particle filtering and smoothing. In The Oxford Handbook of Nonlinear Filtering, 656–704.
[[nodiscard]] graphics::RLayout plot_particle_filter(const std::vector<ParticleStep>& steps, const ParticlePlotOptions& options = {});

/// @brief One filter's estimates for plot_filter_comparison().
struct FilterRun {
  std::string name;                 ///< Legend name.
  std::vector<KalmanState> states;  ///< One state per step.
};

/// @brief Draws several filters' errors in one state coordinate on the same sequence, and their
///        consistency: the average normalized estimation error squared (NEES) e² / P against its
///        95% range for a consistent filter.
/// @param runs Filters to compare (same length as @p truth).
/// @param truth True value of the coordinate at each step.
/// @param coordinate State coordinate compared.
/// @param title Layout title.
/// @return A 1 × 2 layout: absolute error against step on a log scale, and average NEES per filter
///         with the χ² band; subtitles give each filter's RMSE and how many filters fall inside
///         the band.
/// @throws std::invalid_argument For no runs, mismatched lengths, a missing coordinate or a
///         non-positive variance.
/// @par Example
/// @code
/// const auto l = dm::filter::plot_filter_comparison({{"a", {{{1}, {{1}}}, {{2}, {{1}}}}}}, {1, 3});
/// std::println("{}", l.panel(0).subtitle_text()); // RMSE: a 0.707
/// @endcode
/// @par References
/// - Y. Bar-Shalom, X. R. Li and T. Kirubarajan (2001). Estimation with Applications to Tracking and Navigation. Wiley, §5.4.2 (NEES).
[[nodiscard]] graphics::RLayout plot_filter_comparison(const std::vector<FilterRun>& runs, const std::vector<double>& truth, std::size_t coordinate = 0,
                                                       const std::string& title = "Filter comparison");

}  // namespace datamunge::filter
