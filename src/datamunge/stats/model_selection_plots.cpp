/// @file model_selection_plots.cpp
/// @brief Model selection and resampling figures: wrappers over model_selection_plots.h (the
///        nested-CV layout is assembled here from the two C panels).

#include <datamunge/stats/model_selection_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/model_selection_plots.h>

#include "../plot/detail/builder.hpp"

#include <algorithm>
#include <utility>

namespace datamunge::stats {

using graphics::RPlot;

namespace {

datamunge_cvec_f64 cv(const std::vector<double>& v) noexcept { return datamunge_cvec_f64_of(v.data(), v.size()); }

std::vector<datamunge_cvec_f64> rows_of(const std::vector<std::vector<double>>& v) {
  std::vector<datamunge_cvec_f64> out;
  out.reserve(v.size());
  for (const auto& r : v) out.push_back(cv(r));
  return out;
}

std::vector<double> copy(const double* p, std::size_t n) { return n ? std::vector<double>(p, p + n) : std::vector<double>{}; }

template <class F>
RPlot build_plot(F&& draw) {
  auto p = RPlot::create();
  graphics::detail::Builder b(p);
  base::check(draw(b.c()));
  return p;
}


datamunge_status call_fit(void* user, const std::size_t* train, std::size_t ntr, const std::size_t* test, std::size_t nte,
                          double out[2]) {
  return base::guard([&] {
    const auto& f = *static_cast<const FitScore*>(user);
    const auto s = f(std::vector<std::size_t>(train, train + ntr), std::vector<std::size_t>(test, test + nte));
    out[0] = s[0], out[1] = s[1];
  });
}

datamunge_status call_param_fit(void* user, double param, const std::size_t* train, std::size_t ntr, const std::size_t* test,
                                std::size_t nte, double out[2]) {
  return base::guard([&] {
    const auto& f = *static_cast<const ParamFitScore*>(user);
    const auto s = f(param, std::vector<std::size_t>(train, train + ntr), std::vector<std::size_t>(test, test + nte));
    out[0] = s[0], out[1] = s[1];
  });
}

using Statistic = std::function<double(const std::vector<double>&)>;

datamunge_status call_statistic(void* user, const double* x, std::size_t n, double* out) {
  return base::guard([&] { *out = (*static_cast<const Statistic*>(user))(std::vector<double>(x, x + n)); });
}

} // namespace

std::vector<std::vector<std::size_t>> kfold_indices(std::size_t n, std::size_t k, std::uint64_t seed) {
  std::vector<std::size_t> idx(n), off(std::min(k, n) + 1);
  base::check(datamunge_stats_kfold_indices(n, k, seed, idx.data(), off.data()));
  std::vector<std::vector<std::size_t>> folds(k);
  for (std::size_t f = 0; f < k; ++f)
    folds[f].assign(idx.begin() + static_cast<std::ptrdiff_t>(off[f]), idx.begin() + static_cast<std::ptrdiff_t>(off[f + 1]));
  return folds;
}

LearningCurve learning_curve(std::size_t n, const FitScore& fit_score, std::vector<double> fractions, std::size_t folds,
                             std::uint64_t seed) {
  datamunge_stats_LearningCurve c{};
  base::check(datamunge_stats_learning_curve(n, &call_fit, const_cast<FitScore*>(&fit_score), fractions.data(),
                                             fractions.size(), folds, seed, &c));
  try {
    LearningCurve lc;
    lc.sizes = copy(c.sizes, c.count);
    for (std::size_t s = 0; s < c.count; ++s) {
      lc.train.push_back(copy(c.train + s * c.folds, c.folds));
      lc.valid.push_back(copy(c.valid + s * c.folds, c.folds));
    }
    lc.train_mean = copy(c.train_mean, c.count), lc.train_sd = copy(c.train_sd, c.count);
    lc.valid_mean = copy(c.valid_mean, c.count), lc.valid_sd = copy(c.valid_sd, c.count);
    datamunge_stats_LearningCurve_free(&c);
    return lc;
  } catch (...) {
    datamunge_stats_LearningCurve_free(&c);
    throw;
  }
}

RPlot plot_learning_curve(const LearningCurve& curve, const std::string& score_name) {
  const datamunge_stats_LearningCurveView v{cv(curve.sizes), cv(curve.train_mean), cv(curve.train_sd), cv(curve.valid_mean),
                                            cv(curve.valid_sd)};
  return build_plot([&](datamunge_plot_PlotBuilder* b) { return datamunge_stats_plot_learning_curve(b, &v, base::text(score_name)); });
}

ValidationCurve validation_curve(std::size_t n, const std::vector<double>& params, const ParamFitScore& fit_score,
                                 const ValidationCurveOptions& options) {
  const datamunge_stats_ValidationCurveOptions o{options.folds, options.seed, options.lower_is_better,
                                                 options.larger_is_simpler};
  datamunge_stats_ValidationCurve c{};
  base::check(datamunge_stats_validation_curve(n, params.data(), params.size(), &call_param_fit,
                                               const_cast<ParamFitScore*>(&fit_score), &o, &c));
  try {
    ValidationCurve vc;
    vc.params = copy(c.params, c.count);
    vc.train_mean = copy(c.train_mean, c.count), vc.train_sd = copy(c.train_sd, c.count);
    vc.valid_mean = copy(c.valid_mean, c.count), vc.valid_se = copy(c.valid_se, c.count);
    vc.best = c.best, vc.one_se = c.one_se;
    datamunge_stats_ValidationCurve_free(&c);
    return vc;
  } catch (...) {
    datamunge_stats_ValidationCurve_free(&c);
    throw;
  }
}

RPlot plot_validation_curve(const ValidationCurve& curve, const std::string& param_name, bool log_x) {
  const datamunge_stats_ValidationCurveView v{cv(curve.params), cv(curve.train_mean), cv(curve.valid_mean), cv(curve.valid_se),
                                              curve.best, curve.one_se};
  return build_plot([&](datamunge_plot_PlotBuilder* b) {
    return datamunge_stats_plot_validation_curve(b, &v, base::text(param_name), log_x);
  });
}

RPlot plot_fold_scores(const std::vector<std::vector<double>>& scores, const std::vector<std::string>& names,
                       const std::string& score_name) {
  const auto rows = rows_of(scores);
  const graphics::detail::TextArray nm(names);
  return build_plot([&](datamunge_plot_PlotBuilder* b) {
    return datamunge_stats_plot_fold_scores(b, rows.data(), rows.size(), nm.data(), nm.size(), base::text(score_name));
  });
}

RPlot plot_hyperparameter_grid(const std::vector<double>& x_values, const std::vector<double>& y_values,
                               const std::vector<std::vector<double>>& scores, const std::string& x_name,
                               const std::string& y_name, bool lower_is_better) {
  const auto rows = rows_of(scores);
  return build_plot([&](datamunge_plot_PlotBuilder* b) {
    return datamunge_stats_plot_hyperparameter_grid(b, x_values.data(), x_values.size(), y_values.data(), y_values.size(),
                                                    rows.data(), rows.size(), base::text(x_name), base::text(y_name),
                                                    lower_is_better);
  });
}

RPlot plot_search_history(const std::vector<double>& scores, bool lower_is_better) {
  return build_plot([&](datamunge_plot_PlotBuilder* b) {
    return datamunge_stats_plot_search_history(b, scores.data(), scores.size(), lower_is_better);
  });
}

RPlot plot_trials_parallel(const std::vector<std::vector<double>>& params, const std::vector<std::string>& names,
                           const std::vector<double>& scores) {
  const auto rows = rows_of(params);
  const graphics::detail::TextArray nm(names);
  return build_plot([&](datamunge_plot_PlotBuilder* b) {
    return datamunge_stats_plot_trials_parallel(b, rows.data(), rows.size(), nm.data(), nm.size(), scores.data(),
                                                scores.size());
  });
}

NestedCv nested_cross_validation(std::size_t n, const std::vector<double>& params, const ParamFitScore& fit_score,
                                 std::size_t outer, std::size_t inner, bool lower_is_better, std::uint64_t seed) {
  datamunge_stats_NestedCv c{};
  base::check(datamunge_stats_nested_cross_validation(n, params.data(), params.size(), &call_param_fit,
                                                      const_cast<ParamFitScore*>(&fit_score), outer, inner,
                                                      lower_is_better, seed, &c));
  try {
    NestedCv r;
    r.outer_score = copy(c.outer_score, c.outer);
    r.selected = copy(c.selected, c.outer);
    for (std::size_t o = 0; o < c.outer; ++o) r.inner_mean.push_back(copy(c.inner_mean + o * c.count, c.count));
    r.params = copy(c.params, c.count);
    datamunge_stats_NestedCv_free(&c);
    return r;
  } catch (...) {
    datamunge_stats_NestedCv_free(&c);
    throw;
  }
}

graphics::RLayout plot_nested_cv(const NestedCv& result, const std::string& param_name, bool log_x) {
  const auto inner = rows_of(result.inner_mean);
  const datamunge_stats_NestedCvView v{cv(result.outer_score), cv(result.selected), inner.data(), inner.size(),
                                       cv(result.params)};
  auto left = RPlot::create(), right = RPlot::create();
  {
    graphics::detail::Builder lb(left), rb(right);
    base::check(datamunge_stats_plot_nested_cv(lb.c(), rb.c(), &v, base::text(param_name), log_x));
  }
  auto fig = graphics::RLayout::create(1, 2);
  fig.size(1150, 460).add(left).add(right).fit_panels();
  return fig;
}

ModelComparison corrected_comparison(const std::vector<double>& a, const std::vector<double>& b, double test_train_ratio,
                                     double level) {
  datamunge_stats_ModelComparison c{};
  base::check(datamunge_stats_corrected_comparison(a.data(), a.size(), b.data(), b.size(), test_train_ratio, level, &c));
  ModelComparison r;
  r.mean_difference = c.mean_difference, r.standard_error = c.standard_error;
  r.lower = c.lower, r.upper = c.upper, r.p_value = c.p_value;
  return r;
}

RPlot plot_model_comparison(const std::vector<std::vector<double>>& scores, const std::vector<std::string>& names,
                            std::size_t reference, double test_train_ratio) {
  const auto rows = rows_of(scores);
  const graphics::detail::TextArray nm(names);
  return build_plot([&](datamunge_plot_PlotBuilder* b) {
    return datamunge_stats_plot_model_comparison(b, rows.data(), rows.size(), nm.data(), nm.size(), reference,
                                                 test_train_ratio);
  });
}

RPlot plot_bootstrap(const BootstrapResult& result, const StudentizedBootstrapResult* studentized,
                     const std::string& statistic_name) {
  datamunge_stats_BootstrapPlotView v{};
  v.replicates = result.replicates.data(), v.n_replicates = result.replicates.size();
  v.estimate = result.estimate, v.bias = result.bias, v.standard_error = result.standard_error;
  v.confidence_level = result.confidence_level;
  const auto put = [](double (&d)[2], const std::pair<double, double>& p) { d[0] = p.first, d[1] = p.second; };
  put(v.percentile, result.percentile_interval);
  put(v.basic, result.basic_interval);
  put(v.normal, result.normal_interval);
  put(v.bca, result.bca_interval);
  v.has_studentized = studentized != nullptr;
  if (studentized) put(v.studentized, studentized->interval);
  return build_plot([&](datamunge_plot_PlotBuilder* b) { return datamunge_stats_plot_bootstrap(b, &v, base::text(statistic_name)); });
}

RPlot plot_permutation_null(const PermutationTestResult& result, Alternative alternative, const std::string& statistic_name) {
  return build_plot([&](datamunge_plot_PlotBuilder* b) {
    return datamunge_stats_plot_permutation_null(b, result.null_distribution.data(), result.null_distribution.size(),
                                                 result.observed, result.null_mean, result.p_value,
                                                 static_cast<datamunge_stats_Alternative>(alternative),
                                                 base::text(statistic_name));
  });
}

JackAfterBoot jackknife_after_bootstrap(const std::vector<double>& data,
                                        const std::function<double(const std::vector<double>&)>& statistic,
                                        std::size_t resamples, std::uint64_t seed, std::vector<double> probabilities) {
  datamunge_stats_JackAfterBoot c{};
  base::check(datamunge_stats_jackknife_after_bootstrap(data.data(), data.size(), &call_statistic,
                                                        const_cast<Statistic*>(&statistic), resamples, seed,
                                                        probabilities.data(), probabilities.size(), &c));
  try {
    JackAfterBoot r;
    r.probabilities = copy(c.probabilities, c.count);
    r.influence = copy(c.influence, c.n);
    for (std::size_t q = 0; q < c.count; ++q) r.quantiles.push_back(copy(c.quantiles + q * c.n, c.n));
    r.overall = copy(c.overall, c.count);
    datamunge_stats_JackAfterBoot_free(&c);
    return r;
  } catch (...) {
    datamunge_stats_JackAfterBoot_free(&c);
    throw;
  }
}

RPlot plot_jackknife_after_bootstrap(const JackAfterBoot& result) {
  const auto q = rows_of(result.quantiles);
  const datamunge_stats_JackAfterBootView v{cv(result.probabilities), cv(result.influence), q.data(), q.size(),
                                            cv(result.overall)};
  return build_plot([&](datamunge_plot_PlotBuilder* b) { return datamunge_stats_plot_jackknife_after_bootstrap(b, &v); });
}

RPlot plot_stability_path(const StabilitySelectionResult& result, const std::vector<std::string>& names, double threshold,
                          bool log_x) {
  const graphics::detail::TextArray nm(names);
  const auto& f = result.frequencies;
  return build_plot([&](datamunge_plot_PlotBuilder* b) {
    return datamunge_stats_plot_stability_path(b, datamunge_cmat_f64_of(f.data().data(), f.rows(), f.cols()),
                                               result.levels.data(), result.levels.size(), result.maximum_frequency.data(),
                                               result.maximum_frequency.size(), nm.data(), nm.size(), threshold, log_x);
  });
}

BiasVariance bias_variance(const std::vector<double>& truth,
                           const std::vector<std::vector<std::vector<double>>>& predictions, double noise_variance) {
  std::vector<datamunge_cvec_f64> flat;
  std::vector<std::size_t> counts;
  counts.reserve(predictions.size());
  for (const auto& reps : predictions) {
    counts.push_back(reps.size());
    for (const auto& r : reps) flat.push_back(cv(r));
  }
  datamunge_stats_BiasVariance c{};
  base::check(datamunge_stats_bias_variance(truth.data(), truth.size(), flat.data(), counts.data(), counts.size(),
                                            noise_variance, &c));
  try {
    BiasVariance r;
    r.bias2 = copy(c.bias2, c.count), r.variance = copy(c.variance, c.count), r.error = copy(c.error, c.count);
    r.noise = c.noise;
    datamunge_stats_BiasVariance_free(&c);
    return r;
  } catch (...) {
    datamunge_stats_BiasVariance_free(&c);
    throw;
  }
}

RPlot plot_bias_variance(const std::vector<double>& complexity, const BiasVariance& result, const std::string& complexity_name) {
  return build_plot([&](datamunge_plot_PlotBuilder* b) {
    return datamunge_stats_plot_bias_variance(b, complexity.data(), complexity.size(), cv(result.bias2), cv(result.variance),
                                              cv(result.error), result.noise, base::text(complexity_name));
  });
}

} // namespace datamunge::stats
