/// @file inla_diagnostics.cpp
/// @brief INLA diagnostics wrappers over the C implementation (inla_diagnostics.h): result views,
///        DataFrame assembly and the likelihood trampoline.
#include <datamunge/bayes/inla_diagnostics.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>
#include <datamunge/bayes/inla_diagnostics.hpp>

#include <string>
#include <vector>

namespace datamunge::bayes {
/// @brief Private views of C++ results and the scalar-reference callback bridge.
namespace {

/// @brief Read-only C view of a vector.
datamunge_cvec_f64 cvec(const std::vector<double>& v) noexcept { return datamunge_cvec_f64_of(v.data(), v.size()); }

/// @brief Read-only C view of a row-major DenseMatrix.
datamunge_cmat_f64 cmat(const linalg::DenseMatrix<double>& m) noexcept {
  return {m.data().data(), m.rows(), m.cols(), static_cast<std::ptrdiff_t>(m.cols()), 1};
}

/// @brief A C view of an INLAResult with the per-point views it borrows.
struct ResultView {
  std::vector<datamunge_cvec_f64> means;       ///< One view per conditional mean.
  std::vector<datamunge_cmat_f64> covariances; ///< One view per conditional covariance.
  datamunge_bayes_INLAResultView  view{};      ///< The view.

  /// @brief Views @p fit (borrowed).
  explicit ResultView(const INLAResult& fit) {
    means.reserve(fit.conditional_means.size());
    for (const auto& m : fit.conditional_means) means.push_back(cvec(m));
    covariances.reserve(fit.conditional_covariances.size());
    for (const auto& c : fit.conditional_covariances) covariances.push_back(cmat(c));
    view.latent_mean                  = cvec(fit.latent_mean);
    view.latent_sd                    = cvec(fit.latent_sd);
    view.latent_within_variance       = cvec(fit.latent_within_variance);
    view.latent_between_variance      = cvec(fit.latent_between_variance);
    view.theta_dim                    = fit.theta_dim;
    view.theta_grid                   = cvec(fit.theta_grid);
    view.theta_grid_weights           = cvec(fit.theta_grid_weights);
    view.theta_grid_cell_volumes      = cvec(fit.theta_grid_cell_volumes);
    view.theta_log_posterior          = cvec(fit.theta_log_posterior);
    view.conditional_iterations       = fit.conditional_iterations.data();
    view.conditional_iterations_size  = fit.conditional_iterations.size();
    view.conditional_gradient_inf     = cvec(fit.conditional_gradient_inf);
    view.conditional_means            = means.data();
    view.conditional_means_size       = means.size();
    view.conditional_covariances      = covariances.data();
    view.conditional_covariances_size = covariances.size();
  }
};

/// @brief Fixed theta handed to the likelihood as the caller's vector.
struct Likelihood {
  const INLALikelihoodFn*    fn;    ///< Borrowed callback.
  const std::vector<double>* theta; ///< Borrowed hyperparameters (the C theta equals *theta).
};

/// @brief C likelihood callback over a Likelihood.
datamunge_status likelihood_trampoline(void* self, double y, double eta, const double*, std::size_t,
                                       datamunge_bayes_INLALikelihoodPoint* out) {
  return base::guard([&] {
    const auto* c  = static_cast<const Likelihood*>(self);
    const auto  pt = (*c->fn)(y, eta, *c->theta);
    out->log_density = pt.log_density;
    out->score       = pt.score;
    out->curvature   = pt.curvature;
  });
}

/// @brief Rows of a row-major C array.
std::vector<std::vector<double>> rows(const double* data, std::size_t count, std::size_t width) {
  std::vector<std::vector<double>> m(count);
  for (std::size_t i = 0; i < count; ++i) m[i].assign(data + i * width, data + (i + 1) * width);
  return m;
}

} // namespace

dstruct::DataFrame inla_conditional_table(const INLAConditional& fit) {
  const datamunge_bayes_INLAConditionalView view{cvec(fit.mode), cmat(fit.covariance)};
  std::vector<double> sd(fit.mode.size());
  base::check(datamunge_bayes_inla_conditional_table(&view, sd.data()));
  const auto p = fit.mode.size();
  std::vector<double> index;
  for (std::size_t j = 0; j < p; ++j) index.push_back(j);
  dstruct::DataFrame out;
  out.add_column("component", index);
  out.add_column("mode", fit.mode);
  out.add_column("sd", sd);
  out.add_column("iterations", std::vector<double>(p, fit.iterations));
  out.add_column("gradient_inf", std::vector<double>(p, fit.gradient_inf));
  out.add_column("conditional_log_evidence", std::vector<double>(p, fit.log_marginal_likelihood));
  return out;
}

dstruct::DataFrame inla_latent_summary(const INLAResult& fit) {
  const ResultView    view(fit);
  std::vector<double> total(fit.latent_mean.size());
  base::check(datamunge_bayes_inla_latent_summary(&view.view, total.data()));
  std::vector<double> index;
  for (std::size_t j = 0; j < fit.latent_mean.size(); ++j) index.push_back(j);
  dstruct::DataFrame out;
  out.add_column("component", index);
  out.add_column("mean", fit.latent_mean);
  out.add_column("sd", fit.latent_sd);
  out.add_column("within_variance", fit.latent_within_variance);
  out.add_column("between_variance", fit.latent_between_variance);
  out.add_column("total_variance", total);
  return out;
}

dstruct::DataFrame inla_grid_table(const INLAResult& fit) {
  const ResultView view(fit);
  double*          table = nullptr;
  std::size_t      k = 0, width = 0;
  base::check(datamunge_bayes_inla_grid_table(&view.view, &table, &k, &width));
  struct Release {
    double* p; ///< Owned table.
    ~Release() { datamunge_free(p); }
  } release{table};
  const auto column = [&](std::size_t j) { return std::vector<double>(table + j * k, table + (j + 1) * k); };
  const std::size_t d = fit.theta_dim, p = fit.latent_mean.size();
  dstruct::DataFrame out;
  for (std::size_t j = 0; j < d; ++j) out.add_column("theta_" + std::to_string(j), column(j));
  out.add_column("weight", column(d));
  out.add_column("cell_volume", column(d + 1));
  out.add_column("log_posterior", column(d + 2));
  out.add_column("iterations", column(d + 3));
  out.add_column("gradient_inf", column(d + 4));
  for (std::size_t j = 0; j < p; ++j) out.add_column("mode_" + std::to_string(j), column(d + 5 + j));
  return out;
}

dstruct::DataFrame inla_latent_density(
    const INLAResult&          fit,
    std::size_t                component,
    const std::vector<double>& values) {
  const ResultView    view(fit);
  std::vector<double> density(values.size());
  base::check(
      datamunge_bayes_inla_latent_density(&view.view, component, values.data(), values.size(), density.data()));
  dstruct::DataFrame out;
  out.add_column("value", values);
  out.add_column("density", density);
  return out;
}

double inla_latent_quantile(const INLAResult& fit, std::size_t component, double probability) {
  const ResultView view(fit);
  double           q = 0;
  base::check(datamunge_bayes_inla_latent_quantile(&view.view, component, probability, &q));
  return q;
}

GridPosterior inla_scalar_reference(
    const std::vector<double>& y,
    const INLALikelihoodFn&    likelihood,
    double                     precision,
    const std::vector<double>& theta,
    double                     lower,
    double                     upper,
    std::size_t                points) {
  Likelihood                           call{&likelihood, &theta};
  const datamunge_bayes_INLALikelihood L{&call, likelihood ? &likelihood_trampoline : nullptr};
  datamunge_bayes_GridPosterior        r{};
  struct Release {
    datamunge_bayes_GridPosterior* p; ///< Owned posterior.
    ~Release() { datamunge_bayes_GridPosterior_free(p); }
  } release{&r};
  base::check(datamunge_bayes_inla_scalar_reference(y.data(), y.size(), &L, precision, theta.data(), theta.size(),
                                                    lower, upper, points, &r));
  const std::size_t d = r.dim, n = r.points;
  GridPosterior     out;
  out.log_evidence = r.log_evidence;
  out.mean.assign(r.mean, r.mean + d);
  out.sd.assign(r.sd, r.sd + d);
  out.covariance       = rows(r.covariance, d, d);
  out.marginal_grid    = rows(r.marginal_grid, d, n);
  out.marginal_density = rows(r.marginal_density, d, n);
  if (r.joint_density) out.joint_density = rows(r.joint_density, n, n);
  out.edge_mass = r.edge_mass;
  return out;
}
} // namespace datamunge::bayes
