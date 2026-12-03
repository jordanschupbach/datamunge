/// @file inla.cpp
/// @brief INLA wrappers over the C implementation (inla.h): callback trampolines and result
///        conversion.
#include <datamunge/bayes/inla.h>

#include <algorithm>
#include <datamunge/base/bridge.hpp>
#include <datamunge/bayes/inla.hpp>

namespace datamunge::bayes {

/// @brief Trampolines from the C callbacks to the C++ std::function callbacks.
namespace {

/// @brief Owned DenseMatrix type.
using linalg::DenseMatrix;

/// @brief The C controls matching @p o.
/// @param o C++ controls.
/// @return The same controls as a C struct.
datamunge_bayes_INLAOptions to_c(const INLAOptions& o) noexcept {
  datamunge_bayes_INLAOptions c;
  c.strategy              = static_cast<int>(o.strategy);
  c.newton_max_iterations = o.newton_max_iterations;
  c.newton_tolerance      = o.newton_tolerance;
  c.grid_points_per_dim   = o.grid_points_per_dim;
  c.grid_span             = o.grid_span;
  c.mode_population_size  = o.mode_population_size;
  c.mode_max_generations  = o.mode_max_generations;
  c.seed                  = o.seed;
  return c;
}

/// @brief Read-only C view of a row-major DenseMatrix.
/// @param m The matrix.
/// @return The view.
datamunge_cmat_f64 cview(const DenseMatrix<double>& m) noexcept {
  return {m.data().data(), m.rows(), m.cols(), static_cast<std::ptrdiff_t>(m.cols()), 1};
}

/// @brief A callback with a reused theta vector handed to it as `const std::vector<double>&`.
/// @tparam F The std::function type.
template <class F>
struct Callback {
  const F*            fn;    ///< Borrowed C++ callback.
  std::vector<double> theta; ///< Copy of the current hyperparameters.
  /// @brief The C theta as a C++ vector (reusing its storage).
  /// @param t Hyperparameters.  @param n Their count.
  /// @return The vector.
  const std::vector<double>& vec(const double* t, std::size_t n) {
    theta.assign(t, t + n);
    return theta;
  }
};

/// @brief C likelihood callback over a Callback<INLALikelihoodFn>.
datamunge_status likelihood_trampoline(void* self, double y, double eta, const double* theta, std::size_t n,
                                       datamunge_bayes_INLALikelihoodPoint* out) {
  return base::guard([&] {
    auto*      c  = static_cast<Callback<INLALikelihoodFn>*>(self);
    const auto pt = (*c->fn)(y, eta, c->vec(theta, n));
    out->log_density = pt.log_density;
    out->score       = pt.score;
    out->curvature   = pt.curvature;
  });
}

/// @brief C precision callback over a Callback<INLAPrecisionFn>: every failure (including an
///        exception) only marks the point unusable, as the C++ implementation did.
datamunge_status precision_trampoline(void* self, const double* theta, std::size_t n, double* q,
                                      std::size_t p) noexcept {
  try {
    auto*                     c = static_cast<Callback<INLAPrecisionFn>*>(self);
    const DenseMatrix<double> Q = (*c->fn)(c->vec(theta, n));
    if (Q.rows() != Q.cols() || Q.rows() != p)
      return DATAMUNGE_INVALID_ARGUMENT;
    std::copy(Q.data().begin(), Q.data().end(), q);
    return DATAMUNGE_OK;
  } catch (...) {
    return DATAMUNGE_RUNTIME_ERROR;
  }
}

/// @brief C log-prior callback over a Callback<INLALogPriorFn>.
datamunge_status log_prior_trampoline(void* self, const double* theta, std::size_t n, double* value) {
  return base::guard([&] {
    auto* c = static_cast<Callback<INLALogPriorFn>*>(self);
    *value  = (*c->fn)(c->vec(theta, n));
  });
}

/// @brief Sigma callback of a Gaussian likelihood, with the caller's theta vector.
struct SigmaCall {
  const std::function<double(const std::vector<double>&)>* fn;    ///< Borrowed sigma callback.
  const std::vector<double>*                                theta; ///< Borrowed theta.
};

/// @brief C sigma callback over a SigmaCall (the C theta equals *theta).
datamunge_status sigma_trampoline(void* self, const double*, std::size_t, double* value) {
  return base::guard([&] {
    const auto* c = static_cast<const SigmaCall*>(self);
    *value        = (*c->fn)(*c->theta);
  });
}

/// @brief Frees a C result on scope exit.
struct ResultGuard {
  datamunge_bayes_INLAResult* r; ///< Borrowed result.
  ~ResultGuard() { datamunge_bayes_INLAResult_free(r); }
};

/// @brief C likelihood point as a C++ point.
/// @param pt The C point.
/// @return The same values.
INLALikelihoodPoint to_cpp(const datamunge_bayes_INLALikelihoodPoint& pt) noexcept {
  INLALikelihoodPoint out;
  out.log_density = pt.log_density;
  out.score       = pt.score;
  out.curvature   = pt.curvature;
  return out;
}

} // namespace

INLA::INLA(INLAOptions options) : options_(options) {
  const auto c = to_c(options_);
  base::check(datamunge_bayes_INLAOptions_validate(&c));
}

INLAResult INLA::fit(
    const DenseMatrix<double>& design,
    const std::vector<double>& y,
    const INLALikelihoodFn&    likelihood,
    const INLAPrecisionFn&     precision,
    const INLALogPriorFn&      log_prior,
    const std::vector<double>& theta_lower,
    const std::vector<double>& theta_upper,
    const std::vector<double>& theta_init) const {
  const auto                        options = to_c(options_);
  Callback<INLALikelihoodFn>        lc{&likelihood, {}};
  Callback<INLAPrecisionFn>         pc{&precision, {}};
  Callback<INLALogPriorFn>          gc{&log_prior, {}};
  const datamunge_bayes_INLALikelihood L{&lc, likelihood ? &likelihood_trampoline : nullptr};
  const datamunge_bayes_INLAPrecision  P{&pc, precision ? &precision_trampoline : nullptr};
  const datamunge_bayes_INLAScalar     G{&gc, log_prior ? &log_prior_trampoline : nullptr};
  datamunge_bayes_INLAResult           r{};
  base::check(datamunge_bayes_INLA_fit(&options, cview(design), y.data(), y.size(), &L, &P, &G,
                                       theta_lower.data(), theta_lower.size(), theta_upper.data(),
                                       theta_upper.size(), theta_init.data(), theta_init.size(), &r));
  const ResultGuard free_r{&r};
  const std::size_t p = r.latent_dim, d = r.theta_dim, K = r.grid_size;

  INLAResult out;
  out.latent_mean.assign(r.latent_mean, r.latent_mean + p);
  out.latent_sd.assign(r.latent_sd, r.latent_sd + p);
  out.theta_mean.assign(r.theta_mean, r.theta_mean + d);
  out.theta_sd.assign(r.theta_sd, r.theta_sd + d);
  out.log_marginal_likelihood = r.log_marginal_likelihood;
  out.theta_dim               = d;
  out.theta_grid.assign(r.theta_grid, r.theta_grid + K * d);
  out.theta_grid_weights.assign(r.theta_grid_weights, r.theta_grid_weights + K);
  out.theta_mode.assign(r.theta_mode, r.theta_mode + d);
  out.log_posterior_at_mode = r.log_posterior_at_mode;
  out.theta_log_posterior.assign(r.theta_log_posterior, r.theta_log_posterior + K);
  out.conditional_means.reserve(K);
  out.conditional_covariances.reserve(K);
  for (std::size_t k = 0; k < K; ++k) {
    out.conditional_means.emplace_back(r.conditional_means + k * p, r.conditional_means + (k + 1) * p);
    out.conditional_covariances.emplace_back(
        p, p,
        std::vector<double>(r.conditional_covariances + k * p * p,
                            r.conditional_covariances + (k + 1) * p * p));
  }
  out.conditional_iterations.assign(r.conditional_iterations, r.conditional_iterations + K);
  out.conditional_gradient_inf.assign(r.conditional_gradient_inf, r.conditional_gradient_inf + K);
  out.latent_covariance =
      DenseMatrix<double>(p, p, std::vector<double>(r.latent_covariance, r.latent_covariance + p * p));
  out.latent_within_variance.assign(r.latent_within_variance, r.latent_within_variance + p);
  out.latent_between_variance.assign(r.latent_between_variance, r.latent_between_variance + p);
  out.grid_cell_volume = r.grid_cell_volume;
  out.theta_grid_cell_volumes.assign(r.theta_grid_cell_volumes, r.theta_grid_cell_volumes + K);
  out.grid_covariance_fallback = r.grid_covariance_fallback != 0;
  out.grid_edge_mass           = r.grid_edge_mass;
  out.grid_requested_points    = r.grid_requested_points;
  out.grid_skipped_points      = r.grid_skipped_points;
  return out;
}

INLAConditional INLA::conditional(
    const DenseMatrix<double>& design,
    const std::vector<double>& y,
    const INLALikelihoodFn&    likelihood,
    const DenseMatrix<double>& precision,
    const std::vector<double>& theta) const {
  const auto                           options = to_c(options_);
  Callback<INLALikelihoodFn>           lc{&likelihood, {}};
  const datamunge_bayes_INLALikelihood L{&lc, likelihood ? &likelihood_trampoline : nullptr};
  datamunge_bayes_INLAConditional      c{};
  base::check(datamunge_bayes_INLA_conditional(&options, cview(design), y.data(), y.size(), &L,
                                               cview(precision), theta.data(), theta.size(), &c));
  struct Free {
    datamunge_bayes_INLAConditional* c;
    ~Free() { datamunge_bayes_INLAConditional_free(c); }
  } const free_c{&c};
  const std::size_t p = c.latent_dim;
  return {
      std::vector<double>(c.mode, c.mode + p),
      DenseMatrix<double>(p, p, std::vector<double>(c.covariance, c.covariance + p * p)),
      c.log_marginal_likelihood,
      c.iterations,
      c.gradient_inf};
}

INLALikelihoodFn inla_gaussian_likelihood(
    std::function<double(const std::vector<double>&)> sigma_of_theta) {
  {
    const datamunge_bayes_INLAScalar probe{nullptr, sigma_of_theta ? &sigma_trampoline : nullptr};
    datamunge_bayes_INLALikelihood   table{};
    base::check(datamunge_bayes_inla_gaussian_likelihood(&probe, &table));
  }
  return [sigma_of_theta](double y, double eta, const std::vector<double>& theta) {
    SigmaCall                        call{&sigma_of_theta, &theta};
    datamunge_bayes_INLAScalar       sigma{&call, &sigma_trampoline};
    datamunge_bayes_INLALikelihoodPoint pt{};
    base::check(datamunge_bayes_inla_gaussian_likelihood_evaluate(&sigma, y, eta, theta.data(),
                                                                  theta.size(), &pt));
    return to_cpp(pt);
  };
}

INLALikelihoodFn inla_binomial_logit_likelihood() {
  return [](double y, double eta, const std::vector<double>& theta) {
    datamunge_bayes_INLALikelihoodPoint pt{};
    base::check(datamunge_bayes_inla_binomial_logit_likelihood_evaluate(nullptr, y, eta, theta.data(),
                                                                        theta.size(), &pt));
    return to_cpp(pt);
  };
}

INLALikelihoodFn inla_poisson_log_likelihood() {
  return [](double y, double eta, const std::vector<double>& theta) {
    datamunge_bayes_INLALikelihoodPoint pt{};
    base::check(datamunge_bayes_inla_poisson_log_likelihood_evaluate(nullptr, y, eta, theta.data(),
                                                                     theta.size(), &pt));
    return to_cpp(pt);
  };
}

} // namespace datamunge::bayes
