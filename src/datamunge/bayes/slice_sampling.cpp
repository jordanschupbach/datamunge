/// @file slice_sampling.cpp
/// @brief C++ API over the C implementation (datamunge/bayes/slice_sampling.h).
#include <datamunge/bayes/slice_sampling.h>
#include <datamunge/bayes/slice_sampling.hpp>

#include <datamunge/base/bridge.hpp>

#include <utility>

namespace datamunge::bayes {

namespace {

/// @brief Scalar trampoline over a std::function log density.
datamunge_status scalar_log(void* context, double x, double* out) {
  return base::guard([&] { *out = (*static_cast<const std::function<double(double)>*>(context))(x); });
}

/// @brief Vector trampoline over a std::function log likelihood.
datamunge_status vector_log(void* context, const double* x, std::size_t n, double* out) {
  return base::guard([&] {
    const std::vector<double> point(x, x + n);
    *out = (*static_cast<const std::function<double(const std::vector<double>&)>*>(context))(point);
  });
}

} // namespace

double univariate_slice_step(const std::function<double(double)>& log_density, double current,
                             random::RandomGenerator& rng, SliceOptions options) {
  const datamunge_bayes_SliceOptions o{options.width, options.max_intervals, options.max_proposals};
  double out = 0;
  datamunge_status status;
  {
    random::RandomSource source(rng);
    status = datamunge_bayes_univariate_slice_step(log_density ? &scalar_log : nullptr,
                                                   const_cast<std::function<double(double)>*>(&log_density),
                                                   current, source.get(), &o, &out);
  }
  base::check(status);
  return out;
}

EllipticalSliceSampler::EllipticalSliceSampler(std::vector<double> prior_mean,
                                               const linalg::DenseMatrix<double>& prior_covariance)
    : prior_mean_(std::move(prior_mean)) {
  datamunge_bayes_EllipticalSliceSampler c{};
  base::check(datamunge_bayes_EllipticalSliceSampler_init(
      prior_mean_.data(), prior_mean_.size(),
      datamunge_cmat_f64_of(prior_covariance.data().data(), prior_covariance.rows(), prior_covariance.cols()), &c));
  const auto n = c.n;
  prior_factor_ = linalg::DenseMatrix<double>(n, n);
  std::copy(c.prior_factor, c.prior_factor + n * n, prior_factor_.data().begin());
  datamunge_bayes_EllipticalSliceSampler_clear(&c);
}

std::vector<double> EllipticalSliceSampler::step(
    const std::function<double(const std::vector<double>&)>& log_likelihood,
    const std::vector<double>& current, random::RandomGenerator& rng, std::size_t max_proposals) const {
  const datamunge_bayes_EllipticalSliceSampler view{const_cast<double*>(prior_mean_.data()),
                                                    const_cast<double*>(prior_factor_.data().data()),
                                                    prior_mean_.size()};
  std::vector<double> out(current.size());
  datamunge_status status;
  {
    random::RandomSource source(rng);
    status = datamunge_bayes_EllipticalSliceSampler_step(
        &view, log_likelihood ? &vector_log : nullptr,
        const_cast<std::function<double(const std::vector<double>&)>*>(&log_likelihood), current.data(),
        current.size(), source.get(), max_proposals, out.data());
  }
  base::check(status);
  return out;
}

} // namespace datamunge::bayes
