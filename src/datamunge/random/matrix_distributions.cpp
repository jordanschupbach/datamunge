/// @file matrix_distributions.cpp
/// @brief Wishart and inverse-Wishart functions as wrappers over random/matrix_distributions.h.
#include <datamunge/random/matrix_distributions.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/random/matrix_distributions.h>

namespace datamunge::random {
namespace {

datamunge_cmat_f64 view_of(const linalg::DenseMatrix<double>& m) {
  return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

template <typename F>
linalg::DenseMatrix<double> sample(RandomGenerator& rng, const linalg::DenseMatrix<double>& scale, F&& call) {
  linalg::DenseMatrix<double> result(scale.rows(), scale.rows());
  datamunge_status status;
  {
    RandomSource source(rng);
    status = call(source.get(), datamunge_mat_f64_of(result.data().data(), result.rows(), result.cols()));
  }
  base::check(status);
  return result;
}

} // namespace

double wishart_log_pdf(const linalg::DenseMatrix<double>& value, double df,
                       const linalg::DenseMatrix<double>& scale) {
  double out = 0;
  base::check(datamunge_random_wishart_log_pdf(view_of(value), df, view_of(scale), &out));
  return out;
}

double inverse_wishart_log_pdf(const linalg::DenseMatrix<double>& value, double df,
                               const linalg::DenseMatrix<double>& scale) {
  double out = 0;
  base::check(datamunge_random_inverse_wishart_log_pdf(view_of(value), df, view_of(scale), &out));
  return out;
}

linalg::DenseMatrix<double> wishart_sample(RandomGenerator& rng, double df,
                                           const linalg::DenseMatrix<double>& scale) {
  return sample(rng, scale, [&](datamunge_random_Source* source, datamunge_mat_f64 out) {
    return datamunge_random_wishart_sample(source, df, view_of(scale), out);
  });
}

linalg::DenseMatrix<double> inverse_wishart_sample(RandomGenerator& rng, double df,
                                                   const linalg::DenseMatrix<double>& scale) {
  return sample(rng, scale, [&](datamunge_random_Source* source, datamunge_mat_f64 out) {
    return datamunge_random_inverse_wishart_sample(source, df, view_of(scale), out);
  });
}

} // namespace datamunge::random
