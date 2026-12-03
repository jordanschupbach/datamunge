/// @file multinomial_logistic.cpp
/// @brief C++ wrappers over the C multinomial logistic regression (datamunge/stats/multinomial_logistic.h).
#include <datamunge/stats/multinomial_logistic.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/multinomial_logistic.h>

namespace datamunge::stats {

namespace {

/// @brief Read-only C view of a dense matrix.
datamunge_cmat_f64 view(const linalg::DenseMatrix<double>& m) {
    return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

/// @brief Converts C++ options (the weights stay borrowed).
datamunge_stats_MultinomialLogisticOptions to_c(const MultinomialLogisticOptions& options) {
    datamunge_stats_MultinomialLogisticOptions o{};
    o.has_baseline = options.baseline.has_value() ? 1 : 0;
    o.baseline = options.baseline.value_or(0);
    o.weights = options.weights.data();
    o.weights_size = options.weights.size();
    o.max_iterations = options.max_iterations;
    o.tolerance = options.tolerance;
    return o;
}

/// @brief Runs a C fit and converts (and releases) its result.
template <class F> MultinomialLogisticResult run(F&& call) {
    datamunge_stats_MultinomialLogisticResult c{};
    base::check(call(&c));
    const base::Handle<datamunge_stats_MultinomialLogisticResult, datamunge_stats_MultinomialLogisticResult_clear>
        guard(&c);
    const auto k = c.class_count, p = c.p, d = (k - 1) * p;
    MultinomialLogisticResult result{std::vector<std::int64_t>(c.classes, c.classes + k),
                                     c.baseline,
                                     linalg::DenseMatrix<double>(k - 1, p, std::vector<double>(c.coefficients, c.coefficients + d)),
                                     {},
                                     linalg::DenseMatrix<double>(c.n, k, std::vector<double>(c.fitted_probabilities,
                                                                                              c.fitted_probabilities + c.n * k)),
                                     c.log_likelihood,
                                     c.iterations,
                                     static_cast<MultinomialLogisticStatus>(c.status)};
    if (c.covariance)
        result.covariance = linalg::DenseMatrix<double>(d, d, std::vector<double>(c.covariance, c.covariance + d * d));
    return result;
}

} // namespace

linalg::DenseMatrix<double> MultinomialLogisticResult::predict(const linalg::DenseMatrix<double>& design) const {
    linalg::DenseMatrix<double> result(design.rows(), classes.size());
    base::check(datamunge_stats_multinomial_logistic_predict(classes.data(), classes.size(), baseline,
                                                             view(coefficients), view(design),
                                                             result.data().data()));
    return result;
}

MultinomialLogisticResult multinomial_logistic(const linalg::DenseMatrix<double>& design,
    const std::vector<std::int64_t>& labels, const MultinomialLogisticOptions& options) {
    const auto o = to_c(options);
    return run([&](datamunge_stats_MultinomialLogisticResult* out) {
        return datamunge_stats_multinomial_logistic_labels(view(design), labels.data(), labels.size(), &o, out);
    });
}

MultinomialLogisticResult multinomial_logistic(const linalg::DenseMatrix<double>& design,
    const linalg::DenseMatrix<double>& counts, const MultinomialLogisticOptions& options) {
    const auto o = to_c(options);
    return run([&](datamunge_stats_MultinomialLogisticResult* out) {
        return datamunge_stats_multinomial_logistic_counts(view(design), view(counts), &o, out);
    });
}

} // namespace datamunge::stats
