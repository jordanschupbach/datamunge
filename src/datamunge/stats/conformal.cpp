/// @file conformal.cpp
/// @brief Split conformal wrappers over the C implementation (conformal.h).

#include <datamunge/stats/conformal.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/conformal.hpp>

#include <algorithm>
#include <stdexcept>

namespace datamunge::stats {

/// @brief Conversions shared by the conformal classes.
namespace {
/// @brief Converts a C coverage law.
/// @param c C value.
/// @return C++ value.
ConformalCoverage convert(const datamunge_stats_ConformalCoverage& c) {
    return {c.rank, c.mean, c.beta_a, c.beta_b, c.sd};
}
/// @brief Score kind of a validated score name.
/// @param score "lac" or "aps".
/// @return The C score.
datamunge_stats_ConformalScore score_kind(const std::string& score) {
    return score == "aps" ? DATAMUNGE_STATS_CONFORMAL_APS : DATAMUNGE_STATS_CONFORMAL_LAC;
}
} // namespace

double conformal_quantile(std::vector<double> scores, double alpha) {
    double out = 0;
    base::check(datamunge_stats_conformal_quantile(scores.data(), scores.size(), alpha, &out));
    return out;
}

ConformalCoverage conformal_coverage(std::size_t n, double alpha) {
    datamunge_stats_ConformalCoverage c{};
    base::check(datamunge_stats_conformal_coverage(n, alpha, &c));
    return convert(c);
}

// --- classification -------------------------------------------------------------------------

/// @brief The C description of a calibrated classifier.
/// @param o Options.
/// @param K Class count.
/// @param n Calibration size.
/// @param class_quantiles Per-class thresholds.
/// @param scores Calibration scores.
/// @param labels Calibration labels.
/// @return Borrowing view.
static datamunge_stats_ConformalClassifier classifier_view(const ConformalClassifierOptions& o, std::size_t K,
                                                           std::size_t n, const std::vector<double>& class_quantiles,
                                                           const std::vector<double>& scores,
                                                           const std::vector<std::size_t>& labels) {
    return {o.alpha, score_kind(o.score), o.class_conditional ? 1 : 0, o.nonempty ? 1 : 0, K, n,
            class_quantiles.data(), scores.data(), labels.data()};
}

double SplitConformalClassifier::nonconformity(const std::vector<double>& probabilities, std::size_t k) const {
    double out = 0;
    base::check(datamunge_stats_conformal_nonconformity(score_kind(options_.score), probabilities.data(),
                                                        probabilities.size(), k, &out));
    return out;
}

void SplitConformalClassifier::calibrate(const std::vector<std::vector<double>>& rows, const std::vector<std::size_t>& labels) {
    std::vector<datamunge_text> names(classes_.size());
    for (std::size_t k = 0; k < names.size(); ++k) names[k] = base::text(classes_[k]);
    std::vector<const double*> data(rows.size());
    std::vector<std::size_t>   sizes(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) data[i] = rows[i].data(), sizes[i] = rows[i].size();
    std::vector<double> scores(rows.size()), class_quantiles(classes_.size());
    double              quantile = 0;
    base::check(datamunge_stats_conformal_classifier_calibrate(
        options_.alpha, base::text(options_.score), options_.class_conditional ? 1 : 0, names.data(), names.size(),
        data.data(), sizes.data(), rows.size(), labels.data(), labels.size(), scores.data(), class_quantiles.data(),
        &quantile));
    n_cal_           = rows.size();
    scores_          = std::move(scores);
    labels_          = labels;
    quantile_        = quantile;
    class_quantiles_ = std::move(class_quantiles);
}

SplitConformalClassifier::SplitConformalClassifier(const linalg::DenseMatrix<double>& calibration_probabilities,
                                                   const std::vector<std::size_t>& calibration_labels,
                                                   std::vector<std::string> classes, ConformalClassifierOptions options)
    : options_(std::move(options)), classes_(std::move(classes)) {
    std::vector<std::vector<double>> rows(calibration_probabilities.rows(), std::vector<double>(calibration_probabilities.cols()));
    for (std::size_t i = 0; i < rows.size(); ++i)
        for (std::size_t k = 0; k < rows[i].size(); ++k) rows[i][k] = calibration_probabilities(i, k);
    calibrate(rows, calibration_labels);
}

SplitConformalClassifier::SplitConformalClassifier(const std::vector<std::vector<double>>& calibration_probabilities,
                                                   const std::vector<std::string>& calibration_labels,
                                                   std::vector<std::string> classes, ConformalClassifierOptions options)
    : options_(std::move(options)), classes_(std::move(classes)) {
    std::vector<std::size_t> idx;
    idx.reserve(calibration_labels.size());
    for (const auto& l : calibration_labels) idx.push_back(class_index(l));
    calibrate(calibration_probabilities, idx);
}

std::size_t SplitConformalClassifier::class_index(const std::string& label) const {
    const auto it = std::find(classes_.begin(), classes_.end(), label);
    if (it == classes_.end()) throw std::invalid_argument("SplitConformalClassifier: unknown class '" + label + "'");
    return static_cast<std::size_t>(it - classes_.begin());
}

ConformalCoverage SplitConformalClassifier::coverage() const { return conformal_coverage(n_cal_, options_.alpha); }

std::vector<char> SplitConformalClassifier::membership(const std::vector<double>& probabilities) const {
    const auto c = classifier_view(options_, classes_.size(), n_cal_, class_quantiles_, scores_, labels_);
    std::vector<char> in(classes_.size(), 0);
    base::check(datamunge_stats_ConformalClassifier_membership(&c, probabilities.data(), probabilities.size(), in.data()));
    return in;
}

std::vector<std::string> SplitConformalClassifier::predict_set(const std::vector<double>& probabilities) const {
    const auto               in = membership(probabilities);
    std::vector<std::string> set;
    for (std::size_t k = 0; k < classes_.size(); ++k)
        if (in[k]) set.push_back(classes_[k]);
    return set;
}

std::vector<std::vector<std::string>> SplitConformalClassifier::predict_sets(const std::vector<std::vector<double>>& probabilities) const {
    std::vector<std::vector<std::string>> out;
    out.reserve(probabilities.size());
    for (const auto& row : probabilities) out.push_back(predict_set(row));
    return out;
}

std::vector<double> SplitConformalClassifier::p_values(const std::vector<double>& probabilities) const {
    const auto c = classifier_view(options_, classes_.size(), n_cal_, class_quantiles_, scores_, labels_);
    std::vector<double> p(classes_.size());
    base::check(datamunge_stats_ConformalClassifier_p_values(&c, probabilities.data(), probabilities.size(), p.data()));
    return p;
}

SplitConformalClassifier::Evaluation SplitConformalClassifier::evaluate(const linalg::DenseMatrix<double>& test_probabilities,
                                                                        const std::vector<std::size_t>& test_labels) const {
    const std::size_t K = classes_.size();
    const auto c = classifier_view(options_, K, n_cal_, class_quantiles_, scores_, labels_);
    Evaluation ev;
    ev.set_sizes.resize(test_probabilities.rows(), 0);
    ev.size_counts.assign(K + 1, 0);
    ev.class_coverage.resize(K);
    datamunge_stats_ConformalClassifierEvaluation e{};
    base::check(datamunge_stats_ConformalClassifier_evaluate(
        &c,
        datamunge_cmat_f64_of(test_probabilities.data().data(), test_probabilities.rows(), test_probabilities.cols()),
        test_labels.data(), test_labels.size(), &e, ev.set_sizes.data(), ev.class_coverage.data(),
        ev.size_counts.data()));
    ev.coverage         = e.coverage;
    ev.average_set_size = e.average_set_size;
    ev.empty_rate       = e.empty_rate;
    return ev;
}

SplitConformalClassifier::Evaluation SplitConformalClassifier::evaluate(const std::vector<std::vector<double>>& test_probabilities,
                                                                        const std::vector<std::string>& test_labels) const {
    if (test_labels.size() != test_probabilities.size())
        throw std::invalid_argument("SplitConformalClassifier::evaluate: labels must match test rows");
    const std::size_t           K = classes_.size();
    linalg::DenseMatrix<double> P(test_probabilities.size(), K);
    std::vector<std::size_t>    idx;
    for (std::size_t i = 0; i < test_probabilities.size(); ++i) {
        if (test_probabilities[i].size() != K) throw std::invalid_argument("SplitConformalClassifier: wrong number of probabilities");
        for (std::size_t k = 0; k < K; ++k) P(i, k) = test_probabilities[i][k];
        idx.push_back(class_index(test_labels[i]));
    }
    return evaluate(P, idx);
}

// --- regression -----------------------------------------------------------------------------

SplitConformalRegressor::SplitConformalRegressor(const std::vector<double>& calibration_predictions,
                                                 const std::vector<double>& calibration_truth, ConformalRegressorOptions options)
    : SplitConformalRegressor(calibration_predictions, calibration_predictions,
                              std::vector<double>(calibration_predictions.size(), 1.0), calibration_truth, options) {}

SplitConformalRegressor::SplitConformalRegressor(const std::vector<double>& lower, const std::vector<double>& upper,
                                                 const std::vector<double>& scale, const std::vector<double>& truth,
                                                 ConformalRegressorOptions options)
    : options_(options) {
    std::vector<double> scores(truth.size());
    base::check(datamunge_stats_conformal_regressor_calibrate(options_.alpha, lower.data(), lower.size(), upper.data(),
                                                              upper.size(), scale.data(), scale.size(), truth.data(),
                                                              truth.size(), scores.data(), &quantile_));
    n_cal_  = truth.size();
    scores_ = std::move(scores);
}

SplitConformalRegressor SplitConformalRegressor::normalized(const std::vector<double>& predictions, const std::vector<double>& scale,
                                                            const std::vector<double>& truth, ConformalRegressorOptions options) {
    return SplitConformalRegressor(predictions, predictions, scale, truth, options);
}

SplitConformalRegressor SplitConformalRegressor::quantile_band(const std::vector<double>& lower, const std::vector<double>& upper,
                                                               const std::vector<double>& truth, ConformalRegressorOptions options) {
    return SplitConformalRegressor(lower, upper, std::vector<double>(lower.size(), 1.0), truth, options);
}

ConformalCoverage SplitConformalRegressor::coverage() const { return conformal_coverage(n_cal_, options_.alpha); }

std::pair<double, double> SplitConformalRegressor::predict_interval(double prediction) const {
    return predict_interval(prediction, prediction, 1.0);
}

std::pair<double, double> SplitConformalRegressor::predict_interval(double lower, double upper, double scale) const {
    double out[2];
    datamunge_stats_conformal_interval(quantile_, lower, upper, scale, out);
    return {out[0], out[1]};
}

SplitConformalRegressor::Evaluation SplitConformalRegressor::evaluate(const std::vector<double>& test_predictions,
                                                                      const std::vector<double>& test_truth) const {
    return evaluate(test_predictions, test_predictions, std::vector<double>(test_predictions.size(), 1.0), test_truth);
}

SplitConformalRegressor::Evaluation SplitConformalRegressor::evaluate(const std::vector<double>& lower, const std::vector<double>& upper,
                                                                      const std::vector<double>& scale,
                                                                      const std::vector<double>& truth) const {
    Evaluation ev;
    ev.covered.resize(truth.size()), ev.widths.resize(truth.size());
    datamunge_stats_ConformalRegressorEvaluation e{};
    base::check(datamunge_stats_conformal_regressor_evaluate(quantile_, lower.data(), lower.size(), upper.data(),
                                                             upper.size(), scale.data(), scale.size(), truth.data(),
                                                             truth.size(), &e, ev.covered.data(), ev.widths.data()));
    ev.coverage      = e.coverage;
    ev.average_width = e.average_width;
    return ev;
}

} // namespace datamunge::stats
