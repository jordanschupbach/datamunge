/// @file item_response.cpp
/// @brief C++ wrappers over the C item-response models (stats/item_response.h).

#include <datamunge/stats/item_response.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/item_response.h>

namespace datamunge::stats {
namespace {

/// @brief Read-only C view of a dense matrix.
datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) {
    return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

datamunge_stats_IrtItem to_c(const IrtItem& item) {
    return {item.difficulty, item.discrimination, item.difficulty_se, item.discrimination_se};
}

std::vector<datamunge_stats_IrtItem> to_c(const std::vector<IrtItem>& items) {
    std::vector<datamunge_stats_IrtItem> out;
    out.reserve(items.size());
    for (const auto& item : items) out.push_back(to_c(item));
    return out;
}

/// @brief Borrowing C view of a graded item (the C side only reads the thresholds and slope).
datamunge_stats_GradedItem to_c(const GradedItem& item) {
    return {const_cast<double*>(item.thresholds.data()), item.thresholds.size(), item.discrimination, nullptr,
            item.discrimination_se};
}

std::vector<datamunge_stats_GradedItem> to_c(const std::vector<GradedItem>& items) {
    std::vector<datamunge_stats_GradedItem> out;
    out.reserve(items.size());
    for (const auto& item : items) out.push_back(to_c(item));
    return out;
}

} // namespace

IrtFit fit_irt(const linalg::DenseMatrix<double>& responses, const IrtOptions& options) {
    const datamunge_stats_IrtOptions o{static_cast<datamunge_stats_IrtModel>(options.model),
                                       options.rasch_discrimination, options.quadrature_points,
                                       options.max_iterations, options.tolerance};
    datamunge_stats_IrtFit r{};
    base::check(datamunge_stats_fit_irt(cview(responses), &o, &r));
    struct Release {
        datamunge_stats_IrtFit* r;
        ~Release() { datamunge_stats_IrtFit_clear(r); }
    } release{&r};
    IrtFit fit;
    fit.model = static_cast<IrtModel>(r.model);
    fit.n = r.n;
    fit.items.reserve(r.n_items);
    for (std::size_t j = 0; j < r.n_items; ++j) {
        const auto& c = r.items[j];
        IrtItem item;
        item.difficulty = c.difficulty;
        item.discrimination = c.discrimination;
        item.difficulty_se = c.difficulty_se;
        item.discrimination_se = c.discrimination_se;
        fit.items.push_back(item);
    }
    fit.log_likelihood = r.log_likelihood;
    fit.parameters = r.parameters;
    fit.aic = r.aic;
    fit.bic = r.bic;
    fit.iterations = r.iterations;
    fit.converged = r.converged != 0;
    fit.quadrature_points = r.quadrature_points;
    return fit;
}

double irt_probability(const IrtItem& item, double theta) {
    const auto c = to_c(item);
    return datamunge_stats_irt_probability(&c, theta);
}

double irt_test_information(const IrtFit& fit, double theta) {
    const auto items = to_c(fit.items);
    return datamunge_stats_irt_test_information(items.data(), items.size(), theta);
}

std::vector<IrtScore> irt_scores(const IrtFit& fit, const linalg::DenseMatrix<double>& responses,
                                 std::size_t quadrature_points) {
    const auto items = to_c(fit.items);
    std::vector<datamunge_stats_IrtScore> c(responses.rows());
    base::check(datamunge_stats_irt_scores(items.data(), items.size(), fit.quadrature_points, cview(responses),
                                           quadrature_points, c.data()));
    std::vector<IrtScore> out;
    out.reserve(c.size());
    for (const auto& s : c) out.push_back({s.map, s.map_se, s.eap, s.eap_sd});
    return out;
}

GradedFit fit_graded_response(const linalg::DenseMatrix<double>& responses, const GradedOptions& options) {
    const datamunge_stats_GradedOptions o{options.common_discrimination ? 1 : 0, options.quadrature_points,
                                          options.max_iterations, options.tolerance};
    datamunge_stats_GradedFit r{};
    base::check(datamunge_stats_fit_graded_response(cview(responses), &o, &r));
    struct Release {
        datamunge_stats_GradedFit* r;
        ~Release() { datamunge_stats_GradedFit_clear(r); }
    } release{&r};
    GradedFit fit;
    fit.n = r.n;
    fit.items.reserve(r.n_items);
    for (std::size_t j = 0; j < r.n_items; ++j) {
        const auto& c = r.items[j];
        GradedItem item;
        item.thresholds.assign(c.thresholds, c.thresholds + c.n_thresholds);
        item.discrimination = c.discrimination;
        item.threshold_se.assign(c.threshold_se, c.threshold_se + c.n_thresholds);
        item.discrimination_se = c.discrimination_se;
        fit.items.push_back(std::move(item));
    }
    fit.log_likelihood = r.log_likelihood;
    fit.parameters = r.parameters;
    fit.aic = r.aic;
    fit.bic = r.bic;
    fit.iterations = r.iterations;
    fit.converged = r.converged != 0;
    fit.quadrature_points = r.quadrature_points;
    return fit;
}

std::vector<double> graded_category_probabilities(const GradedItem& item, double theta) {
    const auto c = to_c(item);
    std::vector<double> out(item.thresholds.size() + 1);
    datamunge_stats_graded_category_probabilities(&c, theta, out.data());
    return out;
}

double graded_item_information(const GradedItem& item, double theta) {
    const auto c = to_c(item);
    return datamunge_stats_graded_item_information(&c, theta);
}

double graded_test_information(const GradedFit& fit, double theta) {
    const auto items = to_c(fit.items);
    return datamunge_stats_graded_test_information(items.data(), items.size(), theta);
}

std::vector<IrtScore> graded_scores(const GradedFit& fit, const linalg::DenseMatrix<double>& responses,
                                    std::size_t quadrature_points) {
    const auto items = to_c(fit.items);
    std::vector<datamunge_stats_IrtScore> c(responses.rows());
    base::check(datamunge_stats_graded_scores(items.data(), items.size(), fit.quadrature_points, cview(responses),
                                              quadrature_points, c.data()));
    std::vector<IrtScore> out;
    out.reserve(c.size());
    for (const auto& s : c) out.push_back({s.map, s.map_se, s.eap, s.eap_sd});
    return out;
}

} // namespace datamunge::stats
