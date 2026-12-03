/// @file survey.cpp
/// @brief Design-based survey estimation (wrappers over the C API in survey.h).

#include <datamunge/stats/survey.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/survey.h>

#include <memory>

namespace datamunge::stats {

/// @brief Conversions between the C and C++ records.
namespace {

/// @brief Borrowed C view of a design.
datamunge_stats_SurveyDesign to_c(const SurveyDesign& d) {
    return {d.weights.data(),         d.weights.size(),
            d.strata.data(),          d.strata.size(),
            d.clusters.data(),        d.clusters.size(),
            d.population_psus.data(), d.population_psus.size(),
            static_cast<datamunge_stats_LonelyPsu>(d.lonely_psu), d.confidence};
}

/// @brief Borrowed C view of a replicate design.
datamunge_stats_ReplicateDesignView to_c(const ReplicateDesign& d) {
    const auto& r = d.replicate_weights;
    return {d.weights.data(),
            d.weights.size(),
            datamunge_cmat_f64_of(r.data().data(), r.rows(), r.cols()),
            d.scale,
            d.rscales.data(),
            d.rscales.size(),
            d.mse,
            d.confidence};
}

/// @brief A domain mask as a contiguous bool array.
struct Mask {
    std::unique_ptr<bool[]> values; ///< One flag per unit (null when empty).
    std::size_t size = 0;           ///< Number of flags.
    /// @brief Copies @p domain.
    explicit Mask(const std::vector<bool>& domain) : size(domain.size()) {
        if (size) {
            values.reset(new bool[size]);
            for (std::size_t i = 0; i < size; ++i)
                values[i] = domain[i];
        }
    }
};

/// @brief C++ estimate from the C record.
SurveyEstimate from_c(const datamunge_stats_SurveyEstimate& e) {
    return {e.estimate, e.standard_error, e.lower, e.upper, e.variance};
}

/// @brief C++ Horvitz-Thompson result from the C record.
HorvitzThompsonResult from_c(const datamunge_stats_HorvitzThompsonResult& c) {
    HorvitzThompsonResult r;
    r.total = from_c(c.total);
    r.hajek_mean = from_c(c.hajek_mean);
    if (c.has_ht_mean)
        r.ht_mean = from_c(c.ht_mean);
    r.estimated_population_size = c.estimated_population_size;
    r.sample_size = c.sample_size;
    r.negative_variance = c.negative_variance;
    return r;
}

} // namespace

ReplicateDesign make_replicate_design(const SurveyDesign& design, const ReplicateOptions& options) {
    const auto d = to_c(design);
    const datamunge_stats_ReplicateOptions o{static_cast<datamunge_stats_ReplicateMethod>(options.method),
                                             options.fay_rho, options.mse};
    datamunge_stats_ReplicateDesign r{};
    base::check(datamunge_stats_make_replicate_design(&d, &o, &r));
    struct Guard {
        datamunge_stats_ReplicateDesign* p;
        ~Guard() { datamunge_stats_ReplicateDesign_free(p); }
    } guard{&r};
    ReplicateDesign out;
    out.weights.assign(r.weights, r.weights + r.units);
    out.mse = r.mse;
    out.confidence = r.confidence;
    out.replicate_weights = linalg::DenseMatrix<double>(
        r.units, r.replicates, std::vector<double>(r.replicate_weights, r.replicate_weights + r.units * r.replicates));
    out.scale = r.scale;
    out.rscales.assign(r.rscales, r.rscales + r.rscale_count);
    return out;
}

SurveyEstimate replicate_total(const ReplicateDesign& design, const std::vector<double>& y,
                               const std::vector<bool>& domain) {
    const auto d = to_c(design);
    const Mask m(domain);
    datamunge_stats_SurveyEstimate e{};
    base::check(datamunge_stats_replicate_total(&d, y.data(), y.size(), m.values.get(), m.size, &e));
    return from_c(e);
}

SurveyEstimate replicate_mean(const ReplicateDesign& design, const std::vector<double>& y,
                              const std::vector<bool>& domain) {
    const auto d = to_c(design);
    const Mask m(domain);
    datamunge_stats_SurveyEstimate e{};
    base::check(datamunge_stats_replicate_mean(&d, y.data(), y.size(), m.values.get(), m.size, &e));
    return from_c(e);
}

SurveyEstimate replicate_ratio(const ReplicateDesign& design, const std::vector<double>& numerator,
                               const std::vector<double>& denominator, const std::vector<bool>& domain) {
    const auto d = to_c(design);
    const Mask m(domain);
    datamunge_stats_SurveyEstimate e{};
    base::check(datamunge_stats_replicate_ratio(&d, numerator.data(), numerator.size(), denominator.data(),
                                                denominator.size(), m.values.get(), m.size, &e));
    return from_c(e);
}

SurveyEstimate survey_total(const SurveyDesign& design, const std::vector<double>& y, const std::vector<bool>& domain) {
    const auto d = to_c(design);
    const Mask m(domain);
    datamunge_stats_SurveyEstimate e{};
    base::check(datamunge_stats_survey_total(&d, y.data(), y.size(), m.values.get(), m.size, &e));
    return from_c(e);
}

SurveyEstimate survey_mean(const SurveyDesign& design, const std::vector<double>& y, const std::vector<bool>& domain) {
    const auto d = to_c(design);
    const Mask m(domain);
    datamunge_stats_SurveyEstimate e{};
    base::check(datamunge_stats_survey_mean(&d, y.data(), y.size(), m.values.get(), m.size, &e));
    return from_c(e);
}

SurveyEstimate survey_ratio(const SurveyDesign& design, const std::vector<double>& numerator,
                            const std::vector<double>& denominator, const std::vector<bool>& domain) {
    const auto d = to_c(design);
    const Mask m(domain);
    datamunge_stats_SurveyEstimate e{};
    base::check(datamunge_stats_survey_ratio(&d, numerator.data(), numerator.size(), denominator.data(),
                                             denominator.size(), m.values.get(), m.size, &e));
    return from_c(e);
}

HorvitzThompsonResult horvitz_thompson_joint(const std::vector<double>& y, const linalg::DenseMatrix<double>& joint_inclusion,
                                             const JointInclusionOptions& options) {
    const datamunge_stats_JointInclusionOptions o{static_cast<datamunge_stats_SurveyVariance>(options.method),
                                                  options.population_size.has_value(),
                                                  options.population_size.value_or(0.0), options.confidence};
    datamunge_stats_HorvitzThompsonResult r{};
    base::check(datamunge_stats_horvitz_thompson_joint(
        y.data(), y.size(),
        datamunge_cmat_f64_of(joint_inclusion.data().data(), joint_inclusion.rows(), joint_inclusion.cols()), &o, &r));
    return from_c(r);
}

HorvitzThompsonResult horvitz_thompson(const std::vector<double>& y, const std::vector<double>& inclusion_probabilities,
                                       const HorvitzThompsonOptions& options) {
    const datamunge_stats_HorvitzThompsonOptions o{options.population_size.has_value(),
                                                   options.population_size.value_or(0.0), options.confidence};
    datamunge_stats_HorvitzThompsonResult r{};
    base::check(datamunge_stats_horvitz_thompson(y.data(), y.size(), inclusion_probabilities.data(),
                                                 inclusion_probabilities.size(), &o, &r));
    return from_c(r);
}

linalg::DenseMatrix<double> survey_score_covariance(const SurveyDesign& design, const linalg::DenseMatrix<double>& scores) {
    const auto d = to_c(design);
    double* v = nullptr;
    base::check(datamunge_stats_survey_score_covariance(
        &d, datamunge_cmat_f64_of(scores.data().data(), scores.rows(), scores.cols()), &v));
    struct Guard {
        double* p;
        ~Guard() { datamunge_free(p); }
    } guard{v};
    const std::size_t q = scores.cols();
    return linalg::DenseMatrix<double>(q, q, std::vector<double>(v, v + q * q));
}

double survey_degrees_of_freedom(const SurveyDesign& design, const std::vector<bool>& domain) {
    const auto d = to_c(design);
    const Mask m(domain);
    double out = 0;
    base::check(datamunge_stats_survey_degrees_of_freedom(&d, m.values.get(), m.size, &out));
    return out;
}

} // namespace datamunge::stats
