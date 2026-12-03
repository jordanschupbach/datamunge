/// @file synthetic_control.cpp
/// @brief C++ wrappers over the C synthetic control estimator (synthetic_control.h).
#include <datamunge/base/bridge.hpp>
#include <datamunge/causal/synthetic_control.h>
#include <datamunge/causal/synthetic_control.hpp>

namespace datamunge::causal {
namespace {
/// @brief Borrowed C view of a panel.
datamunge_causal_SyntheticControlData view(const SyntheticControlData& d) {
    return {d.treated_predictors.data(),    d.treated_predictors.size(), d.donor_predictors.data().data(),
            d.donor_predictors.rows(),      d.donor_predictors.cols(),   d.treated_outcome.data(),
            d.treated_outcome.size(),       d.donor_outcomes.data().data(), d.donor_outcomes.rows(),
            d.donor_outcomes.cols(),        d.fit_periods.data(),        d.fit_periods.size(),
            d.treatment_period};
}
/// @brief Borrowed C view of the options.
datamunge_causal_SyntheticControlOptions view(const SyntheticControlOptions& o) {
    return {o.predictor_weights.data(), o.predictor_weights.size(), o.restarts, o.max_iterations};
}
/// @brief Copies one C fit.
SyntheticControlFit convert(const datamunge_causal_SyntheticControlFit& c) {
    SyntheticControlFit f;
    f.weights.assign(c.weights, c.weights + c.donor_count);
    f.predictor_weights.assign(c.predictor_weights, c.predictor_weights + c.predictor_count);
    f.synthetic_predictors.assign(c.synthetic_predictors, c.synthetic_predictors + c.predictor_count);
    f.synthetic.assign(c.synthetic, c.synthetic + c.period_count);
    f.gap.assign(c.gap, c.gap + c.period_count);
    f.predictor_loss = c.predictor_loss;
    f.fit_mspe       = c.fit_mspe;
    f.pre_rmspe      = c.pre_rmspe;
    f.post_rmspe     = c.post_rmspe;
    f.rmspe_ratio    = c.rmspe_ratio;
    return f;
}
} // namespace

SyntheticControlFit synthetic_control(const SyntheticControlData& data, const SyntheticControlOptions& options) {
    const auto d = view(data);
    const auto o = view(options);
    datamunge_causal_SyntheticControlFit c{};
    base::check(datamunge_causal_synthetic_control(&d, &o, &c));
    base::Handle<datamunge_causal_SyntheticControlFit, datamunge_causal_SyntheticControlFit_free> owned(&c);
    return convert(c);
}

SyntheticControlPlacebos synthetic_control_placebos(const SyntheticControlData& data,
                                                    const SyntheticControlOptions& options,
                                                    double max_pre_mspe_ratio) {
    const auto d = view(data);
    const auto o = view(options);
    datamunge_causal_SyntheticControlPlacebos c{};
    base::check(datamunge_causal_synthetic_control_placebos(&d, &o, max_pre_mspe_ratio, &c));
    base::Handle<datamunge_causal_SyntheticControlPlacebos, datamunge_causal_SyntheticControlPlacebos_free> owned(&c);
    SyntheticControlPlacebos out;
    out.treated = convert(c.treated);
    out.placebos.reserve(c.placebo_count);
    for (std::size_t i = 0; i < c.placebo_count; ++i) out.placebos.push_back(convert(c.placebos[i]));
    out.included.assign(c.included, c.included + c.included_count);
    out.p_value = c.p_value;
    return out;
}

} // namespace datamunge::causal
