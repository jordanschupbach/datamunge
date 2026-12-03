/// @file mediation.cpp
/// @brief C++ wrapper over the C causal mediation analysis (causal/mediation.h).

#include <datamunge/causal/mediation.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/causal/mediation.h>

namespace datamunge::causal {
namespace {

MediationEffect effect(const datamunge_causal_MediationEffect& e) {
    MediationEffect out;
    out.estimate = e.estimate;
    out.standard_error = e.standard_error;
    out.lower = e.lower;
    out.upper = e.upper;
    return out;
}

} // namespace

MediationResult mediation_analysis(const std::vector<double>& outcome, const std::vector<double>& treatment,
                                   const std::vector<double>& mediator, const linalg::DenseMatrix<double>& covariates,
                                   const MediationOptions& options) {
    const datamunge_causal_MediationOptions o{static_cast<datamunge_causal_MediationModel>(options.mediator_model),
                                              static_cast<datamunge_causal_MediationModel>(options.outcome_model),
                                              options.interaction ? 1 : 0,
                                              options.control_value,
                                              options.treated_value,
                                              options.bootstrap,
                                              options.seed,
                                              options.confidence,
                                              options.quadrature_points};
    datamunge_causal_MediationResult r{};
    base::check(datamunge_causal_mediation_analysis(
        outcome.data(), outcome.size(), treatment.data(), treatment.size(), mediator.data(), mediator.size(),
        datamunge_cmat_f64_of(covariates.data().data(), covariates.rows(), covariates.cols()), &o, &r));
    struct Release {
        datamunge_causal_MediationResult* r;
        ~Release() { datamunge_causal_MediationResult_clear(r); }
    } release{&r};
    MediationResult out;
    out.indirect_control = effect(r.indirect_control);
    out.indirect_treated = effect(r.indirect_treated);
    out.direct_control = effect(r.direct_control);
    out.direct_treated = effect(r.direct_treated);
    out.total = effect(r.total);
    out.proportion_mediated = effect(r.proportion_mediated);
    out.mediator_coefficients.assign(r.mediator_coefficients, r.mediator_coefficients + r.n_mediator_coefficients);
    out.outcome_coefficients.assign(r.outcome_coefficients, r.outcome_coefficients + r.n_outcome_coefficients);
    out.mediator_sigma = r.mediator_sigma;
    out.bootstrap_failures = r.bootstrap_failures;
    return out;
}

} // namespace datamunge::causal
