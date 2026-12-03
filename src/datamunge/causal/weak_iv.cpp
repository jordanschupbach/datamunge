/// @file weak_iv.cpp
/// @brief Anderson-Rubin test inversion, 2SLS and LIML after partialling out exogenous controls
///        (C++ wrapper over weak_iv.h).
#include <datamunge/causal/weak_iv.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/causal/weak_iv.h>

namespace datamunge::causal {
/// @brief Implementation helpers local to this translation unit.
namespace {
/// @brief Copies a C k-class estimate.
/// @param c The C estimate.
/// @return The C++ estimate.
KClassEstimate from_c(const datamunge_causal_KClassEstimate& c) {
    KClassEstimate e;
    e.estimate = c.estimate;
    e.standard_error = c.standard_error;
    e.lower = c.lower;
    e.upper = c.upper;
    e.k = c.k;
    return e;
}
} // namespace

WeakIvInference weak_iv_inference(const std::vector<double>& outcome, const std::vector<double>& endogenous,
                                  const linalg::DenseMatrix<double>& instruments,
                                  const linalg::DenseMatrix<double>& controls, const WeakIvOptions& options) {
    const datamunge_causal_WeakIvOptions o{options.null_value, options.alpha, options.intercept};
    datamunge_causal_WeakIvInference c{};
    base::check(datamunge_causal_weak_iv_inference(outcome.data(), outcome.size(), endogenous.data(), endogenous.size(),
                                                   instruments.data().data(), instruments.rows(), instruments.cols(),
                                                   controls.data().data(), controls.rows(), controls.cols(), &o, &c));
    WeakIvInference out;
    out.tsls = from_c(c.tsls);
    out.liml = from_c(c.liml);
    out.first_stage_f = c.first_stage_f;
    out.ar_statistic = c.ar_statistic;
    out.ar_p_value = c.ar_p_value;
    out.df1 = c.df1;
    out.df2 = c.df2;
    switch (c.ar_set.shape) {
    case DATAMUNGE_CAUSAL_CONFIDENCE_SET_INTERVAL: out.ar_set.shape = ConfidenceSetShape::interval; break;
    case DATAMUNGE_CAUSAL_CONFIDENCE_SET_TWO_RAYS: out.ar_set.shape = ConfidenceSetShape::two_rays; break;
    case DATAMUNGE_CAUSAL_CONFIDENCE_SET_WHOLE_LINE: out.ar_set.shape = ConfidenceSetShape::whole_line; break;
    case DATAMUNGE_CAUSAL_CONFIDENCE_SET_EMPTY: out.ar_set.shape = ConfidenceSetShape::empty; break;
    }
    for (std::size_t k = 0; k < c.ar_set.piece_count; ++k)
        out.ar_set.pieces.emplace_back(c.ar_set.pieces[k][0], c.ar_set.pieces[k][1]);
    return out;
}

} // namespace datamunge::causal
