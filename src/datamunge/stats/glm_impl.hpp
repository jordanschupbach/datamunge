#pragma once
/// @file glm_impl.hpp
/// @brief Shared C++ frame and design conversions for native formula users.

#include <datamunge/stats/formula.hpp>
#include <datamunge/stats/glm.h>
#include <datamunge/stats/glm_plots.h>

namespace datamunge::stats::detail {

/// @brief Fits the native formula model and converts only its resolved design metadata.
/// @param data Frame whose columns are borrowed during fitting.
/// @param formula Formula text to parse.
/// @param options Native fitting controls.
/// @param trials Optional grouped-binomial trial column.
/// @param weights Optional prior-weight column.
/// @param fitted Receives the owned native fit.
/// @return Independent C++ design metadata for public access and prediction.
/// Native fit statuses map to C++ exceptions through base::check().
DesignInfo fit_glm_frame(const dstruct::DataFrame& data, datamunge_text formula,
                         const datamunge_stats_GLMOptions& options, const datamunge_text* trials,
                         const datamunge_text* weights, datamunge_stats_GLMFormulaFit* fitted);

/// @brief Borrows a C++ frame for the native half-normal simulation and formula refits.
/// @param data Original data frame.
/// @param formula Original formula text.
/// @param refit Borrowed refit controls and fitted rows. This adapter supplies the parsed formula and frame.
/// @param model Fitted response data.
/// @param residuals Original standardized residuals.
/// @param simulations Number of simulated refits.
/// @param draw Legacy standard-library sampler.
/// @param user Caller-owned sampler state.
/// @param out Receives the owned pointwise envelope.
void refit_glm_envelope_frame(const dstruct::DataFrame& data, datamunge_text formula,
    datamunge_stats_GLMEnvelopeRefit refit, const datamunge_stats_GLMResidualData& model, const double* residuals,
    std::size_t simulations, datamunge_stats_GLMEnvelopeDraw draw, void* user, datamunge_stats_HalfNormalEnvelope* out);

/// @brief Borrows the model design and source columns for a native marginal probability plot.
/// @param plot Destination builder.
/// @param data Source data frame.
/// @param design Resolved training design.
/// @param fit Borrowed coefficient and response data.
/// @param x Horizontal source predictor.
/// @param y Vertical source predictor, or null for a curve.
/// @param resolution Requested grid resolution for a surface.
/// @param level Confidence level for a curve.
void plot_glm_formula_frame(datamunge_plot_PlotBuilder* plot, const dstruct::DataFrame& data, const DesignInfo& design,
    datamunge_stats_GLMFormulaPlotFit fit, datamunge_text x, const datamunge_text* y, std::size_t resolution,
    double level);

/// @brief Borrows the formula design and query columns for native GLM prediction.
/// @param design Resolved C++ model design.
/// @param data Query frame.
/// @param coefficients Fitted coefficients.
/// @param family Response family.
/// @param link Binomial link.
/// @param means Receives fitted means in source row order.
/// @param interval Optional confidence controls and output views.
void predict_glm_frame(const DesignInfo& design, const dstruct::DataFrame& data, datamunge_cvec_f64 coefficients,
                       datamunge_stats_GLMFamily family, datamunge_stats_GLMBinomialLink link,
                       datamunge_vec_f64 means, const datamunge_stats_GLMMeanInterval* interval);

/// @brief Borrows the query columns for native binomial formula scoring.
/// @param design Resolved C++ training design.
/// @param data Query frame containing numeric outcomes.
/// @param coefficients Fitted coefficients.
/// @param link Binomial link.
/// @param threshold Classification cutoff.
/// @param scores Receives accuracy, Brier score, and log loss.
/// @return Number of scored observations.
std::size_t score_glm_frame(const DesignInfo& design, const dstruct::DataFrame& data,
                             datamunge_cvec_f64 coefficients, datamunge_stats_GLMBinomialLink link,
                             double threshold, double scores[3]);

} // namespace datamunge::stats::detail
