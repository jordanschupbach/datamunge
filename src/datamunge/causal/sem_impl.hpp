#pragma once
/// @file sem_impl.hpp
/// @brief Private bridge from C++ structural models to borrowed native views.

#include <datamunge/causal/sem.h>
#include <datamunge/causal/sem.hpp>

#include "dag.hpp"

namespace datamunge::causal {

/// @brief Borrows the parameters and graph of a fitted C++ model.
inline datamunge_causal_LinearSEM native_sem(const LinearSEM& model) {
    const auto* graph = DAGAccess::get(model.graph());
    if (!graph) return {};
    const auto& b = model.coefficients();
    return {graph, datamunge_cmat_f64_of(b.data().data(), b.rows(), b.cols()),
        datamunge_cvec_f64_of(model.intercepts().data(), model.intercepts().size()),
        datamunge_cvec_f64_of(model.residual_variances().data(), model.residual_variances().size())};
}

} // namespace datamunge::causal
