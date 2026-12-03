#pragma once

/// @file extreme_detail.hpp
/// @brief Internal numerical helpers shared by the extreme-value fitters (GEV, GPD): central-difference
/// derivatives and a damped Newton-Raphson maximizer.

#include <datamunge/base/bridge.hpp>
#include <datamunge/linalg/cholesky.hpp>
#include <datamunge/linalg/dense_matrix.hpp>

#include "extreme_detail.h"

#include <cstddef>
#include <functional>
#include <vector>

namespace datamunge::stats::detail {

/// @brief Dense matrix alias.
using Matrix = linalg::DenseMatrix<double>;

/// @brief A log-likelihood in k free coordinates.
using Objective = std::function<double(const std::vector<double>&)>;

/// @brief C view of @p f (a trampoline that rethrows the objective's exceptions in base::check()).
/// @param f Function (must outlive the returned view).
/// @return The C objective.
inline datamunge_stats_ExtremeObjective extreme_objective(const Objective& f) {
    datamunge_stats_ExtremeObjective o{};
    o.evaluate = [](void* user, const double* x, std::size_t k, double* value) {
        return base::guard([&] { *value = (*static_cast<const Objective*>(user))(std::vector<double>(x, x + k)); });
    };
    o.user = const_cast<Objective*>(&f);
    return o;
}

/// @brief Central-difference gradient and Hessian.
/// @param f Function.
/// @param p Point.
/// @param g Output gradient.
/// @param h Output Hessian.
inline void derivatives(const Objective& f, const std::vector<double>& p, std::vector<double>& g, Matrix& h) {
    const std::size_t k = p.size();
    g.assign(k, 0.0);
    h = Matrix(k, k, 0.0);
    const auto objective = extreme_objective(f);
    base::check(datamunge_stats_extreme_derivatives(&objective, p.data(), k, g.data(), h.data().data()));
}

/// @brief Newton-Raphson maximization with step halving and a gradient-ascent fallback.
/// @param f Function to maximize.
/// @param p Start (updated).
/// @param max_it Iteration cap.
/// @param tol Step tolerance.
/// @param it Output iterations.
/// @return Whether converged.
inline bool newton(const Objective& f, std::vector<double>& p, std::size_t max_it, double tol, std::size_t& it) {
    const auto objective = extreme_objective(f);
    int converged = 0;
    base::check(datamunge_stats_extreme_newton(&objective, p.data(), p.size(), max_it, tol, &it, &converged));
    return converged != 0;
}

} // namespace datamunge::stats::detail
