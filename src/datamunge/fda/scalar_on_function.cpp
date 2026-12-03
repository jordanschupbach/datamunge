/// @file scalar_on_function.cpp
/// @brief C++ wrappers over the C scalar-on-function regression (fda/scalar_on_function.h).

#include <datamunge/fda/scalar_on_function.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/fda/scalar_on_function.h>

namespace datamunge::fda {
namespace {

/// @brief Read-only C view of a basis.
datamunge_fda_BSplineBasisView view_of(const BSplineBasis& basis) {
    return {basis.degree(), basis.knots().data(), basis.knots().size(), basis.basis_size()};
}

/// @brief Read-only C view of a dense matrix.
datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) {
    return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

} // namespace

std::vector<double> ScalarOnFunctionFit::coefficient_function(const std::vector<double>& points) const {
    const auto view = view_of(basis);
    std::vector<double> response(points.size());
    base::check(datamunge_fda_scalar_on_function_coefficient_function(&view, intercept, coefficients.data(),
                                                                      coefficients.size(), points.data(),
                                                                      points.size(), response.data()));
    return response;
}

std::vector<double> ScalarOnFunctionFit::predict(const linalg::DenseMatrix<double>& curves) const {
    const auto view = view_of(basis);
    std::vector<double> prediction(curves.rows());
    base::check(datamunge_fda_scalar_on_function_predict(&view, grid.data(), grid.size(), intercept,
                                                         coefficients.data(), coefficients.size(), cview(curves),
                                                         prediction.data()));
    return prediction;
}

ScalarOnFunctionFit fit_scalar_on_function(const std::vector<double>& grid,
    const linalg::DenseMatrix<double>& curves, const std::vector<double>& response,
    const BSplineBasis& basis, const PSplineOptions& options) {
    const auto view = view_of(basis);
    datamunge_fda_ScalarOnFunctionFit r{};
    base::check(datamunge_fda_fit_scalar_on_function(grid.data(), grid.size(), cview(curves), response.data(),
                                                     response.size(), &view, options.lambda, options.penalty_order,
                                                     &r));
    struct Release {
        datamunge_fda_ScalarOnFunctionFit* r;
        ~Release() { datamunge_fda_ScalarOnFunctionFit_clear(r); }
    } release{&r};
    return ScalarOnFunctionFit{basis,
                               grid,
                               r.intercept,
                               std::vector<double>(r.coefficients, r.coefficients + r.basis_size),
                               std::vector<double>(r.fitted, r.fitted + r.n),
                               std::vector<double>(r.residuals, r.residuals + r.n),
                               r.roughness};
}

} // namespace datamunge::fda
