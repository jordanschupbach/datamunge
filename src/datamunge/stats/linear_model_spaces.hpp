#pragma once

/// @file linear_model_spaces.hpp
/// @brief Column bases and nesting for full and reduced linear models.

#include <datamunge/base/bridge.hpp>
#include <datamunge/linalg/svd.hpp>

#include "linear_model_spaces.h"

#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace datamunge::stats::detail {

/// @brief Extended-precision matrix for model projections.
using WorkingDesignMatrix = linalg::DenseMatrix<long double>;

/// @brief Builds an orthonormal column basis after scaling predictors to comparable magnitude.
inline WorkingDesignMatrix orthonormal_design(const linalg::DenseMatrix<double>& design, std::string_view method) {
    if (design.cols() == 0)
        return WorkingDesignMatrix(design.rows(), 0);
    if (design.rows() > std::vector<long double>{}.max_size() / design.cols())
        throw std::length_error(std::string(method) + ": dense design exceeds storage capacity");
    WorkingDesignMatrix basis(design.rows(), design.cols());
    base::check(datamunge_stats_orthonormal_design(
        datamunge_cmat_f64_of(design.data().data(), design.rows(), design.cols()), base::text(method),
        datamunge_mat_ld_of(basis.data().data(), basis.rows(), basis.cols())));
    return basis;
}

/// @brief Returns coordinates of the reduced model in the full basis and rejects non-nested models.
inline WorkingDesignMatrix nested_coordinates(const WorkingDesignMatrix& full, const WorkingDesignMatrix& reduced,
    std::string_view method) {
    WorkingDesignMatrix coordinates(full.cols(), reduced.cols());
    base::check(datamunge_stats_nested_coordinates(
        datamunge_cmat_ld_of(full.data().data(), full.rows(), full.cols()),
        datamunge_cmat_ld_of(reduced.data().data(), reduced.rows(), reduced.cols()), base::text(method),
        datamunge_mat_ld_of(coordinates.data().data(), coordinates.rows(), coordinates.cols())));
    return coordinates;
}

} // namespace datamunge::stats::detail
