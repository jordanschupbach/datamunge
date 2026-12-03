#pragma once
/// @file decompositions_detail.hpp
/// @brief Internal bridge from the factorization templates (cholesky.hpp, lu.hpp, qr.hpp, svd.hpp,
///        eigen.hpp) to the C kernels of decompositions.h.

#include <datamunge/base/bridge.hpp>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/least_squares.h>
#include <datamunge/linalg/dense_matrix.hpp>

#include <cstddef>
#include <type_traits>
#include <vector>

namespace datamunge::linalg::decomp_detail {

/// @brief True for the element types with C factorizations (double, float, long double).
template <typename T>
inline constexpr bool has_c =
    std::is_same_v<T, double> || std::is_same_v<T, float> || std::is_same_v<T, long double>;

/// @brief The C kernels and view types for element type T (specialized for has_c types).
template <typename T>
struct C;

/// @brief Specializes C<TYPE> for view suffix S.
#define DATAMUNGE_DECOMP_C(TYPE, S)                                                                    \
    template <>                                                                                        \
    struct C<TYPE> {                                                                                   \
        using cmat = datamunge_cmat_##S;                                                               \
        using mat  = datamunge_mat_##S;                                                                \
        using cvec = datamunge_cvec_##S;                                                               \
        using vec  = datamunge_vec_##S;                                                                \
        static constexpr auto cholesky             = &datamunge_linalg_cholesky_##S;                    \
        static constexpr auto cholesky_solve       = &datamunge_linalg_CholeskyDecomposition_solve_##S; \
        static constexpr auto cholesky_solve_matrix =                                                  \
            &datamunge_linalg_CholeskyDecomposition_solve_matrix_##S;                                  \
        static constexpr auto cholesky_det         = &datamunge_linalg_CholeskyDecomposition_det_##S;   \
        static constexpr auto lu                   = &datamunge_linalg_lu_##S;                          \
        static constexpr auto lu_solve             = &datamunge_linalg_LUDecomposition_solve_##S;       \
        static constexpr auto lu_solve_matrix      = &datamunge_linalg_LUDecomposition_solve_matrix_##S; \
        static constexpr auto lu_inverse           = &datamunge_linalg_LUDecomposition_inverse_##S;     \
        static constexpr auto lu_det               = &datamunge_linalg_LUDecomposition_det_##S;         \
        static constexpr auto qr                   = &datamunge_linalg_qr_##S;                          \
        static constexpr auto qr_rank_threshold    = &datamunge_linalg_QRDecomposition_rank_threshold_##S; \
        static constexpr auto qr_solve             = &datamunge_linalg_QRDecomposition_solve_##S;       \
        static constexpr auto qr_solve_matrix      = &datamunge_linalg_QRDecomposition_solve_matrix_##S; \
        static constexpr auto qr_is_full_rank      = &datamunge_linalg_QRDecomposition_is_full_rank_##S; \
        static constexpr auto qr_r_inverse         = &datamunge_linalg_QRDecomposition_r_inverse_##S;   \
        static constexpr auto svd                  = &datamunge_linalg_svd_##S;                         \
        static constexpr auto svd_rank             = &datamunge_linalg_SVDDecomposition_rank_##S;       \
        static constexpr auto svd_condition_number =                                                   \
            &datamunge_linalg_SVDDecomposition_condition_number_##S;                                   \
        static constexpr auto svd_solve            = &datamunge_linalg_SVDDecomposition_solve_##S;      \
        static constexpr auto svd_pseudo_inverse   = &datamunge_linalg_SVDDecomposition_pseudo_inverse_##S; \
        static constexpr auto svd_reconstruct      = &datamunge_linalg_SVDDecomposition_reconstruct_##S; \
        static constexpr auto jacobi_eigen         = &datamunge_linalg_jacobi_eigen_##S;                \
        static constexpr auto symmetric_eigen      = &datamunge_linalg_symmetric_eigen_##S;             \
        static constexpr auto gram                 = &datamunge_linalg_gram_##S;                        \
        static constexpr auto least_squares        = &datamunge_linalg_least_squares_##S;               \
        static constexpr auto relative_error       = &datamunge_linalg_relative_error_##S;              \
        static constexpr auto backward_error       = &datamunge_linalg_backward_error_##S;              \
        static constexpr auto vandermonde          = &datamunge_linalg_vandermonde_##S;                 \
        static constexpr auto equilibrate_columns  = &datamunge_linalg_equilibrate_columns_##S;         \
        static constexpr auto standardize_columns  = &datamunge_linalg_standardize_columns_##S;         \
        static constexpr auto correlation_matrix   = &datamunge_linalg_correlation_matrix_##S;          \
    }
DATAMUNGE_DECOMP_C(double, f64);
DATAMUNGE_DECOMP_C(float, f32);
DATAMUNGE_DECOMP_C(long double, ld);
#undef DATAMUNGE_DECOMP_C

/// @brief Read-only row-major view of a dense matrix.
template <typename T>
typename C<T>::cmat cview(const DenseMatrix<T>& m) {
    return {m.data().data(), m.rows(), m.cols(), static_cast<std::ptrdiff_t>(m.cols()), 1};
}

/// @brief Mutable row-major view of a dense matrix.
template <typename T>
typename C<T>::mat view(DenseMatrix<T>& m) {
    return {m.data().data(), m.rows(), m.cols(), static_cast<std::ptrdiff_t>(m.cols()), 1};
}

/// @brief Read-only contiguous view of a vector.
template <typename T>
typename C<T>::cvec cview(const std::vector<T>& v) {
    return {v.data(), v.size(), 1};
}

/// @brief Mutable contiguous view of a vector.
template <typename T>
typename C<T>::vec view(std::vector<T>& v) {
    return {v.data(), v.size(), 1};
}

} // namespace datamunge::linalg::decomp_detail
