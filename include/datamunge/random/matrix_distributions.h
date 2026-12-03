/** @file matrix_distributions.h
 *  @brief Wishart and inverse-Wishart log densities and Bartlett samplers over row-major
 *         matrix views.
 *
 *  Errors (DATAMUNGE_INVALID_ARGUMENT unless noted) carry the C++ messages: "Wishart: degrees
 *  of freedom must be finite and greater than dimension minus one", "Wishart: matrices must be
 *  nonempty and square", "... finite symmetric entries", "... positive definite"; samplers
 *  give DATAMUNGE_OVERFLOW when a draw leaves the double range. C++:
 *  datamunge/random/matrix_distributions.hpp.
 */
#ifndef DATAMUNGE_RANDOM_MATRIX_DISTRIBUTIONS_H
#define DATAMUNGE_RANDOM_MATRIX_DISTRIBUTIONS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <datamunge/random/random.h>

DATAMUNGE_C_BEGIN

/** @brief Wishart(df, scale) log density at @p value. */
DATAMUNGE_C_API datamunge_status datamunge_random_wishart_log_pdf(datamunge_cmat_f64 value, double df,
                                                                 datamunge_cmat_f64 scale, double* out);
/** @brief Inverse-Wishart(df, scale) log density at @p value. */
DATAMUNGE_C_API datamunge_status datamunge_random_inverse_wishart_log_pdf(datamunge_cmat_f64 value, double df,
                                                                         datamunge_cmat_f64 scale, double* out);
/** @brief Wishart(df, scale) draw into @p out (n x n). */
DATAMUNGE_C_API datamunge_status datamunge_random_wishart_sample(datamunge_random_Source* source, double df,
                                                                datamunge_cmat_f64 scale, datamunge_mat_f64 out);
/** @brief Inverse-Wishart(df, scale) draw into @p out (n x n). */
DATAMUNGE_C_API datamunge_status datamunge_random_inverse_wishart_sample(datamunge_random_Source* source, double df,
                                                                        datamunge_cmat_f64 scale,
                                                                        datamunge_mat_f64 out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_RANDOM_MATRIX_DISTRIBUTIONS_H */
