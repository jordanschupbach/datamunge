/** @file linear_model_spaces.h
 *  @brief Private column bases and nesting checks for full and reduced linear models, in long
 *         double.
 *  Library-internal (not installed). C++: linear_model_spaces.hpp wraps it.
 */
#ifndef DATAMUNGE_STATS_LINEAR_MODEL_SPACES_H
#define DATAMUNGE_STATS_LINEAR_MODEL_SPACES_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Orthonormal column basis of @p design after scaling each column by its largest
 *         absolute value: the left singular vectors of the scaled design.
 *  @param design  rows x cols design.
 *  @param method  Prefix of error messages.
 *  @param basis   Output, rows x cols (untouched when cols is 0).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("<method>: dense design exceeds storage capacity");
 *          DATAMUNGE_INVALID_ARGUMENT ("<method>: zero design column", "<method>: aliased design");
 *          DATAMUNGE_RUNTIME_ERROR ("<method>: design factorization failed"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_orthonormal_design(datamunge_cmat_f64 design, datamunge_text method,
                                                                   datamunge_mat_ld basis);

/** @brief Coordinates full^T reduced of the reduced basis in the full basis, rejecting a reduced
 *         model that is not nested in the full one.
 *  @param full         rows x p orthonormal basis.
 *  @param reduced      rows x q orthonormal basis.
 *  @param method       Prefix of error messages.
 *  @param coordinates  Output, p x q.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("<method>: reduced design must be nested in the
 *          full design", or a shape error of the matrix products); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_nested_coordinates(datamunge_cmat_ld full, datamunge_cmat_ld reduced,
                                                                   datamunge_text method,
                                                                   datamunge_mat_ld coordinates);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_LINEAR_MODEL_SPACES_H */
