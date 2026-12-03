/** @file structured_svm_analysis.h
 *  @brief Seeded three-class Gaussian cohorts and decision-grid predictions for two-feature
 *         multiclass SVM models.
 *
 *  C++: datamunge/algorithms/structured_svm_analysis.hpp wraps this API
 *  (datamunge::algorithms::structured_svm_example_cohort, structured_svm_regions).
 */
#ifndef DATAMUNGE_ALGORITHMS_STRUCTURED_SVM_ANALYSIS_H
#define DATAMUNGE_ALGORITHMS_STRUCTURED_SVM_ANALYSIS_H

#include <datamunge/algorithms/structured_svm.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief A cohort of two-feature rows in class order. Release with
 *  datamunge_algorithms_StructuredSVMCohort_free(). */
typedef struct datamunge_algorithms_StructuredSVMCohort {
  double* features; /**< Row-major rows x 2 features. */
  int* labels;      /**< Generating class 0, 1, 2 of each row. */
  size_t rows;      /**< Number of rows (3 * per_class). */
} datamunge_algorithms_StructuredSVMCohort;

/** @brief Grid points grouped by predicted class. Release with
 *  datamunge_algorithms_StructuredSVMRegions_free(). */
typedef struct datamunge_algorithms_StructuredSVMRegions {
  double* x;          /**< x coordinates, class 0 first, grid order within a class. */
  double* y;          /**< Matching y coordinates. */
  size_t* counts;     /**< Points per class (num_classes entries). */
  size_t num_classes; /**< Number of classes. */
  size_t points;      /**< Total points (sum of counts). */
} datamunge_algorithms_StructuredSVMRegions;

/** @brief Releases a cohort's arrays and zeroes it (NULL is ignored).
 *  @param cohort The cohort. */
DATAMUNGE_C_API void datamunge_algorithms_StructuredSVMCohort_free(datamunge_algorithms_StructuredSVMCohort* cohort);

/** @brief Releases a region set's arrays and zeroes it (NULL is ignored).
 *  @param regions The regions. */
DATAMUNGE_C_API void datamunge_algorithms_StructuredSVMRegions_free(datamunge_algorithms_StructuredSVMRegions* regions);

/** @brief Three Gaussian clusters centred at (0,0), (6,0), (3,6) with standard deviation 0.5.
 *
 *  Draws come from MT19937-64 seeded with @p seed through datamunge_random_normal_scaled(), x then y
 *  for each row, rows in class order.
 *  @param per_class Rows per class (at most 100000).
 *  @param seed Engine seed.
 *  @param[out] out The cohort; untouched on error.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("SVM cohort count"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_structured_svm_example_cohort(
    size_t per_class, uint64_t seed, datamunge_algorithms_StructuredSVMCohort* out);

/** @brief Predicts every point of the inclusive square grid [low, high]^2 with @p points per axis.
 *
 *  Coordinates are lerp(low, high, i / (points - 1)) (P0811R3 lerp); x varies slowest.
 *  @param model A two-feature model.
 *  @param low Finite lower endpoint.
 *  @param high Finite upper endpoint (greater than @p low).
 *  @param points Points per axis, 2..1000.
 *  @param[out] out The grouped points; untouched on error.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("SVM two-dimensional grid" and the model errors of
 *          datamunge_algorithms_structured_svm_predict()); DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_structured_svm_regions(
    const datamunge_algorithms_StructuredSVMModelView* model, double low, double high, size_t points,
    datamunge_algorithms_StructuredSVMRegions* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_STRUCTURED_SVM_ANALYSIS_H */
