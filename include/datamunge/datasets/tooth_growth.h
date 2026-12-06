/** @file tooth_growth.h
 *  @brief Borrowed columns of the built-in guinea pig tooth growth dataset.
 *
 *  C++: datamunge::datasets::tooth_growth() copies these columns into a DataFrame. */
#ifndef DATAMUNGE_DATASETS_TOOTH_GROWTH_H
#define DATAMUNGE_DATASETS_TOOTH_GROWTH_H

#include <stddef.h>
#include <datamunge/base/export.h>

DATAMUNGE_C_BEGIN

/** @brief Immutable columns in the original R ToothGrowth row order. */
typedef struct datamunge_datasets_ToothGrowthData {
  size_t rows;                   /**< Entries per column (60). */
  const double* length;          /**< Odontoblast length. */
  const char* const* supplement; /**< "VC" for ascorbic acid or "OJ" for orange juice. */
  const double* dose;            /**< Vitamin C dose in mg/day. */
} datamunge_datasets_ToothGrowthData;

/** @brief Borrow Crampton's measurements as distributed in R's ToothGrowth dataset.
 *
 *  The first 30 rows use ascorbic acid and the last 30 use orange juice. Within
 *  each supplement the rows are grouped in tens by dose (0.5, 1 and 2 mg/day).
 *  All observations are present.
 *
 *  @return Borrowed columns valid for the lifetime of the library.
 *  @par Example
 *  @code
 *  datamunge_datasets_ToothGrowthData data = datamunge_datasets_tooth_growth_data();
 *  printf("%s %.1f %.1f\n", data.supplement[0], data.dose[0], data.length[0]);
 *  // VC 0.5 4.2
 *  @endcode
 *  @see datamunge_datasets_iris_data() */
DATAMUNGE_C_API datamunge_datasets_ToothGrowthData datamunge_datasets_tooth_growth_data(void);

DATAMUNGE_C_END
#endif
