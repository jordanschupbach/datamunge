/** @file penguins.h
 *  @brief Borrowed columns of the Palmer Archipelago penguin dataset.
 *
 *  C++: datamunge::datasets::penguins() adapts these columns to an owned DataFrame. */
#ifndef DATAMUNGE_DATASETS_PENGUINS_H
#define DATAMUNGE_DATASETS_PENGUINS_H

#include <datamunge/base/export.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Immutable columns in the original palmerpenguins row order. */
typedef struct datamunge_datasets_PenguinData {
  size_t rows;                 /**< Number of entries in each column (344). */
  const char* const* species;  /**< Adelie, Chinstrap or Gentoo. */
  const char* const* island;   /**< Island on which the penguin was observed. */
  const double* bill_length;   /**< Bill length in millimeters, NaN when missing. */
  const double* bill_depth;    /**< Bill depth in millimeters, NaN when missing. */
  const double* flipper_length; /**< Flipper length in millimeters, NaN when missing. */
  const double* body_mass;      /**< Body mass in grams, NaN when missing. */
  const char* const* sex;       /**< "male", "female" or NULL for missing data. */
  const double* year;           /**< Year of observation (2007, 2008 or 2009). */
} datamunge_datasets_PenguinData;

/** @brief Borrow the built-in data from R's palmerpenguins penguins table.
 *
 *  The four measurement columns each contain two missing values. The sex
 *  column has 11 missing values. The other columns are complete.
 *
 *  @return Columns valid for the lifetime of the library.
 *  @par Example
 *  @code
 *  datamunge_datasets_PenguinData data = datamunge_datasets_penguins_data();
 *  printf("%s %.1f\n", data.species[0], data.bill_length[0]);  // Adelie 39.1
 *  @endcode
 *  @see datamunge_datasets_iris_data() */
DATAMUNGE_C_API datamunge_datasets_PenguinData datamunge_datasets_penguins_data(void);

DATAMUNGE_C_END
#endif
