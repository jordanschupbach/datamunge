/** @file iris.h
 *  @brief Borrowed column data for the built-in Iris dataset.
 *
 *  C++: datamunge::datasets::iris() adapts these arrays to an owned DataFrame. */
#ifndef DATAMUNGE_DATASETS_IRIS_H
#define DATAMUNGE_DATASETS_IRIS_H

#include <datamunge/base/text.h>

DATAMUNGE_C_BEGIN

/** @brief Species of a row in the built-in Iris dataset. */
typedef enum datamunge_datasets_IrisSpecies {
  DATAMUNGE_DATASETS_IRIS_SETOSA     = 0, /**< Setosa. */
  DATAMUNGE_DATASETS_IRIS_VERSICOLOR = 1, /**< Versicolor. */
  DATAMUNGE_DATASETS_IRIS_VIRGINICA  = 2, /**< Virginica. */
  DATAMUNGE_DATASETS_IRIS_UNKNOWN    = 3  /**< Row outside the dataset. */
} datamunge_datasets_IrisSpecies;

/** @brief Four immutable measurement columns in the original row order. */
typedef struct datamunge_datasets_IrisData {
  size_t        rows;         /**< Number of entries in each column (150). */
  const double* sepal_length; /**< Sepal length in centimeters. */
  const double* sepal_width;  /**< Sepal width in centimeters. */
  const double* petal_length; /**< Petal length in centimeters. */
  const double* petal_width;  /**< Petal width in centimeters. */
} datamunge_datasets_IrisData;

/** @brief Get the built-in measurements, valid for the lifetime of the library.
 *  @return Borrowed, immutable column arrays. The caller does not release them. */
DATAMUNGE_C_API datamunge_datasets_IrisData datamunge_datasets_iris_data(void);

/** @brief Identify the species of a row in the built-in dataset.
 *  @param row Zero-based row index.
 *  @return Its species, or DATAMUNGE_DATASETS_IRIS_UNKNOWN if the row is out of range. */
DATAMUNGE_C_API datamunge_datasets_IrisSpecies datamunge_datasets_iris_species(size_t row);

/** @brief Convert an Iris species to the lowercase species name.
 *  @param species Species code.
 *  @return Static text, empty for an unknown code. */
DATAMUNGE_C_API datamunge_text
datamunge_datasets_iris_species_name(datamunge_datasets_IrisSpecies species);

DATAMUNGE_C_END
#endif
