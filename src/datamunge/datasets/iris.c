/** @file iris.c
 *  @brief Built-in Iris measurements and species in the original dataset order. */
#include <datamunge/datasets/iris.h>

/** @brief Sepal length in centimeters, in canonical row order. */
static const double sepal_length[] = {
    5.1, 4.9, 4.7, 4.6, 5, 5.4, 4.6, 5, 4.4, 4.9,
    5.4, 4.8, 4.8, 4.3, 5.8, 5.7, 5.4, 5.1, 5.7, 5.1,
    5.4, 5.1, 4.6, 5.1, 4.8, 5, 5, 5.2, 5.2, 4.7,
    4.8, 5.4, 5.2, 5.5, 4.9, 5, 5.5, 4.9, 4.4, 5.1,
    5, 4.5, 4.4, 5, 5.1, 4.8, 5.1, 4.6, 5.3, 5,
    7, 6.4, 6.9, 5.5, 6.5, 5.7, 6.3, 4.9, 6.6, 5.2,
    5, 5.9, 6, 6.1, 5.6, 6.7, 5.6, 5.8, 6.2, 5.6,
    5.9, 6.1, 6.3, 6.1, 6.4, 6.6, 6.8, 6.7, 6, 5.7,
    5.5, 5.5, 5.8, 6, 5.4, 6, 6.7, 6.3, 5.6, 5.5,
    5.5, 6.1, 5.8, 5, 5.6, 5.7, 5.7, 6.2, 5.1, 5.7,
    6.3, 5.8, 7.1, 6.3, 6.5, 7.6, 4.9, 7.3, 6.7, 7.2,
    6.5, 6.4, 6.8, 5.7, 5.8, 6.4, 6.5, 7.7, 7.7, 6,
    6.9, 5.6, 7.7, 6.3, 6.7, 7.2, 6.2, 6.1, 6.4, 7.2,
    7.4, 7.9, 6.4, 6.3, 6.1, 7.7, 6.3, 6.4, 6, 6.9,
    6.7, 6.9, 5.8, 6.8, 6.7, 6.7, 6.3, 6.5, 6.2, 5.9,
};

/** @brief Sepal width in centimeters, in canonical row order. */
static const double sepal_width[] = {
    3.5, 3, 3.2, 3.1, 3.6, 3.9, 3.4, 3.4, 2.9, 3.1,
    3.7, 3.4, 3, 3, 4, 4.4, 3.9, 3.5, 3.8, 3.8,
    3.4, 3.7, 3.6, 3.3, 3.4, 3, 3.4, 3.5, 3.4, 3.2,
    3.1, 3.4, 4.1, 4.2, 3.1, 3.2, 3.5, 3.6, 3, 3.4,
    3.5, 2.3, 3.2, 3.5, 3.8, 3, 3.8, 3.2, 3.7, 3.3,
    3.2, 3.2, 3.1, 2.3, 2.8, 2.8, 3.3, 2.4, 2.9, 2.7,
    2, 3, 2.2, 2.9, 2.9, 3.1, 3, 2.7, 2.2, 2.5,
    3.2, 2.8, 2.5, 2.8, 2.9, 3, 2.8, 3, 2.9, 2.6,
    2.4, 2.4, 2.7, 2.7, 3, 3.4, 3.1, 2.3, 3, 2.5,
    2.6, 3, 2.6, 2.3, 2.7, 3, 2.9, 2.9, 2.5, 2.8,
    3.3, 2.7, 3, 2.9, 3, 3, 2.5, 2.9, 2.5, 3.6,
    3.2, 2.7, 3, 2.5, 2.8, 3.2, 3, 3.8, 2.6, 2.2,
    3.2, 2.8, 2.8, 2.7, 3.3, 3.2, 2.8, 3, 2.8, 3,
    2.8, 3.8, 2.8, 2.8, 2.6, 3, 3.4, 3.1, 3, 3.1,
    3.1, 3.1, 2.7, 3.2, 3.3, 3, 2.5, 3, 3.4, 3,
};

/** @brief Petal length in centimeters, in canonical row order. */
static const double petal_length[] = {
    1.4, 1.4, 1.3, 1.5, 1.4, 1.7, 1.4, 1.5, 1.4, 1.5,
    1.5, 1.6, 1.4, 1.1, 1.2, 1.5, 1.3, 1.4, 1.7, 1.5,
    1.7, 1.5, 1, 1.7, 1.9, 1.6, 1.6, 1.5, 1.4, 1.6,
    1.6, 1.5, 1.5, 1.4, 1.5, 1.2, 1.3, 1.4, 1.3, 1.5,
    1.3, 1.3, 1.3, 1.6, 1.9, 1.4, 1.6, 1.4, 1.5, 1.4,
    4.7, 4.5, 4.9, 4, 4.6, 4.5, 4.7, 3.3, 4.6, 3.9,
    3.5, 4.2, 4, 4.7, 3.6, 4.4, 4.5, 4.1, 4.5, 3.9,
    4.8, 4, 4.9, 4.7, 4.3, 4.4, 4.8, 5, 4.5, 3.5,
    3.8, 3.7, 3.9, 5.1, 4.5, 4.5, 4.7, 4.4, 4.1, 4,
    4.4, 4.6, 4, 3.3, 4.2, 4.2, 4.2, 4.3, 3, 4.1,
    6, 5.1, 5.9, 5.6, 5.8, 6.6, 4.5, 6.3, 5.8, 6.1,
    5.1, 5.3, 5.5, 5, 5.1, 5.3, 5.5, 6.7, 6.9, 5,
    5.7, 4.9, 6.7, 4.9, 5.7, 6, 4.8, 4.9, 5.6, 5.8,
    6.1, 6.4, 5.6, 5.1, 5.6, 6.1, 5.6, 5.5, 4.8, 5.4,
    5.6, 5.1, 5.1, 5.9, 5.7, 5.2, 5, 5.2, 5.4, 5.1,
};

/** @brief Petal width in centimeters, in canonical row order. */
static const double petal_width[] = {
    0.2, 0.2, 0.2, 0.2, 0.2, 0.4, 0.3, 0.2, 0.2, 0.1,
    0.2, 0.2, 0.1, 0.1, 0.2, 0.4, 0.4, 0.3, 0.3, 0.3,
    0.2, 0.4, 0.2, 0.5, 0.2, 0.2, 0.4, 0.2, 0.2, 0.2,
    0.2, 0.4, 0.1, 0.2, 0.2, 0.2, 0.2, 0.1, 0.2, 0.2,
    0.3, 0.3, 0.2, 0.6, 0.4, 0.3, 0.2, 0.2, 0.2, 0.2,
    1.4, 1.5, 1.5, 1.3, 1.5, 1.3, 1.6, 1, 1.3, 1.4,
    1, 1.5, 1, 1.4, 1.3, 1.4, 1.5, 1, 1.5, 1.1,
    1.8, 1.3, 1.5, 1.2, 1.3, 1.4, 1.4, 1.7, 1.5, 1,
    1.1, 1, 1.2, 1.6, 1.5, 1.6, 1.5, 1.3, 1.3, 1.3,
    1.2, 1.4, 1.2, 1, 1.3, 1.2, 1.3, 1.3, 1.1, 1.3,
    2.5, 1.9, 2.1, 1.8, 2.2, 2.1, 1.7, 1.8, 1.8, 2.5,
    2, 1.9, 2.1, 2, 2.4, 2.3, 1.8, 2.2, 2.3, 1.5,
    2.3, 2, 2, 1.8, 2.1, 1.8, 1.8, 1.8, 2.1, 1.6,
    1.9, 2, 2.2, 1.5, 1.4, 2.3, 2.4, 1.8, 1.8, 2.1,
    2.4, 2.3, 1.9, 2.3, 2.5, 2.3, 1.9, 2, 2.3, 1.8,
};

enum { ROWS_PER_SPECIES = 50, SPECIES = 3, IRIS_ROWS = ROWS_PER_SPECIES * SPECIES };
_Static_assert(sizeof sepal_length / sizeof *sepal_length == IRIS_ROWS, "Iris sepal length");
_Static_assert(sizeof sepal_width / sizeof *sepal_width == IRIS_ROWS, "Iris sepal width");
_Static_assert(sizeof petal_length / sizeof *petal_length == IRIS_ROWS, "Iris petal length");
_Static_assert(sizeof petal_width / sizeof *petal_width == IRIS_ROWS, "Iris petal width");

datamunge_datasets_IrisData datamunge_datasets_iris_data(void) {
  return (datamunge_datasets_IrisData){IRIS_ROWS, sepal_length, sepal_width, petal_length, petal_width};
}

datamunge_datasets_IrisSpecies datamunge_datasets_iris_species(size_t row) {
  return row < IRIS_ROWS ? (datamunge_datasets_IrisSpecies)(row / ROWS_PER_SPECIES) :
                          DATAMUNGE_DATASETS_IRIS_UNKNOWN;
}

datamunge_text datamunge_datasets_iris_species_name(datamunge_datasets_IrisSpecies species) {
  static const datamunge_text names[SPECIES] = {{"setosa", 6}, {"versicolor", 10}, {"virginica", 9}};
  return (unsigned int)species < SPECIES ? names[species] : (datamunge_text){"", 0};
}
