/** @file tooth_growth.c
 *  @brief Original observations of the built-in guinea pig tooth growth dataset. */
#include <datamunge/datasets/tooth_growth.h>

/** @brief Odontoblast lengths in source order. */
static const double lengths[] = {
    4.2, 11.5, 7.3, 5.8, 6.4, 10, 11.2, 11.2, 5.2, 7,
    16.5, 16.5, 15.2, 17.3, 22.5, 17.3, 13.6, 14.5, 18.8, 15.5,
    23.6, 18.5, 33.9, 25.5, 26.4, 32.5, 26.7, 21.5, 23.3, 29.5,
    15.2, 21.5, 17.6, 9.7, 14.5, 10, 8.2, 9.4, 16.5, 9.7,
    19.7, 23.3, 23.6, 26.4, 20, 25.2, 25.8, 21.2, 14.5, 27.3,
    25.5, 26.4, 22.4, 24.5, 24.8, 30.9, 26.4, 27.3, 29.4, 23,
};

/** @brief Supplement codes in source order. */
static const char* const supplements[] = {
    "VC", "VC", "VC", "VC", "VC", "VC", "VC", "VC", "VC", "VC",
    "VC", "VC", "VC", "VC", "VC", "VC", "VC", "VC", "VC", "VC",
    "VC", "VC", "VC", "VC", "VC", "VC", "VC", "VC", "VC", "VC",
    "OJ", "OJ", "OJ", "OJ", "OJ", "OJ", "OJ", "OJ", "OJ", "OJ",
    "OJ", "OJ", "OJ", "OJ", "OJ", "OJ", "OJ", "OJ", "OJ", "OJ",
    "OJ", "OJ", "OJ", "OJ", "OJ", "OJ", "OJ", "OJ", "OJ", "OJ",
};

/** @brief Vitamin C doses in source order. */
static const double doses[] = {
    0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
};

datamunge_datasets_ToothGrowthData datamunge_datasets_tooth_growth_data(void) {
  return (datamunge_datasets_ToothGrowthData){
      sizeof lengths / sizeof lengths[0], lengths, supplements, doses};
}
