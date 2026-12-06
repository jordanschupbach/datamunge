/** @file generators_impl.h
 *  @brief Distribution compatibility adapter for the historical C++ Swiss roll. */
#ifndef DATAMUNGE_DATASETS_GENERATORS_IMPL_H
#define DATAMUNGE_DATASETS_GENERATORS_IMPL_H

#include <datamunge/datasets/generators.h>

DATAMUNGE_C_BEGIN

/** @brief Draw one value from the selected compatibility distribution.
 *  @param state Borrowed distribution state.
 *  @param value Receives a uniform or standard normal draw.
 *  @return DATAMUNGE_OK or a callback error. */
typedef datamunge_status (*datamunge_datasets_SwissRollDraw)(void* state, double* value);

/** @brief Generate the historical MT Swiss-roll geometry from a supplied distribution mapping.
 *  @param n Number of points.
 *  @param noise Finite nonnegative coordinate noise.
 *  @param uniform Draws values in [0,1).
 *  @param normal Draws standard normal values, called only for positive noise.
 *  @param state Context for both callbacks.
 *  @param out Receives the owned column-major result.
 *  @return The statuses of datamunge_datasets_swiss_roll_engine() or a callback error. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_swiss_roll_with_draws(
    size_t n, double noise, datamunge_datasets_SwissRollDraw uniform,
    datamunge_datasets_SwissRollDraw normal, void* state, datamunge_mat_f64* out);

DATAMUNGE_C_END
#endif
