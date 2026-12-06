/** @file midpoint_uniform.h
 *  @brief Deterministic local-MT19937 midpoint draws. C++: midpoint_uniform.hpp. */
#ifndef DATAMUNGE_NN_MIDPOINT_UNIFORM_H
#define DATAMUNGE_NN_MIDPOINT_UNIFORM_H

#include <datamunge/nn/dtype.h>

DATAMUNGE_C_BEGIN

/** @brief Write a row-major matrix of uniform midpoint draws from a local MT19937 stream.
 *  Each coordinate uses one raw word and the double-precision transform
 *  (word + 0.5) / 2^32, with a final cast for Float32. The Double result lies
 *  strictly inside (0, 1). The Float32 result may round to 1.
 *  @param rows Positive row count.
 *  @param columns Positive column count. The product with rows must fit in int64.
 *  @param seed Explicit seed. The call uses no shared generator.
 *  @param dtype DATAMUNGE_NN_FLOAT32 or DATAMUNGE_NN_FLOAT64.
 *  @param out Writable packed array of rows times columns elements of dtype.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  float uniforms[6];
 *  datamunge_nn_midpoint_uniform(3, 2, 6601, DATAMUNGE_NN_FLOAT32, uniforms);
 *  @endcode
 *  @see datamunge_nn_random_fill() */
DATAMUNGE_C_API datamunge_status datamunge_nn_midpoint_uniform(
    int64_t rows, int64_t columns, uint32_t seed, int dtype, void* out);

DATAMUNGE_C_END
#endif
