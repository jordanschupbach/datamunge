/** @file params.h
 *  @brief Native weight initializers for contiguous tensors. */
#ifndef DATAMUNGE_NN_PARAMS_H
#define DATAMUNGE_NN_PARAMS_H

#include <datamunge/base/text.h>
#include <datamunge/nn/dtype.h>
#include <datamunge/nn/random.h>
#include <datamunge/nn/shape.h>

DATAMUNGE_C_BEGIN

/** @brief Select the random distribution and fan scaling for a weight initializer. */
typedef enum datamunge_nn_InitializerKind {
  DATAMUNGE_NN_INIT_UNIFORM = DATAMUNGE_NN_UNIFORM, /**< Uniform on the supplied interval. */
  DATAMUNGE_NN_INIT_NORMAL  = DATAMUNGE_NN_NORMAL,  /**< Normal with supplied mean and deviation. */
  DATAMUNGE_NN_INIT_TRUNCATED_NORMAL =
      DATAMUNGE_NN_TRUNCATED_NORMAL, /**< Normal rejecting samples over two deviations away. */
  DATAMUNGE_NN_INIT_GLOROT_UNIFORM,  /**< Uniform with variance 2 / (fan_in + fan_out). */
  DATAMUNGE_NN_INIT_GLOROT_NORMAL,   /**< Normal with variance 2 / (fan_in + fan_out). */
  DATAMUNGE_NN_INIT_HE_UNIFORM,      /**< Uniform with variance 2 / fan_in. */
  DATAMUNGE_NN_INIT_HE_NORMAL,       /**< Normal with variance 2 / fan_in. */
  DATAMUNGE_NN_INIT_LECUN_UNIFORM,   /**< Uniform with variance 1 / fan_in. */
  DATAMUNGE_NN_INIT_LECUN_NORMAL     /**< Normal with variance 1 / fan_in. */
} datamunge_nn_InitializerKind;

/** @brief Compute input and output fans from trailing tensor axes.
 *
 *  Rank zero gives (1, 1). Rank one gives the length twice. In higher ranks
 *  the preceding dimensions are the receptive field and multiply both fans.
 *  @param shape Weight dimensions.
 *  @param in Receives fan-in.
 *  @param out Receives fan-out. Use storage distinct from in.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for missing buffers.
 *  @par Example
 *  @code{.c}
 *  const int64_t dims[] = {3, 3, 4, 8};
 *  double in, out;
 *  datamunge_nn_initializer_fans((datamunge_nn_ShapeSpan){dims, 4}, &in, &out);
 *  // in = 36, out = 72.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status
datamunge_nn_initializer_fans(datamunge_nn_ShapeSpan shape, double* in, double* out);

/** @brief Fill packed weights from the supplied random stream.
 *
 *  Uses the same draw order as the scalar generator. Explicit sampler parameters
 *  are passed through to the sampler.
 *  @param kind Distribution and fan scaling.
 *  @param shape Output shape.
 *  @param dtype Float32 or Float64.
 *  @param first Uniform lower bound or normal mean. Ignored for fan-scaled kinds.
 *  @param second Uniform upper bound or normal standard deviation. Ignored for fan-scaled kinds.
 *  @param generator Seeded mutable random stream.
 *  @param output Caller-owned writable buffer. May be null for zero elements.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_Generator rng;
 *  datamunge_nn_Generator_seed(&rng, 13);
 *  const int64_t shape[] = {2, 3};
 *  float weights[6];
 *  datamunge_nn_initializer_fill(DATAMUNGE_NN_INIT_HE_NORMAL,
 *      (datamunge_nn_ShapeSpan){shape, 2}, DATAMUNGE_NN_FLOAT32, 0, 0, &rng, weights);
 *  @endcode
 *  @par References
 *  - Glorot and Bengio (2010), https://proceedings.mlr.press/v9/glorot10a.html
 *  - He et al. (2015), https://arxiv.org/abs/1502.01852
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_initializer_fill(
    datamunge_nn_InitializerKind kind,
    datamunge_nn_ShapeSpan       shape,
    int                          dtype,
    double                       first,
    double                       second,
    datamunge_nn_Generator*      generator,
    void*                        output);

/** @brief Fill weights using the sign-corrected QR factor of Gaussian samples.
 *
 *  The last axis is the column axis, and all earlier axes are collapsed into
 *  rows. The smaller dimension gives the number of orthogonal vectors.
 *  @param shape Output dimensions with at least two axes.
 *  @param gain Multiplier for the resulting vectors.
 *  @param generator Seeded mutable random stream.
 *  @param output Caller-owned packed double buffer, nullable when empty.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_Generator rng;
 *  datamunge_nn_Generator_seed(&rng, 13);
 *  const int64_t shape[] = {2, 3};
 *  double weights[6];
 *  datamunge_nn_initializer_orthogonal(
 *      (datamunge_nn_ShapeSpan){shape, 2}, 1, &rng, weights);
 *  // The two rows have unit norm and zero dot product to roundoff.
 *  @endcode
 *  @par References
 *  - Mezzadri (2007), https://arxiv.org/abs/math-ph/0609050
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_initializer_orthogonal(
    datamunge_nn_ShapeSpan  shape,
    double                  gain,
    datamunge_nn_Generator* generator,
    double*                 output);

/** @brief Borrow the name bytes at a creation-order index.
 *  The returned bytes must remain valid until this operation returns.
 */
typedef datamunge_text (*datamunge_nn_ParameterNameAt)(const void* user, size_t index);

/** @brief Read-only name index over caller-owned ordered keys and buckets.
 *  Use datamunge_nn_parameter_index_rebuild() to populate the buckets. Each
 *  nonzero bucket holds the creation-order index plus one.
 */
typedef struct datamunge_nn_ParameterNames {
  const size_t* buckets;  /**< Table containing the indexed keys. */
  size_t        capacity; /**< Power-of-two bucket count, or zero for an empty table. */
  size_t        size;     /**< Number of ordered names. */
  datamunge_nn_ParameterNameAt name_at; /**< Borrow a name by its creation-order index. */
  const void*                  user;    /**< Caller data for name_at. */
} datamunge_nn_ParameterNames;

/** @brief Choose a bucket capacity that keeps the load at or below one half.
 *  @param current Existing capacity, zero or a power of two.
 *  @param size Number of names to accommodate.
 *  @param capacity Receives the capacity in buckets.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  size_t capacity;
 *  datamunge_nn_parameter_index_capacity(0, 3, &capacity); // capacity = 32.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status
datamunge_nn_parameter_index_capacity(size_t current, size_t size, size_t* capacity);

/** @brief Populate a new table from the names in creation order.
 *  @param buckets Caller-owned table, approximately twice as large as the name list.
 *  @param capacity Capacity in buckets, from datamunge_nn_parameter_index_capacity().
 *  @param size Number of names to index.
 *  @param name_at Callback returning a distinct name for each index in [0, size).
 *  @param user Caller data for name_at.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  size_t buckets[32];
 *  datamunge_nn_parameter_index_rebuild(buckets, 32, 0, NULL, NULL);
 *  // All buckets are empty.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_parameter_index_rebuild(
    size_t*                      buckets,
    size_t                       capacity,
    size_t                       size,
    datamunge_nn_ParameterNameAt name_at,
    const void*                  user);

/** @brief Find a parameter by exact name bytes, including any embedded NUL.
 *  An absent name returns names->size and the first empty bucket. A zero-capacity
 *  table returns bucket zero so the caller can allocate the first table.
 *  @param names Index built with datamunge_nn_parameter_index_rebuild().
 *  @param key Borrowed name bytes.
 *  @param index Receives the creation-order index or names->size when absent.
 *  @param bucket Optional output for the match or insertion bucket.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for malformed metadata.
 *  @par Example
 *  @code{.c}
 *  const datamunge_nn_ParameterNames names = {0};
 *  size_t index;
 *  datamunge_nn_parameter_index_find(&names, datamunge_text_of("W"), &index, NULL);
 *  // index equals names.size because the key is absent.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_parameter_index_find(
    const datamunge_nn_ParameterNames* names,
    datamunge_text                     key,
    size_t*                            index,
    size_t*                            bucket);

/** @brief Borrow the logical shape of the parameter at a creation-order index. */
typedef datamunge_nn_ShapeSpan (*datamunge_nn_ParameterShapeAt)(const void* user, size_t index);

/** @brief Ordered names and tensor shapes borrowed for a synchronous store operation.
 *  Destination lookups use the name index. Sources may supply only ordered names
 *  and shapes, without constructing lookup buckets.
 */
typedef struct datamunge_nn_ParameterView {
  datamunge_nn_ParameterNames names; /**< Ordered names and optional search index. */
  datamunge_nn_ParameterShapeAt
              shape_at; /**< Borrow a shape until the current operation returns. */
  const void* tensors;  /**< Caller data for shape_at. */
} datamunge_nn_ParameterView;

/** @brief Consume one parameter in creation order. Stop by returning an error status. */
typedef datamunge_status (
    *datamunge_nn_ParameterVisitor)(void* user, size_t index, datamunge_text name);

/** @brief Visit the ordered parameters for cloning, transfer, or serialization.
 *  @param names Supplies a count and name callback. Search buckets are optional.
 *  @param visit Invoked once per parameter in creation order.
 *  @param user Caller data for visit.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or the first callback error.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_ParameterNames empty = {0};
 *  datamunge_nn_parameter_visit(&empty, NULL, NULL); // No parameters to visit.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_parameter_visit(
    const datamunge_nn_ParameterNames* names,
    datamunge_nn_ParameterVisitor      visit,
    void*                              user);

/** @brief Count all scalar parameters, with checked extent arithmetic.
 *  @param store Supplies the ordered shapes.
 *  @param count Receives the sum of the shape products.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_ParameterView empty = {0};
 *  size_t count;
 *  datamunge_nn_parameter_count(&empty, &count); // count = 0.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status
datamunge_nn_parameter_count(const datamunge_nn_ParameterView* store, size_t* count);

/** @brief Prepare or validate the full flat buffer before transferring any block. */
typedef datamunge_status (*datamunge_nn_ParameterFlatPrepare)(void* user, size_t count);

/** @brief Transfer a parameter to or from its assigned interval in the flat buffer. */
typedef datamunge_status (
    *datamunge_nn_ParameterFlatBlock)(void* user, size_t index, size_t offset, size_t count);

/** @brief Walk the flat layout of an ordered parameter store.
 *  Calls prepare with the complete element count before the first transfer.
 *  Then calls block in creation order, including zero-length blocks.
 *  @param store Supplies ordered shapes that stay fixed for this call.
 *  @param prepare Obtains the output buffer or validates input length.
 *  @param block Transfers a slice of the flat buffer.
 *  @param user Caller data for both callbacks.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW, or a callback error.
 *  @par Example
 *  @code{.c}
 *  const datamunge_nn_ParameterView empty = {0};
 *  datamunge_nn_parameter_flat(&empty, NULL, NULL, NULL); // No slices to transfer.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_parameter_flat(
    const datamunge_nn_ParameterView* store,
    datamunge_nn_ParameterFlatPrepare prepare,
    datamunge_nn_ParameterFlatBlock   block,
    void*                             user);

/** @brief Set a destination parameter from a matched source with the supplied weights.
 *
 *  When source_weight is one, copy directly. Otherwise blend the source and
 *  destination with the supplied weights, using the backend's normal precision.
 */
typedef datamunge_status (*datamunge_nn_ParameterBlend)(
    void*  user,
    size_t destination,
    size_t source,
    double source_weight,
    double destination_weight);

/** @brief Validate and update a named destination from a source store.
 *  Checks all names and shapes before invoking blend. Backend errors stop the
 *  operation and may leave earlier successful updates in place.
 *  @param destination Supplies a lookup index and shapes.
 *  @param source Supplies names and shapes in update order.
 *  @param tau Source weight in [0, 1].
 *  @param blend Backend operation for one matched pair.
 *  @param user Caller data for blend.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY, or a callback error.
 *  @par Example
 *  @code{.c}
 *  const datamunge_nn_ParameterView empty = {0};
 *  datamunge_nn_parameter_copy(&empty, &empty, 1, NULL, NULL);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_parameter_copy(
    const datamunge_nn_ParameterView* destination,
    const datamunge_nn_ParameterView* source,
    double                            tau,
    datamunge_nn_ParameterBlend       blend,
    void*                             user);

/** @brief Apply decoded checkpoint members in archive order.
 *  With strict loading, validate the count, unique names, and shapes before
 *  invoking the update callback. Non-strict loading leaves creation and
 *  replacement to the callback and permits repeated member names.
 *  @param destination Supplies the store's index and shapes for strict mode.
 *  @param archive Supplies the decoded names and shapes.
 *  @param path Checkpoint name to include in diagnostics.
 *  @param strict Require exactly the destination's members.
 *  @param update Receives archive entries in order, stopping at its first error.
 *  @param user Caller data for update.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY, or a callback error.
 *  @par Example
 *  @code{.c}
 *  const datamunge_nn_ParameterView empty = {0};
 *  datamunge_nn_parameter_load(&empty, &empty, datamunge_text_of("weights.npz"),
 *                             true, NULL, NULL);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_parameter_load(
    const datamunge_nn_ParameterView* destination,
    const datamunge_nn_ParameterView* archive,
    datamunge_text                    path,
    bool                              strict,
    datamunge_nn_ParameterVisitor     update,
    void*                             user);

DATAMUNGE_C_END
#endif
