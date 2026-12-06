/** @file shape.h
 *  @brief Shape and stride calculations for tensor views. */
#ifndef DATAMUNGE_NN_SHAPE_H
#define DATAMUNGE_NN_SHAPE_H

#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Count logical tensor elements.
 *  @param shape Borrowed nonnegative dimensions, or null for rank zero.
 *  @param rank Number of dimensions.
 *  @param out Element count. Scalars contain one element, and any zero axis makes the count zero.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for negative dimensions or missing storage,
 *          or DATAMUNGE_OVERFLOW for a nonempty shape whose product exceeds INT64_MAX.
 *  @par Example
 *  @code
 *  const int64_t shape[] = {2, 3};
 *  int64_t count;
 *  datamunge_nn_shape_numel(shape, 2, &count); // count == 6
 *  @endcode */
DATAMUNGE_C_API datamunge_status
datamunge_nn_shape_numel(const int64_t* shape, size_t rank, int64_t* out);

/** @brief Compute row-major strides, treating zero dimensions as one.
 *  @param shape Borrowed nonnegative dimensions, or null for rank zero.
 *  @param rank Number of dimensions.
 *  @param out Disjoint output with rank entries, which may be partially written on error.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for negative dimensions or missing storage,
 *          or DATAMUNGE_OVERFLOW for a stride or product exceeding INT64_MAX.
 *  @see datamunge_nn_shape_numel() */
DATAMUNGE_C_API datamunge_status
datamunge_nn_contiguous_strides(const int64_t* shape, size_t rank, int64_t* out);

/** @brief Check row-major contiguity, ignoring strides along singleton axes.
 *  @param shape Borrowed nonnegative dimensions, or null for rank zero.
 *  @param strides Borrowed strides measured in elements, or null for rank zero.
 *  @param rank Number of dimensions.
 *  @return True for a row-major layout. With zero dimensions, the stride product
 *          becomes zero after the first zero axis encountered from the right.
 *  @see datamunge_nn_contiguous_strides() */
DATAMUNGE_C_API bool
datamunge_nn_shape_is_contiguous(const int64_t* shape, const int64_t* strides, size_t rank);

/** @brief Compute a common broadcast shape by aligning input axes from the right.
 *  @param a First input dimensions, or null for rank zero.
 *  @param a_rank First input rank.
 *  @param b Second input dimensions, or null for rank zero.
 *  @param b_rank Second input rank.
 *  @param out Disjoint output with max(a_rank, b_rank) entries, partially written on error.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for missing storage or incompatible
 * dimensions.
 *  @par Example
 *  @code
 *  const int64_t a[] = {2, 1}, b[] = {3};
 *  int64_t out[2];
 *  datamunge_nn_broadcast_shapes(a, 2, b, 1, out); // {2, 3}
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_broadcast_shapes(
    const int64_t* a,
    size_t         a_rank,
    const int64_t* b,
    size_t         b_rank,
    int64_t*       out);

/** @brief Find strides for a reshape that can share the original storage.
 *  @param shape Borrowed original dimensions.
 *  @param strides Borrowed strides in elements, including zero and negative strides.
 *  @param rank Number of entries in shape and strides.
 *  @param new_shape Borrowed requested dimensions.
 *  @param new_rank Number of requested dimensions.
 *  @param out Disjoint output with new_rank entries, meaningful when compatible is true.
 *  @param compatible Whether the requested layout can be expressed without copying.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid dimensions or buffers,
 *          DATAMUNGE_LENGTH_ERROR for unequal element counts, or DATAMUNGE_OVERFLOW
 *          for an unrepresentable layout.
 *  @see datamunge_nn_contiguous_strides() */
DATAMUNGE_C_API datamunge_status datamunge_nn_view_strides(
    const int64_t* shape,
    const int64_t* strides,
    size_t         rank,
    const int64_t* new_shape,
    size_t         new_rank,
    int64_t*       out,
    bool*          compatible);

/** @brief A clipped slice of one axis. */
typedef struct datamunge_nn_AxisSlice {
  int64_t start; /**< First selected index or clipped bound for an empty slice. */
  int64_t step;  /**< Signed, nonzero increment. */
  int64_t count; /**< Number of selected elements. */
} datamunge_nn_AxisSlice;

/** @brief Clip explicit Python-style slice bounds and count the selected elements.
 *  @param size Nonnegative axis length.
 *  @param start Inclusive index, relative to the end when negative.
 *  @param stop Exclusive index, relative to the end when negative.
 *  @param step Nonzero traversal step, negative for reverse traversal.
 *  @param out Clipped slice.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for a negative size, zero step, or missing
 * result.
 *  @par Example
 *  @code
 *  datamunge_nn_AxisSlice slice;
 *  datamunge_nn_shape_slice(5, -1, -6, -2, &slice); // {4, -2, 3}
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_shape_slice(
    int64_t                 size,
    int64_t                 start,
    int64_t                 stop,
    int64_t                 step,
    datamunge_nn_AxisSlice* out);

/** @brief Apply normalized slices to a shape, strides, and storage offset in place.
 *  @param shape Mutable dimensions, with one entry per sliced axis.
 *  @param strides Mutable element strides for those axes.
 *  @param slices Normalized slices, in order from the leading axis.
 *  @param count Number of sliced axes. Remaining dimensions are unchanged.
 *  @param offset Element offset before and after slicing.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for an invalid slice or buffer,
 *          or DATAMUNGE_OVERFLOW for an unrepresentable offset or stride.
 *          Shape and strides may be partially updated on failure. Empty and singleton
 *          slices retain the old stride when their scaled stride cannot be represented.
 *  @see datamunge_nn_shape_slice() */
DATAMUNGE_C_API datamunge_status datamunge_nn_slice_layout(
    int64_t*                      shape,
    int64_t*                      strides,
    const datamunge_nn_AxisSlice* slices,
    size_t                        count,
    int64_t*                      offset);

/** @brief Borrow contiguous signed dimensions or axis indices. */
typedef struct datamunge_nn_ShapeSpan {
  const int64_t* dims; /**< Elements, or NULL when rank is zero. */
  size_t         rank; /**< Number of elements. */
} datamunge_nn_ShapeSpan;

/** @brief Normalize one possibly negative axis.
 *  @param axis Axis in [-rank, rank).
 *  @param rank Number of dimensions.
 *  @param operation Operation name used in error diagnostics.
 *  @param out Receives the nonnegative axis.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status
datamunge_nn_shape_axis(int64_t axis, size_t rank, const char* operation, size_t* out);

/** @brief Resolve a reshape request, including at most one inferred dimension.
 *  @param source Original shape with nonnegative dimensions.
 *  @param request Desired dimensions, where -1 requests inference.
 *  @param out Disjoint output with request.rank entries. May be partially written on error.
 *  @return DATAMUNGE_OK or an argument or arithmetic overflow error.
 *  @par Example
 *  @code{.c}
 *  const int64_t original[] = {3, 4}, requested[] = {2, -1};
 *  int64_t shape[2];
 *  datamunge_nn_shape_resolve_reshape((datamunge_nn_ShapeSpan){original, 2},
 *                                     (datamunge_nn_ShapeSpan){requested, 2}, shape);
 *  // shape is {2, 6}.
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_shape_resolve_reshape(
    datamunge_nn_ShapeSpan source,
    datamunge_nn_ShapeSpan request,
    int64_t*               out);

/** @brief Plan the ordered sum axes needed to reduce to a target broadcast shape.
 *  @param source Original shape.
 *  @param target Shape after reduction and removal of excess leading axes.
 *  @param axes Disjoint buffer of at least source.rank entries.
 *  @param count Receives the number of axes actually written.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_nn_shape_sum_axes(
    datamunge_nn_ShapeSpan source,
    datamunge_nn_ShapeSpan target,
    int64_t*               axes,
    size_t*                count);

/** @brief Compute read strides for an exact target broadcast shape.
 *  @param source Original dimensions.
 *  @param strides Element strides of the source.
 *  @param target Target dimensions.
 *  @param out Disjoint buffer of target.rank strides. Singleton and added axes get stride zero.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_nn_shape_broadcast_to(
    datamunge_nn_ShapeSpan source,
    const int64_t*         strides,
    datamunge_nn_ShapeSpan target,
    int64_t*               out);

/** @brief Insert a singleton axis without changing the other dimensions.
 *  @param source Original shape.
 *  @param axis Axis in the result rank, possibly negative.
 *  @param out Disjoint buffer of source.rank + 1 entries.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status
datamunge_nn_shape_expand(datamunge_nn_ShapeSpan source, int64_t axis, int64_t* out);

/** @brief Remove requested singleton axes, or all singletons if axes is empty.
 *  @param source Original shape.
 *  @param axes Distinct axes, including possibly negative indices.
 *  @param out Disjoint buffer of source.rank entries used as workspace and result.
 *  @param count Receives the new rank.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_nn_shape_squeeze(
    datamunge_nn_ShapeSpan source,
    datamunge_nn_ShapeSpan axes,
    int64_t*               out,
    size_t*                count);

/** @brief Apply a permutation to a layout and compute the inverse permutation.
 *  @param source Original shape.
 *  @param strides Original strides.
 *  @param permutation One distinct source axis for each output axis. Empty reverses the axes.
 *  @param out_shape Disjoint result dimensions with source.rank entries.
 *  @param out_strides Disjoint result strides with source.rank entries.
 *  @param inverse Disjoint inverse permutation with source.rank entries, also used as workspace.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_nn_shape_transpose(
    datamunge_nn_ShapeSpan source,
    const int64_t*         strides,
    datamunge_nn_ShapeSpan permutation,
    int64_t*               out_shape,
    int64_t*               out_strides,
    int64_t*               inverse);

/** @brief Build a permutation swapping two possibly negative axes.
 *  @param rank Number of dimensions.
 *  @param a First axis.
 *  @param b Second axis.
 *  @param out Buffer of rank entries.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status
datamunge_nn_shape_swap_axes(size_t rank, int64_t a, int64_t b, int64_t* out);

/** @brief Plan full unit-stride slices for a shape.
 *  @param source Original shape.
 *  @param out Disjoint buffer of source.rank slices.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status
datamunge_nn_shape_full_slices(datamunge_nn_ShapeSpan source, datamunge_nn_AxisSlice* out);

/** @brief Plan a rectangular slice with nonnegative starts and lengths.
 *  @param source Original dimensions.
 *  @param begin Start of each axis.
 *  @param size Length of each axis, with -1 reading to the end.
 *  @param out Disjoint buffer of source.rank slices.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_nn_shape_slices(
    datamunge_nn_ShapeSpan  source,
    datamunge_nn_ShapeSpan  begin,
    datamunge_nn_ShapeSpan  size,
    datamunge_nn_AxisSlice* out);

/** @brief Plan a Python slice on one axis and full slices elsewhere.
 *  @param source Original dimensions.
 *  @param axis Possibly negative axis index.
 *  @param start Inclusive bound.
 *  @param stop Exclusive bound.
 *  @param step Nonzero element increment.
 *  @param out Disjoint buffer of source.rank slices.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_nn_shape_slice_axis(
    datamunge_nn_ShapeSpan  source,
    int64_t                 axis,
    int64_t                 start,
    int64_t                 stop,
    int64_t                 step,
    datamunge_nn_AxisSlice* out);

/** @brief Plan Python slices on an initial sequence of axes and full trailing slices.
 *  @param source Original dimensions.
 *  @param begin Inclusive bounds.
 *  @param end Exclusive bounds.
 *  @param steps Element increments. Empty uses a unit increment.
 *  @param out Disjoint buffer of source.rank slices.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_nn_shape_strided_slices(
    datamunge_nn_ShapeSpan  source,
    datamunge_nn_ShapeSpan  begin,
    datamunge_nn_ShapeSpan  end,
    datamunge_nn_ShapeSpan  steps,
    datamunge_nn_AxisSlice* out);

/** @brief Plan selection of one possibly negative index on a possibly negative axis.
 *  @param source Original dimensions.
 *  @param axis Axis containing the selected index.
 *  @param index Selected element index.
 *  @param out Disjoint buffer of source.rank slices, including one singleton slice.
 *  @param normalized Receives the selected normalized axis.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_OUT_OF_RANGE. */
DATAMUNGE_C_API datamunge_status datamunge_nn_shape_select(
    datamunge_nn_ShapeSpan  source,
    int64_t                 axis,
    int64_t                 index,
    datamunge_nn_AxisSlice* out,
    size_t*                 normalized);

/** @brief Plan reverse slices on the specified distinct axes and full slices elsewhere.
 *  @param source Original dimensions.
 *  @param axes Axes to reverse. Empty selects none.
 *  @param out Disjoint buffer of source.rank slices.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_nn_shape_reverse(
    datamunge_nn_ShapeSpan  source,
    datamunge_nn_ShapeSpan  axes,
    datamunge_nn_AxisSlice* out);

/** @brief Extend a concatenation by one shape, validating dimensions away from the joined axis.
 *  @param first Shape of the first input.
 *  @param next Shape of the input being added.
 *  @param axis Normalized concatenation axis.
 *  @param extent In/out length along the concatenation axis.
 *  @return DATAMUNGE_OK or an argument or overflow error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_shape_concat_extend(
    datamunge_nn_ShapeSpan first,
    datamunge_nn_ShapeSpan next,
    size_t                 axis,
    int64_t*               extent);

/** @brief Resolve requested split lengths and compute their starting indices.
 *  @param extent Length of the source axis.
 *  @param requested Partition lengths, with at most one -1 to infer.
 *  @param lengths Disjoint output of requested.rank resolved lengths.
 *  @param starts Optional disjoint output of requested.rank starting indices.
 *  @return DATAMUNGE_OK or an argument or overflow error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_shape_split(
    int64_t                extent,
    datamunge_nn_ShapeSpan requested,
    int64_t*               lengths,
    int64_t*               starts);

/** @brief Resolve the size of an equal partition.
 *  @param extent Length of the source axis.
 *  @param count Positive number of partitions.
 *  @param out Receives the partition length.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status
datamunge_nn_shape_equal_split(int64_t extent, int64_t count, int64_t* out);

/** @brief Check that two input shapes can be stacked.
 *  @param first Shape of the first input.
 *  @param next Shape of another input.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status
datamunge_nn_shape_stack_match(datamunge_nn_ShapeSpan first, datamunge_nn_ShapeSpan next);

/** @brief Compute reshape and broadcast dimensions for tiling.
 *  @param source Original shape.
 *  @param multiples Number of copies per axis.
 *  @param expanded Disjoint output of twice source.rank entries for the first reshape.
 *  @param broadcast Disjoint output of twice source.rank entries for the broadcast.
 *  @param result Disjoint output of source.rank entries for the final reshape.
 *  @return DATAMUNGE_OK or an argument or overflow error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_shape_tile(
    datamunge_nn_ShapeSpan source,
    datamunge_nn_ShapeSpan multiples,
    int64_t*               expanded,
    int64_t*               broadcast,
    int64_t*               result);

/** @brief Compute reshape and broadcast dimensions for repeating one axis.
 *  @param source Original shape.
 *  @param repeats Number of copies per element on the selected axis.
 *  @param axis Possibly negative axis.
 *  @param expanded Disjoint output of source.rank + 1 entries for the first reshape.
 *  @param broadcast Disjoint output of source.rank + 1 entries for the broadcast.
 *  @param result Disjoint output of source.rank entries for the final reshape.
 *  @return DATAMUNGE_OK or an argument or overflow error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_shape_repeat(
    datamunge_nn_ShapeSpan source,
    int64_t                repeats,
    int64_t                axis,
    int64_t*               expanded,
    int64_t*               broadcast,
    int64_t*               result);

/** @brief Determine the new extent of one axis after padding.
 *  @param extent Original extent.
 *  @param before Number of new leading elements.
 *  @param after Number of new trailing elements.
 *  @param out Receives the padded extent when supplied. NULL checks only the padding signs.
 *  @return DATAMUNGE_OK or an argument or overflow error. */
DATAMUNGE_C_API datamunge_status
datamunge_nn_shape_pad_axis(int64_t extent, int64_t before, int64_t after, int64_t* out);

/** @brief Generate indices for a mirror-padded axis or query the required size.
 *  @param extent Original extent.
 *  @param before Number of leading elements.
 *  @param after Number of trailing elements.
 *  @param reflect True excludes the edge from the mirror, false repeats it.
 *  @param indices Optional disjoint output. If supplied, it has extent + before + after entries.
 *  @param count Receives the number of resulting elements.
 *  @return DATAMUNGE_OK or an argument or overflow error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_shape_mirror_indices(
    int64_t  extent,
    int64_t  before,
    int64_t  after,
    bool     reflect,
    int64_t* indices,
    size_t*  count);

DATAMUNGE_C_END
#endif
