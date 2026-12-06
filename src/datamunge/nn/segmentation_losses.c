/** @file segmentation_losses.c
 *  @brief Native segmentation objectives and detached boundary distance preprocessing. */

#include <datamunge/base/alloc.h>
#include <datamunge/geometry/distance_transform.h>
#include <datamunge/nn/host_storage.h>
#include <datamunge/nn/segmentation_losses.h>
#include <math.h>
#include <string.h>

#include "ops_impl.h"

/** @brief Operand and scratch slots for the loss programs. */
enum {
  P   = DATAMUNGE_NN_SEGMENTATION_INPUT,  /**< Probabilities. */
  Y   = DATAMUNGE_NN_SEGMENTATION_TARGET, /**< Labels or distances. */
  OUT = DATAMUNGE_NN_SEGMENTATION_RESULT, /**< Running total and final result. */
  A,                                      /**< Reusable arithmetic scratch. */
  B,                                      /**< Reusable arithmetic scratch. */
  D,                                      /**< Reusable arithmetic scratch. */
  E,                                      /**< Reusable arithmetic scratch. */
  TRUTH,                                  /**< Flattened labels. */
  VALID,                                  /**< Floating indicator of nonvoid pixels. */
  FG,           /**< Floating indicator of the current foreground class. */
  COUNT,        /**< Number of pixels in the current class. */
  ERRORS,       /**< Differentiable class errors. */
  ORDER,        /**< Stable order of detached Float32 errors. */
  INTERSECTION, /**< Cumulative Jaccard intersection. */
  COMBINED,     /**< Cumulative Jaccard union. */
  JACCARD,      /**< Sorted Jaccard loss values. */
  PREVIOUS,     /**< Jaccard values shifted one position. */
  TP,           /**< Summed true positives. */
  FP            /**< Summed false positives. */
};

/** @brief Execute a primitive, propagating its first failure. */
#define APPLY(operation, dest, left, right, size, column, scalar) \
  DATAMUNGE_TRY(backend->apply(                                   \
      backend->user,                                              \
      &(datamunge_nn_SegmentationStep){                           \
          DATAMUNGE_NN_SEGMENTATION_##operation, dest, left, right, size, column, scalar}))
/** @brief Execute a unary primitive. */
#define UNARY(op, dest, a) APPLY(op, dest, a, a, 0, 0, 0)
/** @brief Execute a binary primitive. */
#define BINARY(op, dest, a, b) APPLY(op, dest, a, b, 0, 0, 0)
/** @brief Execute a scalar-parameter primitive. */
#define NUMBER(op, dest, a, scalar) APPLY(op, dest, a, a, 0, 0, scalar)

/** @brief Check that a backend provides the needed tensor callbacks. */
static datamunge_status check_backend(const datamunge_nn_SegmentationBackend* backend) {
  if (!backend || !backend->layout || !backend->apply || !backend->scalar)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "segmentation loss: incomplete tensor backend");
  return DATAMUNGE_OK;
}

/** @brief Borrow the layout of a defined tensor, preserving the undefined diagnostic. */
static datamunge_status defined_layout(
    const datamunge_nn_SegmentationBackend* backend,
    size_t                                  slot,
    datamunge_nn_FormulaLayout*             out) {
  DATAMUNGE_TRY(backend->layout(backend->user, slot, out));
  if (out->dtype < 0)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Tensor: use of an undefined tensor");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_segmentation_validate(
    const datamunge_nn_SegmentationBackend* backend,
    int                                     classes) {
  DATAMUNGE_TRY(check_backend(backend));
  datamunge_nn_FormulaLayout p, y;
  DATAMUNGE_TRY(defined_layout(backend, P, &p));
  const char* geometry = "invalid segmentation loss geometry/dtype";
  if (p.shape.rank < 2 || !p.shape.dims)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", geometry);
  int64_t elements;
  DATAMUNGE_TRY(datamunge_nn_shape_numel(p.shape.dims, p.shape.rank, &elements));
  if (elements < 1 || classes < 2 || p.shape.dims[p.shape.rank - 1] != classes ||
      !datamunge_nn_dtype_is_floating(p.dtype))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", geometry);
  DATAMUNGE_TRY(defined_layout(backend, Y, &y));
  if (y.dtype != DATAMUNGE_NN_INT32 && y.dtype != DATAMUNGE_NN_INT64)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", geometry);

  const char* incompatible = "invalid segmentation probabilities/labels";
  if (y.shape.rank != p.shape.rank - 1 || !y.shape.dims)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", incompatible);
  for (size_t axis = 0; axis < y.shape.rank; ++axis)
    if (y.shape.dims[axis] != p.shape.dims[axis])
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", incompatible);

  NUMBER(GE_NUMBER, A, P, 0);
  NUMBER(LE_NUMBER, B, P, 1);
  BINARY(AND, A, A, B);
  UNARY(ALL, A, A);
  double valid;
  DATAMUNGE_TRY(backend->scalar(backend->user, A, &valid));
  if (valid == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", incompatible);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_segmentation_column(
    const datamunge_nn_SegmentationBackend* backend,
    int                                     classes,
    int                                     index) {
  DATAMUNGE_TRY(check_backend(backend));
  APPLY(COLUMN, OUT, P, P, classes, index, 0);
  return DATAMUNGE_OK;
}

/** @brief Prepare flattened labels, valid pixels and a graph-connected zero. */
static datamunge_status initialize_loss(
    const datamunge_nn_SegmentationBackend* backend,
    int                                     classes) {
  UNARY(FLATTEN, TRUTH, Y);
  NUMBER(GE_NUMBER, A, TRUTH, 0);
  NUMBER(LT_NUMBER, B, TRUTH, (double)classes);
  BINARY(AND, VALID, A, B);
  BINARY(CAST_LIKE, VALID, VALID, P);
  UNARY(SUM, OUT, P);
  NUMBER(SCALE_RIGHT, OUT, OUT, 0);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_soft_tversky_loss(
    const datamunge_nn_SegmentationBackend* backend,
    int                                     classes,
    double                                  alpha,
    double                                  beta,
    int                                     first_class,
    double                                  epsilon) {
  DATAMUNGE_TRY(datamunge_nn_segmentation_validate(backend, classes));
  if (first_class < 0 || first_class >= classes ||
      !(alpha >= 0 && beta >= 0 && alpha + beta > 0 && epsilon > 0) ||
      !isfinite(alpha + beta + epsilon))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid Tversky settings");

  DATAMUNGE_TRY(initialize_loss(backend, classes));
  for (int c = first_class; c < classes; ++c) {
    NUMBER(EQ_NUMBER, FG, TRUTH, (double)c);
    BINARY(CAST_LIKE, FG, FG, P);
    APPLY(COLUMN, A, P, P, classes, c, 0);
    BINARY(MULTIPLY, A, A, VALID);

    BINARY(MULTIPLY, B, A, FG);
    UNARY(SUM, TP, B);
    NUMBER(NUMBER_SUB, B, FG, 1);
    BINARY(MULTIPLY, B, A, B);
    UNARY(SUM, FP, B);
    BINARY(SUBTRACT, B, VALID, A);
    BINARY(MULTIPLY, B, B, FG);
    UNARY(SUM, E, B);

    NUMBER(SCALE_LEFT, B, FP, alpha);
    BINARY(ADD, B, TP, B);
    NUMBER(SCALE_LEFT, D, E, beta);
    BINARY(ADD, B, B, D);
    NUMBER(ADD_NUMBER, B, B, epsilon);
    NUMBER(ADD_NUMBER, D, TP, epsilon);
    BINARY(DIVIDE, D, D, B);
    NUMBER(ADD_NUMBER, OUT, OUT, 1);
    BINARY(SUBTRACT, OUT, OUT, D);
  }
  NUMBER(DIVIDE_NUMBER, OUT, OUT, (double)(classes - first_class));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_soft_dice_loss(
    const datamunge_nn_SegmentationBackend* backend,
    int                                     classes,
    int                                     first_class,
    double                                  epsilon) {
  return datamunge_nn_soft_tversky_loss(backend, classes, .5, .5, first_class, epsilon);
}

datamunge_status datamunge_nn_lovasz_softmax_loss(
    const datamunge_nn_SegmentationBackend* backend,
    int                                     classes,
    int                                     first_class) {
  DATAMUNGE_TRY(datamunge_nn_segmentation_validate(backend, classes));
  if (first_class < 0 || first_class >= classes)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid Lovasz classes");
  DATAMUNGE_TRY(initialize_loss(backend, classes));
  datamunge_nn_FormulaLayout truth;
  DATAMUNGE_TRY(backend->layout(backend->user, TRUTH, &truth));
  const int64_t n       = truth.shape.dims[0];
  int           present = 0;
  for (int c = first_class; c < classes; ++c) {
    NUMBER(EQ_NUMBER, FG, TRUTH, (double)c);
    BINARY(CAST_LIKE, FG, FG, P);
    UNARY(SUM, COUNT, FG);
    double count;
    DATAMUNGE_TRY(backend->scalar(backend->user, COUNT, &count));
    if (count == 0)
      continue;
    ++present;

    APPLY(COLUMN, A, P, P, classes, c, 0);
    BINARY(SUBTRACT, A, FG, A);
    UNARY(ABS, A, A);
    BINARY(MULTIPLY, ERRORS, A, VALID);
    UNARY(FLOAT_SORT_INPUT, A, ERRORS);
    UNARY(SORT_DESC, ORDER, A);
    BINARY(GATHER, A, FG, ORDER);
    UNARY(CUMSUM, B, A);
    BINARY(SUBTRACT, INTERSECTION, COUNT, B);
    NUMBER(NUMBER_SUB, B, A, 1);
    UNARY(CUMSUM, B, B);
    BINARY(ADD, COMBINED, COUNT, B);
    NUMBER(FULL, B, P, 1e-6);
    BINARY(MAXIMUM, B, COMBINED, B);
    BINARY(DIVIDE, B, INTERSECTION, B);
    NUMBER(NUMBER_SUB, JACCARD, B, 1);

    UNARY(ZEROS_ONE, A, P);
    APPLY(PREFIX, B, JACCARD, JACCARD, n - 1, 0, 0);
    BINARY(CONCAT, PREVIOUS, A, B);
    BINARY(SUBTRACT, B, JACCARD, PREVIOUS);
    UNARY(DETACH, B, B);
    BINARY(GATHER, A, ERRORS, ORDER);
    BINARY(MULTIPLY, A, A, B);
    UNARY(SUM, A, A);
    BINARY(ADD, OUT, OUT, A);
  }
  NUMBER(DIVIDE_NUMBER, OUT, OUT, (double)(present ? present : 1));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_boundary_loss(const datamunge_nn_SegmentationBackend* backend) {
  DATAMUNGE_TRY(check_backend(backend));
  datamunge_nn_FormulaLayout p, y;
  DATAMUNGE_TRY(defined_layout(backend, P, &p));
  int64_t elements;
  DATAMUNGE_TRY(datamunge_nn_shape_numel(p.shape.dims, p.shape.rank, &elements));
  const char* diagnostic = "invalid boundary loss geometry/dtype/distances";
  if (elements < 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", diagnostic);
  DATAMUNGE_TRY(defined_layout(backend, Y, &y));
  if (!datamunge_nn_formula_same_layout(p, y) || !datamunge_nn_dtype_is_floating(p.dtype))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", diagnostic);
  UNARY(ABS, A, Y);
  NUMBER(LT_NUMBER, A, A, INFINITY);
  UNARY(ALL, A, A);
  double finite;
  DATAMUNGE_TRY(backend->scalar(backend->user, A, &finite));
  if (finite == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", diagnostic);
  UNARY(DETACH, A, Y);
  BINARY(MULTIPLY, A, P, A);
  UNARY(MEAN, OUT, A);
  return DATAMUNGE_OK;
}

/** @brief Return the original undefined or host data diagnostics for a distance input. */
static datamunge_status view_status(datamunge_nn_SegmentationView view, bool defined) {
  if (view.layout.rank == SIZE_MAX)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Tensor: use of an undefined tensor");
  if (defined && !view.host)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "GPU buffer has no host pointer");
  return DATAMUNGE_OK;
}

/** @brief Borrow host offsets and strides for packed conversion. */
static datamunge_nn_HostLayout host_layout(datamunge_nn_SegmentationView view) {
  return (datamunge_nn_HostLayout){
      view.layout.storage_bytes, view.layout.strides, view.layout.offset};
}

/** @brief Last grid position that can be represented individually as a Float32 integer. */
#define EXACT_GRID_LIMIT UINT64_C(16777216)

/** @brief Preserve Float32 coordinate rounding, then take a separately rounded Float64 square. */
static double legacy_square(size_t from, size_t to, bool exact_coordinates) {
  if (exact_coordinates) {
    const int64_t delta = (int64_t)from - (int64_t)to;
    return (double)(delta * delta);
  }
  const double          delta  = (double)(float)from - (double)(float)to;
  const volatile double square = delta * delta;
  return square;
}

datamunge_status datamunge_nn_segmentation_squared_distance_1d(
    datamunge_nn_SegmentationView input,
    double**                      out) {
  DATAMUNGE_TRY(view_status(input, false));
  const datamunge_nn_TensorLayout view = input.layout;
  if (!out || view.rank != 1 || !view.shape || view.shape[0] < 0 ||
      !datamunge_nn_dtype_is_floating(view.dtype))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid distance costs");
  DATAMUNGE_TRY(view_status(input, true));
  const int64_t elements = view.shape[0];
  if (!elements) {
    *out = NULL;
    return DATAMUNGE_OK;
  }
  if ((uint64_t)elements > SIZE_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_OVERFLOW, "distance costs: workspace too large");
  const size_t n = (size_t)elements, bytes = n * sizeof(double);
  double*      cost = datamunge_alloc(bytes);
  if (!cost)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "distance costs: workspace");
  datamunge_status status = datamunge_nn_host_cast(
      input.storage,
      host_layout(input),
      view.dtype,
      cost,
      bytes,
      DATAMUNGE_NN_FLOAT64,
      view.shape,
      1);
  if (status == DATAMUNGE_OK)
    for (size_t j = 0; j < n; ++j)
      if (!(cost[j] > -INFINITY)) {
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid distance costs");
        break;
      }
  double* result = NULL;
  if (status == DATAMUNGE_OK) {
    result = datamunge_alloc(bytes);
    if (!result)
      status = datamunge_error(DATAMUNGE_NO_MEMORY, "distance costs: output");
  }
  if (status == DATAMUNGE_OK) {
    const bool exact = n <= EXACT_GRID_LIMIT;
    for (size_t i = 0; i < n; ++i) {
      double best = INFINITY;
      for (size_t j = 0; j < n; ++j) {
        const double candidate = cost[j] + legacy_square(i, j, exact);
        if (candidate < best)
          best = candidate;
      }
      result[i] = best;
    }
    *out = result;
  }
  datamunge_free(cost);
  return status;
}

/** @brief Preserve original rounded coordinates for grids larger than exact Float32 integers. */
static datamunge_status rounded_grid(const uint8_t* seeds, size_t rows, size_t cols, double** out) {
  const size_t bytes      = rows * cols * sizeof(double);
  double*      horizontal = datamunge_alloc(bytes);
  double*      result     = datamunge_alloc(bytes);
  if (!horizontal || !result) {
    datamunge_free(horizontal);
    datamunge_free(result);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "distance grid: workspace");
  }
  for (size_t i = 0; i < rows; ++i)
    for (size_t j = 0; j < cols; ++j) {
      double closest = INFINITY;
      for (size_t k = 0; k < cols; ++k)
        if (seeds[i * cols + k]) {
          const double square = legacy_square(j, k, cols <= EXACT_GRID_LIMIT);
          if (square < closest)
            closest = square;
        }
      horizontal[i * cols + j] = closest;
    }
  for (size_t i = 0; i < rows; ++i)
    for (size_t j = 0; j < cols; ++j) {
      double closest = INFINITY;
      for (size_t k = 0; k < rows; ++k) {
        const double candidate =
            horizontal[k * cols + j] + legacy_square(i, k, rows <= EXACT_GRID_LIMIT);
        if (candidate < closest)
          closest = candidate;
      }
      result[i * cols + j] = closest;
    }
  datamunge_free(horizontal);
  *out = result;
  return DATAMUNGE_OK;
}

/** @brief Reuse the native Euclidean transform on exact binary grids. */
static datamunge_status squared_grid(const uint8_t* seeds, size_t rows, size_t cols, double** out) {
  if (rows > EXACT_GRID_LIMIT || cols > EXACT_GRID_LIMIT)
    return rounded_grid(seeds, rows, cols, out);
  if (rows > SIZE_MAX / sizeof(datamunge_cvec_u8))
    return datamunge_error(DATAMUNGE_OVERFLOW, "distance grid: view size overflow");
  datamunge_cvec_u8* parts = datamunge_alloc(rows * sizeof *parts);
  if (!parts)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "distance grid: row views");
  for (size_t i = 0; i < rows; ++i)
    parts[i] = datamunge_cvec_u8_of(seeds + i * cols, cols);
  datamunge_geometry_DistanceTransformTrace field;
  const datamunge_status status = datamunge_geometry_euclidean_distance_transform(
      parts, rows, DATAMUNGE_GEOMETRY_DT_DISTANCE, 0, &field);
  datamunge_free(parts);
  if (status == DATAMUNGE_OK) {
    *out                   = field.squared_distance;
    field.squared_distance = NULL;
  }
  datamunge_geometry_DistanceTransformTrace_free(&field);
  return status;
}

datamunge_status datamunge_nn_segmentation_squared_distance_2d(
    datamunge_nn_SegmentationView input,
    double**                      out) {
  DATAMUNGE_TRY(view_status(input, false));
  const datamunge_nn_TensorLayout view = input.layout;
  if (!out || view.rank != 2 || !view.shape || view.shape[0] < 1 || view.shape[1] < 1 ||
      view.dtype != DATAMUNGE_NN_BOOL)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "distance seeds require Bool[H,W]");
  DATAMUNGE_TRY(view_status(input, true));
  int64_t elements;
  DATAMUNGE_TRY(datamunge_nn_shape_numel(view.shape, 2, &elements));
  if ((uint64_t)elements > SIZE_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_OVERFLOW, "distance grid: workspace too large");
  const size_t n     = (size_t)elements;
  uint8_t*     seeds = datamunge_alloc(n);
  if (!seeds)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "distance grid: packed seeds");
  datamunge_status status =
      datamunge_nn_host_pack(input.storage, host_layout(input), seeds, n, 1, view.shape, 2);
  if (status == DATAMUNGE_OK)
    status = squared_grid(seeds, (size_t)view.shape[0], (size_t)view.shape[1], out);
  datamunge_free(seeds);
  return status;
}

/** @brief Combine inside and outside transforms while excluding void only from the output. */
static datamunge_status boundary_map(
    const int64_t* labels,
    size_t         rows,
    size_t         cols,
    int            classes,
    int            c,
    uint8_t*       sites,
    float*         out) {
  const size_t cells      = rows * cols;
  size_t       foreground = 0;
  for (size_t i = 0; i < cells; ++i) {
    sites[i] = labels[i] == c;
    foreground += sites[i];
  }
  if (foreground == 0 || foreground == cells)
    return DATAMUNGE_OK;
  double *         outside = NULL, *inside = NULL;
  datamunge_status status = squared_grid(sites, rows, cols, &outside);
  if (status == DATAMUNGE_OK) {
    for (size_t i = 0; i < cells; ++i)
      sites[i] = !sites[i];
    status = squared_grid(sites, rows, cols, &inside);
  }
  if (status == DATAMUNGE_OK)
    for (size_t i = 0; i < cells; ++i) {
      if (labels[i] >= 0 && labels[i] < classes) {
        const double value             = labels[i] == c ? 1. - sqrt(inside[i]) : sqrt(outside[i]);
        out[i * (size_t)(classes - 1)] = (float)value;
      }
    }
  datamunge_free(inside);
  datamunge_free(outside);
  return status;
}

datamunge_status datamunge_nn_segmentation_signed_boundary_distances(
    datamunge_nn_SegmentationView input,
    int                           classes,
    float**                       out) {
  DATAMUNGE_TRY(view_status(input, false));
  const datamunge_nn_TensorLayout view = input.layout;
  if (!out || view.rank != 3 || !view.shape || view.shape[0] < 1 || view.shape[1] < 1 ||
      view.shape[2] < 1 || classes < 2 ||
      (view.dtype != DATAMUNGE_NN_INT32 && view.dtype != DATAMUNGE_NN_INT64))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "signed distances require integer NHW labels");
  DATAMUNGE_TRY(view_status(input, true));
  const int64_t shape[] = {view.shape[0], view.shape[1], view.shape[2], classes - 1};
  int64_t       elements, output_elements;
  DATAMUNGE_TRY(datamunge_nn_shape_numel(view.shape, 3, &elements));
  DATAMUNGE_TRY(datamunge_nn_shape_numel(shape, 4, &output_elements));
  if ((uint64_t)elements > SIZE_MAX / sizeof(int64_t) ||
      (uint64_t)output_elements > SIZE_MAX / sizeof(float))
    return datamunge_error(DATAMUNGE_OVERFLOW, "signed distances: workspace too large");
  const size_t     cells  = (size_t)view.shape[1] * (size_t)view.shape[2];
  int64_t*         labels = datamunge_alloc((size_t)elements * sizeof *labels);
  uint8_t*         sites  = datamunge_alloc(cells);
  float*           output = datamunge_calloc((size_t)output_elements, sizeof *output);
  datamunge_status status = DATAMUNGE_OK;
  if (!labels || !sites || !output)
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "signed distances: workspace");
  if (status == DATAMUNGE_OK)
    status = datamunge_nn_host_cast(
        input.storage,
        host_layout(input),
        view.dtype,
        labels,
        (size_t)elements * sizeof *labels,
        DATAMUNGE_NN_INT64,
        view.shape,
        3);
  for (size_t batch = 0; status == DATAMUNGE_OK && batch < (size_t)view.shape[0]; ++batch)
    for (int c = 1; status == DATAMUNGE_OK && c < classes; ++c)
      status = boundary_map(
          labels + batch * cells,
          (size_t)view.shape[1],
          (size_t)view.shape[2],
          classes,
          c,
          sites,
          output + batch * cells * (size_t)(classes - 1) + (size_t)(c - 1));
  datamunge_free(sites);
  datamunge_free(labels);
  if (status == DATAMUNGE_OK)
    *out = output;
  else
    datamunge_free(output);
  return status;
}
