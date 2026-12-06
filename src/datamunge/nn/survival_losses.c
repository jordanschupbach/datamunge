/** @file survival_losses.c
 *  @brief Native Cox and DeepHit objective formulas and competing-risk column scheduling. */

#include <datamunge/nn/survival_losses.h>
#include <math.h>

/** @brief Formula inputs, results, and reusable intermediate slots. */
enum {
  INPUT = DATAMUNGE_NN_SURVIVAL_INPUT,   /**< Risk for Cox or probability mass for DeepHit. */
  TIME  = DATAMUNGE_NN_SURVIVAL_TIME,    /**< Observed times. */
  EVENT = DATAMUNGE_NN_SURVIVAL_EVENT,   /**< Event indicator or cause. */
  NLL   = DATAMUNGE_NN_SURVIVAL_NLL,     /**< Likelihood output. */
  RANK  = DATAMUNGE_NN_SURVIVAL_RANKING, /**< Ranking output. */
  A,                                     /**< Temporary value or predicate. */
  B,                                     /**< Temporary value or predicate. */
  C,                                     /**< Temporary value or predicate. */
  D,                                     /**< Temporary value or predicate. */
  E,                                     /**< Temporary value or predicate. */
  BIN,                                   /**< Subject time bins. */
  GRID,                                  /**< Grid of supported bins. */
  OBSERVED,                              /**< Event predicate as a broadcastable column. */
  LATER,                                 /**< Bins strictly after the observed times. */
  HIT,                                   /**< Bins equal to the observed times. */
  PREFIX,                                /**< Bins through the observed times. */
  MASK,                                  /**< Joined ranking prefixes. */
  TIME_ROW,                              /**< Time expanded as a row. */
  TIME_COLUMN                            /**< Time expanded as a column. */
};

/** @brief Evaluate a primitive and return from the formula on failure. */
#define APPLY(operation, destination, lhs, rhs, third, i, scalar) \
  DATAMUNGE_TRY(backend->apply(                                   \
      backend->user,                                              \
      &(datamunge_nn_SurvivalStep){                               \
          DATAMUNGE_NN_SURVIVAL_##operation, destination, lhs, rhs, third, i, scalar}))
/** @brief Evaluate a unary primitive. */
#define UNARY(op, dest, a) APPLY(op, dest, a, a, a, 0, 0)
/** @brief Evaluate a binary primitive. */
#define BINARY(op, dest, a, b) APPLY(op, dest, a, b, a, 0, 0)
/** @brief Evaluate a primitive with an integer argument. */
#define INTEGER(op, dest, a, i) APPLY(op, dest, a, a, a, i, 0)
/** @brief Evaluate a primitive with a scalar argument. */
#define NUMBER(op, dest, a, value) APPLY(op, dest, a, a, a, 0, value)

/** @brief Check the tensor callbacks and read input layouts. */
static datamunge_status layouts(
    const datamunge_nn_SurvivalBackend* backend,
    datamunge_nn_FormulaLayout*         input,
    datamunge_nn_FormulaLayout*         time,
    datamunge_nn_FormulaLayout*         event) {
  if (!backend || !backend->layout || !backend->apply)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "survival loss: incomplete tensor backend");
  DATAMUNGE_TRY(backend->layout(backend->user, INPUT, input));
  DATAMUNGE_TRY(backend->layout(backend->user, TIME, time));
  return backend->layout(backend->user, EVENT, event);
}

/** @brief Check a defined vector with the expected sample count. */
static bool vector_of(datamunge_nn_FormulaLayout layout, int64_t samples) {
  return layout.dtype >= 0 && layout.shape.rank == 1 && layout.shape.dims &&
         layout.shape.dims[0] == samples;
}

datamunge_status datamunge_nn_cox_partial_nll(const datamunge_nn_SurvivalBackend* backend) {
  datamunge_nn_FormulaLayout risk, time, event;
  DATAMUNGE_TRY(layouts(backend, &risk, &time, &event));
  const int64_t samples = risk.shape.rank == 1 && risk.shape.dims ? risk.shape.dims[0] : 0;
  if (risk.dtype < 0 || samples < 1 || !vector_of(time, samples) || !vector_of(event, samples))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "Cox objective expects matching nonempty vectors");

  INTEGER(EXPAND, A, TIME, 0);
  INTEGER(EXPAND, B, TIME, 1);
  BINARY(GE, A, A, B);
  INTEGER(EXPAND, B, INPUT, 0);
  INTEGER(BROADCAST, B, B, samples);
  APPLY(WHERE_NUMBER, C, A, B, A, 0, -INFINITY);
  BINARY(CAST_LIKE, D, EVENT, INPUT);
  UNARY(SUM, E, D);
  // Keep the named risk-set intermediates alive for the final reductions.
  UNARY(ONES_LIKE, B, E);
  BINARY(MAXIMUM, RANK, E, B);
  UNARY(LOGSUMEXP, NLL, C);
  BINARY(SUBTRACT, NLL, NLL, INPUT);
  BINARY(MULTIPLY, NLL, D, NLL);
  UNARY(SUM, NLL, NLL);
  BINARY(DIVIDE, NLL, NLL, RANK);
  return DATAMUNGE_OK;
}

datamunge_status
datamunge_nn_deep_hit_loss(const datamunge_nn_SurvivalBackend* backend, int causes, int bins) {
  datamunge_nn_FormulaLayout mass, time, cause;
  DATAMUNGE_TRY(layouts(backend, &mass, &time, &cause));
  const char*    diagnostic = "invalid DeepHit mass, time or cause geometry";
  const int64_t* dimensions = mass.shape.dims;
  if (mass.dtype < 0 || mass.shape.rank != 2 || !dimensions || dimensions[0] <= 0 || causes <= 0 ||
      bins <= 0 || dimensions[1] != (int64_t)causes * bins + 1 || !vector_of(time, dimensions[0]) ||
      !vector_of(cause, dimensions[0]) ||
      (cause.dtype != DATAMUNGE_NN_INT32 && cause.dtype != DATAMUNGE_NN_INT64))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", diagnostic);
  if (!backend->all)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DeepHit: missing predicate callback");

  NUMBER(GE_NUMBER, A, EVENT, 0.);
  NUMBER(LE_NUMBER, B, EVENT, (double)causes);
  BINARY(AND, A, A, B);
  bool valid;
  DATAMUNGE_TRY(backend->all(backend->user, A, &valid));
  if (!valid)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", diagnostic);

  NUMBER(CLIP, BIN, TIME, (double)bins - 1.);
  UNARY(CAST_INT64, BIN, BIN);
  INTEGER(EXPAND, BIN, BIN, 1);
  INTEGER(ARANGE, GRID, INPUT, bins);
  NUMBER(GT_NUMBER, A, EVENT, 0.);
  INTEGER(EXPAND, OBSERVED, A, 1);
  BINARY(GT, LATER, GRID, BIN);
  BINARY(EQUAL, HIT, GRID, BIN);
  BINARY(LE, PREFIX, GRID, BIN);

  for (int64_t k = 1; k <= causes; ++k) {
    NUMBER(EQUAL_NUMBER, B, EVENT, (double)k);
    INTEGER(EXPAND, B, B, 1);
    BINARY(AND, C, B, HIT);
    APPLY(WHERE, C, OBSERVED, C, LATER, 0, 0);
    UNARY(APPEND_LIKELIHOOD, C, C);
    BINARY(AND, C, B, PREFIX);
    UNARY(APPEND_PREFIX, C, C);
  }

  NUMBER(EQUAL_NUMBER, B, EVENT, 0.);
  INTEGER(EXPAND, B, B, 1);
  UNARY(APPEND_LIKELIHOOD, B, B);
  UNARY(ZEROS_LIKE, A, A);
  INTEGER(EXPAND, A, A, 1);
  UNARY(APPEND_PREFIX, A, A);
  UNARY(JOIN_LIKELIHOOD, A, A);
  BINARY(CAST_LIKE, A, A, INPUT);
  BINARY(MULTIPLY, A, INPUT, A);
  UNARY(SUM_COLUMNS, A, A);
  NUMBER(FULL_LIKE, B, A, 1e-12);
  BINARY(MAXIMUM, A, A, B);
  UNARY(LOG, A, A);
  UNARY(MEAN, A, A);
  UNARY(NEGATE, NLL, A);

  UNARY(JOIN_PREFIX, MASK, A);
  BINARY(CAST_LIKE, MASK, MASK, INPUT);
  BINARY(MATMUL_NT, C, MASK, INPUT);
  BINARY(MULTIPLY, D, MASK, INPUT);
  UNARY(SUM_COLUMNS_KEEP, D, D);
  BINARY(SUBTRACT, C, C, D);
  INTEGER(EXPAND, TIME_ROW, TIME, 0);
  INTEGER(EXPAND, TIME_COLUMN, TIME, 1);
  BINARY(GT, D, TIME_ROW, TIME_COLUMN);
  BINARY(AND, D, OBSERVED, D);
  BINARY(CAST_LIKE, D, D, INPUT);
  UNARY(SUM, E, D);
  NUMBER(DIVIDE_NUMBER, C, C, .25);
  UNARY(EXP, C, C);
  BINARY(MULTIPLY, C, D, C);
  UNARY(SUM, C, C);
  UNARY(ONES_LIKE, D, E);
  BINARY(MAXIMUM, E, E, D);
  BINARY(DIVIDE, RANK, C, E);
  return DATAMUNGE_OK;
}
