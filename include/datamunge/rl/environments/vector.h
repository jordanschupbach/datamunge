/** @file vector.h
 *  @brief Native vector environment dispatch, seeded construction and terminal auto-reset. */
#ifndef DATAMUNGE_RL_ENVIRONMENTS_VECTOR_H
#define DATAMUNGE_RL_ENVIRONMENTS_VECTOR_H

#include <datamunge/rl/environments/interface.h>

DATAMUNGE_C_BEGIN

/** @brief Opaque batch of borrowed environments and persistent workers.
 *  @par Example
 *  See datamunge_rl_VecEnv_create().
 */
typedef struct datamunge_rl_VecEnv datamunge_rl_VecEnv;

/** @brief Produce one borrowed environment per index, in increasing index order. */
typedef datamunge_status (*datamunge_rl_VecFactory)(void* user, int row, datamunge_rl_Env* env);

/** @brief Run a caller-supplied operation on one row. */
typedef datamunge_status (*datamunge_rl_VecVisit)(void* user, int row);

/** @brief Handle a failed row on the same thread that executed it. */
typedef void (*datamunge_rl_VecFailure)(void* user, int row);

/** @brief Synchronous output callbacks for vector reset and step.
 *
 * Output callbacks can run concurrently on distinct rows. Observation views must be consumed
 * during the callback. The caller serializes calls on a single vector environment.
 * @par Example
 * See datamunge_rl_VecEnv_step().
 */
typedef struct datamunge_rl_VecSinks {
  void* user; /**< Caller-owned context, valid for the synchronous call. */
  /** @brief Prepare output storage after validation, on the calling thread. Optional. */
  datamunge_status (*begin)(void* user, int count);
  /** @brief Consume a reset observation, including after a terminal or truncated step. Required. */
  datamunge_status (*observe)(void* user, int row, datamunge_cvec_f32 obs);
  /** @brief Consume a step result before any auto-reset can invalidate its view. Required for step.
   */
  datamunge_status (*step)(void* user, int row, const datamunge_rl_StepResult* result);
  /** @brief Called on the thread of a failed row, before returning its error. Optional. */
  void (*failure)(void* user, int row);
} datamunge_rl_VecSinks;

/** @brief Build a homogeneous batch and seed row i with seed+i.
 * The factory and its user pointer are used only during construction. Borrowed child contexts
 * must remain alive through destruction of the vector environment. Distinct rows must be
 * independently usable, with no shared mutable simulation state accessed by workers.
 * @param factory Function supplying each child environment.
 * @param user Context passed to the factory.
 * @param count Number of child environments in [1,4096].
 * @param seed Seed for the first row. Unsigned addition wraps for subsequent rows.
 * @param threads Worker count in [1,64], capped at count. One uses the calling thread.
 * @param out Receives the batch on success. The caller releases it with datamunge_rl_VecEnv_free().
 * @return DATAMUNGE_OK, the first constructor callback failure, invalid geometry or a resource
 * error.
 * @par Example
 * With a factory supplying four live child handles, call
 * `datamunge_rl_VecEnv_create(factory, user, 4, 7, 2, &batch)`.
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_VecEnv_create(
    datamunge_rl_VecFactory factory,
    void*                   user,
    int                     count,
    uint64_t                seed,
    int                     threads,
    datamunge_rl_VecEnv**   out);

/** @brief Join the worker team and free the batch. The caller retains ownership of its children.
 * @param env Batch to release, or NULL.
 * @par Example
 * Call `datamunge_rl_VecEnv_free(batch)` after the last synchronous operation.
 */
DATAMUNGE_C_API void datamunge_rl_VecEnv_free(datamunge_rl_VecEnv* env);

/** @brief Count the environments in the batch.
 * @param env Batch, or NULL to return zero.
 * @return Number of environments.
 * @par Example
 * Use `datamunge_rl_VecEnv_size(batch)` to size an action array.
 */
DATAMUNGE_C_API int datamunge_rl_VecEnv_size(const datamunge_rl_VecEnv* env);

/** @brief Borrow the child handle at a validated row index.
 * @param env Batch.
 * @param row Child index in [0,size).
 * @param out Receives the original borrowed handle.
 * @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE or DATAMUNGE_INVALID_ARGUMENT.
 * @par Example
 * Pass `datamunge_rl_VecEnv_child(batch, 0, &child)` to obtain the first child.
 */
DATAMUNGE_C_API datamunge_status
datamunge_rl_VecEnv_child(const datamunge_rl_VecEnv* env, int row, datamunge_rl_Env* out);

/** @brief Reset all environments, retaining their active random streams.
 * On a serial failure, later rows do not run. Workers finish their batch before a failure returns.
 * @param env Batch.
 * @param sinks Output callbacks with observe required.
 * @param failed_row Optional output for the first failed row or -1 for a non-row error or success.
 * @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or the first callback failure.
 * @par Example
 * Use an observe callback to copy each reset observation into a caller-owned row buffer.
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_VecEnv_reset(
    datamunge_rl_VecEnv*         env,
    const datamunge_rl_VecSinks* sinks,
    int*                         failed_row);

/** @brief Validate every action, then step each child, immediately resetting finished episodes.
 * For ongoing episodes, step receives the next observation. For finished episodes, step receives
 * the final observation and observe receives the initial observation from the following reset.
 * @param env Batch.
 * @param actions Contiguous actions in environment order. Each owns or borrows its coordinates
 *                through the call.
 * @param count Number of actions, equal to the batch size.
 * @param sinks Output callbacks with step and observe required.
 * @param failed_row Optional output for the first failed row or -1 for a non-row error or success.
 * @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or the first callback failure. Invalid actions
 *         leave all child states untouched. Other failures can leave some children advanced.
 * @par Example
 * In the step callback, copy terminated or truncated observations to final rows. In the observe
 * callback, copy the initial observation of the next episode to the live row.
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_VecEnv_step(
    datamunge_rl_VecEnv*         env,
    const datamunge_rl_Action*   actions,
    size_t                       count,
    const datamunge_rl_VecSinks* sinks,
    int*                         failed_row);

/** @brief Dispatch a custom row operation on the persistent team.
 * The operation is synchronous. Calls on one batch must be serialized. In serial mode a
 * failure stops later rows. In threaded mode all rows finish before the first failure returns.
 * @param env Batch.
 * @param user Caller context available through completion.
 * @param visit Operation on one row, possibly concurrent with other rows.
 * @param failure Optional callback on the thread of each failed row.
 * @param failed_row Optional output for the first failed row, or -1 for success or a non-row error.
 * @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or the first row failure.
 * @par Example
 * Use a row callback to collect custom observations from independent children.
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_VecEnv_dispatch(
    datamunge_rl_VecEnv*    env,
    void*                   user,
    datamunge_rl_VecVisit   visit,
    datamunge_rl_VecFailure failure,
    int*                    failed_row);

/** @brief Test whether a row is terminal or truncated, with the C++ API's index validation.
 * @param terminated Termination flags.
 * @param truncated Truncation flags of the same size.
 * @param row Row index.
 * @param out Receives the combined flag.
 * @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE or DATAMUNGE_INVALID_ARGUMENT.
 * @par Example
 * With aligned one-row flag views, call `datamunge_rl_vec_done(terminal, truncated, 0, &done)`.
 */
DATAMUNGE_C_INLINE datamunge_status datamunge_rl_vec_done(
    datamunge_cvec_u8 terminated,
    datamunge_cvec_u8 truncated,
    int               row,
    bool*             out) {
  if (row < 0 || (size_t)row >= terminated.size || terminated.size != truncated.size)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "vector result row");
  if (!out || !terminated.data || !truncated.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid vector result views");
  *out = datamunge_cvec_u8_get(terminated, (size_t)row) ||
         datamunge_cvec_u8_get(truncated, (size_t)row);
  return DATAMUNGE_OK;
}

DATAMUNGE_C_END
/** @brief Process rows in order, stopping before advancing past the first failure. */
#ifdef __cplusplus
template<class Visit>
#endif
static inline datamunge_status datamunge_rl_vec_each_row_impl(
    int count,
#ifdef __cplusplus
    Visit visit,
#else
    datamunge_rl_VecVisit visit,
    void*                 user,
#endif
    int* failed_row) {
  for (int row = 0; row < count; ++row) {
#ifdef __cplusplus
    const datamunge_status status = visit(row);
#else
    const datamunge_status status = visit(user, row);
#endif
    if (status != DATAMUNGE_OK) {
      if (failed_row)
        *failed_row = row;
      return status;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Execute the common step and auto-reset sequence for a single row. */
#ifdef __cplusplus
template<class Row>
#endif
static inline datamunge_status datamunge_rl_vec_run_row_impl(
#ifdef __cplusplus
    Row* task,
#else
    void* task,
    datamunge_status (*step)(void*, int, bool*),
    datamunge_rl_VecVisit reset,
#endif
    int  row,
    bool stepping) {
  if (stepping) {
    bool finished = false;
#ifdef __cplusplus
    DATAMUNGE_TRY(task->step(row, &finished));
#else
    DATAMUNGE_TRY(step(task, row, &finished));
#endif
    if (!finished)
      return DATAMUNGE_OK;
  }
#ifdef __cplusplus
  return task->reset(row);
#else
  return reset(task, row);
#endif
}

#endif
