/** @file vector.c
 *  @brief Seeded vector environments with a persistent portable worker team. */
#include <datamunge/base/alloc.h>
#include <datamunge/rl/environments/vector.h>
#include <string.h>

#include "../../base/platform/thread.h"

/** @brief A synchronous batch operation, borrowed by workers until completion. */
typedef struct VecTask {
  void*                   user;    /**< Borrowed callback context. */
  datamunge_rl_VecVisit   visit;   /**< Operation on one row. */
  datamunge_rl_VecFailure failure; /**< Optional failed-row callback. */
} VecTask;

/** @brief Original vector reset or step and its result receivers. */
typedef struct EnvRows {
  datamunge_rl_VecEnv*         env;     /**< Batch supplying the child handles. */
  const datamunge_rl_Action*   actions; /**< Step actions, or NULL for reset. */
  const datamunge_rl_VecSinks* sinks;   /**< Borrowed output callbacks. */
} EnvRows;

/** @brief Native batch state and the worker synchronization it owns. */
struct datamunge_rl_VecEnv {
  datamunge_rl_Env* children;       /**< Borrowed child handles, stored in row order. */
  int               count;          /**< Number of children. */
  datamunge_thread* workers[64];    /**< Owned native workers, started only for parallel batches. */
  int               started;        /**< Number of workers successfully created. */
  int               rows_per_claim; /**< Bounded number of adjacent rows assigned together. */
  datamunge_mutex*  mutex;          /**< Protects shared dispatch and failure state. */
  datamunge_cond*   ready;      /**< Broadcast when a batch is ready or the team needs to stop. */
  datamunge_cond*   done;       /**< Signals when all rows have finished. */
  const VecTask*    pending;    /**< Borrowed operation for the current generation. */
  uint64_t          generation; /**< Increased on each submission. */
  int               next;       /**< Next row to assign to a worker. */
  int               remaining;  /**< Outstanding rows, including those in flight. */
  bool              stopping;   /**< Worker shutdown request. */
  datamunge_status  status;     /**< Status of the first failed row in completion order. */
  int               failed_row; /**< Index of that row. */
  char              failure_message[4096]; /**< Copy of the worker's thread-local diagnostic. */
};

/** @brief Compare validated borrowed Float32 sequences, preserving source equality semantics. */
static bool equal_coordinates(datamunge_cvec_f32 a, datamunge_cvec_f32 b) {
  if (a.size != b.size || (a.size && (!a.data || !b.data)))
    return false;
  for (size_t i = 0; i < a.size; ++i)
    if (datamunge_cvec_f32_get(a, i) != datamunge_cvec_f32_get(b, i))
      return false;
  return true;
}

/** @brief Match every field of the original action-space descriptor. */
static bool equal_space(datamunge_rl_ActionSpace a, datamunge_rl_ActionSpace b) {
  return a.kind == b.kind && a.n == b.n && a.dim == b.dim && equal_coordinates(a.low, b.low) &&
         equal_coordinates(a.high, b.high);
}

/** @brief Create, validate and seed one child before requesting the next one. */
static datamunge_status prepare_children(
    datamunge_rl_VecEnv*    env,
    datamunge_rl_VecFactory factory,
    void*                   user,
    uint64_t                seed) {
  for (int row = 0; row < env->count; ++row) {
    datamunge_rl_Env* child = &env->children[row];
    DATAMUNGE_TRY(factory(user, row, child));
    if (!child->ops)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "null environment factory result");
    int width = 0;
    DATAMUNGE_TRY(datamunge_rl_Env_obs_size(*child, &width));
    if (width < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "negative observation width");
    if (row) {
      const datamunge_rl_Env   first   = env->children[0];
      datamunge_rl_ActionSpace initial = {0}, current = {0};
      DATAMUNGE_TRY(datamunge_rl_Env_action_space(first, &initial));
      DATAMUNGE_TRY(datamunge_rl_Env_action_space(*child, &current));
      const bool matches     = equal_space(initial, current);
      int        first_width = 0;
      DATAMUNGE_TRY(datamunge_rl_Env_obs_size(*child, &width));
      DATAMUNGE_TRY(datamunge_rl_Env_obs_size(first, &first_width));
      if (width != first_width || !matches)
        return datamunge_error(
            DATAMUNGE_INVALID_ARGUMENT, "heterogeneous vector environment geometry");
    }
    DATAMUNGE_TRY(datamunge_rl_Env_seed(*child, seed + (uint64_t)row));
  }
  return DATAMUNGE_OK;
}

/** @brief Step a native child and publish its observation before a possible reset. */
static datamunge_status step_row(void* user, int row, bool* finished) {
  const EnvRows*          task   = user;
  datamunge_rl_StepResult result = {0};
  DATAMUNGE_TRY(datamunge_rl_Env_step(task->env->children[row], task->actions[row], &result));
  *finished = result.terminated || result.truncated;
  return task->sinks->step(task->sinks->user, row, &result);
}

/** @brief Reset a native child and publish its initial observation. */
static datamunge_status reset_row(void* user, int row) {
  const EnvRows*     task = user;
  datamunge_cvec_f32 obs  = {0};
  DATAMUNGE_TRY(datamunge_rl_Env_reset(task->env->children[row], &obs));
  return task->sinks->observe(task->sinks->user, row, obs);
}

/** @brief Dispatch one native environment operation. */
static datamunge_status env_row(void* user, int row) {
  const EnvRows* task = user;
  return datamunge_rl_vec_run_row_impl(user, step_row, reset_row, row, task->actions != NULL);
}

/** @brief Validate one native action before any child advances. */
static datamunge_status validate_row(void* user, int row) {
  const EnvRows*           task  = user;
  datamunge_rl_ActionSpace space = {0};
  DATAMUNGE_TRY(datamunge_rl_Env_action_space(task->env->children[row], &space));
  return datamunge_rl_env_validate_action(space, task->actions[row]);
}

/** @brief Notify the caller of a failure during a native batch. */
static void notify_failure(void* user, int row) {
  const EnvRows* task = user;
  task->sinks->failure(task->sinks->user, row);
}

/** @brief Retain the first failure and its worker-local diagnostic. */
static void record_failure(datamunge_rl_VecEnv* env, datamunge_status status, int row) {
  datamunge_mutex_lock(env->mutex);
  if (env->status == DATAMUNGE_OK) {
    const char*  message  = datamunge_last_error();
    const size_t length   = strlen(message);
    const size_t capacity = sizeof env->failure_message;
    const size_t copied   = length < capacity ? length : capacity - 1;
    memcpy(env->failure_message, message, copied);
    env->failure_message[copied] = '\0';
    env->status                  = status;
    env->failed_row              = row;
  }
  datamunge_mutex_unlock(env->mutex);
}

/** @brief Claim a short row range under the mutex and execute it on independent children. */
static int worker_main(void* user) {
  datamunge_rl_VecEnv* env  = user;
  uint64_t             seen = 0;
  datamunge_mutex_lock(env->mutex);
  for (;;) {
    while (!env->stopping && seen == env->generation)
      datamunge_cond_wait(env->ready, env->mutex);
    if (env->stopping)
      break;
    seen = env->generation;
    while (env->next < env->count) {
      const int first     = env->next;
      const int limit     = first + env->rows_per_claim;
      const int end       = limit < env->count ? limit : env->count;
      env->next           = end;
      const VecTask* task = env->pending;
      datamunge_mutex_unlock(env->mutex);
      for (int row = first; row < end; ++row) {
        datamunge_clear_error();
        const datamunge_status status = task->visit(task->user, row);
        if (status != DATAMUNGE_OK) {
          if (task->failure)
            task->failure(task->user, row);
          record_failure(env, status, row);
        }
      }
      datamunge_mutex_lock(env->mutex);
      env->remaining -= end - first;
      if (!env->remaining)
        datamunge_cond_signal(env->done);
    }
  }
  datamunge_mutex_unlock(env->mutex);
  return 0;
}

/** @brief Allocate synchronization resources and start the effective number of workers. */
static datamunge_status start_workers(datamunge_rl_VecEnv* env, int threads) {
  if (threads <= 1)
    return DATAMUNGE_OK;
  enum { claims_per_worker = 8, maximum_claim_size = 8 };
  const int share     = env->count / (claims_per_worker * threads);
  env->rows_per_claim = share < 1 ? 1 : (share > maximum_claim_size ? maximum_claim_size : share);
  DATAMUNGE_TRY(datamunge_mutex_create(&env->mutex));
  DATAMUNGE_TRY(datamunge_cond_create(&env->ready));
  DATAMUNGE_TRY(datamunge_cond_create(&env->done));
  for (int i = 0; i < threads; ++i) {
    DATAMUNGE_TRY(datamunge_thread_start(&env->workers[i], worker_main, env));
    ++env->started;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_VecEnv_create(
    datamunge_rl_VecFactory factory,
    void*                   user,
    int                     count,
    uint64_t                seed,
    int                     threads,
    datamunge_rl_VecEnv**   out) {
  if (!factory || count < 1 || count > 4096 || threads < 1 || threads > 64 || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "vector environment factory/count/threads");
  datamunge_rl_VecEnv* env = datamunge_calloc(1, sizeof *env);
  if (!env)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate vector environment");
  env->count    = count;
  env->children = datamunge_calloc((size_t)count, sizeof *env->children);
  datamunge_status status =
      env->children
          ? prepare_children(env, factory, user, seed)
          : datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate vector environment children");
  if (status == DATAMUNGE_OK)
    status = start_workers(env, threads < count ? threads : count);
  if (status == DATAMUNGE_OK)
    *out = env;
  else
    datamunge_rl_VecEnv_free(env);
  return status;
}

void datamunge_rl_VecEnv_free(datamunge_rl_VecEnv* env) {
  if (!env)
    return;
  if (env->started) {
    datamunge_mutex_lock(env->mutex);
    env->stopping = true;
    datamunge_mutex_unlock(env->mutex);
    datamunge_cond_broadcast(env->ready);
    for (int i = 0; i < env->started; ++i)
      (void)datamunge_thread_join(env->workers[i], NULL);
  }
  datamunge_cond_free(env->done);
  datamunge_cond_free(env->ready);
  datamunge_mutex_free(env->mutex);
  datamunge_free(env->children);
  datamunge_free(env);
}

int datamunge_rl_VecEnv_size(const datamunge_rl_VecEnv* env) {
  return env ? env->count : 0;
}

datamunge_status
datamunge_rl_VecEnv_child(const datamunge_rl_VecEnv* env, int row, datamunge_rl_Env* out) {
  if (!env || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid vector environment query");
  if (row < 0 || row >= env->count)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "environment index");
  *out = env->children[row];
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_VecEnv_dispatch(
    datamunge_rl_VecEnv*    env,
    void*                   user,
    datamunge_rl_VecVisit   visit,
    datamunge_rl_VecFailure failure,
    int*                    failed_row) {
  if (failed_row)
    *failed_row = -1;
  if (!env || !visit)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid vector dispatch");
  if (!env->started) {
    int                    row    = -1;
    const datamunge_status status = datamunge_rl_vec_each_row_impl(env->count, visit, user, &row);
    if (status != DATAMUNGE_OK && failure)
      failure(user, row);
    if (failed_row)
      *failed_row = row;
    return status;
  }
  const VecTask task = {user, visit, failure};

  datamunge_mutex_lock(env->mutex);
  env->next      = 0;
  env->remaining = env->count;
  env->status    = DATAMUNGE_OK;
  env->pending   = &task;
  ++env->generation;
  datamunge_mutex_unlock(env->mutex);
  datamunge_cond_broadcast(env->ready);
  datamunge_mutex_lock(env->mutex);
  while (env->remaining)
    datamunge_cond_wait(env->done, env->mutex);
  env->pending                  = NULL;
  const datamunge_status status = env->status;
  if (status != DATAMUNGE_OK) {
    if (failed_row)
      *failed_row = env->failed_row;
    datamunge_error(status, "%s", env->failure_message);
  }
  datamunge_mutex_unlock(env->mutex);
  return status;
}

datamunge_status datamunge_rl_VecEnv_reset(
    datamunge_rl_VecEnv*         env,
    const datamunge_rl_VecSinks* sinks,
    int*                         failed_row) {
  if (failed_row)
    *failed_row = -1;
  if (!env || !sinks || !sinks->observe)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid vector reset output");
  if (sinks->begin)
    DATAMUNGE_TRY(sinks->begin(sinks->user, env->count));
  EnvRows task = {env, NULL, sinks};
  return datamunge_rl_VecEnv_dispatch(
      env, &task, env_row, sinks->failure ? notify_failure : NULL, failed_row);
}

datamunge_status datamunge_rl_VecEnv_step(
    datamunge_rl_VecEnv*         env,
    const datamunge_rl_Action*   actions,
    size_t                       count,
    const datamunge_rl_VecSinks* sinks,
    int*                         failed_row) {
  if (failed_row)
    *failed_row = -1;
  if (!env || !actions || count != (size_t)env->count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "one action per environment required");
  if (!sinks || !sinks->observe || !sinks->step)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid vector step output");
  EnvRows task = {env, actions, sinks};
  DATAMUNGE_TRY(datamunge_rl_vec_each_row_impl(env->count, validate_row, &task, NULL));
  if (sinks->begin)
    DATAMUNGE_TRY(sinks->begin(sinks->user, env->count));
  return datamunge_rl_VecEnv_dispatch(
      env, &task, env_row, sinks->failure ? notify_failure : NULL, failed_row);
}
