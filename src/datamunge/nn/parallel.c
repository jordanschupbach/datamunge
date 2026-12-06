/** @file parallel.c
 *  @brief Persistent worker groups with generation-tagged range claims. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/blas.h>
#include <datamunge/nn/parallel.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../base/platform/affinity.h"
#include "../base/platform/clock.h"
#include "../base/platform/thread.h"
#include "parallel_impl.h"

enum { index_bits = 12, index_mask = (1 << index_bits) - 1, spin_ns = 50000 };
static const uint64_t tag_mask = (UINT64_C(1) << (64 - 2 * index_bits)) - 1;

/** @brief A range claim kept on a separate cache line from other workers' claims. */
typedef struct Claim {
  _Alignas(64) DATAMUNGE_ATOMIC(uint64_t) word;
} Claim;

typedef struct Team Team;

typedef struct Worker {
  datamunge_thread* thread;
  Team*             team;
  int               participant;
} Worker;

/** @brief Borrowed callback state valid until the last claimed chunk finishes. */
typedef struct Job {
  int64_t                   first, extent, step;
  datamunge_nn_ParallelTask task;
  void*                     userdata;
  atomic_bool               failed;
  datamunge_status          status;
  char*                     error;
} Job;

/** @brief One worker configuration. Submission and replacement are externally serialized. */
struct Team {
  int                 participants;
  int                 started;
  Claim*              claims;
  void*               claim_allocation;
  Worker*             workers;
  datamunge_affinity* affinity;
  uint64_t            binding_epoch;

  datamunge_mutex* wake_mutex;
  datamunge_mutex* done_mutex;
  datamunge_cond*  wake;
  datamunge_cond*  done;
  Job*             job;
  atomic_int       active;
  atomic_bool      stop;
  _Alignas(64) DATAMUNGE_ATOMIC(int64_t) remaining;
  _Alignas(64) DATAMUNGE_ATOMIC(uint64_t) generation;
  void* allocation;
  char  error[4096];
};

/** @brief Global submission gate and atomically published configuration. */
static struct {
  atomic_flag      init;
  atomic_bool      ready;
  datamunge_mutex* submit;
  Team*            team;
  atomic_int       threads;
  uint64_t         binding_epoch;
} pool = {.init = ATOMIC_FLAG_INIT};

/** @brief Nesting and affinity binding information for one submitting thread or worker. */
typedef struct ParallelThread {
  bool in_parallel; /**< Whether nested calls must run serially. */
  uint64_t bound_epoch; /**< Latest team affinity applied to this thread. */
} ParallelThread;

DATAMUNGE_THREAD_STORAGE(ParallelThread, parallel_storage, {0})

/** @brief Return the thread state needed for safe kernel nesting. */
static ParallelThread* parallel_thread(void) {
  return datamunge_thread_require(parallel_storage());
}

static int64_t min_i(int64_t a, int64_t b) {
  return a < b ? a : b;
}
static int64_t div_up(int64_t a, int64_t b) {
  return 1 + (a - 1) / b;
}

/** @brief Choose one worker per physical core unless explicitly configured. */
static int default_threads(void) {
  const char* env = getenv("DATAMUNGE_NUM_THREADS");
  if (env) {
    char*      end;
    const long n = strtol(env, &end, 10);
    if (end != env && n > 0 && n <= INT_MAX)
      return (int)n;
  }
  const int physical = datamunge_physical_cores();
  if (physical > 0)
    return physical;
  const size_t count = datamunge_hardware_concurrency();
  return count <= INT_MAX ? (int)count : 1;
}

static uint64_t pack_claim(uint64_t tag, int64_t next, int64_t end) {
  return (tag << (2 * index_bits)) | ((uint64_t)next << index_bits) | (uint64_t)end;
}

/** @brief Claim the next chunk only if the claim still belongs to this generation. */
static int64_t take(Claim* claim, uint64_t tag) {
  uint64_t word = atomic_load_explicit(&claim->word, memory_order_relaxed);
  while ((word >> (2 * index_bits)) == tag) {
    const int64_t next = (int64_t)((word >> index_bits) & index_mask);
    if (next >= (int64_t)(word & index_mask))
      break;
    if (atomic_compare_exchange_weak_explicit(
            &claim->word,
            &word,
            word + (1 << index_bits),
            memory_order_acquire,
            memory_order_relaxed))
      return next;
  }
  return -1;
}

static bool finished(Team* team) {
  return atomic_load_explicit(&team->remaining, memory_order_acquire) == 0;
}

static bool wanted(Team* team, uint64_t seen) {
  return atomic_load_explicit(&team->stop, memory_order_acquire) ||
         atomic_load_explicit(&team->generation, memory_order_acquire) != seen;
}

/** @brief Briefly spin for work or completion before waiting on a condition variable. */
static bool spin(Team* team, bool worker, uint64_t seen) {
  const uint64_t start = datamunge_clock_monotonic_ns();
  do {
    for (int i = 0; i < 64; ++i) {
      if (worker ? wanted(team, seen) : finished(team))
        return true;
      datamunge_thread_relax();
    }
  } while (datamunge_clock_monotonic_ns() - start < spin_ns);
  return worker ? wanted(team, seen) : finished(team);
}

/** @brief Preserve the first failure while the other ranges continue executing. */
static void record_failure(Job* job, datamunge_status status) {
  bool expected = false;
  if (status != DATAMUNGE_OK &&
      atomic_compare_exchange_strong_explicit(
          &job->failed, &expected, true, memory_order_relaxed, memory_order_relaxed)) {
    job->status = status;
    snprintf(job->error, 4096, "%s", datamunge_last_error());
  }
}

/** @brief Work the local claim block first, then steal from other active participants. */
static void work(Team* team, int part, uint64_t tag) {
  const int active = atomic_load_explicit(&team->active, memory_order_relaxed);
  if (part >= active)
    return;
  ParallelThread* thread = parallel_thread();
  const bool saved = thread->in_parallel;
  thread->in_parallel = true;
  int64_t completed = 0;
  for (int k = 0; k < active; ++k) {
    Claim*  claim = &team->claims[(part + k) % active];
    int64_t chunk;
    while ((chunk = take(claim, tag)) >= 0) {
      // A successful claim keeps remaining nonzero and the borrowed job alive.
      Job* job = team->job;
      if (chunk <= (job->extent - 1) / job->step) {
        const int64_t offset = chunk * job->step;
        const int64_t first  = job->first + offset;
        const int64_t last   = first + min_i(job->extent - offset, job->step);
        record_failure(job, job->task(job->userdata, first, last));
      }
      ++completed;
    }
  }
  if (completed &&
      atomic_fetch_sub_explicit(&team->remaining, completed, memory_order_acq_rel) == completed) {
    datamunge_mutex_lock(team->done_mutex);
    datamunge_cond_broadcast(team->done);
    datamunge_mutex_unlock(team->done_mutex);
  }
  thread->in_parallel = saved;
}

static int worker_main(void* data) {
  const Worker* worker = data;
  Team*         team   = worker->team;
  parallel_thread()->in_parallel = true;
  datamunge_affinity_bind_worker(team->affinity, worker->participant);
  uint64_t seen = 0;
  for (;;) {
    if (!spin(team, true, seen)) {
      datamunge_mutex_lock(team->wake_mutex);
      while (!wanted(team, seen))
        datamunge_cond_wait(team->wake, team->wake_mutex);
      datamunge_mutex_unlock(team->wake_mutex);
    }
    if (atomic_load_explicit(&team->stop, memory_order_acquire))
      return 0;
    seen = atomic_load_explicit(&team->generation, memory_order_acquire);
    work(team, worker->participant, seen & tag_mask);
  }
}

/** @brief Stop workers before freeing state, including a partially started team. */
static void team_destroy(Team* team) {
  if (!team)
    return;
  if (team->started) {
    datamunge_mutex_lock(team->wake_mutex);
    atomic_store_explicit(&team->stop, true, memory_order_release);
    datamunge_mutex_unlock(team->wake_mutex);
    datamunge_cond_broadcast(team->wake);
    for (int i = 0; i < team->started; ++i)
      (void)datamunge_thread_join(team->workers[i].thread, NULL);
  }
  datamunge_affinity_free(team->affinity);
  datamunge_cond_free(team->done);
  datamunge_cond_free(team->wake);
  datamunge_mutex_free(team->done_mutex);
  datamunge_mutex_free(team->wake_mutex);
  datamunge_free(team->workers);
  datamunge_free(team->claim_allocation);
  datamunge_free(team->allocation);
}

static datamunge_status team_start(Team* team, int participants) {
  team->participants = participants;
  atomic_init(&team->active, 1);
  atomic_init(&team->stop, false);
  atomic_init(&team->generation, 0);
  atomic_init(&team->remaining, 0);
  if ((size_t)participants > (SIZE_MAX - 63) / sizeof(Claim))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "parallel pool: claim extent");
  team->claim_allocation = datamunge_alloc((size_t)participants * sizeof(Claim) + 63);
  team->workers          = datamunge_calloc((size_t)(participants - 1), sizeof *team->workers);
  if (!team->claim_allocation || !team->workers)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "parallel pool: worker allocation");
  team->claims = (Claim*)(((uintptr_t)team->claim_allocation + 63) & ~(uintptr_t)63);
  for (int i = 0; i < participants; ++i)
    atomic_init(&team->claims[i].word, 0);
  DATAMUNGE_TRY(datamunge_mutex_create(&team->wake_mutex));
  DATAMUNGE_TRY(datamunge_mutex_create(&team->done_mutex));
  DATAMUNGE_TRY(datamunge_cond_create(&team->wake));
  DATAMUNGE_TRY(datamunge_cond_create(&team->done));
  team->affinity = datamunge_affinity_create(participants);
  for (int i = 0; i < participants - 1; ++i) {
    Worker* worker      = &team->workers[i];
    worker->team        = team;
    worker->participant = i + 1;
    DATAMUNGE_TRY(datamunge_thread_start(&worker->thread, worker_main, worker));
    ++team->started;
  }
  return DATAMUNGE_OK;
}

/** @brief Build a replacement before discarding a usable worker configuration. */
static datamunge_status configure(int threads) {
  Team* replacement = NULL;
  if (threads > 1) {
    void* allocation = datamunge_calloc(1, sizeof *replacement + 63);
    if (!allocation)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "parallel pool: team");
    replacement             = (Team*)(((uintptr_t)allocation + 63) & ~(uintptr_t)63);
    replacement->allocation = allocation;
    const datamunge_status status =
        team_start(replacement, threads < index_mask ? threads : index_mask);
    if (status != DATAMUNGE_OK) {
      team_destroy(replacement);
      return status;
    }
    replacement->binding_epoch = ++pool.binding_epoch;
  }
  team_destroy(pool.team);
  pool.team = replacement;
  atomic_store_explicit(&pool.threads, threads, memory_order_release);
  return DATAMUNGE_OK;
}

static void pool_destroy(void) {
  if (parallel_thread()->in_parallel)
    return;
  datamunge_mutex_lock(pool.submit);
  atomic_store_explicit(&pool.threads, 1, memory_order_release);
  team_destroy(pool.team);
  pool.team = NULL;
  datamunge_mutex_unlock(pool.submit);
  datamunge_mutex_free(pool.submit);
}

/** @brief Initialize the submission gate, allowing a failed allocation to be retried. */
static datamunge_status ensure_gate(void) {
  if (atomic_load_explicit(&pool.ready, memory_order_acquire))
    return DATAMUNGE_OK;
  while (atomic_flag_test_and_set_explicit(&pool.init, memory_order_acquire))
    datamunge_thread_yield();

  datamunge_status status = DATAMUNGE_OK;
  if (!atomic_load_explicit(&pool.ready, memory_order_relaxed)) {
    status = datamunge_mutex_create(&pool.submit);
    if (status == DATAMUNGE_OK && atexit(pool_destroy) != 0) {
      datamunge_mutex_free(pool.submit);
      status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "parallel pool: teardown registration");
    }
    if (status == DATAMUNGE_OK)
      atomic_store_explicit(&pool.ready, true, memory_order_release);
  }
  atomic_flag_clear_explicit(&pool.init, memory_order_release);
  return status;
}

static datamunge_status ensure_pool(void) {
  if (atomic_load_explicit(&pool.threads, memory_order_acquire) != 0)
    return DATAMUNGE_OK;
  DATAMUNGE_TRY(ensure_gate());
  if (atomic_load_explicit(&pool.threads, memory_order_acquire) != 0)
    return DATAMUNGE_OK;
  datamunge_mutex_lock(pool.submit);
  datamunge_status status = DATAMUNGE_OK;
  if (atomic_load_explicit(&pool.threads, memory_order_relaxed) == 0)
    status = configure(default_threads());
  datamunge_mutex_unlock(pool.submit);
  return status;
}

bool datamunge_nn_parallel_one_thread(void) {
  return atomic_load_explicit(&pool.threads, memory_order_acquire) == 1;
}

datamunge_status datamunge_nn_get_num_threads(int* threads) {
  if (!threads)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "parallel pool: output required");
  DATAMUNGE_TRY(ensure_pool());
  *threads = atomic_load_explicit(&pool.threads, memory_order_relaxed);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_set_num_threads(int threads) {
  if (parallel_thread()->in_parallel)
    return datamunge_error(
        DATAMUNGE_LOGIC_ERROR, "parallel pool: cannot resize inside a pool task");
  DATAMUNGE_TRY(ensure_gate());
  datamunge_mutex_lock(pool.submit);
  const datamunge_status status = configure(threads < 1 ? default_threads() : threads);
  datamunge_mutex_unlock(pool.submit);
  return status;
}

/** @brief Publish a job under the wake mutex, then participate and wait for completion. */
static void submit_job(Team* team, Job* job, int64_t chunks) {
  ParallelThread* thread = parallel_thread();
  if (team->affinity && thread->bound_epoch != team->binding_epoch) {
    thread->bound_epoch = team->binding_epoch;
    datamunge_affinity_bind_caller(team->affinity);
  }
  const uint64_t generation = atomic_load_explicit(&team->generation, memory_order_relaxed) + 1;
  const uint64_t tag        = generation & tag_mask;
  team->job                 = job;
  atomic_store_explicit(&team->remaining, chunks, memory_order_relaxed);
  const int active = (int)min_i(team->participants, chunks);
  for (int p = 0; p < team->participants; ++p) {
    const int64_t lo = p < active ? chunks * p / active : 0;
    const int64_t hi = p < active ? chunks * (p + 1) / active : 0;
    atomic_store_explicit(&team->claims[p].word, pack_claim(tag, lo, hi), memory_order_relaxed);
  }
  atomic_store_explicit(&team->active, active, memory_order_relaxed);
  datamunge_mutex_lock(team->wake_mutex);
  atomic_store_explicit(&team->generation, generation, memory_order_release);
  datamunge_mutex_unlock(team->wake_mutex);
  datamunge_cond_broadcast(team->wake);
  work(team, 0, tag);
  if (!spin(team, false, 0)) {
    datamunge_mutex_lock(team->done_mutex);
    while (!finished(team))
      datamunge_cond_wait(team->done, team->done_mutex);
    datamunge_mutex_unlock(team->done_mutex);
  }
}

/** @brief Execute an inline callback or leave it to the calling wrapper. */
static datamunge_status serial_range(
    int64_t                   first,
    int64_t                   last,
    datamunge_nn_ParallelTask task,
    void*                     userdata,
    bool*                     deferred) {
  if (deferred) {
    *deferred = true;
    return DATAMUNGE_OK;
  }
  return task(userdata, first, last);
}

/** @brief Prepare and publish a job while the submitting caller holds the pool gate. */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static datamunge_status run_locked(
    Team*                     team,
    int64_t                   first,
    int64_t                   extent,
    int64_t                   grain,
    datamunge_nn_ParallelTask task,
    void*                     userdata) {
  const int64_t chunks =
      min_i(min_i(div_up(extent, grain), (int64_t)team->participants * 4), index_mask);
  Job job;
  job.first    = first;
  job.extent   = extent;
  job.step     = div_up(extent, chunks);
  job.task     = task;
  job.userdata = userdata;
  job.status   = DATAMUNGE_OK;
  job.error    = team->error;
  atomic_init(&job.failed, false);
  submit_job(team, &job, chunks);
  if (job.status != DATAMUNGE_OK)
    datamunge_error(job.status, "%s", job.error);
  datamunge_mutex_unlock(pool.submit);
  return job.status;
}

datamunge_status datamunge_nn_parallel_for_deferred(
    int64_t                   first,
    int64_t                   last,
    int64_t                   grain,
    datamunge_nn_ParallelTask task,
    void*                     userdata,
    bool*                     deferred) {
  if (last <= first)
    return DATAMUNGE_OK;
  if (!task)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "parallel pool: callback required");
  if (first < 0 && last > INT64_MAX + first)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "parallel pool: range extent");
  const int64_t extent = last - first;
  grain                = grain < 1 ? 1 : grain;
  if (datamunge_nn_parallel_short(first, last, grain))
    return serial_range(first, last, task, userdata, deferred);
  int threads = atomic_load_explicit(&pool.threads, memory_order_acquire);
  if (threads == 1 || parallel_thread()->in_parallel)
    return serial_range(first, last, task, userdata, deferred);
  if (!threads) {
    DATAMUNGE_TRY(ensure_pool());
    threads = atomic_load_explicit(&pool.threads, memory_order_acquire);
  }
  if (threads <= 1 || !datamunge_mutex_try_lock(pool.submit))
    return serial_range(first, last, task, userdata, deferred);

  Team* team = pool.team;
  if (!team) {
    datamunge_mutex_unlock(pool.submit);
    return serial_range(first, last, task, userdata, deferred);
  }
  return run_locked(team, first, extent, grain, task, userdata);
}

datamunge_status datamunge_nn_parallel_for(
    int64_t                   first,
    int64_t                   last,
    int64_t                   grain,
    datamunge_nn_ParallelTask task,
    void*                     userdata) {
  return datamunge_nn_parallel_for_deferred(first, last, grain, task, userdata, NULL);
}

const char* datamunge_nn_gemm_backend(void) {
#if defined(DATAMUNGE_HAVE_CBLAS) && defined(__APPLE__)
  return "accelerate";
#elif defined(DATAMUNGE_HAVE_OPENBLAS)
  return "openblas";
#elif defined(DATAMUNGE_HAVE_CBLAS)
  return "cblas";
#else
  const char* isa = datamunge_nn_blas_isa();
  if (strcmp(isa, "avx512") == 0)
    return "inhouse-avx512";
  if (strcmp(isa, "avx2") == 0)
    return "inhouse-avx2";
  return "inhouse-generic";
#endif
}
