/** @file halving_search.c
 *  @brief Synchronous bracket and asynchronous worker scheduling. */
#include <datamunge/nn/halving_search.h>
#include "../base/u64map.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/** @brief A completed trial with score for one rung. */
typedef struct TrialScore {
  double loss;
  int id;
} TrialScore;

/** @brief Compare finite scores by loss then trial ID. */
static int compare_scores(const void* left, const void* right) {
  const TrialScore* a = left;
  const TrialScore* b = right;
  if (a->loss < b->loss) return -1;
  if (a->loss > b->loss) return 1;
  return (a->id > b->id) - (a->id < b->id);
}

datamunge_status datamunge_nn_hyperband_search(
    datamunge_nn_TrialStart start, datamunge_nn_TrialAdvance advance, void* user) {
  if (!start || !advance)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Missing Hyperband callback");
  int cursor = 0;
  for (int bracket = 2; bracket >= 0; --bracket) {
    int count = (3 * (1 << bracket) + bracket) / (bracket + 1);
    TrialScore ranked[4];
    for (int i = 0; i < count; ++i)
      DATAMUNGE_TRY(start(user, cursor++, &ranked[i].id));
    for (int rung = 0; rung <= bracket; ++rung) {
      const int resource = 4 >> (bracket - rung);
      for (int i = 0; i < count; ++i) {
        DATAMUNGE_TRY(advance(user, ranked[i].id, resource, bracket, -1, &ranked[i].loss));
        if (!isfinite(ranked[i].loss))
          return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Nonfinite trial score");
      }
      if (rung < bracket) {
        qsort(ranked, (size_t)count, sizeof *ranked, compare_scores);
        count /= 2;
      }
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Ranked completed scores and IDs already promoted from one rung. */
typedef struct Rung {
  TrialScore* ranked;
  size_t count, capacity;
  datamunge_u64map promoted;
} Rung;

/** @brief Add a score to a rung while maintaining its promotion order. */
static datamunge_status insert_score(Rung* rung, TrialScore entry) {
  if (rung->count == rung->capacity) {
    if (rung->capacity > SIZE_MAX / sizeof *rung->ranked / 2)
      return datamunge_error(DATAMUNGE_OVERFLOW, "ASHA rung capacity overflow");
    const size_t capacity = rung->capacity ? 2 * rung->capacity : 8;
    TrialScore* ranked = datamunge_realloc(rung->ranked, capacity * sizeof *ranked);
    if (!ranked)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "ASHA rung workspace");
    rung->ranked = ranked;
    rung->capacity = capacity;
  }
  size_t low = 0, high = rung->count;
  while (low < high) {
    const size_t mid = low + (high - low) / 2;
    if (compare_scores(&entry, rung->ranked + mid) < 0) high = mid;
    else low = mid + 1;
  }
  memmove(rung->ranked + low + 1, rung->ranked + low,
          (rung->count - low) * sizeof *rung->ranked);
  rung->ranked[low] = entry;
  ++rung->count;
  return DATAMUNGE_OK;
}

/** @brief One logical worker's currently scheduled tranche. */
typedef struct Job {
  int id, resource;
  double finish;
} Job;

/** @brief ASHA dispatch state shared by both logical workers. */
typedef struct Search {
  Rung rungs[2];
  datamunge_nn_TrialStart start;
  datamunge_nn_TrialDuration duration;
  void* user;
  int cursor, starts;
  double time;
} Search;

/** @brief Assign a tranche using the callback's duration relative to the current time. */
static datamunge_status schedule(const Search* search, Job* worker, int id, int resource, int additional) {
  double elapsed;
  DATAMUNGE_TRY(search->duration(search->user, id, additional, &elapsed));
  const double finish = search->time + elapsed;
  if (!(elapsed > 0) || !isfinite(finish))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid ASHA duration");
  *worker = (Job){id, resource, finish};
  return DATAMUNGE_OK;
}

/** @brief Promote a top-half trial or start the next candidate on an idle worker. */
static datamunge_status dispatch(Search* search, Job* worker) {
  for (int level = 1; level >= 0; --level) {
    Rung* rung = search->rungs + level;
    for (size_t i = 0; i < rung->count / 2; ++i) {
      const int id = rung->ranked[i].id;
      size_t existing;
      int inserted;
      DATAMUNGE_TRY(datamunge_u64map_emplace(&rung->promoted, (uint64_t)id, 1, &existing, &inserted));
      if (inserted)
        return schedule(search, worker, id, 2 << level, 1 << level);
    }
  }
  if (search->cursor < search->starts) {
    int id = -1;
    DATAMUNGE_TRY(search->start(search->user, search->cursor++, &id));
    return schedule(search, worker, id, 1, 1);
  }
  return DATAMUNGE_OK;
}

/** @brief Run callbacks until no worker has a pending completion. */
static datamunge_status run_asha(Search* search, datamunge_nn_TrialAdvance advance) {
  Job workers[2] = {{.id = -1}, {.id = -1}};
  for (int i = 0; i < 2; ++i)
    DATAMUNGE_TRY(dispatch(search, workers + i));
  for (;;) {
    int next = -1;
    for (int i = 0; i < 2; ++i)
      if (workers[i].id >= 0 && (next < 0 || workers[i].finish < workers[next].finish))
        next = i;
    if (next < 0)
      return DATAMUNGE_OK;
    const Job job = workers[next];
    workers[next].id = -1;
    search->time = job.finish;
    TrialScore score = {.id = job.id};
    DATAMUNGE_TRY(advance(search->user, job.id, job.resource, 0, search->time, &score.loss));
    if (!isfinite(score.loss))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Nonfinite trial score");
    if (job.resource < 4)
      DATAMUNGE_TRY(insert_score(search->rungs + job.resource - 1, score));
    for (int i = 0; i < 2; ++i)
      if (workers[i].id < 0)
        DATAMUNGE_TRY(dispatch(search, workers + i));
  }
}

datamunge_status datamunge_nn_asha_search(
    int starts, datamunge_nn_TrialStart start, datamunge_nn_TrialAdvance advance,
    datamunge_nn_TrialDuration duration, void* user) {
  if (starts < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Negative ASHA trial budget");
  if (!start || !advance || !duration)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Missing ASHA callback");
  Search search = {.start = start, .duration = duration, .user = user, .starts = starts};
  const datamunge_status status = run_asha(&search, advance);
  for (int i = 0; i < 2; ++i) {
    datamunge_free(search.rungs[i].ranked);
    datamunge_u64map_free(&search.rungs[i].promoted);
  }
  return status;
}
