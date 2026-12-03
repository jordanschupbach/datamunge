/** @file resource_search.c
 *  @brief Synchronous and logical asynchronous scheduling with additive resource accounting. */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/resource_search.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <string.h>

typedef datamunge_optim_ResourceObservation observation;

/** @brief Growable array of observations. */
typedef struct obs_list {
  observation* data;
  size_t size, capacity;
} obs_list;

/** @brief Growable array of trial identifiers. */
typedef struct id_list {
  size_t* data;
  size_t size, capacity;
} id_list;

static datamunge_status grow(void** data, size_t* capacity, size_t need, size_t element) {
  if (need <= *capacity) return DATAMUNGE_OK;
  size_t cap = *capacity ? *capacity : 4;
  while (cap < need) {
    if (cap > SIZE_MAX / 2 / element) return datamunge_error(DATAMUNGE_NO_MEMORY, "resource_search: out of memory");
    cap *= 2;
  }
  void* p = datamunge_realloc(*data, cap * element);
  if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "resource_search: out of memory");
  *data = p;
  *capacity = cap;
  return DATAMUNGE_OK;
}

static datamunge_status obs_push(obs_list* l, observation o) {
  DATAMUNGE_TRY(grow((void**)&l->data, &l->capacity, l->size + 1, sizeof(observation)));
  l->data[l->size++] = o;
  return DATAMUNGE_OK;
}

static datamunge_status id_push(id_list* l, size_t id) {
  DATAMUNGE_TRY(grow((void**)&l->data, &l->capacity, l->size + 1, sizeof(size_t)));
  l->data[l->size++] = id;
  return DATAMUNGE_OK;
}

/** @brief Numerical loss ordering with identifier ties. */
static int better(const observation* a, const observation* b) {
  return a->loss == b->loss ? a->trial < b->trial : a->loss < b->loss;
}

/** @brief Stable merge sort by better(); @p tmp holds n elements. */
static void sort_observations(observation* a, observation* tmp, size_t n) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = n - lo > width ? lo + width : n;
      const size_t hi = n - lo > 2 * width ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = better(&a[j], &a[i]) ? a[j++] : a[i++];
      while (i < mid) tmp[k++] = a[i++];
      while (j < hi) tmp[k++] = a[j++];
    }
    memcpy(a, tmp, n * sizeof *a);
    if (width > SIZE_MAX / 4) break;
  }
}

/** @brief Scheduler state shared by the methods. */
typedef struct schedule {
  datamunge_optim_StartTrial start;
  datamunge_optim_AdvanceTrial advance;
  void* user;
  const datamunge_optim_ResourceSearchOptions* options;
  datamunge_random_MersenneTwister64 rng;
  datamunge_optim_ResourceSearchResult* result;
  obs_list trace;
} schedule;

static size_t remaining(const schedule* s) { return s->options->resource_budget - s->result->consumed; }

/** @brief Initialises the next trial with a fresh seed. */
static datamunge_status begin(schedule* s, size_t* id) {
  *id = s->result->starts++;
  return s->start(s->user, *id, datamunge_random_MersenneTwister64_next(&s->rng));
}

/** @brief Runs the advance callback for a funded tranche and records it. */
static datamunge_status complete(schedule* s, observation* o) {
  double loss = 0;
  DATAMUNGE_TRY(s->advance(s->user, o->trial, o->previous, o->resource, &loss));
  o->loss = loss;
  if (!isfinite(o->loss)) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Nonfinite resource search loss");
  datamunge_optim_ResourceSearchResult* r = s->result;
  r->consumed += o->resource - o->previous;
  ++r->evaluations;
  if (!r->has_best || o->resource > r->best.resource || (o->resource == r->best.resource && better(o, &r->best))) {
    r->best = *o;
    r->has_best = 1;
  }
  if (s->trace.size < s->options->trace_limit) DATAMUNGE_TRY(obs_push(&s->trace, *o));
  return DATAMUNGE_OK;
}

static size_t min_size(size_t a, size_t b) { return b < a ? b : a; }

/** @brief Scores one synchronous bracket, keeping the leading cohort at each rung. */
static datamunge_status run_bracket(schedule* s, const size_t* rungs, size_t rung_count, size_t start_rung,
                                    size_t desired, size_t index) {
  const size_t trials = min_size(min_size(desired, s->options->trials - s->result->starts),
                                 remaining(s) / rungs[start_rung]);
  datamunge_status status = DATAMUNGE_OK;
  observation* active = NULL;
  observation* tmp = NULL;
  if (trials > 0) {
    if (trials > SIZE_MAX / sizeof(observation)) return datamunge_error(DATAMUNGE_NO_MEMORY, "resource_search: out of memory");
    active = (observation*)datamunge_alloc(trials * sizeof(observation));
    tmp = (observation*)datamunge_alloc(trials * sizeof(observation));
    if (!active || !tmp) {
      status = datamunge_error(DATAMUNGE_NO_MEMORY, "resource_search: out of memory");
      goto done;
    }
  }
  size_t count = 0;
  for (size_t i = 0; i < trials; ++i) {
    size_t id;
    if ((status = begin(s, &id)) != DATAMUNGE_OK) goto done;
    observation o = {id, 0, rungs[start_rung], index, 0, -1};
    if ((status = complete(s, &o)) != DATAMUNGE_OK) goto done;
    active[count++] = o;
  }
  for (size_t rung = start_rung + 1; rung < rung_count && count > 0; ++rung) {
    const size_t extra = rungs[rung] - rungs[rung - 1];
    const size_t share = count / s->options->reduction;
    const size_t promoted = min_size(share < 1 ? 1 : share, remaining(s) / extra);
    sort_observations(active, tmp, count);
    count = promoted;
    for (size_t i = 0; i < count; ++i) {
      observation o = {active[i].trial, rungs[rung - 1], rungs[rung], index, 0, -1};
      if ((status = complete(s, &o)) != DATAMUNGE_OK) goto done;
      active[i] = o;
    }
  }
done:
  datamunge_free(active);
  datamunge_free(tmp);
  return status;
}

/** @brief One running ASHA tranche. */
typedef struct job {
  int busy;
  observation observation;
  size_t rung;
} job;

/** @brief ASHA scheduler state. */
typedef struct asha {
  schedule* s;
  const size_t* rungs;
  size_t rung_count;
  datamunge_optim_TrialDuration duration;
  obs_list* completed; /* rung_count lists */
  id_list* promoted;   /* rung_count - 1 lists */
  obs_list ranked;     /* scratch: sorted copy of one completed list */
  obs_list scratch;    /* merge buffer */
  size_t reserved;
  double now;
} asha;

/** @brief Reserves a funded job and assigns its completion time. */
static datamunge_status enqueue(asha* a, job* worker, observation o, size_t rung) {
  const size_t extra = o.resource - o.previous;
  double elapsed = (double)extra;
  if (a->duration) DATAMUNGE_TRY(a->duration(a->s->user, o.trial, extra, &elapsed));
  o.completion = a->now + elapsed;
  if (!(elapsed > 0 && o.completion > a->now && isfinite(o.completion)))
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Invalid virtual ASHA duration");
  worker->busy = 1;
  worker->observation = o;
  worker->rung = rung;
  a->reserved += extra;
  return DATAMUNGE_OK;
}

/** @brief Promotes an eligible completed trial or starts a fresh one on an idle worker. */
static datamunge_status dispatch(asha* a, job* worker) {
  schedule* s = a->s;
  const size_t available = remaining(s) - a->reserved;
  for (size_t from = a->rung_count - 1; from != 0; --from) {
    const size_t source = from - 1;
    if (a->rungs[from] - a->rungs[source] > available) continue;
    const obs_list* done = &a->completed[source];
    DATAMUNGE_TRY(grow((void**)&a->ranked.data, &a->ranked.capacity, done->size, sizeof(observation)));
    DATAMUNGE_TRY(grow((void**)&a->scratch.data, &a->scratch.capacity, done->size, sizeof(observation)));
    if (done->size) memcpy(a->ranked.data, done->data, done->size * sizeof(observation));
    a->ranked.size = done->size;
    sort_observations(a->ranked.data, a->scratch.data, a->ranked.size);
    const size_t count = a->ranked.size / s->options->reduction;
    id_list* promoted = &a->promoted[source];
    if (promoted->size >= count) continue;
    for (size_t i = 0; i < count; ++i) {
      const size_t id = a->ranked.data[i].trial;
      int seen = 0;
      for (size_t j = 0; j < promoted->size; ++j)
        if (promoted->data[j] == id) {
          seen = 1;
          break;
        }
      if (seen) continue;
      DATAMUNGE_TRY(id_push(promoted, id));
      const observation o = {id, a->rungs[source], a->rungs[from], 0, 0, 0};
      return enqueue(a, worker, o, from);
    }
  }
  if (a->rungs[0] <= available && s->result->starts < s->options->trials) {
    size_t id;
    DATAMUNGE_TRY(begin(s, &id));
    const observation o = {id, 0, a->rungs[0], 0, 0, 0};
    return enqueue(a, worker, o, 0);
  }
  return DATAMUNGE_OK;
}

/** @brief Runs an asynchronous schedule on logical workers. */
static datamunge_status run_asha(schedule* s, const size_t* rungs, size_t rung_count,
                                 datamunge_optim_TrialDuration duration) {
  const size_t worker_count =
      min_size(min_size(s->options->workers, s->options->trials), remaining(s) / rungs[0]);
  asha a;
  memset(&a, 0, sizeof a);
  a.s = s;
  a.rungs = rungs;
  a.rung_count = rung_count;
  a.duration = duration;
  datamunge_status status = DATAMUNGE_OK;
  job* workers = NULL;
  if (worker_count > SIZE_MAX / sizeof(job)) return datamunge_error(DATAMUNGE_NO_MEMORY, "resource_search: out of memory");
  workers = (job*)datamunge_alloc((worker_count ? worker_count : 1) * sizeof(job));
  a.completed = (obs_list*)datamunge_alloc(rung_count * sizeof(obs_list));
  a.promoted = (id_list*)datamunge_alloc(rung_count * sizeof(id_list));
  if (!workers || !a.completed || !a.promoted) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "resource_search: out of memory");
    goto done;
  }
  memset(workers, 0, (worker_count ? worker_count : 1) * sizeof(job));
  memset(a.completed, 0, rung_count * sizeof(obs_list));
  memset(a.promoted, 0, rung_count * sizeof(id_list));
  for (;;) {
    for (size_t w = 0; w < worker_count; ++w)
      if (!workers[w].busy && (status = dispatch(&a, &workers[w])) != DATAMUNGE_OK) goto done;
    size_t next = worker_count;
    for (size_t w = 0; w < worker_count; ++w)
      if (workers[w].busy &&
          (next == worker_count || workers[w].observation.completion < workers[next].observation.completion))
        next = w;
    if (next == worker_count) break;
    const job current = workers[next];
    a.now = current.observation.completion;
    a.reserved -= current.observation.resource - current.observation.previous;
    observation observed = current.observation;
    if ((status = complete(s, &observed)) != DATAMUNGE_OK) goto done;
    if (current.rung + 1 < rung_count && (status = obs_push(&a.completed[current.rung], observed)) != DATAMUNGE_OK)
      goto done;
    workers[next].busy = 0;
  }
done:
  if (a.completed)
    for (size_t r = 0; r < rung_count; ++r) datamunge_free(a.completed[r].data);
  if (a.promoted)
    for (size_t r = 0; r < rung_count; ++r) datamunge_free(a.promoted[r].data);
  datamunge_free(a.completed);
  datamunge_free(a.promoted);
  datamunge_free(a.ranked.data);
  datamunge_free(a.scratch.data);
  datamunge_free(workers);
  return status;
}

void datamunge_optim_ResourceSearchResult_free(datamunge_optim_ResourceSearchResult* result) {
  if (!result) return;
  datamunge_free(result->trace);
  memset(result, 0, sizeof *result);
}

datamunge_status datamunge_optim_resource_search(datamunge_optim_StartTrial start, datamunge_optim_AdvanceTrial advance,
                                                 datamunge_optim_TrialDuration duration, void* userdata,
                                                 const datamunge_optim_ResourceSearchOptions* options,
                                                 datamunge_optim_ResourceSearchResult* out) {
  memset(out, 0, sizeof *out);
  const int method = options->method;
  if (!start || !advance || options->resource_budget == 0 || options->trials == 0 || options->minimum_resource == 0 ||
      options->maximum_resource < options->minimum_resource || options->reduction < 2 ||
      (method == DATAMUNGE_OPTIM_RESOURCE_SEARCH_ASHA && options->workers == 0) ||
      (method != DATAMUNGE_OPTIM_RESOURCE_SEARCH_ASHA && method != DATAMUNGE_OPTIM_RESOURCE_SEARCH_HYPERBAND &&
       method != DATAMUNGE_OPTIM_RESOURCE_SEARCH_SUCCESSIVE_HALVING))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid resource search callbacks or controls");

  /* Cumulative fidelity ladder ending at the maximum. */
  size_t rung_count = 0, capacity = 0;
  size_t* rungs = NULL;
  datamunge_status status = grow((void**)&rungs, &capacity, 1, sizeof(size_t));
  if (status != DATAMUNGE_OK) return status;
  rungs[rung_count++] = options->minimum_resource;
  while (rungs[rung_count - 1] < options->maximum_resource) {
    const size_t previous = rungs[rung_count - 1];
    if ((status = grow((void**)&rungs, &capacity, rung_count + 1, sizeof(size_t))) != DATAMUNGE_OK) {
      datamunge_free(rungs);
      return status;
    }
    rungs[rung_count++] = previous > options->maximum_resource / options->reduction ? options->maximum_resource
                                                                                    : previous * options->reduction;
  }

  schedule s;
  memset(&s, 0, sizeof s);
  s.start = start;
  s.advance = advance;
  s.user = userdata;
  s.options = options;
  s.result = out;
  datamunge_random_MersenneTwister64_seed(&s.rng, options->seed);
  if (method == DATAMUNGE_OPTIM_RESOURCE_SEARCH_ASHA) {
    status = run_asha(&s, rungs, rung_count, duration);
  } else if (method == DATAMUNGE_OPTIM_RESOURCE_SEARCH_SUCCESSIVE_HALVING) {
    status = run_bracket(&s, rungs, rung_count, 0, options->trials, 0);
  } else {
    for (size_t index = 0; index < rung_count && out->starts < options->trials; ++index) {
      const size_t bracket = rung_count - 1 - index;
      const size_t available = options->trials - out->starts;
      const long double planned =
          ceill((long double)rung_count / (long double)(bracket + 1) *
                powl((long double)options->reduction, (long double)bracket));
      const size_t count = planned >= (long double)available ? available : (size_t)planned;
      if ((status = run_bracket(&s, rungs, rung_count, index, count, bracket)) != DATAMUNGE_OK) break;
    }
  }
  datamunge_free(rungs);
  if (status != DATAMUNGE_OK) {
    datamunge_free(s.trace.data);
    memset(out, 0, sizeof *out);
    return status;
  }
  out->trace = s.trace.data;
  out->trace_size = s.trace.size;
  return DATAMUNGE_OK;
}
