/** @file realtime_scheduling.c
 *  @brief Exact utilization screening, retained-backlog periodic scheduling and timelines. */
#include <datamunge/algorithms/realtime_scheduling.h>

#include "../base/u64map.h"
#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/palette.h>

#include <math.h>
#include <string.h>

#define RT_IDLE SIZE_MAX

datamunge_status datamunge_algorithms_rt_validate(const datamunge_algorithms_RTTask* tasks, size_t n) {
  datamunge_u64map ids;
  datamunge_u64map_init(&ids);
  datamunge_status st = DATAMUNGE_OK;
  for (size_t i = 0; i < n && st == DATAMUNGE_OK; ++i) {
    const datamunge_algorithms_RTTask* t = &tasks[i];
    size_t existing = 0;
    int inserted = 0;
    if (t->period <= 0 || t->wcet < 0 || t->id == RT_IDLE) {
      inserted = 0;
    } else {
      st = datamunge_u64map_emplace(&ids, (uint64_t)t->id, i, &existing, &inserted);
      if (st != DATAMUNGE_OK) break;
    }
    if (!inserted)
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "real-time tasks need positive periods, nonnegative work and unique non-idle ids");
  }
  datamunge_u64map_free(&ids);
  return st;
}

/** @brief Checks the policy value. */
static datamunge_status validate_policy(int policy) {
  if (policy != DATAMUNGE_RT_EARLIEST_DEADLINE && policy != DATAMUNGE_RT_RATE_MONOTONIC)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid real-time scheduling policy");
  return DATAMUNGE_OK;
}

/** @brief Checked size_t addition. */
static datamunge_status rt_add(size_t* a, size_t b) {
  if (b > RT_IDLE - *a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "real-time count overflow");
  *a += b;
  return DATAMUNGE_OK;
}

/** @brief Release counts and N + H + J; @p jobs receives J. */
static datamunge_status geometry(const datamunge_algorithms_RTTask* tasks, size_t n, int horizon, size_t* jobs,
                                 size_t* entries) {
  if (horizon < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "negative real-time horizon");
  const size_t h = (size_t)horizon;
  *jobs = 0;
  if (h && n > RT_IDLE / h) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "real-time release-check count overflow");
  for (size_t i = 0; i < n; ++i)
    if (h) DATAMUNGE_TRY(rt_add(jobs, 1 + (h - 1) / (size_t)tasks[i].period));
  /* The C++ history vectors' size limits (libstdc++ max_size: PTRDIFF_MAX / element size). */
  if (h > (size_t)PTRDIFF_MAX / sizeof(size_t) || *jobs > (size_t)PTRDIFF_MAX / sizeof(datamunge_algorithms_RTJob))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "real-time history geometry exceeds container limits");
  size_t total = n;
  DATAMUNGE_TRY(rt_add(&total, h));
  DATAMUNGE_TRY(rt_add(&total, *jobs));
  *entries = total;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_rt_utilization(const datamunge_algorithms_RTTask* tasks, size_t n, double* out) {
  DATAMUNGE_TRY(datamunge_algorithms_rt_validate(tasks, n));
  double total = 0;
  for (size_t i = 0; i < n; ++i) total += (double)tasks[i].wcet / tasks[i].period;
  *out = total;
  return DATAMUNGE_OK;
}

/** @brief Little-endian base-2^32 natural number. */
typedef struct Natural {
  uint32_t* w; /**< Limbs. */
  size_t size; /**< Used limbs (at least one). */
} Natural;

static void nat_multiply(Natural* a, uint32_t factor) {
  uint64_t carry = 0;
  for (size_t i = 0; i < a->size; ++i) {
    const uint64_t product = (uint64_t)a->w[i] * factor + carry;
    a->w[i] = (uint32_t)product;
    carry = product >> 32;
  }
  if (carry) a->w[a->size++] = (uint32_t)carry;
  while (a->size > 1 && a->w[a->size - 1] == 0) --a->size;
}

static void nat_add(Natural* a, const Natural* b) {
  while (a->size < b->size) a->w[a->size++] = 0;
  uint64_t carry = 0;
  for (size_t i = 0; i < a->size; ++i) {
    const uint64_t sum = (uint64_t)a->w[i] + (i < b->size ? b->w[i] : 0) + carry;
    a->w[i] = (uint32_t)sum;
    carry = sum >> 32;
  }
  if (carry) a->w[a->size++] = (uint32_t)carry;
}

static int nat_greater(const Natural* a, const Natural* b) {
  if (a->size != b->size) return a->size > b->size;
  for (size_t i = a->size; i-- > 0;)
    if (a->w[i] != b->w[i]) return a->w[i] > b->w[i];
  return 0;
}

datamunge_status datamunge_algorithms_edf_schedulable(const datamunge_algorithms_RTTask* tasks, size_t n, int* out) {
  DATAMUNGE_TRY(datamunge_algorithms_rt_validate(tasks, n));
  if (n > SIZE_MAX / 4 / sizeof(uint32_t) - 4) return DATAMUNGE_NO_MEMORY;
  const size_t limbs = n + 4;
  uint32_t* storage = (uint32_t*)datamunge_alloc(3 * limbs * sizeof(uint32_t));
  if (!storage) return DATAMUNGE_NO_MEMORY;
  Natural numerator = {storage, 1}, denominator = {storage + limbs, 1}, contribution = {storage + 2 * limbs, 1};
  numerator.w[0] = 0;
  denominator.w[0] = 1;
  *out = 1;
  for (size_t i = 0; i < n; ++i) {
    memcpy(contribution.w, denominator.w, denominator.size * sizeof(uint32_t));
    contribution.size = denominator.size;
    nat_multiply(&contribution, (uint32_t)tasks[i].wcet);
    nat_multiply(&numerator, (uint32_t)tasks[i].period);
    nat_add(&numerator, &contribution);
    nat_multiply(&denominator, (uint32_t)tasks[i].period);
    if (nat_greater(&numerator, &denominator)) {
      *out = 0;
      break;
    }
  }
  datamunge_free(storage);
  return DATAMUNGE_OK;
}

double datamunge_algorithms_rate_monotonic_bound(size_t n) {
  if (!n) return 1;
  const double count = (double)n;
  return count * expm1(log(2.) / count);
}

datamunge_status datamunge_algorithms_rate_monotonic_schedulable(const datamunge_algorithms_RTTask* tasks, size_t n,
                                                                 int* out) {
  double u = 0;
  DATAMUNGE_TRY(datamunge_algorithms_rt_utilization(tasks, n, &u));
  *out = u <= datamunge_algorithms_rate_monotonic_bound(n);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_rate_monotonic_priorities(const datamunge_algorithms_RTTask* tasks, size_t n,
                                                                size_t* out) {
  DATAMUNGE_TRY(datamunge_algorithms_rt_validate(tasks, n));
  size_t* order = (size_t*)datamunge_alloc((2 * n + 1) * sizeof(size_t));
  if (!order) return DATAMUNGE_NO_MEMORY;
  size_t* tmp = order + n;
  for (size_t i = 0; i < n; ++i) order[i] = i;
  /* Bottom-up stable merge sort by period. */
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t a = lo, b = mid, k = lo;
      while (a < mid && b < hi) tmp[k++] = tasks[order[b]].period < tasks[order[a]].period ? order[b++] : order[a++];
      while (a < mid) tmp[k++] = order[a++];
      while (b < hi) tmp[k++] = order[b++];
    }
    memcpy(order, tmp, n * sizeof(size_t));
  }
  for (size_t i = 0; i < n; ++i) out[i] = tasks[order[i]].id;
  datamunge_free(order);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_rt_trace_entries(const datamunge_algorithms_RTTask* tasks, size_t n, int horizon,
                                                       size_t* out) {
  DATAMUNGE_TRY(datamunge_algorithms_rt_validate(tasks, n));
  size_t jobs = 0;
  return geometry(tasks, n, horizon, &jobs, out);
}

/** @brief One unfinished job in the ready heap. */
typedef struct Ready {
  size_t task;      /**< Task index. */
  int release;      /**< Release time. */
  int64_t deadline; /**< Absolute deadline. */
  int remaining;    /**< Positive remaining work. */
  size_t id;        /**< Global release-order id. */
} Ready;

/** @brief Heap state. */
typedef struct Heap {
  Ready* data;                          /**< Entries. */
  size_t size;                          /**< Entries used. */
  size_t cap;                           /**< Allocated. */
  const datamunge_algorithms_RTTask* tasks; /**< Task metadata. */
  datamunge_algorithms_RTPolicy policy; /**< Policy. */
} Heap;

/** @brief Whether @p a has higher priority than @p b (smaller key, task, release). */
static int higher(const Heap* h, const Ready* a, const Ready* b) {
  const int64_t ka = h->policy == DATAMUNGE_RT_EARLIEST_DEADLINE ? a->deadline : (int64_t)h->tasks[a->task].period;
  const int64_t kb = h->policy == DATAMUNGE_RT_EARLIEST_DEADLINE ? b->deadline : (int64_t)h->tasks[b->task].period;
  if (ka != kb) return ka < kb;
  if (a->task != b->task) return a->task < b->task;
  return a->release < b->release;
}

static datamunge_status heap_push(Heap* h, Ready r) {
  if (h->size == h->cap) {
    const size_t cap = h->cap ? 2 * h->cap : 16;
    Ready* d = (Ready*)datamunge_realloc(h->data, cap * sizeof *d);
    if (!d) return DATAMUNGE_NO_MEMORY;
    h->data = d;
    h->cap = cap;
  }
  size_t i = h->size++;
  while (i > 0) {
    const size_t parent = (i - 1) / 2;
    if (!higher(h, &r, &h->data[parent])) break;
    h->data[i] = h->data[parent];
    i = parent;
  }
  h->data[i] = r;
  return DATAMUNGE_OK;
}

static Ready heap_pop(Heap* h) {
  const Ready top = h->data[0];
  const Ready last = h->data[--h->size];
  size_t i = 0;
  for (;;) {
    size_t child = 2 * i + 1;
    if (child >= h->size) break;
    if (child + 1 < h->size && higher(h, &h->data[child + 1], &h->data[child])) ++child;
    if (!higher(h, &h->data[child], &last)) break;
    h->data[i] = h->data[child];
    i = child;
  }
  if (h->size) h->data[i] = last;
  return top;
}

/** @brief Growable timeline. */
typedef struct Timeline {
  datamunge_algorithms_RTSlice* data; /**< Slices. */
  size_t size;                        /**< Used. */
  size_t cap;                         /**< Allocated. */
} Timeline;

static datamunge_status append(Timeline* tl, size_t id, int t) {
  if (tl->size && tl->data[tl->size - 1].id == id && tl->data[tl->size - 1].end == t) {
    tl->data[tl->size - 1].end = t + 1;
    return DATAMUNGE_OK;
  }
  if (tl->size == tl->cap) {
    const size_t cap = tl->cap ? 2 * tl->cap : 16;
    datamunge_algorithms_RTSlice* d = (datamunge_algorithms_RTSlice*)datamunge_realloc(tl->data, cap * sizeof *d);
    if (!d) return DATAMUNGE_NO_MEMORY;
    tl->data = d;
    tl->cap = cap;
  }
  const datamunge_algorithms_RTSlice s = {id, t, t + 1};
  tl->data[tl->size++] = s;
  return DATAMUNGE_OK;
}

/** @brief Counts a task's unfinished latest job at its deadline. */
static datamunge_status due(size_t task, const size_t* pending, const size_t* last,
                            datamunge_algorithms_RTSimulation* out, datamunge_algorithms_RTJob* jobs) {
  if (!pending[task]) return DATAMUNGE_OK;
  DATAMUNGE_TRY(rt_add(&out->work.deadline_misses, 1));
  out->deadline_missed = 1;
  if (jobs) jobs[last[task]].missed = true;
  return DATAMUNGE_OK;
}

/** @brief The shared EDF/RMS run; @p jobs and @p tick_jobs are non-NULL when tracing. */
static datamunge_status core(const datamunge_algorithms_RTTask* tasks, size_t n, int horizon,
                             datamunge_algorithms_RTPolicy policy, datamunge_algorithms_RTSimulation* out,
                             datamunge_algorithms_RTJob* jobs, size_t* tick_jobs, size_t* pending, size_t* last,
                             Heap* ready, Timeline* tl) {
  size_t previous = RT_IDLE;
  int previous_unfinished = 0;
  ready->tasks = tasks;
  ready->policy = policy;
  for (size_t i = 0; i < n; ++i) {
    pending[i] = 0;
    last[i] = RT_IDLE;
  }
  for (int t = 0; t < horizon; ++t) {
    DATAMUNGE_TRY(rt_add(&out->work.ticks, 1));
    DATAMUNGE_TRY(rt_add(&out->work.release_checks, n));
    for (size_t i = 0; i < n; ++i)
      if (t % tasks[i].period == 0) {
        if (t) DATAMUNGE_TRY(due(i, pending, last, out, jobs));
        const size_t id = out->work.jobs_released;
        DATAMUNGE_TRY(rt_add(&out->work.jobs_released, 1));
        last[i] = id;
        const int64_t deadline = (int64_t)t + tasks[i].period;
        if (jobs) {
          const datamunge_algorithms_RTJob job = {i, t, deadline, 0, tasks[i].wcet == 0 ? t : -1, false};
          jobs[id] = job;
        }
        if (tasks[i].wcet == 0) {
          DATAMUNGE_TRY(rt_add(&out->work.jobs_completed, 1));
        } else {
          DATAMUNGE_TRY(rt_add(&pending[i], 1));
          const Ready r = {i, t, deadline, tasks[i].wcet, id};
          DATAMUNGE_TRY(heap_push(ready, r));
        }
      }
    if (out->work.peak_ready < ready->size) out->work.peak_ready = ready->size;
    if (ready->size == 0) {
      DATAMUNGE_TRY(append(tl, RT_IDLE, t));
      DATAMUNGE_TRY(rt_add(&out->work.idle_ticks, 1));
      previous = RT_IDLE;
      previous_unfinished = 0;
      continue;
    }
    Ready job = heap_pop(ready);
    if (previous_unfinished && job.id != previous) DATAMUNGE_TRY(rt_add(&out->work.preemptions, 1));
    DATAMUNGE_TRY(append(tl, tasks[job.task].id, t));
    DATAMUNGE_TRY(rt_add(&out->work.busy_ticks, 1));
    --job.remaining;
    if (jobs) {
      tick_jobs[(size_t)t] = job.id;
      ++jobs[job.id].executed;
      if (!job.remaining) jobs[job.id].completion = t + 1;
    }
    if (!job.remaining) {
      --pending[job.task];
      DATAMUNGE_TRY(rt_add(&out->work.jobs_completed, 1));
    } else {
      DATAMUNGE_TRY(heap_push(ready, job));
    }
    previous = job.id;
    previous_unfinished = job.remaining > 0;
  }
  if (horizon)
    for (size_t i = 0; i < n; ++i)
      if (horizon % tasks[i].period == 0) DATAMUNGE_TRY(due(i, pending, last, out, jobs));
  return DATAMUNGE_OK;
}

/** @brief Runs core with scratch buffers. */
static datamunge_status run(const datamunge_algorithms_RTTask* tasks, size_t n, int horizon,
                            int policy, datamunge_algorithms_RTSimulation* out,
                            datamunge_algorithms_RTJob* jobs, size_t* tick_jobs) {
  size_t* scratch = (size_t*)datamunge_alloc((2 * n + 1) * sizeof(size_t));
  if (!scratch) return DATAMUNGE_NO_MEMORY;
  Heap ready = {NULL, 0, 0, tasks, (datamunge_algorithms_RTPolicy)policy};
  Timeline tl = {NULL, 0, 0};
  const datamunge_status st = core(tasks, n, horizon, policy, out, jobs, tick_jobs, scratch, scratch + n, &ready, &tl);
  datamunge_free(scratch);
  datamunge_free(ready.data);
  out->timeline = tl.data;
  out->ntimeline = tl.size;
  return st;
}

void datamunge_algorithms_RTSimulation_free(datamunge_algorithms_RTSimulation* s) {
  if (!s) return;
  datamunge_free(s->timeline);
  memset(s, 0, sizeof *s);
}

void datamunge_algorithms_RTTrace_free(datamunge_algorithms_RTTrace* t) {
  if (!t) return;
  datamunge_algorithms_RTSimulation_free(&t->simulation);
  datamunge_free(t->jobs);
  datamunge_free(t->tick_jobs);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_rt_simulate_work(const datamunge_algorithms_RTTask* tasks, size_t n, int horizon,
                                                       int policy, datamunge_algorithms_RTSimulation* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(datamunge_algorithms_rt_validate(tasks, n));
  DATAMUNGE_TRY(validate_policy(policy));
  size_t jobs = 0, entries = 0;
  DATAMUNGE_TRY(geometry(tasks, n, horizon, &jobs, &entries));
  const datamunge_status st = run(tasks, n, horizon, policy, out, NULL, NULL);
  if (st != DATAMUNGE_OK) datamunge_algorithms_RTSimulation_free(out);
  return st;
}

datamunge_status datamunge_algorithms_rt_trace(const datamunge_algorithms_RTTask* tasks, size_t n, int horizon,
                                               int policy, size_t max_entries,
                                               datamunge_algorithms_RTTrace* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(datamunge_algorithms_rt_validate(tasks, n));
  DATAMUNGE_TRY(validate_policy(policy));
  size_t jobs = 0, entries = 0;
  DATAMUNGE_TRY(geometry(tasks, n, horizon, &jobs, &entries));
  if (max_entries && entries > max_entries)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "real-time capture limit exceeded");
  const size_t h = (size_t)horizon;
  out->jobs = (datamunge_algorithms_RTJob*)datamunge_alloc((jobs + 1) * sizeof(datamunge_algorithms_RTJob));
  out->tick_jobs = (size_t*)datamunge_alloc((h + 1) * sizeof(size_t));
  datamunge_status st = DATAMUNGE_NO_MEMORY;
  if (out->jobs && out->tick_jobs) {
    for (size_t i = 0; i < h; ++i) out->tick_jobs[i] = RT_IDLE;
    out->njobs = jobs;
    out->nticks = h;
    out->captured_entries = entries;
    st = run(tasks, n, horizon, policy, &out->simulation, out->jobs, out->tick_jobs);
  }
  if (st != DATAMUNGE_OK) datamunge_algorithms_RTTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_plot_rt_schedule(datamunge_plot_PlotBuilder* p,
                                                       const datamunge_algorithms_RTTask* tasks, size_t n,
                                                       const datamunge_algorithms_RTSlice* timeline, size_t ntimeline) {
  DATAMUNGE_TRY(datamunge_algorithms_rt_validate(tasks, n));
  datamunge_u64map row;
  datamunge_u64map_init(&row);
  double* ticks = (double*)datamunge_alloc((n + 1) * sizeof(double));
  datamunge_text* labels = (datamunge_text*)datamunge_alloc((n + 1) * sizeof(datamunge_text));
  char* digits = (char*)datamunge_alloc((n + 1) * 24);
  datamunge_status st = DATAMUNGE_OK;
  if (!ticks || !labels || !digits) {
    st = DATAMUNGE_NO_MEMORY;
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    size_t existing = 0;
    int inserted = 0;
    st = datamunge_u64map_emplace(&row, (uint64_t)tasks[i].id, i, &existing, &inserted);
    if (st != DATAMUNGE_OK) goto done;
  }
  {
    int end = 0;
    for (size_t k = 0; k < ntimeline; ++k) {
      const datamunge_algorithms_RTSlice s = timeline[k];
      size_t r = 0;
      if (s.start != end || s.end <= s.start || (s.id != RT_IDLE && !datamunge_u64map_find(&row, (uint64_t)s.id, &r))) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid real-time timeline interval or task id");
        goto done;
      }
      end = s.end;
    }
    const datamunge_plot_RGB* palette = NULL;
    const size_t npalette = datamunge_plot_class_palette(&palette);
    for (size_t k = 0; k < ntimeline; ++k) {
      const datamunge_algorithms_RTSlice s = timeline[k];
      if (s.id == RT_IDLE) continue;
      size_t index = 0;
      datamunge_u64map_find(&row, (uint64_t)s.id, &index);
      const double y = (double)index;
      const double xs[4] = {(double)s.start, (double)s.end, (double)s.end, (double)s.start},
                   ys[4] = {y - .35, y - .35, y + .35, y + .35};
      st = datamunge_plot_polygon(p, xs, 4, ys, 4, palette[index % npalette], 1);
      if (st != DATAMUNGE_OK) goto done;
    }
    for (size_t i = 0; i < n; ++i) {
      ticks[i] = (double)i;
      char* d = digits + 24 * i;
      const int len = datamunge_text_snprintf(d, 24, "T%zu", tasks[i].id);
      labels[i] = datamunge_text_n(d, (size_t)len);
    }
    datamunge_plot_PlotSettings* s = datamunge_plot_settings(p);
    const double top = (double)n - .3;
    st = datamunge_plot_PlotSettings_set_x_limits(s, 0, end < 1 ? 1 : end);
    if (st == DATAMUNGE_OK) st = datamunge_plot_PlotSettings_set_y_limits(s, -.7, .7 < top ? top : .7);
    if (st == DATAMUNGE_OK) st = datamunge_plot_y_ticks(p, ticks, n, labels, n);
    if (st == DATAMUNGE_OK)
      st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE,
                                   datamunge_text_of("Periodic task execution (idle intervals blank)"));
    if (st == DATAMUNGE_OK) st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("Time boundary"));
    if (st == DATAMUNGE_OK)
      st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Task id (input order)"));
  }
done:
  datamunge_u64map_free(&row);
  datamunge_free(ticks);
  datamunge_free(labels);
  datamunge_free(digits);
  return st;
}
