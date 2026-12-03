/** @file round_robin.c
 *  @brief One validated FIFO execution stream and a sparse-id Gantt renderer. */
#include <datamunge/algorithms/round_robin.h>

#include "../base/u64map.h"
#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/palette.h>

#include <limits.h>
#include <stdint.h>
#include <string.h>

/** @brief Growable array of fixed-size elements. */
typedef struct Grow {
  void* data;      /**< Storage. */
  size_t size;     /**< Used elements. */
  size_t capacity; /**< Allocated elements. */
} Grow;

/** @brief Ensures room for @p extra more elements of @p width bytes. */
static datamunge_status grow(Grow* g, size_t extra, size_t width) {
  if (extra <= g->capacity - g->size) return DATAMUNGE_OK;
  if (extra > SIZE_MAX / 2 / width - g->size) return DATAMUNGE_NO_MEMORY;
  size_t cap = g->capacity ? g->capacity : 16;
  while (cap - g->size < extra) cap *= 2;
  void* d = datamunge_realloc(g->data, cap * width);
  if (!d) return DATAMUNGE_NO_MEMORY;
  g->data = d;
  g->capacity = cap;
  return DATAMUNGE_OK;
}

/** @brief FIFO ring over input indices (capacity n + 1). */
typedef struct Ring {
  size_t* data; /**< Storage. */
  size_t cap;   /**< Capacity. */
  size_t head;  /**< Front position. */
  size_t size;  /**< Entries. */
} Ring;

static void ring_push(Ring* r, size_t v) {
  r->data[(r->head + r->size) % r->cap] = v;
  ++r->size;
}
static size_t ring_pop(Ring* r) {
  const size_t v = r->data[r->head];
  r->head = (r->head + 1) % r->cap;
  --r->size;
  return v;
}
/** @brief Appends the queue to the id pool. */
static datamunge_status ring_copy(const Ring* r, Grow* pool) {
  DATAMUNGE_TRY(grow(pool, r->size, sizeof(size_t)));
  size_t* d = (size_t*)pool->data + pool->size;
  for (size_t i = 0; i < r->size; ++i) d[i] = r->data[(r->head + i) % r->cap];
  pool->size += r->size;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_RoundRobinRun_free(datamunge_algorithms_RoundRobinRun* run) {
  if (!run) return;
  datamunge_algorithms_ScheduleResult_free(&run->result);
  datamunge_free(run->steps);
  datamunge_free(run->queue_ids);
  memset(run, 0, sizeof *run);
}

/** @brief Scratch state of one run. */
typedef struct Work {
  const datamunge_algorithms_SchedProcess* p;   /**< Workload. */
  size_t n;                                     /**< Process count. */
  const datamunge_algorithms_RoundRobinOptions* o; /**< Policies. */
  int* remaining;                               /**< Remaining bursts. */
  int* completion;                              /**< Completion times. */
  char* enqueued;                               /**< Admitted or finished flags. */
  Ring ready;                                   /**< FIFO. */
  int time;                                     /**< Clock. */
} Work;

/** @brief Admits every newly ready positive-work process in input order. */
static datamunge_status arrivals(Work* w, datamunge_algorithms_RoundRobinRun* out) {
  for (size_t i = 0; i < w->n; ++i) {
    if (out->arrival_checks == SIZE_MAX || (w->o->max_arrival_checks && out->arrival_checks >= w->o->max_arrival_checks))
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "round robin: arrival work policy");
    ++out->arrival_checks;
    if (!w->enqueued[i] && w->p[i].arrival <= w->time && w->remaining[i] > 0) {
      ring_push(&w->ready, i);
      w->enqueued[i] = 1;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief The schedule loop. */
static datamunge_status solve(Work* w, int quantum, int capture, datamunge_algorithms_RoundRobinRun* out, Grow* gantt,
                              Grow* steps, Grow* pool) {
  const size_t n = w->n, max = SIZE_MAX;
  size_t total = 0, completed = 0, retained = 0;
  datamunge_u64map ids;
  datamunge_u64map_init(&ids);
  datamunge_status st = DATAMUNGE_OK;
  for (size_t i = 0; i < n && st == DATAMUNGE_OK; ++i) {
    const datamunge_algorithms_SchedProcess* p = &w->p[i];
    size_t existing = 0;
    int inserted = 0;
    if (p->arrival < 0 || p->burst < 0) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "round robin: process");
      break;
    }
    st = datamunge_u64map_emplace(&ids, (uint64_t)p->id, i, &existing, &inserted);
    if (st != DATAMUNGE_OK) break;
    if (!inserted) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "round robin: process");
      break;
    }
    if ((size_t)p->burst > max - total) {
      st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "round robin: aggregate capacity");
      break;
    }
    total += (size_t)p->burst;
    if (w->o->max_busy_ticks && total > w->o->max_busy_ticks) {
      st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "round robin: complete busy policy");
      break;
    }
    w->remaining[i] = p->burst;
    if (p->burst == 0) {
      w->completion[i] = p->arrival;
      w->enqueued[i] = 1;
      ++completed;
    }
  }
  datamunge_u64map_free(&ids);
  DATAMUNGE_TRY(st);
  w->time = 0;
  DATAMUNGE_TRY(arrivals(w, out));
  while (completed < n) {
    if (w->ready.size == 0) {
      int next = INT_MAX;
      for (size_t i = 0; i < n; ++i)
        if (!w->enqueued[i] && w->remaining[i] > 0 && w->p[i].arrival < next) next = w->p[i].arrival;
      if (next <= w->time) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "round robin: admission invariant");
      w->time = next;
      ++out->idle_jumps;
      DATAMUNGE_TRY(arrivals(w, out));
      continue;
    }
    const size_t id = w->ready.data[w->ready.head];
    datamunge_algorithms_RoundRobinStep event;
    memset(&event, 0, sizeof event);
    event.process_index = id;
    event.start = w->time;
    event.remaining_before = w->remaining[id];
    if (capture) {
      event.before_first = pool->size;
      event.before_count = w->ready.size;
      DATAMUNGE_TRY(ring_copy(&w->ready, pool));
    }
    ring_pop(&w->ready);
    ++out->dispatches;
    const int slice = w->remaining[id] < quantum ? w->remaining[id] : quantum;
    if (w->time > INT_MAX - slice) return datamunge_error(DATAMUNGE_OVERFLOW, "round robin: completion time");
    for (int tick = 0; tick < slice; ++tick) {
      datamunge_algorithms_GanttSegment* g = (datamunge_algorithms_GanttSegment*)gantt->data;
      if (gantt->size && g[gantt->size - 1].id == w->p[id].id && g[gantt->size - 1].end == w->time) {
        ++g[gantt->size - 1].end;
      } else {
        DATAMUNGE_TRY(grow(gantt, 1, sizeof *g));
        g = (datamunge_algorithms_GanttSegment*)gantt->data;
        const datamunge_algorithms_GanttSegment seg = {w->p[id].id, w->time, w->time + 1};
        g[gantt->size++] = seg;
      }
      ++w->time;
      --w->remaining[id];
      ++out->busy_ticks;
      DATAMUNGE_TRY(arrivals(w, out));
    }
    if (w->remaining[id] == 0) {
      w->completion[id] = w->time;
      ++completed;
    } else {
      ring_push(&w->ready, id);
      ++out->preemptions;
    }
    if (capture) {
      event.end = w->time;
      event.remaining_after = w->remaining[id];
      if (w->ready.size == max || event.before_count > max - w->ready.size - 1)
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "round robin: queue history capacity");
      const size_t cost = event.before_count + w->ready.size + 1;
      const size_t cap = w->o->max_trace_entries;
      if (cost > max - retained || (cap && (retained > cap || cost > cap - retained)))
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "round robin: history policy");
      retained += cost;
      event.after_first = pool->size;
      event.after_count = w->ready.size;
      DATAMUNGE_TRY(ring_copy(&w->ready, pool));
      DATAMUNGE_TRY(grow(steps, 1, sizeof event));
      ((datamunge_algorithms_RoundRobinStep*)steps->data)[steps->size++] = event;
    }
  }
  out->result.metrics = (datamunge_algorithms_SchedMetrics*)datamunge_alloc((n ? n : 1) * sizeof(*out->result.metrics));
  if (!out->result.metrics) return DATAMUNGE_NO_MEMORY;
  long double waiting = 0, turnaround = 0;
  for (size_t i = 0; i < n; ++i) {
    const datamunge_algorithms_SchedProcess* p = &w->p[i];
    const int turn = w->completion[i] - p->arrival, wait = turn - p->burst;
    const datamunge_algorithms_SchedMetrics m = {p->id, w->completion[i], turn, wait};
    out->result.metrics[i] = m;
    waiting += wait;
    turnaround += turn;
  }
  out->result.metric_count = n;
  if (n) {
    out->result.avg_waiting = (double)(waiting / n);
    out->result.avg_turnaround = (double)(turnaround / n);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_round_robin_run(const datamunge_algorithms_SchedProcess* processes, size_t n,
                                                      int quantum, const datamunge_algorithms_RoundRobinOptions* o,
                                                      int capture, datamunge_algorithms_RoundRobinRun* out) {
  memset(out, 0, sizeof *out);
  if (quantum <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "round robin: quantum");
  if (o->max_processes && n > o->max_processes)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "round robin: population policy");
  Work w;
  memset(&w, 0, sizeof w);
  w.p = processes;
  w.n = n;
  w.o = o;
  if (n >= SIZE_MAX / sizeof(size_t)) return DATAMUNGE_NO_MEMORY;
  w.remaining = (int*)datamunge_alloc((n + 1) * sizeof(int));
  w.completion = (int*)datamunge_alloc((n + 1) * sizeof(int));
  w.enqueued = (char*)datamunge_alloc(n + 1);
  w.ready.data = (size_t*)datamunge_alloc((n + 1) * sizeof(size_t));
  w.ready.cap = n + 1;
  Grow gantt = {NULL, 0, 0}, steps = {NULL, 0, 0}, pool = {NULL, 0, 0};
  datamunge_status st = DATAMUNGE_NO_MEMORY;
  if (w.remaining && w.completion && w.enqueued && w.ready.data) {
    memset(w.remaining, 0, (n + 1) * sizeof(int));
    memset(w.completion, 0, (n + 1) * sizeof(int));
    memset(w.enqueued, 0, n + 1);
    st = solve(&w, quantum, capture, out, &gantt, &steps, &pool);
  }
  datamunge_free(w.remaining);
  datamunge_free(w.completion);
  datamunge_free(w.enqueued);
  datamunge_free(w.ready.data);
  out->result.gantt = (datamunge_algorithms_GanttSegment*)gantt.data;
  out->result.gantt_count = gantt.size;
  out->steps = (datamunge_algorithms_RoundRobinStep*)steps.data;
  out->nsteps = steps.size;
  out->queue_ids = (size_t*)pool.data;
  out->nqueue_ids = pool.size;
  if (st != DATAMUNGE_OK) datamunge_algorithms_RoundRobinRun_free(out);
  return st;
}

datamunge_status datamunge_algorithms_plot_round_robin_schedule(datamunge_plot_PlotBuilder* p,
                                                                const datamunge_algorithms_SchedProcess* processes,
                                                                size_t n, const datamunge_algorithms_GanttSegment* gantt,
                                                                size_t ngantt, size_t max_segments) {
  if (max_segments && ngantt > max_segments)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "round robin plot: segment policy");
  datamunge_u64map rows;
  datamunge_u64map_init(&rows);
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
    st = datamunge_u64map_emplace(&rows, (uint64_t)processes[i].id, i, &existing, &inserted);
    if (st != DATAMUNGE_OK) goto done;
    if (!inserted) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "round robin plot: duplicate id");
      goto done;
    }
    ticks[i] = (double)i;
    char* d = digits + 24 * i;
    const int len = datamunge_text_snprintf(d, 24, "%zu", processes[i].id);
    labels[i] = datamunge_text_n(d, (size_t)len);
  }
  {
    const datamunge_plot_RGB* palette = NULL;
    const size_t npalette = datamunge_plot_class_palette(&palette);
    int end = 0;
    for (size_t k = 0; k < ngantt; ++k) {
      const datamunge_algorithms_GanttSegment s = gantt[k];
      size_t row = 0;
      if (!datamunge_u64map_find(&rows, (uint64_t)s.id, &row) || s.start < end || s.start < 0 || s.end <= s.start) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "round robin plot: interval/id");
        goto done;
      }
      end = s.end;
      const double r = (double)row;
      const double x[4] = {(double)s.start, (double)s.end, (double)s.end, (double)s.start},
                   y[4] = {r - .35, r - .35, r + .35, r + .35};
      st = datamunge_plot_polygon(p, x, 4, y, 4, palette[row % npalette], 1);
      if (st != DATAMUNGE_OK) goto done;
    }
    st = datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), 0, end < 1 ? 1 : end);
    if (st == DATAMUNGE_OK) st = datamunge_plot_y_ticks(p, ticks, n, labels, n);
    if (st == DATAMUNGE_OK)
      st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("integral time boundary"));
    if (st == DATAMUNGE_OK)
      st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("external process id (input order)"));
    if (st == DATAMUNGE_OK)
      st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Actual round-robin busy timeline"));
    if (st == DATAMUNGE_OK && n)
      st = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), -.6, (double)n - .4);
  }
done:
  datamunge_u64map_free(&rows);
  datamunge_free(ticks);
  datamunge_free(labels);
  datamunge_free(digits);
  return st;
}
