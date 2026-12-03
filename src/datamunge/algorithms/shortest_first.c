/** @file shortest_first.c
 *  @brief Event-jump shortest-first scheduling with validation and work (see shortest_first.h).
 */
#include <datamunge/algorithms/shortest_first.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <stdint.h>
#include <string.h>

#include "../base/u64map.h"

void datamunge_algorithms_ShortestFirstRun_free(datamunge_algorithms_ShortestFirstRun* r) {
  if (!r) return;
  datamunge_algorithms_ScheduleResult_free(&r->schedule);
  datamunge_free(r->decisions);
  datamunge_free(r->remaining_values);
  memset(r, 0, sizeof *r);
}

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "shortest: out of memory"); }

static datamunge_status grow(void** data, size_t* capacity, size_t need, size_t elem) {
  if (need <= *capacity) return DATAMUNGE_OK;
  size_t cap = *capacity ? *capacity : 16;
  while (cap < need) cap = cap > SIZE_MAX / 2 ? need : 2 * cap;
  if (cap > SIZE_MAX / elem) return no_memory();
  void* grown = datamunge_realloc(*data, cap * elem);
  if (!grown) return no_memory();
  *data = grown;
  *capacity = cap;
  return DATAMUNGE_OK;
}

static datamunge_status validate(const datamunge_algorithms_SchedProcess* p, size_t n) {
  datamunge_u64map ids;
  datamunge_u64map_init(&ids);
  long long horizon = 0, latest = 0;
  datamunge_status st = DATAMUNGE_OK;
  for (size_t i = 0; i < n && st == DATAMUNGE_OK; ++i) {
    size_t existing = 0;
    int inserted = 0;
    if (p[i].arrival < 0 || p[i].burst <= 0) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "shortest: process rows");
      break;
    }
    if ((st = datamunge_u64map_emplace(&ids, (uint64_t)p[i].id, i, &existing, &inserted)) != DATAMUNGE_OK) break;
    if (!inserted) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "shortest: process rows");
      break;
    }
    if (latest < (long long)p[i].arrival) latest = p[i].arrival;
    horizon += p[i].burst;
    if (horizon > INT_MAX) st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "shortest: time capacity");
  }
  datamunge_u64map_free(&ids);
  if (st == DATAMUNGE_OK && horizon + latest > INT_MAX)
    st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "shortest: horizon");
  return st;
}

static datamunge_status run(const datamunge_algorithms_SchedProcess* p, size_t n,
                            datamunge_algorithms_ShortestFirstOptions o, bool preempt, bool capture,
                            datamunge_algorithms_ShortestFirstRun* r) {
  memset(r, 0, sizeof *r);
  if (o.max_processes && n > o.max_processes) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "shortest: processes");
  DATAMUNGE_TRY(validate(p, n));
  if (n > SIZE_MAX / sizeof(int)) return no_memory();
  int* remaining = datamunge_alloc((n ? n : 1) * sizeof *remaining);
  int* completion = datamunge_calloc(n ? n : 1, sizeof *completion);
  datamunge_status st = DATAMUNGE_OK;
  if (!remaining || !completion) {
    st = no_memory();
    goto done;
  }
  r->process_count = n;
  for (size_t i = 0; i < n; ++i) remaining[i] = p[i].burst;
  {
    int t = 0;
    size_t done_count = 0, previous = n, retained = 0, gantt_capacity = 0, decisions_capacity = 0,
           values_capacity = 0;
    while (done_count < n) {
      size_t best = n;
      int next = INT_MAX;
      for (size_t i = 0; i < n; ++i) {
        if (r->scans == SIZE_MAX || (o.max_comparisons && r->scans >= o.max_comparisons)) {
          st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "shortest: scans");
          goto done;
        }
        ++r->scans;
        if (!remaining[i]) continue;
        if (p[i].arrival > t) {
          if (p[i].arrival < next) next = p[i].arrival;
          continue;
        }
        if (best == n || remaining[i] < remaining[best] ||
            (remaining[i] == remaining[best] && p[i].arrival < p[best].arrival))
          best = i;
      }
      const bool idle = best == n;
      int end = idle ? next : t + remaining[best];
      if (preempt && !idle && next < end) end = next;
      if (capture) {
        if (n == SIZE_MAX || retained > SIZE_MAX - n - 1) {
          st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "shortest: history capacity");
          goto done;
        }
        retained += n + 1;
        if (o.max_records && retained > o.max_records) {
          st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "shortest: history");
          goto done;
        }
        const size_t k = r->decision_count;
        if ((st = grow((void**)&r->decisions, &decisions_capacity, k + 1, sizeof *r->decisions)) != DATAMUNGE_OK)
          goto done;
        if (n && (k + 1 > SIZE_MAX / n ||
                  (st = grow((void**)&r->remaining_values, &values_capacity, (k + 1) * n,
                             sizeof *r->remaining_values)) != DATAMUNGE_OK)) {
          if (st == DATAMUNGE_OK) st = no_memory();
          goto done;
        }
        datamunge_algorithms_ShortestFirstDecision* d = &r->decisions[k];
        d->time = t;
        d->end = end;
        d->idle = idle;
        d->id = idle ? 0 : p[best].id;
        if (n) memcpy(r->remaining_values + k * n, remaining, n * sizeof *remaining);
        ++r->decision_count;
      }
      if (idle) {
        t = end;
        previous = n;
        continue;
      }
      if (previous != n && previous != best && remaining[previous]) ++r->preemptions;
      ++r->dispatches;
      datamunge_algorithms_ScheduleResult* s = &r->schedule;
      if (s->gantt_count && s->gantt[s->gantt_count - 1].id == p[best].id && s->gantt[s->gantt_count - 1].end == t) {
        s->gantt[s->gantt_count - 1].end = end;
      } else {
        if ((st = grow((void**)&s->gantt, &gantt_capacity, s->gantt_count + 1, sizeof *s->gantt)) != DATAMUNGE_OK)
          goto done;
        s->gantt[s->gantt_count].id = p[best].id;
        s->gantt[s->gantt_count].start = t;
        s->gantt[s->gantt_count++].end = end;
      }
      remaining[best] -= end - t;
      t = end;
      if (!remaining[best]) {
        completion[best] = t;
        ++done_count;
      }
      previous = best;
    }
  }
  if (n) {
    r->schedule.metrics = datamunge_alloc(n * sizeof *r->schedule.metrics);
    if (!r->schedule.metrics) {
      st = no_memory();
      goto done;
    }
  }
  for (size_t i = 0; i < n; ++i) {
    const int turn = completion[i] - p[i].arrival, wait = turn - p[i].burst;
    datamunge_algorithms_SchedMetrics* m = &r->schedule.metrics[r->schedule.metric_count++];
    m->id = p[i].id;
    m->completion = completion[i];
    m->turnaround = turn;
    m->waiting = wait;
    r->schedule.avg_waiting += (double)wait;
    r->schedule.avg_turnaround += (double)turn;
  }
  if (n) {
    r->schedule.avg_waiting /= (double)n;
    r->schedule.avg_turnaround /= (double)n;
  }
done:
  datamunge_free(remaining);
  datamunge_free(completion);
  if (st != DATAMUNGE_OK) datamunge_algorithms_ShortestFirstRun_free(r);
  return st;
}

datamunge_status datamunge_algorithms_shortest_job_next_run(const datamunge_algorithms_SchedProcess* processes,
                                                            size_t n, datamunge_algorithms_ShortestFirstOptions options,
                                                            datamunge_algorithms_ShortestFirstRun* out) {
  return run(processes, n, options, false, false, out);
}

datamunge_status datamunge_algorithms_shortest_job_next_trace(const datamunge_algorithms_SchedProcess* processes,
                                                              size_t n,
                                                              datamunge_algorithms_ShortestFirstOptions options,
                                                              datamunge_algorithms_ShortestFirstRun* out) {
  return run(processes, n, options, false, true, out);
}

datamunge_status datamunge_algorithms_shortest_remaining_time_run(const datamunge_algorithms_SchedProcess* processes,
                                                                  size_t n,
                                                                  datamunge_algorithms_ShortestFirstOptions options,
                                                                  datamunge_algorithms_ShortestFirstRun* out) {
  return run(processes, n, options, true, false, out);
}

datamunge_status datamunge_algorithms_shortest_remaining_time_trace(const datamunge_algorithms_SchedProcess* processes,
                                                                    size_t n,
                                                                    datamunge_algorithms_ShortestFirstOptions options,
                                                                    datamunge_algorithms_ShortestFirstRun* out) {
  return run(processes, n, options, true, true, out);
}
