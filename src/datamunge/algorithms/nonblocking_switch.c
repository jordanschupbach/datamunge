/** @file nonblocking_switch.c
 *  @brief Original-order bipartite two-colour routing with BFS histories.
 */
#include <datamunge/algorithms/nonblocking_switch.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_SwitchCall sw_call;

static datamunge_status sw_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "switch routes: count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

/** @brief At most two original call ids per group. */
typedef struct sw_list {
  size_t ids[2];
  size_t count;
} sw_list;

static datamunge_status sw_incidences(size_t ni, size_t no, const sw_call* calls, size_t n,
                                      datamunge_algorithms_SwitchRouteOptions options, sw_list** in, sw_list** out) {
  *in = *out = NULL;
  for (size_t i = 0; i < n; ++i)
    if (calls[i].input >= ni || calls[i].output >= no)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "switch routes: endpoint out of range");
  size_t groups = 0;
  DATAMUNGE_TRY(sw_add(ni, no, &groups));
  /* the C++ original bounded these by std::vector max_size() (24-byte rows, 8-byte ids) */
  if (ni > (size_t)PTRDIFF_MAX / 24 || no > (size_t)PTRDIFF_MAX / 24 || n > (size_t)PTRDIFF_MAX / sizeof(size_t))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "switch routes: container geometry");
  if ((options.max_groups && groups > options.max_groups) || (options.max_calls && n > options.max_calls))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "switch routes: complete group/call cap");
  *in = (sw_list*)datamunge_alloc((ni ? ni : 1) * sizeof(sw_list));
  *out = (sw_list*)datamunge_alloc((no ? no : 1) * sizeof(sw_list));
  if (!*in || !*out) {
    datamunge_free(*in);
    datamunge_free(*out);
    *in = *out = NULL;
    return datamunge_error(DATAMUNGE_NO_MEMORY, "switch routes: out of memory");
  }
  memset(*in, 0, (ni ? ni : 1) * sizeof(sw_list));
  memset(*out, 0, (no ? no : 1) * sizeof(sw_list));
  for (size_t i = 0; i < n; ++i) {
    sw_list* a = &(*in)[calls[i].input];
    sw_list* b = &(*out)[calls[i].output];
    if (a->count == 2 || b->count == 2) {
      datamunge_free(*in);
      datamunge_free(*out);
      *in = *out = NULL;
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "switch routes: endpoint degree exceeds two");
    }
    a->ids[a->count++] = i;
    b->ids[b->count++] = i;
  }
  return DATAMUNGE_OK;
}

void datamunge_algorithms_SwitchRouteTrace_free(datamunge_algorithms_SwitchRouteTrace* t) {
  if (!t) return;
  datamunge_free(t->assignments);
  datamunge_free(t->scans);
  memset(t, 0, sizeof *t);
}

static datamunge_status sw_run(size_t ni, size_t no, const sw_call* calls, size_t n,
                               datamunge_algorithms_SwitchRouteOptions options, size_t* routes,
                               datamunge_algorithms_SwitchRouteWork* work, datamunge_algorithms_SwitchRouteTrace* out) {
  sw_list *in_rows = NULL, *out_rows = NULL;
  DATAMUNGE_TRY(sw_incidences(ni, no, calls, n, options, &in_rows, &out_rows));
  datamunge_status st = DATAMUNGE_OK;
  size_t* queue = NULL;
  if (out) {
    size_t reads = 0, tmp = 0;
    for (size_t i = 0; i < n; ++i) {
      if ((st = sw_add(in_rows[calls[i].input].count, out_rows[calls[i].output].count, &tmp)) != DATAMUNGE_OK ||
          (st = sw_add(reads, tmp, &reads)) != DATAMUNGE_OK)
        goto done;
    }
    size_t count = 0;
    if ((st = sw_add(2, reads, &count)) != DATAMUNGE_OK) goto done;
    for (int i = 0; i < 4; ++i)
      if ((st = sw_add(count, n, &count)) != DATAMUNGE_OK) goto done;
    if (options.max_trace_entries && count > options.max_trace_entries) {
      st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "switch routes: complete capture cap");
      goto done;
    }
    out->captured_entries = count;
    out->assignments = (datamunge_algorithms_SwitchRouteAssignment*)datamunge_alloc((n ? n : 1) *
                                                                                    sizeof *out->assignments);
    out->scans = (datamunge_algorithms_SwitchRouteScan*)datamunge_alloc((reads ? reads : 1) * sizeof *out->scans);
    if (!out->assignments || !out->scans) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "switch routes: out of memory");
      goto done;
    }
  }
  queue = (size_t*)datamunge_alloc((n ? n : 1) * sizeof(size_t));
  if (!queue) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "switch routes: out of memory");
    goto done;
  }
  datamunge_algorithms_SwitchRouteWork w = {0, 0, 0, 0};
  for (size_t i = 0; i < n; ++i) routes[i] = 2;
  for (size_t start = 0; start < n; ++start) {
    if (routes[start] != 2) continue;
    const size_t component = w.components++;
    routes[start] = 0;
    ++w.assignments;
    if (out) {
      datamunge_algorithms_SwitchRouteAssignment* a = &out->assignments[out->assignment_count++];
      a->call = start;
      a->middle = 0;
      a->component = component;
      a->parent = n;
      a->via_input = false;
      a->component_start = true;
    }
    size_t head = 0, tail = 0;
    queue[tail++] = start;
    while (head < tail) {
      const size_t e = queue[head++];
      ++w.queue_pops;
      for (int side = 0; side < 2; ++side) {
        const bool input = side == 0;
        const sw_list* list = input ? &in_rows[calls[e].input] : &out_rows[calls[e].output];
        for (size_t k = 0; k < list->count; ++k) {
          const size_t f = list->ids[k];
          ++w.incidence_reads;
          const size_t before = routes[f];
          const bool assigned = before == 2;
          if (assigned) {
            routes[f] = 1 - routes[e];
            queue[tail++] = f;
            ++w.assignments;
            if (out) {
              datamunge_algorithms_SwitchRouteAssignment* a = &out->assignments[out->assignment_count++];
              a->call = f;
              a->middle = routes[f];
              a->component = component;
              a->parent = e;
              a->via_input = input;
              a->component_start = false;
            }
          } else if (f != e && routes[f] == routes[e]) {
            st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "switch routes: conflicting route");
            goto done;
          }
          if (out) {
            datamunge_algorithms_SwitchRouteScan* s = &out->scans[out->scan_count++];
            s->from = e;
            s->candidate = f;
            s->via_input = input;
            s->color_before = before;
            s->assigned = assigned;
          }
        }
      }
    }
  }
  if (work) *work = w;
done:
  datamunge_free(queue);
  datamunge_free(in_rows);
  datamunge_free(out_rows);
  return st;
}

datamunge_status datamunge_algorithms_nonblocking_switch_analyze(size_t ni, size_t no, const sw_call* calls, size_t n,
                                                                 datamunge_algorithms_SwitchRouteOptions options,
                                                                 size_t* routes,
                                                                 datamunge_algorithms_SwitchRouteWork* work) {
  return sw_run(ni, no, calls, n, options, routes, work, NULL);
}

datamunge_status datamunge_algorithms_nonblocking_switch_trace(size_t ni, size_t no, const sw_call* calls, size_t n,
                                                               datamunge_algorithms_SwitchRouteOptions options,
                                                               size_t* routes,
                                                               datamunge_algorithms_SwitchRouteWork* work,
                                                               datamunge_algorithms_SwitchRouteTrace* trace) {
  memset(trace, 0, sizeof *trace);
  datamunge_status st = sw_run(ni, no, calls, n, options, routes, work, trace);
  if (st != DATAMUNGE_OK) datamunge_algorithms_SwitchRouteTrace_free(trace);
  return st;
}

datamunge_status datamunge_algorithms_nonblocking_switch_feasible(size_t ni, size_t no, const sw_call* calls, size_t n,
                                                                  const size_t* routes, size_t route_count, bool* out) {
  const datamunge_algorithms_SwitchRouteOptions none = {0, 0, 0};
  sw_list *in_rows = NULL, *out_rows = NULL;
  DATAMUNGE_TRY(sw_incidences(ni, no, calls, n, none, &in_rows, &out_rows));
  datamunge_free(in_rows);
  datamunge_free(out_rows);
  if (route_count != n) {
    *out = false;
    return DATAMUNGE_OK;
  }
  unsigned char* in_used = (unsigned char*)datamunge_alloc(2 * (ni ? ni : 1));
  unsigned char* out_used = (unsigned char*)datamunge_alloc(2 * (no ? no : 1));
  if (!in_used || !out_used) {
    datamunge_free(in_used);
    datamunge_free(out_used);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "switch routes: out of memory");
  }
  memset(in_used, 0, 2 * (ni ? ni : 1));
  memset(out_used, 0, 2 * (no ? no : 1));
  bool ok = true;
  for (size_t e = 0; e < n && ok; ++e) {
    const size_t u = calls[e].input, v = calls[e].output, color = routes[e];
    if (color > 1 || in_used[2 * u + color] || out_used[2 * v + color]) {
      ok = false;
      break;
    }
    in_used[2 * u + color] = 1;
    out_used[2 * v + color] = 1;
  }
  datamunge_free(in_used);
  datamunge_free(out_used);
  *out = ok;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_nonblocking_switch_demo_calls(sw_call calls[4]) {
  static const sw_call demo[4] = {{0, 0}, {0, 1}, {1, 1}, {1, 0}};
  memcpy(calls, demo, sizeof demo);
}

datamunge_status datamunge_algorithms_nonblocking_switch_cycle_calls(size_t n, sw_call* calls) {
  if (n > 1000000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "switch cycle fixture: group cap");
  for (size_t i = 0; i < n; ++i) {
    calls[2 * i].input = i;
    calls[2 * i].output = i;
    calls[2 * i + 1].input = i;
    calls[2 * i + 1].output = (i + 1) % n;
  }
  return DATAMUNGE_OK;
}
