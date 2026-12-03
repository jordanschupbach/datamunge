/** @file transitive_closure.c
 *  @brief Checked Warshall row gating, path updates and phase capture. */
#include <datamunge/algorithms/transitive_closure.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

void datamunge_algorithms_ClosureRun_free(datamunge_algorithms_ClosureRun* run) {
  if (!run) return;
  datamunge_free(run->reachable);
  if (run->phases)
    for (size_t i = 0; i < run->phase_count; ++i) datamunge_free(run->phases[i].after);
  datamunge_free(run->phases);
  memset(run, 0, sizeof *run);
}

datamunge_status datamunge_algorithms_transitive_closure_run(
    size_t n, const size_t* edges, size_t edge_count, int reflexive,
    datamunge_algorithms_ClosureOptions o, int capture, datamunge_algorithms_ClosureRun* out) {
  memset(out, 0, sizeof *out);
  for (size_t e = 0; e < edge_count; ++e)
    if (edges[2 * e] >= n || edges[2 * e + 1] >= n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "closure endpoint");
  const size_t cap = SIZE_MAX;
  if (n && n > cap / n) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "closure square capacity");
  const size_t cells = n * n;
  if (o.max_cells && cells > o.max_cells) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "closure matrix");
  if (capture && (cells == cap || (n && cells + 1 > cap / n) ||
                  (o.max_history_values && n * (cells + 1) > o.max_history_values)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "closure complete phase history");
  datamunge_algorithms_ClosureRun r;
  memset(&r, 0, sizeof r);
  r.n = n;
  if (cells) {
    r.reachable = (unsigned char*)datamunge_calloc(cells, 1);
    if (!r.reachable) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  if (capture && n) {
    r.phases = (datamunge_algorithms_ClosurePhase*)datamunge_calloc(n, sizeof *r.phases);
    if (!r.phases) {
      datamunge_algorithms_ClosureRun_free(&r);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    }
  }
  unsigned char* R = r.reachable;
  for (size_t e = 0; e < edge_count; ++e) {
    R[edges[2 * e] * n + edges[2 * e + 1]] = 1;
    ++r.seeded_edges;
  }
  if (reflexive)
    for (size_t i = 0; i < n; ++i) R[i * n + i] = 1;
  for (size_t k = 0; k < n; ++k) {
    for (size_t i = 0; i < n; ++i) {
      ++r.row_tests;
      if (R[i * n + k])
        for (size_t j = 0; j < n; ++j) {
          if (r.candidate_updates == cap || (o.max_updates && r.candidate_updates >= o.max_updates)) {
            datamunge_algorithms_ClosureRun_free(&r);
            return datamunge_error(DATAMUNGE_LENGTH_ERROR, "closure actual updates");
          }
          ++r.candidate_updates;
          unsigned char before = R[i * n + j];
          R[i * n + j] = (unsigned char)(before || R[k * n + j]);
          if (!before && R[i * n + j]) ++r.new_paths;
        }
    }
    if (capture) {
      datamunge_algorithms_ClosurePhase* p = &r.phases[r.phase_count];
      p->after = (unsigned char*)datamunge_alloc(cells);
      if (!p->after) {
        datamunge_algorithms_ClosureRun_free(&r);
        return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
      }
      memcpy(p->after, R, cells);
      p->intermediate = k;
      p->candidate_updates = r.candidate_updates;
      p->new_paths = r.new_paths;
      ++r.phase_count;
    }
  }
  *out = r;
  return DATAMUNGE_OK;
}
