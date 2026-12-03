/** @file arc_consistency.c
 *  @brief The AC-3 worklist algorithm with work counters (see arc_consistency.h).
 */
#include <datamunge/algorithms/arc_consistency.h>
#include <datamunge/base/alloc.h>

#include <string.h>

void datamunge_algorithms_Ac3Result_free(datamunge_algorithms_Ac3Result* r) {
  if (!r) return;
  datamunge_free(r->values);
  datamunge_free(r->offsets);
  datamunge_free(r->candidates);
  memset(r, 0, sizeof *r);
}

datamunge_status datamunge_algorithms_ac3(const int* values, const size_t* offsets, size_t nvar,
                                          const datamunge_algorithms_Ac3Arc* arcs, size_t narcs,
                                          datamunge_algorithms_Ac3Compatible compatible, void* user,
                                          datamunge_algorithms_Ac3Result* r) {
  memset(r, 0, sizeof *r);
  for (size_t a = 0; a < narcs; ++a)
    if (arcs[a].i < 0 || (size_t)arcs[a].i >= nvar || arcs[a].j < 0 || (size_t)arcs[a].j >= nvar)
      return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "ac3: arc variable out of range");
  const size_t total_values = nvar ? offsets[nvar] - offsets[0] : 0;
  size_t max_domain = 0;
  for (size_t v = 0; v < nvar; ++v)
    if (offsets[v + 1] - offsets[v] > max_domain) max_domain = offsets[v + 1] - offsets[v];

  datamunge_status st = DATAMUNGE_OK;
  /* Working domains: start[v] fixed, size[v] shrinking. */
  int* work_values = datamunge_alloc((total_values ? total_values : 1) * sizeof(int));
  size_t* start = datamunge_alloc((nvar + 1) * sizeof(size_t));
  size_t* size = datamunge_alloc((nvar ? nvar : 1) * sizeof(size_t));
  int* kept = datamunge_alloc((max_domain ? max_domain : 1) * sizeof(int));
  size_t* in_offsets = datamunge_calloc(nvar + 1, sizeof(size_t));
  size_t* in_arcs = datamunge_alloc((narcs ? narcs : 1) * sizeof(size_t));
  size_t* queue = datamunge_alloc((narcs ? narcs : 1) * sizeof(size_t));
  char* queued = datamunge_alloc(narcs ? narcs : 1);
  r->candidates = datamunge_alloc((total_values + 1) * sizeof(long long));
  if (!work_values || !start || !size || !kept || !in_offsets || !in_arcs || !queue || !queued || !r->candidates) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "ac3: out of memory");
    goto done;
  }
  if (total_values) memcpy(work_values, values + offsets[0], total_values * sizeof(int));
  for (size_t v = 0; v < nvar; ++v) {
    start[v] = offsets[v] - offsets[0];
    size[v] = offsets[v + 1] - offsets[v];
  }

  long long total = 0;
  for (size_t v = 0; v < nvar; ++v) total += (long long)size[v];
  r->candidates[r->candidate_count++] = total;
  r->consistent = true;

  /* incoming arcs per variable, in arc order */
  for (size_t a = 0; a < narcs; ++a) ++in_offsets[(size_t)arcs[a].j + 1];
  for (size_t v = 0; v < nvar; ++v) in_offsets[v + 1] += in_offsets[v];
  {
    size_t* pos = datamunge_alloc((nvar ? nvar : 1) * sizeof(size_t));
    if (!pos) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "ac3: out of memory");
      goto done;
    }
    for (size_t v = 0; v < nvar; ++v) pos[v] = in_offsets[v];
    for (size_t a = 0; a < narcs; ++a) in_arcs[pos[(size_t)arcs[a].j]++] = a;
    datamunge_free(pos);
  }

  size_t head = 0, count = narcs;
  for (size_t a = 0; a < narcs; ++a) {
    queue[a] = a;
    queued[a] = 1;
  }
  while (count > 0) {
    const size_t a = queue[head];
    head = head + 1 == narcs ? 0 : head + 1;
    --count;
    queued[a] = 0;
    const int i = arcs[a].i, j = arcs[a].j;
    ++r->revisions;
    /* revise (i, j) */
    const int* di = work_values + start[i];
    const int* dj = work_values + start[j];
    const size_t ni = size[i], nj = size[j];
    size_t nk = 0;
    for (size_t x = 0; x < ni; ++x) {
      bool supported = false;
      for (size_t y = 0; y < nj; ++y) {
        ++r->checks;
        bool ok = false;
        st = compatible(i, di[x], j, dj[y], user, &ok);
        if (st != DATAMUNGE_OK) goto done;
        if (ok) {
          supported = true;
          break;
        }
      }
      if (supported) kept[nk++] = di[x];
    }
    const long long removed = (long long)(ni - nk);
    if (nk) memcpy(work_values + start[i], kept, nk * sizeof(int));
    size[i] = nk;
    if (removed == 0) continue;
    r->removals += removed;
    total -= removed;
    r->candidates[r->candidate_count++] = total;
    if (size[i] == 0) {
      r->consistent = false;
      break;
    }
    for (size_t k = in_offsets[i]; k < in_offsets[(size_t)i + 1]; ++k) {
      const size_t b = in_arcs[k];
      if (!queued[b] && arcs[b].i != j) {
        queued[b] = 1;
        size_t tail = head + count;
        if (tail >= narcs) tail -= narcs;
        queue[tail] = b;
        ++count;
      }
    }
  }

  /* Pack the surviving domains. */
  {
    size_t kept_total = 0;
    for (size_t v = 0; v < nvar; ++v) kept_total += size[v];
    r->values = datamunge_alloc((kept_total ? kept_total : 1) * sizeof(int));
    r->offsets = datamunge_alloc((nvar + 1) * sizeof(size_t));
    if (!r->values || !r->offsets) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "ac3: out of memory");
      goto done;
    }
    size_t o = 0;
    for (size_t v = 0; v < nvar; ++v) {
      r->offsets[v] = o;
      if (size[v]) memcpy(r->values + o, work_values + start[v], size[v] * sizeof(int));
      o += size[v];
    }
    r->offsets[nvar] = o;
    r->variable_count = nvar;
  }

done:
  datamunge_free(work_values);
  datamunge_free(start);
  datamunge_free(size);
  datamunge_free(kept);
  datamunge_free(in_offsets);
  datamunge_free(in_arcs);
  datamunge_free(queue);
  datamunge_free(queued);
  if (st != DATAMUNGE_OK) datamunge_algorithms_Ac3Result_free(r);
  return st;
}
