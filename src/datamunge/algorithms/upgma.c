/** @file upgma.c
 *  @brief UPGMA clustering and dendrogram (see upgma.h). */
#include <datamunge/algorithms/upgma.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <string.h>

void datamunge_algorithms_UPGMAResult_free(datamunge_algorithms_UPGMAResult* r) {
  if (!r) return;
  datamunge_free(r->merges);
  memset(r, 0, sizeof *r);
}

datamunge_status datamunge_algorithms_upgma(const double* const* rows, const size_t* row_sizes, size_t n,
                                            datamunge_algorithms_UPGMAResult* out) {
  memset(out, 0, sizeof *out);
  if (n > DATAMUNGE_ALGORITHMS_UPGMA_MAX_LEAVES) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "UPGMA vertex cap");
  for (size_t i = 0; i < n; ++i) {
    if (row_sizes[i] != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "UPGMA square matrix");
    for (size_t j = 0; j < n; ++j) {
      const double d = rows[i][j];
      if (!isfinite(d) || d < 0 || (i == j && d != 0))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "UPGMA distances");
    }
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < i; ++j)
      if (rows[i][j] != rows[j][i]) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "UPGMA symmetry");
  if (n < 2) return DATAMUNGE_OK;

  /* Active clusters are parallel arrays over the rows of a shrinking m x m matrix (row-major
     with stride m); each round writes the next matrix into the other buffer. */
  double* dist = (double*)datamunge_alloc(n * n * sizeof(double));
  double* nd = (double*)datamunge_alloc(n * n * sizeof(double));
  double* newrow = (double*)datamunge_alloc(n * sizeof(double));
  int* id = (int*)datamunge_alloc(2 * n * sizeof(int));
  int* size = (int*)datamunge_alloc(2 * n * sizeof(int));
  int* surv = (int*)datamunge_alloc(n * sizeof(int));
  datamunge_algorithms_UPGMAMerge* merges =
      (datamunge_algorithms_UPGMAMerge*)datamunge_alloc((n - 1) * sizeof(datamunge_algorithms_UPGMAMerge));
  if (!dist || !nd || !newrow || !id || !size || !surv || !merges) {
    datamunge_free(dist);
    datamunge_free(nd);
    datamunge_free(newrow);
    datamunge_free(id);
    datamunge_free(size);
    datamunge_free(surv);
    datamunge_free(merges);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "upgma");
  }
  for (size_t i = 0; i < n; ++i) {
    memcpy(dist + i * n, rows[i], n * sizeof(double));
    id[i] = (int)i;
    size[i] = 1;
  }
  size_t m = n, count = 0, pair_checks = 0, updates = 0;
  int next_id = (int)n;
  while (m > 1) {
    size_t bi = 0, bj = 1;
    double best = INFINITY;
    for (size_t i = 0; i < m; ++i)
      for (size_t j = i + 1; j < m; ++j) {
        ++pair_checks;
        if (dist[i * m + j] < best) {
          best = dist[i * m + j];
          bi = i;
          bj = j;
        }
      }
    const int si = size[bi], sj = size[bj];
    datamunge_algorithms_UPGMAMerge mg = {id[bi], id[bj], best / 2.0, next_id, si, sj};
    merges[count++] = mg;

    for (size_t k = 0; k < m; ++k) {
      newrow[k] = 0.0;
      if (k != bi && k != bj) {
        newrow[k] = (double)(((long double)si * dist[bi * m + k] + (long double)sj * dist[bj * m + k]) / (si + sj));
        ++updates;
      }
    }
    size_t s = 0;
    for (size_t k = 0; k < m; ++k)
      if (k != bi && k != bj) surv[s++] = (int)k;
    const size_t w = s + 1; /* new stride */
    for (size_t a = 0; a < s; ++a)
      for (size_t b = 0; b < s; ++b) nd[a * w + b] = dist[(size_t)surv[a] * m + (size_t)surv[b]];
    for (size_t a = 0; a < s; ++a) {
      nd[a * w + s] = newrow[surv[a]];
      nd[s * w + a] = newrow[surv[a]];
    }
    nd[s * w + s] = 0.0;
    for (size_t a = 0; a < s; ++a) { /* compact in place: surv[a] >= a */
      id[a] = id[surv[a]];
      size[a] = size[surv[a]];
    }
    id[s] = next_id++;
    size[s] = si + sj;
    double* t = dist;
    dist = nd;
    nd = t;
    m = w;
  }
  datamunge_free(dist);
  datamunge_free(nd);
  datamunge_free(newrow);
  datamunge_free(id);
  datamunge_free(size);
  datamunge_free(surv);
  out->merges = merges;
  out->merge_count = count;
  out->pair_checks = pair_checks;
  out->distance_updates = updates;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_upgma_plot(datamunge_plot_PlotBuilder* p,
                                                 const datamunge_algorithms_UPGMAMerge* merges, size_t merge_count,
                                                 size_t n, const datamunge_text* labels, size_t nlabels) {
  if ((n > 1 && merge_count != n - 1) || (nlabels != 0 && nlabels != n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "UPGMA plot shape");
  if (!n) return DATAMUNGE_OK;
  const size_t nodes = 2 * n - 1;
  /* The C++ original indexed unchecked; IDs outside the 2n - 1 nodes, missing children and
     cycles (undefined behaviour or an endless loop there) are rejected here. */
  for (size_t i = 0; i < merge_count; ++i) {
    const datamunge_algorithms_UPGMAMerge* mg = &merges[i];
    if (mg->id < 0 || (size_t)mg->id >= nodes || mg->left < 0 || (size_t)mg->left >= nodes || mg->right < 0 ||
        (size_t)mg->right >= nodes)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "UPGMA plot shape");
  }
  double* x = (double*)datamunge_alloc(2 * nodes * sizeof(double));
  int* ch = (int*)datamunge_alloc(2 * nodes * sizeof(int));
  unsigned char* state = (unsigned char*)datamunge_alloc(nodes);
  size_t cap = 2 * nodes;
  int* order = (int*)datamunge_alloc(cap * sizeof(int));
  int* pending = (int*)datamunge_alloc(cap * sizeof(int));
  if (!x || !ch || !state || !order || !pending) {
    datamunge_free(x);
    datamunge_free(ch);
    datamunge_free(state);
    datamunge_free(order);
    datamunge_free(pending);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "upgma_plot");
  }
  double* h = x + nodes;
  for (size_t i = 0; i < nodes; ++i) {
    x[i] = h[i] = 0;
    ch[2 * i] = ch[2 * i + 1] = -1;
    state[i] = 0;
  }
  for (size_t i = 0; i < merge_count; ++i) {
    ch[2 * merges[i].id] = merges[i].left;
    ch[2 * merges[i].id + 1] = merges[i].right;
    h[merges[i].id] = merges[i].height;
  }
  datamunge_status s = DATAMUNGE_OK;
  /* Reject a missing child or a cycle below the root (depth-first, 0 new / 1 open / 2 done;
     pending holds open nodes, order their next child slot). */
  {
    size_t depth = 1;
    pending[0] = (int)(2 * n - 2);
    order[0] = 0;
    state[2 * n - 2] = 1;
    while (depth && s == DATAMUNGE_OK) {
      const int u = pending[depth - 1];
      if ((size_t)u < n || order[depth - 1] == 2) {
        state[u] = 2;
        --depth;
        continue;
      }
      const int c = ch[2 * u + order[depth - 1]++];
      if (c < 0 || state[c] == 1) {
        s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "UPGMA plot shape");
      } else if (state[c] == 0) {
        state[c] = 1;
        pending[depth] = c;
        order[depth++] = 0;
      }
    }
  }
  /* Preorder (right child pushed first), as the original; a DAG revisits shared subtrees. */
  size_t norder = 0, npending = 0;
  if (s == DATAMUNGE_OK) pending[npending++] = (int)(2 * n - 2);
  while (npending && s == DATAMUNGE_OK) {
    const int u = pending[--npending];
    if (norder == cap || npending + 2 > cap) {
      int* o2 = (int*)datamunge_realloc(order, 2 * cap * sizeof(int));
      if (o2) order = o2;
      int* p2 = o2 ? (int*)datamunge_realloc(pending, 2 * cap * sizeof(int)) : NULL;
      if (p2) pending = p2;
      if (!o2 || !p2) {
        s = datamunge_error(DATAMUNGE_NO_MEMORY, "upgma_plot");
        break;
      }
      cap *= 2;
    }
    order[norder++] = u;
    if ((size_t)u >= n) {
      pending[npending++] = ch[2 * u + 1];
      pending[npending++] = ch[2 * u];
    }
  }
  if (s == DATAMUNGE_OK) {
    double leaf = 0;
    for (size_t k = norder; k-- > 0;) {
      const int u = order[k];
      if ((size_t)u < n)
        x[u] = leaf++;
      else
        x[u] = (x[ch[2 * u]] + x[ch[2 * u + 1]]) / 2;
    }
    const datamunge_plot_RGB blue = {37, 99, 235, 1.0};
    for (size_t i = 0; i < merge_count && s == DATAMUNGE_OK; ++i) {
      const datamunge_algorithms_UPGMAMerge* mg = &merges[i];
      const double lx[4] = {x[mg->left], x[mg->left], x[mg->right], x[mg->right]};
      const double ly[4] = {h[mg->left], mg->height, mg->height, h[mg->right]};
      s = datamunge_plot_line(p, lx, 4, ly, 4, datamunge_text_n(NULL, 0), blue, 2);
    }
    const datamunge_plot_RGB ink = {17, 24, 39, 1.0};
    for (size_t i = 0; i < n && s == DATAMUNGE_OK; ++i) {
      char buf[32];
      datamunge_text label;
      if (nlabels) {
        label = labels[i];
      } else {
        const int len = datamunge_text_snprintf(buf, sizeof buf, "%zu", i);
        label = datamunge_text_n(buf, (size_t)len);
      }
      s = datamunge_plot_text(p, x[i], 0, label, ink, 14.0, 0.5);
    }
  }
  datamunge_free(x);
  datamunge_free(ch);
  datamunge_free(state);
  datamunge_free(order);
  datamunge_free(pending);
  DATAMUNGE_TRY(s);
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Actual UPGMA dendrogram")));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("leaf layout")));
  return datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("height = distance /2"));
}
