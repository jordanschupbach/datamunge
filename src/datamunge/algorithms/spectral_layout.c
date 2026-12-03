/** @file spectral_layout.c
 *  @brief One Laplacian/Jacobi producer with explicit finite and cap checks. */
#include <datamunge/algorithms/spectral_layout.h>

#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

datamunge_algorithms_SpectralLayoutOptions datamunge_algorithms_SpectralLayoutOptions_default(void) {
  datamunge_algorithms_SpectralLayoutOptions o;
  o.tolerance = 1e-12;
  o.max_vertices = 256;
  o.max_rotations = 0;
  o.max_scan_visits = 200000000;
  o.max_history_values = 1000000;
  return o;
}

void datamunge_algorithms_SpectralLayoutRun_free(datamunge_algorithms_SpectralLayoutRun* run) {
  if (!run) return;
  datamunge_free(run->positions);
  datamunge_free(run->laplacian);
  datamunge_free(run->eigenvalues);
  datamunge_free(run->eigenvectors);
  for (size_t i = 0; i < run->history_count; ++i) datamunge_free(run->history[i].diagonal);
  datamunge_free(run->history);
  memset(run, 0, sizeof *run);
}

#define SP_FINITE(dst, expr)                                                     \
  do {                                                                           \
    const double sp_v_ = (expr);                                                 \
    if (!isfinite(sp_v_)) {                                                      \
      st = datamunge_error(DATAMUNGE_OVERFLOW, "spectral: arithmetic");          \
      goto done;                                                                 \
    }                                                                            \
    (dst) = sp_v_;                                                               \
  } while (0)

/* Stable merge sort of indices by ascending diagonal value. */
static void sp_sort(size_t* v, size_t* tmp, size_t len, const double* a, size_t n) {
  if (len < 2) return;
  const size_t h = len / 2;
  sp_sort(v, tmp, h, a, n);
  sp_sort(v + h, tmp, len - h, a, n);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < len) tmp[k++] = a[v[j] * n + v[j]] < a[v[i] * n + v[i]] ? v[j++] : v[i++];
  while (i < h) tmp[k++] = v[i++];
  while (j < len) tmp[k++] = v[j++];
  memcpy(v, tmp, len * sizeof *v);
}

datamunge_status datamunge_algorithms_spectral_layout_run(size_t n, const datamunge_algorithms_SpectralEdge* edges,
                                                          size_t edge_count,
                                                          const datamunge_algorithms_SpectralLayoutOptions* options,
                                                          int capture, datamunge_algorithms_SpectralLayoutRun* r) {
  memset(r, 0, sizeof *r);
  const datamunge_algorithms_SpectralLayoutOptions o =
      options ? *options : datamunge_algorithms_SpectralLayoutOptions_default();
  const size_t limit = SIZE_MAX;
  if (!isfinite(o.tolerance) || o.tolerance <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "spectral: tolerance");
  if ((o.max_vertices && n > o.max_vertices) || (n && n > limit / n))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "spectral: vertices/cells");
  const size_t cells = n * n;
  if (cells > limit / 50) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "spectral: rotation capacity");
  for (size_t e = 0; e < edge_count; ++e)
    if (edges[e].first >= n || edges[e].second >= n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "spectral: endpoint");
  if (!n) {
    r->converged = true;
    return DATAMUNGE_OK;
  }
  datamunge_status st = DATAMUNGE_OK;
  size_t history_cap = 0;
  double* a = (double*)datamunge_calloc(cells, sizeof(double));
  double* vectors = (double*)datamunge_calloc(cells, sizeof(double));
  size_t* order = (size_t*)datamunge_calloc(n, sizeof(size_t));
  size_t* tmp = (size_t*)datamunge_calloc(n, sizeof(size_t));
  r->vertex_count = n;
  r->laplacian = (double*)datamunge_calloc(cells, sizeof(double));
  r->eigenvalues = (double*)datamunge_calloc(n, sizeof(double));
  r->eigenvectors = (double*)datamunge_calloc(cells, sizeof(double));
  r->positions = (datamunge_algorithms_Point2D*)datamunge_calloc(n, sizeof(datamunge_algorithms_Point2D));
  if (!a || !vectors || !order || !tmp || !r->laplacian || !r->eigenvalues || !r->eigenvectors || !r->positions) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "spectral: out of memory");
    goto done;
  }
  for (size_t e = 0; e < edge_count; ++e) {
    const size_t u = edges[e].first, v = edges[e].second;
    if (u != v) {
      SP_FINITE(a[u * n + u], a[u * n + u] + 1);
      SP_FINITE(a[v * n + v], a[v * n + v] + 1);
      SP_FINITE(a[u * n + v], a[u * n + v] - 1);
      SP_FINITE(a[v * n + u], a[v * n + u] - 1);
    }
  }
  memcpy(r->laplacian, a, cells * sizeof(double));
  for (size_t i = 0; i < n; ++i) vectors[i * n + i] = 1;
  const size_t cap = o.max_rotations ? o.max_rotations : 50 * cells;
  size_t retained = 0;
  for (;;) {
    size_t p = 0, q = 0;
    double largest = 0;
    for (size_t i = 0; i < n; ++i)
      for (size_t j = i + 1; j < n; ++j) {
        if (r->scan_visits == limit || (o.max_scan_visits && r->scan_visits >= o.max_scan_visits)) {
          st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "spectral: scans");
          goto done;
        }
        ++r->scan_visits;
        if (fabs(a[i * n + j]) > largest) {
          largest = fabs(a[i * n + j]);
          p = i;
          q = j;
        }
      }
    r->remaining_off_diagonal = largest;
    if (largest < o.tolerance) {
      r->converged = true;
      break;
    }
    if (r->rotations == cap) break;
    const double angle = .5 * atan2(2 * a[p * n + q], a[q * n + q] - a[p * n + p]), c = cos(angle), s = sin(angle);
    for (size_t k = 0; k < n; ++k) {
      const double apk = a[p * n + k], aqk = a[q * n + k];
      SP_FINITE(a[p * n + k], c * apk - s * aqk);
      SP_FINITE(a[q * n + k], s * apk + c * aqk);
    }
    for (size_t k = 0; k < n; ++k) {
      const double akp = a[k * n + p], akq = a[k * n + q];
      SP_FINITE(a[k * n + p], c * akp - s * akq);
      SP_FINITE(a[k * n + q], s * akp + c * akq);
      const double vkp = vectors[k * n + p], vkq = vectors[k * n + q];
      SP_FINITE(vectors[k * n + p], c * vkp - s * vkq);
      SP_FINITE(vectors[k * n + q], s * vkp + c * vkq);
    }
    ++r->rotations;
    if (capture) {
      if (n == limit || retained > limit - n - 1) {
        st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "spectral: history capacity");
        goto done;
      }
      retained += n + 1;
      if (o.max_history_values && retained > o.max_history_values) {
        st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "spectral: history");
        goto done;
      }
      if (r->history_count == history_cap) {
        const size_t ncap = history_cap ? history_cap * 2 : 16;
        datamunge_algorithms_SpectralRotation* grown =
            (datamunge_algorithms_SpectralRotation*)datamunge_realloc(r->history, ncap * sizeof *grown);
        if (!grown) {
          st = datamunge_error(DATAMUNGE_NO_MEMORY, "spectral: out of memory");
          goto done;
        }
        r->history = grown;
        history_cap = ncap;
      }
      double* diagonal = (double*)datamunge_calloc(n, sizeof(double));
      if (!diagonal) {
        st = datamunge_error(DATAMUNGE_NO_MEMORY, "spectral: out of memory");
        goto done;
      }
      for (size_t i = 0; i < n; ++i) diagonal[i] = a[i * n + i];
      datamunge_algorithms_SpectralRotation* h = &r->history[r->history_count++];
      h->first = p;
      h->second = q;
      h->largest = largest;
      h->angle = angle;
      h->diagonal = diagonal;
    }
  }
  for (size_t i = 0; i < n; ++i) order[i] = i;
  sp_sort(order, tmp, n, a, n);
  for (size_t j = 0; j < n; ++j) {
    r->eigenvalues[j] = a[order[j] * n + order[j]];
    for (size_t i = 0; i < n; ++i) r->eigenvectors[i * n + j] = vectors[i * n + order[j]];
  }
  {
    const size_t x = n > 1 ? 1 : 0, y = n > 2 ? 2 : x;
    double mx = 0.0, my = 0.0;
    for (size_t i = 0; i < n; ++i) {
      r->positions[i].x = r->eigenvectors[i * n + x];
      r->positions[i].y = r->eigenvectors[i * n + y];
      mx += r->positions[i].x;
      my += r->positions[i].y;
    }
    mx /= (double)n;
    my /= (double)n;
    double scale = 0;
    for (size_t i = 0; i < n; ++i) {
      datamunge_algorithms_Point2D* pt = &r->positions[i];
      SP_FINITE(pt->x, pt->x - mx);
      SP_FINITE(pt->y, pt->y - my);
      const double hy = hypot(pt->x, pt->y);
      scale = scale < hy ? hy : scale;
    }
    if (scale)
      for (size_t i = 0; i < n; ++i) {
        r->positions[i].x /= scale;
        r->positions[i].y /= scale;
      }
  }
done:
  datamunge_free(a);
  datamunge_free(vectors);
  datamunge_free(order);
  datamunge_free(tmp);
  if (st != DATAMUNGE_OK) datamunge_algorithms_SpectralLayoutRun_free(r);
  return st;
}

datamunge_status datamunge_algorithms_spectral_layout(size_t n, const datamunge_algorithms_SpectralEdge* edges,
                                                      size_t edge_count, datamunge_algorithms_Point2D** out) {
  *out = NULL;
  datamunge_algorithms_SpectralLayoutRun r;
  DATAMUNGE_TRY(datamunge_algorithms_spectral_layout_run(n, edges, edge_count, NULL, 0, &r));
  if (!r.converged) {
    datamunge_algorithms_SpectralLayoutRun_free(&r);
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "spectral: unresolved eigenmodes");
  }
  *out = r.positions;
  r.positions = NULL;
  datamunge_algorithms_SpectralLayoutRun_free(&r);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_spectral_path_edges(size_t n, datamunge_algorithms_SpectralEdge** out,
                                                          size_t* count) {
  *out = NULL;
  *count = 0;
  if (n > 1000000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "spectral: path fixture");
  if (n < 2) return DATAMUNGE_OK;
  datamunge_algorithms_SpectralEdge* e =
      (datamunge_algorithms_SpectralEdge*)datamunge_calloc(n - 1, sizeof(datamunge_algorithms_SpectralEdge));
  if (!e) return datamunge_error(DATAMUNGE_NO_MEMORY, "spectral: out of memory");
  for (size_t i = 1; i < n; ++i) {
    e[i - 1].first = i - 1;
    e[i - 1].second = i;
  }
  *out = e;
  *count = n - 1;
  return DATAMUNGE_OK;
}
