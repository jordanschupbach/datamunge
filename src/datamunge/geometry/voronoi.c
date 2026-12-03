/** @file voronoi.c
 *  @brief Voronoi diagram from the Delaunay dual (voronoi.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/geometry/delaunay.h>
#include <datamunge/geometry/voronoi.h>
#include <math.h>
#include <string.h>

datamunge_geometry_Point2D datamunge_geometry_circumcenter(datamunge_geometry_Point2D a, datamunge_geometry_Point2D b,
                                                           datamunge_geometry_Point2D c) {
  const double               d  = 2.0 * (a.x * (b.y - c.y) + b.x * (c.y - a.y) + c.x * (a.y - b.y));
  const double               a2 = a.x * a.x + a.y * a.y;
  const double               b2 = b.x * b.x + b.y * b.y;
  const double               c2 = c.x * c.x + c.y * c.y;
  datamunge_geometry_Point2D r;
  r.x = (a2 * (b.y - c.y) + b2 * (c.y - a.y) + c2 * (a.y - b.y)) / d;
  r.y = (a2 * (c.x - b.x) + b2 * (a.x - c.x) + c2 * (b.x - a.x)) / d;
  return r;
}

void datamunge_geometry_VoronoiDiagram_free(datamunge_geometry_VoronoiDiagram* d) {
  if (!d) return;
  datamunge_free(d->vertices);
  datamunge_free(d->cell_points);
  datamunge_free(d->cell_offsets);
  memset(d, 0, sizeof *d);
}

/** @brief Stable merge sort of idx[0..n) by ascending key[idx] (right first only when strictly less). */
static void sort_by_angle(size_t* idx, double* key, size_t n, size_t* tmp_idx, double* tmp_key) {
  size_t width;
  for (width = 1; width < n; width *= 2) {
    size_t lo;
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n;
      const size_t hi  = lo + 2 * width < n ? lo + 2 * width : n;
      size_t       i = lo, j = mid, k = lo;
      while (i < mid && j < hi) {
        if (key[j] < key[i]) {
          tmp_idx[k] = idx[j];
          tmp_key[k++] = key[j++];
        } else {
          tmp_idx[k] = idx[i];
          tmp_key[k++] = key[i++];
        }
      }
      while (i < mid) {
        tmp_idx[k] = idx[i];
        tmp_key[k++] = key[i++];
      }
      while (j < hi) {
        tmp_idx[k] = idx[j];
        tmp_key[k++] = key[j++];
      }
    }
    memcpy(idx, tmp_idx, n * sizeof *idx);
    memcpy(key, tmp_key, n * sizeof *key);
    if (width > n / 2) break;
  }
}

datamunge_status datamunge_geometry_voronoi_diagram(const datamunge_geometry_Point2D* points, size_t n,
                                                    datamunge_geometry_VoronoiDiagram* out) {
  datamunge_geometry_DelaunayTrace tr;
  size_t *                         fill = NULL, *idx = NULL, *tmp_idx = NULL;
  double *                         key = NULL, *tmp_key = NULL;
  size_t                           t, m, total, p, k;
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(datamunge_geometry_delaunay_run(points, n, 0, 0, 0, 0, &tr));
  m     = tr.triangle_count;
  total = 3 * m;
  out->vertices     = (datamunge_geometry_Point2D*)datamunge_alloc((m ? m : 1) * sizeof *out->vertices);
  out->cell_points  = (datamunge_geometry_Point2D*)datamunge_alloc((total ? total : 1) * sizeof *out->cell_points);
  out->cell_offsets = (size_t*)datamunge_calloc(n + 1, sizeof *out->cell_offsets);
  fill              = (size_t*)datamunge_alloc((n ? n : 1) * sizeof *fill);
  idx               = (size_t*)datamunge_alloc((total ? total : 1) * sizeof *idx);
  tmp_idx           = (size_t*)datamunge_alloc((total ? total : 1) * sizeof *tmp_idx);
  key               = (double*)datamunge_alloc((total ? total : 1) * sizeof *key);
  tmp_key           = (double*)datamunge_alloc((total ? total : 1) * sizeof *tmp_key);
  if (!out->vertices || !out->cell_points || !out->cell_offsets || !fill || !idx || !tmp_idx || !key || !tmp_key) {
    datamunge_geometry_DelaunayTrace_free(&tr);
    datamunge_geometry_VoronoiDiagram_free(out);
    datamunge_free(fill);
    datamunge_free(idx);
    datamunge_free(tmp_idx);
    datamunge_free(key);
    datamunge_free(tmp_key);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "voronoi_diagram: out of memory");
  }
  for (t = 0; t < m; ++t) {
    const datamunge_geometry_Triangle* f = &tr.triangles[t];
    out->vertices[t] = datamunge_geometry_circumcenter(points[f->a], points[f->b], points[f->c]);
    ++out->cell_offsets[f->a + 1];
    ++out->cell_offsets[f->b + 1];
    ++out->cell_offsets[f->c + 1];
  }
  out->vertex_count = m;
  out->cell_count   = n;
  for (p = 0; p < n; ++p) {
    out->cell_offsets[p + 1] += out->cell_offsets[p];
    fill[p] = out->cell_offsets[p];
  }
  for (t = 0; t < m; ++t) {
    const datamunge_geometry_Triangle* f = &tr.triangles[t];
    idx[fill[f->a]++] = t;
    idx[fill[f->b]++] = t;
    idx[fill[f->c]++] = t;
  }
  for (p = 0; p < n; ++p) {
    const size_t lo = out->cell_offsets[p], hi = out->cell_offsets[p + 1];
    for (k = lo; k < hi; ++k)
      key[k] = atan2(out->vertices[idx[k]].y - points[p].y, out->vertices[idx[k]].x - points[p].x);
    sort_by_angle(idx + lo, key + lo, hi - lo, tmp_idx, tmp_key);
    for (k = lo; k < hi; ++k) out->cell_points[k] = out->vertices[idx[k]];
  }
  datamunge_geometry_DelaunayTrace_free(&tr);
  datamunge_free(fill);
  datamunge_free(idx);
  datamunge_free(tmp_idx);
  datamunge_free(key);
  datamunge_free(tmp_key);
  return DATAMUNGE_OK;
}
