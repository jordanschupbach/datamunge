/** @file velocity_verlet.c
 *  @brief Checked drift/kick with acceleration snapshots. */
#include <datamunge/algorithms/velocity_verlet.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <string.h>

void datamunge_algorithms_VerletWork_free(datamunge_algorithms_VerletWork* w) {
  if (!w) return;
  datamunge_free(w->t);
  datamunge_free(w->x);
  datamunge_free(w->v);
  datamunge_free(w->steps);
  datamunge_free(w->step_data);
  memset(w, 0, sizeof *w);
}

/** @brief Counted, checked acceleration call. */
static datamunge_status acceleration(datamunge_algorithms_verlet_accel accel, void* user, const double* at, size_t dim,
                                     double* out, size_t* calls) {
  ++*calls;
  DATAMUNGE_TRY(accel(user, at, dim, out));
  for (size_t i = 0; i < dim; ++i)
    if (!isfinite(out[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Verlet acceleration nonfinite");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_velocity_verlet_work(datamunge_algorithms_verlet_accel accel, void* user,
                                                           const double* x0, const double* v0, size_t dim, double t0,
                                                           double t1, int count, size_t max_records,
                                                           datamunge_algorithms_VerletWork* out) {
  memset(out, 0, sizeof *out);
  if (!accel || !dim || count <= 0 || count > 1000000 || !isfinite(t0) || !isfinite(t1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Verlet inputs");
  if (dim > 2000000 / (2 * ((size_t)count + 1)) || max_records > 1000000 / (6 * dim))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Verlet scalar budget");
  for (size_t i = 0; i < dim; ++i)
    if (!isfinite(x0[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Verlet position");
  for (size_t i = 0; i < dim; ++i)
    if (!isfinite(v0[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Verlet velocity");
  const double h = (t1 - t0) / count;
  if (!isfinite(h) || (h == 0 && t1 != t0)) return datamunge_error(DATAMUNGE_OVERFLOW, "Verlet step");
  datamunge_algorithms_VerletWork r;
  memset(&r, 0, sizeof r);
  r.dim = dim;
  r.step_size = h;
  const size_t points = (size_t)count + 1;
  const size_t records = max_records < (size_t)count ? max_records : (size_t)count;
  r.t = (double*)datamunge_alloc(points * sizeof(double));
  r.x = (double*)datamunge_alloc(points * dim * sizeof(double));
  r.v = (double*)datamunge_alloc(points * dim * sizeof(double));
  double* a = (double*)datamunge_calloc(dim, sizeof(double));
  double* next = (double*)datamunge_alloc(dim * sizeof(double));
  if (records) {
    r.steps = (datamunge_algorithms_VerletStep*)datamunge_alloc(records * sizeof *r.steps);
    r.step_data = (double*)datamunge_alloc(records * 6 * dim * sizeof(double));
  }
  datamunge_status st = DATAMUNGE_OK;
  if (!r.t || !r.x || !r.v || !a || !next || (records && (!r.steps || !r.step_data))) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    goto finish;
  }
  r.t[0] = t0;
  memcpy(r.x, x0, dim * sizeof(double));
  memcpy(r.v, v0, dim * sizeof(double));
  r.points = 1;
  double* x = r.x; /* current row */
  double* v = r.v;
  if (h != 0) {
    st = acceleration(accel, user, x, dim, a, &r.acceleration_calls);
    if (st != DATAMUNGE_OK) goto finish;
  }
  for (int n = 0; n < count; ++n) {
    double* nx = r.x + (size_t)(n + 1) * dim;
    double* nv = r.v + (size_t)(n + 1) * dim;
    double* rec = NULL;
    if (r.step_count < max_records) {
      rec = r.step_data + r.step_count * 6 * dim;
      memcpy(rec, x, dim * sizeof(double));
      memcpy(rec + dim, v, dim * sizeof(double));
      memcpy(rec + 2 * dim, a, dim * sizeof(double));
    }
    for (size_t i = 0; i < dim; ++i) {
      nx[i] = x[i] + (v[i] * h + .5 * a[i] * h * h);
      if (!isfinite(nx[i])) {
        st = datamunge_error(DATAMUNGE_OVERFLOW, "Verlet drift");
        goto finish;
      }
    }
    if (h == 0) {
      memcpy(next, a, dim * sizeof(double));
    } else {
      st = acceleration(accel, user, nx, dim, next, &r.acceleration_calls);
      if (st != DATAMUNGE_OK) goto finish;
    }
    for (size_t i = 0; i < dim; ++i) {
      nv[i] = v[i] + .5 * (a[i] + next[i]) * h;
      if (!isfinite(nv[i])) {
        st = datamunge_error(DATAMUNGE_OVERFLOW, "Verlet kick");
        goto finish;
      }
    }
    if (rec) {
      memcpy(rec + 3 * dim, next, dim * sizeof(double));
      memcpy(rec + 4 * dim, nx, dim * sizeof(double));
      memcpy(rec + 5 * dim, nv, dim * sizeof(double));
      datamunge_algorithms_VerletStep* s = &r.steps[r.step_count++];
      s->before_x = rec;
      s->before_v = rec + dim;
      s->old_acceleration = rec + 2 * dim;
      s->new_acceleration = rec + 3 * dim;
      s->after_x = rec + 4 * dim;
      s->after_v = rec + 5 * dim;
    }
    double* swap = a;
    a = next;
    next = swap;
    r.t[n + 1] = n == count - 1 ? t1 : t0 + (n + 1) * h;
    r.points = (size_t)n + 2;
    x = nx;
    v = nv;
  }
finish:
  datamunge_free(a);
  datamunge_free(next);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_VerletWork_free(&r);
    return st;
  }
  *out = r;
  return DATAMUNGE_OK;
}
