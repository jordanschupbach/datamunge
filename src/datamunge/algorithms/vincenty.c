/** @file vincenty.c
 *  @brief Vincenty inverse iteration and haversine distance. */
#include <datamunge/algorithms/vincenty.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <string.h>

void datamunge_algorithms_VincentyWork_free(datamunge_algorithms_VincentyWork* w) {
  if (!w) return;
  datamunge_free(w->steps);
  memset(w, 0, sizeof *w);
}

/** @brief Validated solve; @p steps (capacity max_records) may be NULL when max_records is 0. */
static datamunge_status solve(double lat1_deg, double lon1_deg, double lat2_deg, double lon2_deg, int max_iter,
                              double tol, size_t max_records, datamunge_algorithms_VincentyWork* work,
                              int allocate) {
  const double q[5] = {lat1_deg, lon1_deg, lat2_deg, lon2_deg, tol};
  for (int i = 0; i < 5; ++i)
    if (!isfinite(q[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Vincenty finite inputs");
  if (fabs(lat1_deg) > 90 || fabs(lat2_deg) > 90 || fabs(lon1_deg) > 180 || fabs(lon2_deg) > 180 || max_iter <= 0 ||
      max_iter > 1000000 || tol <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Vincenty input range");
  if (max_records > 1000000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Vincenty history cap");
  if (lat1_deg == lat2_deg && (fabs(lat1_deg) == 90 || remainder(lon2_deg - lon1_deg, 360.) == 0)) {
    work->result.distance_m = 0;
    work->result.iterations = 0;
    work->result.converged = 1;
    return DATAMUNGE_OK;
  }
  if (!allocate) max_records = 0;
  const double a = 6378137.0;           /* WGS-84 semi-major axis (m) */
  const double f = 1.0 / 298.257223563; /* flattening */
  const double b = (1.0 - f) * a;       /* semi-minor axis */
  const double deg = 3.14159265358979323846 / 180.0;

  double U1 = atan((1 - f) * tan(lat1_deg * deg));
  double U2 = atan((1 - f) * tan(lat2_deg * deg));
  double L = remainder(lon2_deg - lon1_deg, 360.0) * deg;

  double sinU1 = sin(U1), cosU1 = cos(U1);
  double sinU2 = sin(U2), cosU2 = cos(U2);

  double lambda = L, lambda_prev;
  double sinSigma = 0, cosSigma = 0, sigma = 0, cos2Alpha = 0, cos2SigmaM = 0;
  int it = 0;
  int converged = 0;
  size_t cap = 0;

  for (; it < max_iter; ++it) {
    double sinLambda = sin(lambda), cosLambda = cos(lambda);
    sinSigma = sqrt(pow(cosU2 * sinLambda, 2.0) + pow(cosU1 * sinU2 - sinU1 * cosU2 * cosLambda, 2.0));
    if (sinSigma == 0) {
      work->result.distance_m = 0.0;
      work->result.iterations = it;
      work->result.converged = 1;
      return DATAMUNGE_OK;
    }
    cosSigma = sinU1 * sinU2 + cosU1 * cosU2 * cosLambda;
    sigma = atan2(sinSigma, cosSigma);
    double sinAlpha = cosU1 * cosU2 * sinLambda / sinSigma;
    cos2Alpha = 1.0 - sinAlpha * sinAlpha;
    cos2SigmaM = (cos2Alpha != 0.0) ? cosSigma - 2 * sinU1 * sinU2 / cos2Alpha : 0.0;
    double C = f / 16 * cos2Alpha * (4 + f * (4 - 3 * cos2Alpha));
    lambda_prev = lambda;
    lambda = L + (1 - C) * f * sinAlpha *
                     (sigma + C * sinSigma * (cos2SigmaM + C * cosSigma * (-1 + 2 * cos2SigmaM * cos2SigmaM)));
    if (work->step_count < max_records) {
      if (work->step_count == cap) {
        size_t next = cap ? cap * 2 : 16;
        if (next > max_records) next = max_records;
        datamunge_algorithms_VincentyStep* p =
            (datamunge_algorithms_VincentyStep*)datamunge_realloc(work->steps, next * sizeof *p);
        if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
        work->steps = p;
        cap = next;
      }
      datamunge_algorithms_VincentyStep* s = &work->steps[work->step_count++];
      s->before = lambda_prev;
      s->after = lambda;
      s->delta = fabs(lambda - lambda_prev);
    }
    if (fabs(lambda - lambda_prev) < tol) {
      converged = 1;
      ++it;
      break;
    }
  }

  double u2 = cos2Alpha * (a * a - b * b) / (b * b);
  double A = 1 + u2 / 16384 * (4096 + u2 * (-768 + u2 * (320 - 175 * u2)));
  double B = u2 / 1024 * (256 + u2 * (-128 + u2 * (74 - 47 * u2)));
  double deltaSigma =
      B * sinSigma *
      (cos2SigmaM + B / 4 *
                        (cosSigma * (-1 + 2 * cos2SigmaM * cos2SigmaM) -
                         B / 6 * cos2SigmaM * (-3 + 4 * sinSigma * sinSigma) * (-3 + 4 * cos2SigmaM * cos2SigmaM)));
  double s = b * A * (sigma - deltaSigma);
  work->result.distance_m = converged ? s : NAN;
  work->result.iterations = it;
  work->result.converged = converged;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_vincenty_work(double lat1_deg, double lon1_deg, double lat2_deg, double lon2_deg,
                                                    int max_iter, double tol, size_t max_records,
                                                    datamunge_algorithms_VincentyWork* out) {
  memset(out, 0, sizeof *out);
  datamunge_algorithms_VincentyWork w;
  memset(&w, 0, sizeof w);
  datamunge_status st = solve(lat1_deg, lon1_deg, lat2_deg, lon2_deg, max_iter, tol, max_records, &w, 1);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_VincentyWork_free(&w);
    return st;
  }
  *out = w;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_vincenty_inverse(double lat1_deg, double lon1_deg, double lat2_deg,
                                                       double lon2_deg, int max_iter, double tol,
                                                       datamunge_algorithms_VincentyResult* out) {
  datamunge_algorithms_VincentyWork w;
  memset(&w, 0, sizeof w);
  DATAMUNGE_TRY(solve(lat1_deg, lon1_deg, lat2_deg, lon2_deg, max_iter, tol, 0, &w, 0));
  *out = w.result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_haversine_distance(double lat1_deg, double lon1_deg, double lat2_deg,
                                                         double lon2_deg, double radius_m, double* out) {
  const double q[5] = {lat1_deg, lon1_deg, lat2_deg, lon2_deg, radius_m};
  for (int i = 0; i < 5; ++i)
    if (!isfinite(q[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "haversine finite input");
  if (fabs(lat1_deg) > 90 || fabs(lat2_deg) > 90 || fabs(lon1_deg) > 180 || fabs(lon2_deg) > 180 || radius_m <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "haversine range");
  const double deg = 3.14159265358979323846 / 180.0;
  double dlat = (lat2_deg - lat1_deg) * deg;
  double dlon = (lon2_deg - lon1_deg) * deg;
  double h = sin(dlat / 2) * sin(dlat / 2) + cos(lat1_deg * deg) * cos(lat2_deg * deg) * sin(dlon / 2) * sin(dlon / 2);
  double c = h < 0. ? 0. : (1. < h ? 1. : h);
  *out = 2 * radius_m * asin(sqrt(c));
  return DATAMUNGE_OK;
}
