/** @file optical_flow.c
 *  @brief Sparse Lucas-Kanade optical flow (optical_flow.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/cv/detail/gaussian_double.h>
#include <datamunge/cv/optical_flow.h>
#include <math.h>

/** @brief libstdc++-equivalent clamp min(max(v, lo), hi). */
static int clamp_int(int v, int lo, int hi) {
  const int t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

static const int kGx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
static const int kGy[3][3] = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};

/** @brief Clamp-to-edge Sobel response of @p kernel at (x, y), divided by 8. */
static double sobel(const double* gray, int w, int h, const int kernel[3][3], int x, int y) {
  double g = 0.0;
  int    ky, kx;
  for (ky = -1; ky <= 1; ++ky)
    for (kx = -1; kx <= 1; ++kx)
      g += kernel[ky + 1][kx + 1] *
           gray[(size_t)clamp_int(y + ky, 0, h - 1) * (size_t)w + (size_t)clamp_int(x + kx, 0, w - 1)];
  return g / 8.0;
}

datamunge_status datamunge_cv_lucas_kanade_optical_flow(datamunge_image_ImageRef prev, datamunge_image_ImageRef next,
                                                        const int* points, size_t count, int window_radius,
                                                        datamunge_cv_FlowVector* out) {
  const int        w = prev.width, h = prev.height;
  size_t           n, p;
  double*          gp;
  double*          gn;
  datamunge_status st;
  if (prev.width != next.width || prev.height != next.height)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "lucas_kanade_optical_flow: prev and next must have the same dimensions");
  n = (size_t)w * (size_t)h;
  if (n > (size_t)-1 / sizeof(double) / 2) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  gp = (double*)datamunge_alloc((n ? 2 * n : 1) * sizeof(double));
  if (!gp) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  gn = gp + n;
  st = datamunge_cv_to_double_luma(prev.data, w, h, prev.mode, gp);
  if (st == DATAMUNGE_OK) st = datamunge_cv_to_double_luma(next.data, w, h, next.mode, gn);
  if (st != DATAMUNGE_OK) {
    datamunge_free(gp);
    return st;
  }
  for (p = 0; p < count; ++p) {
    const int px = points[2 * p], py = points[2 * p + 1];
    double    sxx = 0.0, syy = 0.0, sxy = 0.0, sxt = 0.0, syt = 0.0, det;
    int       dy, dx;
    out[p].dx    = 0.0;
    out[p].dy    = 0.0;
    out[p].valid = 0;
    if (px - window_radius < 0 || px + window_radius >= w || py - window_radius < 0 || py + window_radius >= h)
      continue;
    for (dy = -window_radius; dy <= window_radius; ++dy) {
      for (dx = -window_radius; dx <= window_radius; ++dx) {
        const int    x = px + dx, y = py + dy;
        const double ix = sobel(gp, w, h, kGx, x, y);
        const double iy = sobel(gp, w, h, kGy, x, y);
        const double it = gn[(size_t)y * (size_t)w + (size_t)x] - gp[(size_t)y * (size_t)w + (size_t)x];
        sxx += ix * ix;
        syy += iy * iy;
        sxy += ix * iy;
        sxt += ix * it;
        syt += iy * it;
      }
    }
    det = sxx * syy - sxy * sxy;
    if (fabs(det) < 1e-6) continue;
    out[p].dx    = (-sxt * syy + syt * sxy) / det;
    out[p].dy    = (-syt * sxx + sxt * sxy) / det;
    out[p].valid = 1;
  }
  datamunge_free(gp);
  return DATAMUNGE_OK;
}
