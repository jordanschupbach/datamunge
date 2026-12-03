/** @file segmentation.c
 *  @brief Connected components, Otsu's threshold and k-means segmentation (segmentation.h).
 *
 *  kmeans_segment() replaces the C++ <random> distributions with the library samplers over
 *  MersenneTwister32 (the std::mt19937 stream): uniform_u64(0, n - 1) for
 *  std::uniform_int_distribution and 0 + uniform01() * (total - 0) for
 *  std::uniform_real_distribution(0, total). */
#include <datamunge/base/alloc.h>
#include <datamunge/cv/segmentation.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <string.h>

/** @brief Grayscale copy of @p src (NULL for an empty image). */
static datamunge_status seg_gray(datamunge_image_ImageRef src, size_t n, uint8_t** out) {
  datamunge_status s;
  *out = NULL;
  if (n == 0) return DATAMUNGE_OK;
  *out = (uint8_t*)datamunge_alloc(n);
  if (!*out) return datamunge_error(DATAMUNGE_NO_MEMORY, "segmentation: out of memory");
  s = datamunge_image_to_grayscale(src, *out);
  if (s != DATAMUNGE_OK) {
    datamunge_free(*out);
    *out = NULL;
  }
  return s;
}

datamunge_status datamunge_cv_connected_components(datamunge_image_ImageRef src, int eight_connected, int* labels,
                                                   int* count) {
  static const int nb[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
  const int        w = src.width, h = src.height, nn = eight_connected ? 8 : 4;
  const size_t     n = (size_t)w * (size_t)h;
  uint8_t*         gray = NULL;
  int*             stack = NULL;
  size_t           top;
  int              next_label = 0, x, y, d;
  DATAMUNGE_TRY(seg_gray(src, n, &gray));
  if (n) {
    /* Each pixel is pushed at most once (it is labeled when pushed). */
    stack = (int*)datamunge_alloc(2 * n * sizeof(int));
    if (!stack) {
      datamunge_free(gray);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "connected_components: out of memory");
    }
    memset(labels, 0, n * sizeof(int));
  }
  for (y = 0; y < h; ++y) {
    for (x = 0; x < w; ++x) {
      const size_t at = (size_t)y * (size_t)w + (size_t)x;
      if (gray[at] < 128 || labels[at] != 0) continue;
      ++next_label;
      top           = 0;
      stack[top++]  = x;
      stack[top++]  = y;
      labels[at]    = next_label;
      while (top) {
        const int cy = stack[--top];
        const int cx = stack[--top];
        for (d = 0; d < nn; ++d) {
          const int nx = cx + nb[d][0], ny = cy + nb[d][1];
          size_t    ni;
          if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
          ni = (size_t)ny * (size_t)w + (size_t)nx;
          if (labels[ni] != 0 || gray[ni] < 128) continue;
          labels[ni]   = next_label;
          stack[top++] = nx;
          stack[top++] = ny;
        }
      }
    }
  }
  *count = next_label;
  datamunge_free(stack);
  datamunge_free(gray);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cv_otsu_threshold(datamunge_image_ImageRef src, int* out) {
  const size_t n = (size_t)src.width * (size_t)src.height;
  long         histogram[256];
  long         total, weight_bg = 0;
  uint8_t*     gray = NULL;
  double       sum_all = 0.0, sum_bg = 0.0, best_variance = -1.0;
  int          best_threshold = 0, i, t;
  size_t       p;
  memset(histogram, 0, sizeof histogram);
  DATAMUNGE_TRY(seg_gray(src, n, &gray));
  for (p = 0; p < n; ++p) ++histogram[gray[p]];
  datamunge_free(gray);

  total = (long)src.width * (long)src.height;
  if (total == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "otsu_threshold: image must be non-empty");

  for (i = 0; i < 256; ++i) sum_all += i * (double)histogram[i];
  for (t = 0; t < 256; ++t) {
    long   weight_fg;
    double mean_bg, mean_fg, between;
    weight_bg += histogram[t];
    if (weight_bg == 0) continue;
    weight_fg = total - weight_bg;
    if (weight_fg == 0) break;
    sum_bg += t * (double)histogram[t];
    mean_bg = sum_bg / weight_bg;
    mean_fg = (sum_all - sum_bg) / weight_fg;
    between = (double)weight_bg * (double)weight_fg * (mean_bg - mean_fg) * (mean_bg - mean_fg);
    if (between > best_variance) {
      best_variance  = between;
      best_threshold = t + 1;
    }
  }
  *out = best_threshold;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cv_kmeans_segment(datamunge_image_ImageRef src, int k, int max_iterations, uint32_t seed,
                                             uint8_t* dst) {
  const size_t                       n = (size_t)src.width * (size_t)src.height;
  datamunge_random_MersenneTwister32 engine;
  datamunge_random_Source            rng;
  datamunge_status                   status = DATAMUNGE_OK;
  uint8_t*                           pixels = NULL; /* RGB bytes */
  double *                           centroids = NULL, *min_sq_dist = NULL, *sums = NULL;
  long*                              counts     = NULL;
  int*                               assignment = NULL;
  size_t                             i;
  int                                c, iter;
  uint64_t                           first = 0;

  if (k <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kmeans_segment: k must be positive");
  if ((size_t)k > n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kmeans_segment: k cannot exceed the number of pixels");

  pixels      = (uint8_t*)datamunge_alloc(3 * n);
  centroids   = (double*)datamunge_alloc(3 * (size_t)k * sizeof(double));
  sums        = (double*)datamunge_alloc(3 * (size_t)k * sizeof(double));
  counts      = (long*)datamunge_alloc((size_t)k * sizeof(long));
  min_sq_dist = (double*)datamunge_alloc(n * sizeof(double));
  assignment  = (int*)datamunge_alloc(n * sizeof(int));
  if (!pixels || !centroids || !sums || !counts || !min_sq_dist || !assignment) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "kmeans_segment: out of memory");
    goto done;
  }
  status = datamunge_image_to_rgb(src, pixels);
  if (status != DATAMUNGE_OK) goto done;
  for (i = 0; i < n; ++i) {
    min_sq_dist[i] = -1.0;
    assignment[i]  = 0;
  }

  datamunge_random_MersenneTwister32_seed(&engine, seed);
  rng    = datamunge_random_MersenneTwister32_source(&engine);
  status = datamunge_random_uniform_u64(&rng, 0, (uint64_t)(n - 1), &first);
  if (status != DATAMUNGE_OK) goto done;
  centroids[0] = (double)pixels[3 * first];
  centroids[1] = (double)pixels[3 * first + 1];
  centroids[2] = (double)pixels[3 * first + 2];
  for (c = 1; c < k; ++c) {
    const double* newest       = centroids + 3 * (size_t)(c - 1);
    double        total_weight = 0.0, u = 0.0, target;
    size_t        chosen       = n - 1;
    for (i = 0; i < n; ++i) {
      const double dr = pixels[3 * i] - newest[0], dg = pixels[3 * i + 1] - newest[1],
                   db = pixels[3 * i + 2] - newest[2];
      const double dist = dr * dr + dg * dg + db * db;
      if (min_sq_dist[i] < 0.0 || dist < min_sq_dist[i]) min_sq_dist[i] = dist;
      total_weight += min_sq_dist[i];
    }
    status = datamunge_random_uniform01(&rng, &u);
    if (status != DATAMUNGE_OK) goto done;
    target = 0.0 + u * (total_weight - 0.0);
    for (i = 0; i < n; ++i) {
      target -= min_sq_dist[i];
      if (target <= 0.0) {
        chosen = i;
        break;
      }
    }
    centroids[3 * (size_t)c]     = (double)pixels[3 * chosen];
    centroids[3 * (size_t)c + 1] = (double)pixels[3 * chosen + 1];
    centroids[3 * (size_t)c + 2] = (double)pixels[3 * chosen + 2];
  }

  for (iter = 0; iter < max_iterations; ++iter) {
    int changed = 0;
    for (i = 0; i < n; ++i) {
      int    best      = 0;
      double best_dist = -1.0;
      for (c = 0; c < k; ++c) {
        const double* centroid = centroids + 3 * (size_t)c;
        const double  dr = pixels[3 * i] - centroid[0], dg = pixels[3 * i + 1] - centroid[1],
                     db = pixels[3 * i + 2] - centroid[2];
        const double dist = dr * dr + dg * dg + db * db;
        if (best_dist < 0.0 || dist < best_dist) {
          best_dist = dist;
          best      = c;
        }
      }
      if (assignment[i] != best) {
        assignment[i] = best;
        changed       = 1;
      }
    }
    for (c = 0; c < 3 * k; ++c) sums[c] = 0.0;
    for (c = 0; c < k; ++c) counts[c] = 0;
    for (i = 0; i < n; ++i) {
      const size_t a = (size_t)assignment[i];
      sums[3 * a] += pixels[3 * i];
      sums[3 * a + 1] += pixels[3 * i + 1];
      sums[3 * a + 2] += pixels[3 * i + 2];
      ++counts[a];
    }
    for (c = 0; c < k; ++c) {
      if (counts[c] == 0) continue; /* keep the previous centroid of an empty cluster */
      centroids[3 * (size_t)c]     = sums[3 * (size_t)c] / counts[c];
      centroids[3 * (size_t)c + 1] = sums[3 * (size_t)c + 1] / counts[c];
      centroids[3 * (size_t)c + 2] = sums[3 * (size_t)c + 2] / counts[c];
    }
    if (!changed) break;
  }

  for (i = 0; i < n; ++i) {
    const double* cc = centroids + 3 * (size_t)assignment[i];
    dst[3 * i]       = (uint8_t)lround(cc[0]);
    dst[3 * i + 1]   = (uint8_t)lround(cc[1]);
    dst[3 * i + 2]   = (uint8_t)lround(cc[2]);
  }

done:
  datamunge_free(pixels);
  datamunge_free(centroids);
  datamunge_free(sums);
  datamunge_free(counts);
  datamunge_free(min_sq_dist);
  datamunge_free(assignment);
  return status;
}
