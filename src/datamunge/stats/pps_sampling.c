/** @file pps_sampling.c
 *  @brief PPS designs, inclusion and joint inclusion probabilities. */
#include <datamunge/stats/pps_sampling.h>

#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define EDGE 1e-12

static datamunge_status no_memory(const char* who) { return datamunge_error(DATAMUNGE_NO_MEMORY, "%s: out of memory", who); }

static datamunge_status sample_size(const double* pi, size_t count, const char* who, size_t* out) {
  if (count == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: need at least one unit", who);
  double total = 0;
  for (size_t k = 0; k < count; ++k) {
    const double p = pi[k];
    if (!isfinite(p) || p < 0 || p > 1 + EDGE)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: inclusion probabilities must lie in [0, 1]", who);
    total += p;
  }
  const double n = round(total);
  if (fabs(total - n) > 1e-6)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: inclusion probabilities must sum to an integer", who);
  *out = (size_t)n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_inclusion_probabilities(const double* sizes, size_t count, size_t n, double* pi) {
  size_t positive = 0;
  for (size_t k = 0; k < count; ++k) {
    const double x = sizes[k];
    if (!isfinite(x) || x < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "inclusion_probabilities: sizes must be finite and nonnegative");
    positive += x > 0;
  }
  if (n == 0 || n > positive)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "inclusion_probabilities: need 0 < n <= number of positive sizes");
  unsigned char* certain = (unsigned char*)datamunge_calloc(count, 1);
  if (!certain) return no_memory("inclusion_probabilities");
  for (size_t k = 0; k < count; ++k) pi[k] = 0.0;
  for (size_t certainties = 0;;) {
    double rest = 0;
    for (size_t k = 0; k < count; ++k)
      if (!certain[k]) rest += sizes[k];
    size_t found = certainties;
    for (size_t k = 0; k < count; ++k) {
      if (certain[k]) continue;
      pi[k] = (double)(n - certainties) * sizes[k] / rest;
      if (pi[k] >= 1) {
        certain[k] = 1;
        pi[k] = 1;
        ++found;
      }
    }
    if (found == certainties) break;
    certainties = found;
  }
  datamunge_free(certain);
  return DATAMUNGE_OK;
}

static int compare_size(const void* a, const void* b) {
  const size_t x = *(const size_t*)a, y = *(const size_t*)b;
  return (x > y) - (x < y);
}

/* First index in [0, size - 1) whose cumulative value exceeds u, else size - 1 (std::upper_bound). */
static size_t upper_bound_index(const double* cumulative, size_t size, double u) {
  size_t first = 0, len = size - 1;
  while (len > 0) {
    const size_t half = len / 2, mid = first + half;
    if (!(u < cumulative[mid])) {
      first = mid + 1;
      len -= half + 1;
    } else {
      len = half;
    }
  }
  return first;
}

static datamunge_status draw(datamunge_random_Source* source, const double* cumulative, size_t size, size_t* out) {
  double u = 0;
  DATAMUNGE_TRY(datamunge_random_uniform01(source, &u));
  u *= cumulative[size - 1];
  *out = upper_bound_index(cumulative, size, u);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_pps_sample(const double* inclusion, size_t N, datamunge_stats_PpsMethod method,
                                            datamunge_random_Source* source, size_t* s, size_t* sample_size_out) {
  size_t n = 0;
  DATAMUNGE_TRY(sample_size(inclusion, N, "pps_sample", &n));
  (void)n;
  size_t count = 0;
  datamunge_status st = DATAMUNGE_OK;
  /* Work: N indices plus N doubles (two cumulative arrays of at most N each) and N flags. */
  size_t* order = (size_t*)datamunge_alloc(N * sizeof(size_t));
  double* buf = (double*)datamunge_alloc(2 * N * sizeof(double));
  unsigned char* taken = (unsigned char*)datamunge_calloc(N, 1);
  size_t* pick = (size_t*)datamunge_alloc(N * sizeof(size_t));
  if (!order || !buf || !taken || !pick) {
    st = no_memory("pps_sample");
    goto done;
  }
  switch (method) {
    case DATAMUNGE_STATS_PPS_SYSTEMATIC:
    case DATAMUNGE_STATS_PPS_RANDOMIZED_SYSTEMATIC: {
      for (size_t k = 0; k < N; ++k) order[k] = k;
      if (method == DATAMUNGE_STATS_PPS_RANDOMIZED_SYSTEMATIC)
        for (size_t k = N; k > 1; --k) {
          uint64_t j = 0;
          if ((st = datamunge_random_uniform_u64(source, 0, k - 1, &j)) != DATAMUNGE_OK) goto done;
          const size_t t = order[k - 1];
          order[k - 1] = order[j];
          order[j] = t;
        }
      double u = 0;
      if ((st = datamunge_random_uniform01(source, &u)) != DATAMUNGE_OK) goto done;
      double cumulative = 0;
      for (size_t i = 0; i < N; ++i) {
        const size_t k = order[i];
        const double before = cumulative;
        cumulative += inclusion[k];
        if (inclusion[k] >= 1 - EDGE || (inclusion[k] > EDGE && floor(cumulative - u) > floor(before - u))) s[count++] = k;
      }
      break;
    }
    case DATAMUNGE_STATS_PPS_SAMPFORD: {
      size_t open = 0;
      for (size_t k = 0; k < N; ++k) {
        if (inclusion[k] >= 1 - EDGE)
          s[count++] = k;
        else if (inclusion[k] > EDGE)
          order[open++] = k;
      }
      const size_t m = n - count;
      if (m == 0) break;
      /* First draw proportional to pi, the rest with replacement proportional to pi/(1-pi);
       * accept when all m draws are distinct. */
      double *first = buf, *rest = buf + N;
      double cf = 0, cr = 0;
      for (size_t i = 0; i < open; ++i) {
        const size_t k = order[i];
        cf += inclusion[k];
        cr += inclusion[k] / (1 - inclusion[k]);
        first[i] = cf;
        rest[i] = cr;
      }
      size_t picked = 0;
      for (size_t attempt = 0;; ++attempt) {
        if (attempt == 1000000) {
          st = datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                               "pps_sample: Sampford rejection did not accept a sample in 1e6 attempts");
          goto done;
        }
        if ((st = draw(source, first, open, &pick[0])) != DATAMUNGE_OK) goto done;
        picked = 1;
        memset(taken, 0, open);
        taken[pick[0]] = 1;
        int distinct = 1;
        while (distinct && picked < m) {
          size_t j = 0;
          if ((st = draw(source, rest, open, &j)) != DATAMUNGE_OK) goto done;
          distinct = !taken[j];
          taken[j] = 1;
          pick[picked++] = j;
        }
        if (distinct) break;
      }
      for (size_t i = 0; i < picked; ++i) s[count++] = order[pick[i]];
      break;
    }
    case DATAMUNGE_STATS_PPS_BREWER: {
      size_t open = 0;
      double m = 0;
      for (size_t k = 0; k < N; ++k) {
        if (inclusion[k] >= 1 - EDGE)
          s[count++] = k;
        else if (inclusion[k] > EDGE) {
          order[open++] = k;
          m += inclusion[k];
        }
      }
      const size_t draws = (size_t)llround(m);
      double a = 0;
      double* weight = buf;
      for (size_t i = 1; i <= draws; ++i) {
        double total = 0;
        for (size_t j = 0; j < open; ++j) {
          const double p = inclusion[order[j]];
          const double w = p * (m - a - p) / (m - a - p * (double)(draws - i + 1));
          weight[j] = taken[j] ? 0.0 : (0.0 < w ? w : 0.0);
          total += weight[j];
        }
        double u = 0;
        if ((st = datamunge_random_uniform01(source, &u)) != DATAMUNGE_OK) goto done;
        u *= total;
        size_t chosen = open;
        for (size_t j = 0; j < open; ++j) {
          if (weight[j] <= 0) continue;
          chosen = j;
          if (u < weight[j]) break;
          u -= weight[j];
        }
        if (chosen == open) {
          st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "pps_sample: Brewer draw found no positive weight");
          goto done;
        }
        taken[chosen] = 1;
        a += inclusion[order[chosen]];
        s[count++] = order[chosen];
      }
      break;
    }
    case DATAMUNGE_STATS_PPS_PIVOTAL: {
      /* Ordered pivotal method: the open unit duels with the next one until one is decided. */
      double* p = buf;
      memcpy(p, inclusion, N * sizeof(double));
      size_t current = N;
      for (size_t k = 0; k < N; ++k) {
        if (p[k] <= EDGE || p[k] >= 1 - EDGE) continue;
        if (current == N) {
          current = k;
          continue;
        }
        const double a = p[current], b = p[k], sum = a + b;
        double u = 0;
        if ((st = datamunge_random_uniform01(source, &u)) != DATAMUNGE_OK) goto done;
        if (sum < 1) {
          if (u < b / sum) {
            p[current] = 0;
            p[k] = sum;
          } else {
            p[current] = sum;
            p[k] = 0;
          }
        } else {
          if (u < (1 - b) / (2 - sum)) {
            p[current] = 1;
            p[k] = sum - 1;
          } else {
            p[current] = sum - 1;
            p[k] = 1;
          }
        }
        /* Keep whichever unit is still undecided open. */
        if (p[current] <= EDGE || p[current] >= 1 - EDGE) current = (p[k] <= EDGE || p[k] >= 1 - EDGE) ? N : k;
      }
      if (current != N) p[current] = round(p[current]); /* rounding residue */
      for (size_t k = 0; k < N; ++k)
        if (p[k] >= 1 - EDGE) s[count++] = k;
      break;
    }
    default:
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pps_sample: unknown method");
      goto done;
  }
  qsort(s, count, sizeof(size_t), compare_size);
  *sample_size_out = count;
done:
  datamunge_free(order);
  datamunge_free(buf);
  datamunge_free(taken);
  datamunge_free(pick);
  return st;
}

static double overlap(double a, double la, double b, double lb) {
  double total = 0;
  for (int shift = -1; shift <= 1; ++shift) {
    const double hi1 = a + la, hi2 = b + lb + shift, lo2 = b + shift;
    const double hi = hi2 < hi1 ? hi2 : hi1, lo = a < lo2 ? lo2 : a, d = hi - lo;
    total += 0.0 < d ? d : 0.0;
  }
  return total;
}

static double min1(double x) { return x < 1.0 ? x : 1.0; }

datamunge_status datamunge_stats_systematic_joint_inclusion(const double* inclusion, size_t N, double* joint) {
  size_t n = 0;
  DATAMUNGE_TRY(sample_size(inclusion, N, "systematic_joint_inclusion", &n));
  double* start = (double*)datamunge_alloc(N * sizeof(double));
  if (!start) return no_memory("systematic_joint_inclusion");
  double cumulative = 0;
  for (size_t k = 0; k < N; ++k) {
    start[k] = cumulative - floor(cumulative);
    cumulative += inclusion[k];
  }
  /* Overlap of the circular arcs [start, start + length) on the unit circle. */
  for (size_t i = 0; i < N * N; ++i) joint[i] = 0.0;
  for (size_t k = 0; k < N; ++k) {
    joint[k * N + k] = inclusion[k];
    for (size_t l = 0; l < k; ++l) {
      double v = overlap(start[k], min1(inclusion[k]), start[l], min1(inclusion[l]));
      if (inclusion[k] < v) v = inclusion[k];
      if (inclusion[l] < v) v = inclusion[l];
      joint[k * N + l] = joint[l * N + k] = v;
    }
  }
  datamunge_free(start);
  return DATAMUNGE_OK;
}

/* Elementary symmetric polynomials e_0..e_m of r without index skip into e. */
static void elementary(const double* r, size_t size, size_t m, size_t skip, double* e) {
  for (size_t s = 0; s <= m; ++s) e[s] = 0.0;
  e[0] = 1;
  size_t used = 0;
  for (size_t k = 0; k < size; ++k) {
    if (k == skip) continue;
    ++used;
    for (size_t s = m < used ? m : used; s >= 1; --s) e[s] += r[k] * e[s - 1];
  }
}

datamunge_status datamunge_stats_sampford_joint_inclusion(const double* inclusion, size_t N, double* joint) {
  size_t n = 0;
  DATAMUNGE_TRY(sample_size(inclusion, N, "sampford_joint_inclusion", &n));
  (void)n;
  size_t M = 0;
  for (size_t k = 0; k < N; ++k)
    if (inclusion[k] > EDGE && inclusion[k] < 1 - EDGE) ++M;
  size_t m = 0;
  {
    double t = 0;
    for (size_t k = 0; k < N; ++k)
      if (inclusion[k] > EDGE && inclusion[k] < 1 - EDGE) t += inclusion[k];
    m = (size_t)llround(t);
  }
  /* Certainty and zero units: pi_kl = pi_k pi_l. */
  for (size_t k = 0; k < N; ++k)
    for (size_t l = 0; l < N; ++l) joint[k * N + l] = k == l ? inclusion[k] : inclusion[k] * inclusion[l];
  if (m < 2) return DATAMUNGE_OK; /* at most one random draw */
  size_t* open = (size_t*)datamunge_alloc(M * sizeof(size_t));
  double* work = (double*)datamunge_alloc((2 * M + 2 * (m + 1)) * sizeof(double));
  if (!open || !work) {
    datamunge_free(open);
    datamunge_free(work);
    return no_memory("sampford_joint_inclusion");
  }
  double *r = work, *p = r + M, *all = p + M, *without_i = all + m + 1;
  M = 0;
  for (size_t k = 0; k < N; ++k)
    if (inclusion[k] > EDGE && inclusion[k] < 1 - EDGE) {
      open[M] = k;
      p[M] = inclusion[k];
      r[M] = inclusion[k] / (1 - inclusion[k]);
      ++M;
    }
  datamunge_status st = DATAMUNGE_OK;
  elementary(r, M, m, M, all);
  double denominator = 0;
  for (size_t s = 0; s < m; ++s) denominator += (double)(m - s) * all[s];
  if (!isfinite(denominator) || !(denominator > 0)) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "sampford_joint_inclusion: elementary symmetric polynomials overflowed");
    goto done;
  }
  for (size_t i = 0; i < M; ++i) {
    elementary(r, M, m, i, without_i);
    for (size_t j = 0; j < M; ++j) {
      if (j == i || r[j] > r[i] || (r[j] == r[i] && j > i)) continue; /* each pair once */
      /* e^(-i,-j)_s = e^(-i)_s - r_j e^(-i,-j)_{s-1} */
      double previous = 0, sum = 0;
      for (size_t s = 0; s + 2 <= m; ++s) {
        const double e = without_i[s] - r[j] * previous;
        sum += ((double)(m - s) - p[i] - p[j]) * e;
        previous = e;
      }
      const double v = r[i] * r[j] * sum / denominator;
      joint[open[i] * N + open[j]] = joint[open[j] * N + open[i]] = v;
    }
  }
done:
  datamunge_free(open);
  datamunge_free(work);
  return st;
}
