/** @file nelder_mead.c
 *  @brief Nelder-Mead simplex iteration (C port of the former nelder_mead.cpp).
 *
 *  The C++ code ranked vertices with std::sort. Here up to 16 vertices are ranked by an
 *  insertion sort (what std::sort reduces to for such short ranges, so ties keep the same
 *  order) and longer simplices by a stable merge sort; equal values may rank differently
 *  from std::sort only above 16 vertices. */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/nelder_mead.h>

#include <math.h>
#include <string.h>

datamunge_optim_NelderMeadOptions datamunge_optim_NelderMeadOptions_default(void) {
  datamunge_optim_NelderMeadOptions o;
  o.initial_simplex_scale = 0.05;
  o.reflection = 1.0;
  o.expansion = 2.0;
  o.contraction = 0.5;
  o.shrink = 0.5;
  o.max_iterations = 2000;
  o.tolerance = 1e-8;
  return o;
}

/** @brief Insertion sort of @p order by values (an element smaller than the first goes to the
 *         front directly, otherwise it moves left past larger elements). */
static void insertion_rank(size_t* order, size_t count, const double* values) {
  size_t i, j;
  for (i = 1; i < count; ++i) {
    const size_t item = order[i];
    if (values[item] < values[order[0]]) {
      for (j = i; j > 0; --j) order[j] = order[j - 1];
      order[0] = item;
    } else {
      for (j = i; values[item] < values[order[j - 1]]; --j) order[j] = order[j - 1];
      order[j] = item;
    }
  }
}

/** @brief Stable top-down merge sort of @p order by values, using @p scratch (count entries). */
static void merge_rank(size_t* order, size_t* scratch, size_t count, const double* values) {
  size_t half, i, j, k;
  if (count < 2) return;
  half = count / 2;
  merge_rank(order, scratch, half, values);
  merge_rank(order + half, scratch, count - half, values);
  memcpy(scratch, order, half * sizeof(size_t));
  i = 0;
  j = half;
  k = 0;
  while (i < half && j < count) order[k++] = values[order[j]] < values[scratch[i]] ? order[j++] : scratch[i++];
  while (i < half) order[k++] = scratch[i++];
}

datamunge_status datamunge_optim_NelderMead_optimize(const datamunge_optim_NelderMeadOptions* options,
                                                      const datamunge_optim_ArbitraryFunction* function,
                                                      double* coordinates, size_t n, double* value) {
  const datamunge_optim_NelderMeadOptions o = *options;
  const size_t dimension = n;
  double *storage = NULL, **simplex = NULL, *values, *centroid, *reflected, *expanded, *contracted, *t;
  size_t *order = NULL, *scratch, i, j, iteration, best;
  datamunge_status st = DATAMUNGE_OK;
  if (o.initial_simplex_scale <= 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NelderMead: initial_simplex_scale must be positive");
  if (o.reflection <= 0.0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NelderMead: reflection must be positive");
  if (o.expansion <= 1.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NelderMead: expansion must be greater than 1");
  if (o.contraction <= 0.0 || o.contraction >= 1.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NelderMead: contraction must be in (0, 1)");
  if (o.shrink <= 0.0 || o.shrink >= 1.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NelderMead: shrink must be in (0, 1)");
  if (o.tolerance < 0.0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NelderMead: tolerance must be non-negative");
  if (dimension == 0) return function->evaluate(function->self, coordinates, n, value);

  if (dimension > (size_t)-1 / sizeof(double) / (dimension + 6) - 1)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "NelderMead: out of memory");
  /* (n + 1) vertices + values + centroid, reflected, expanded, contracted */
  storage = (double*)datamunge_alloc(((dimension + 1) * dimension + (dimension + 1) + 4 * dimension) * sizeof(double));
  simplex = (double**)datamunge_alloc((dimension + 1) * sizeof(double*));
  order = (size_t*)datamunge_alloc(2 * (dimension + 1) * sizeof(size_t));
  if (!storage || !simplex || !order) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "NelderMead: out of memory");
    goto done;
  }
  scratch = order + dimension + 1;
  for (i = 0; i <= dimension; ++i) {
    simplex[i] = storage + i * dimension;
    memcpy(simplex[i], coordinates, dimension * sizeof(double));
  }
  values = storage + (dimension + 1) * dimension;
  centroid = values + dimension + 1;
  reflected = centroid + dimension;
  expanded = reflected + dimension;
  contracted = expanded + dimension;
  for (j = 0; j < dimension; ++j) {
    const double magnitude = fabs(coordinates[j]);
    const double scale = o.initial_simplex_scale * (1.0 < magnitude ? magnitude : 1.0);
    simplex[j + 1][j] += scale;
  }
  for (i = 0; i <= dimension; ++i)
    if ((st = function->evaluate(function->self, simplex[i], n, &values[i])) != DATAMUNGE_OK) goto done;

  for (iteration = 0; iteration < o.max_iterations; ++iteration) {
    size_t worst, second_worst, rank;
    double max_distance = 0.0, reflected_value = 0.0, contracted_value = 0.0;
    int outside;
    for (i = 0; i <= dimension; ++i) order[i] = i;
    if (dimension + 1 <= 16) insertion_rank(order, dimension + 1, values);
    else merge_rank(order, scratch, dimension + 1, values);
    best = order[0];
    worst = order[dimension];
    second_worst = order[dimension - 1];

    for (i = 0; i <= dimension; ++i) {
      double distance_sq = 0.0, distance;
      for (j = 0; j < dimension; ++j) {
        const double delta = simplex[i][j] - simplex[best][j];
        distance_sq += delta * delta;
      }
      distance = sqrt(distance_sq);
      if (max_distance < distance) max_distance = distance;
    }
    if (max_distance <= o.tolerance && values[worst] - values[best] <= o.tolerance) break;

    for (j = 0; j < dimension; ++j) centroid[j] = 0.0;
    for (rank = 0; rank < dimension; ++rank)
      for (j = 0; j < dimension; ++j) centroid[j] += simplex[order[rank]][j];
    for (j = 0; j < dimension; ++j) centroid[j] /= (double)dimension;

    for (j = 0; j < dimension; ++j) reflected[j] = centroid[j] + o.reflection * (centroid[j] - simplex[worst][j]);
    if ((st = function->evaluate(function->self, reflected, n, &reflected_value)) != DATAMUNGE_OK) goto done;
    if (reflected_value < values[best]) {
      double expanded_value = 0.0;
      for (j = 0; j < dimension; ++j) expanded[j] = centroid[j] + o.expansion * (centroid[j] - simplex[worst][j]);
      if ((st = function->evaluate(function->self, expanded, n, &expanded_value)) != DATAMUNGE_OK) goto done;
      if (expanded_value < reflected_value) {
        t = simplex[worst];
        simplex[worst] = expanded;
        expanded = t;
        values[worst] = expanded_value;
      } else {
        t = simplex[worst];
        simplex[worst] = reflected;
        reflected = t;
        values[worst] = reflected_value;
      }
      continue;
    }
    if (reflected_value < values[second_worst]) {
      t = simplex[worst];
      simplex[worst] = reflected;
      reflected = t;
      values[worst] = reflected_value;
      continue;
    }

    outside = reflected_value < values[worst];
    for (j = 0; j < dimension; ++j) {
      const double direction = outside ? reflected[j] - centroid[j] : simplex[worst][j] - centroid[j];
      contracted[j] = centroid[j] + o.contraction * direction;
    }
    if ((st = function->evaluate(function->self, contracted, n, &contracted_value)) != DATAMUNGE_OK) goto done;
    if (contracted_value < (outside ? reflected_value : values[worst])) {
      t = simplex[worst];
      simplex[worst] = contracted;
      contracted = t;
      values[worst] = contracted_value;
      continue;
    }

    for (rank = 1; rank <= dimension; ++rank) {
      const size_t v = order[rank];
      for (j = 0; j < dimension; ++j) simplex[v][j] = simplex[best][j] + o.shrink * (simplex[v][j] - simplex[best][j]);
      if ((st = function->evaluate(function->self, simplex[v], n, &values[v])) != DATAMUNGE_OK) goto done;
    }
  }

  best = 0;
  for (i = 1; i <= dimension; ++i)
    if (values[i] < values[best]) best = i;
  memcpy(coordinates, simplex[best], dimension * sizeof(double));
  *value = values[best];
done:
  datamunge_free(storage);
  datamunge_free(simplex);
  datamunge_free(order);
  return st;
}
