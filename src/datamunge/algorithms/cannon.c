/** @file cannon.c
 *  @brief Numeric Cannon simulation with checked shapes and optional block ownership records. */
#include <datamunge/algorithms/cannon.h>
#include <datamunge/base/alloc.h>

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "Cannon: out of memory"); }

static datamunge_status product(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Cannon: shape/work product exceeds size_t");
  *out = a * b;
  return DATAMUNGE_OK;
}

static size_t cyclic_add(size_t a, size_t b, size_t modulus) { return a >= modulus - b ? a - (modulus - b) : a + b; }

datamunge_status datamunge_algorithms_cannon_work(int n, int mesh_dimension, datamunge_algorithms_CannonWork* out) {
  if (n < 0 || mesh_dimension < 0 || (!n && mesh_dimension) || (n && (!mesh_dimension || n % mesh_dimension)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Cannon: invalid matrix/mesh dimensions");
  memset(out, 0, sizeof *out);
  if (!n) return DATAMUNGE_OK;
  const size_t size = (size_t)n, q = (size_t)mesh_dimension;
  size_t square, cells, skew;
  DATAMUNGE_TRY(product(size, size, &square));
  DATAMUNGE_TRY(product(q, q, &cells));
  DATAMUNGE_TRY(product(2, square, &skew));
  datamunge_algorithms_CannonWork w;
  DATAMUNGE_TRY(product(cells, q, &w.block_updates));
  DATAMUNGE_TRY(product(square, size, &w.multiply_adds));
  w.skew_copies = skew;
  DATAMUNGE_TRY(product(skew, q, &w.shift_copies));
  *out = w;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_CannonTrace_free(datamunge_algorithms_CannonTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->output);
  for (size_t i = 0; i < trace->round_count; ++i) {
    datamunge_free(trace->rounds[i].a_sources);
    datamunge_free(trace->rounds[i].b_sources);
    datamunge_free(trace->rounds[i].partial);
  }
  datamunge_free(trace->rounds);
  datamunge_free(trace->final_a_sources);
  datamunge_free(trace->final_b_sources);
  memset(trace, 0, sizeof *trace);
}

static void* copy_bytes(const void* data, size_t bytes) {
  void* p = datamunge_alloc(bytes ? bytes : 1);
  if (p && bytes) memcpy(p, data, bytes);
  return p;
}

static datamunge_status run(const double* A, size_t a_count, const double* B, size_t b_count, int dimension,
                            int mesh_dimension, size_t budget, bool record, datamunge_algorithms_CannonTrace* out) {
  memset(out, 0, sizeof *out);
  datamunge_algorithms_CannonWork expected;
  DATAMUNGE_TRY(datamunge_algorithms_cannon_work(dimension, mesh_dimension, &expected));
  const size_t n = (size_t)dimension, q = (size_t)mesh_dimension;
  size_t count = 0;
  DATAMUNGE_TRY(product(n, n, &count));
  if (a_count != count || b_count != count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Cannon: input length mismatch");
  if (budget && expected.block_updates > budget) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Cannon: block-update budget exceeded");
  out->dimension = dimension;
  out->mesh_dimension = mesh_dimension;
  if (!n) return DATAMUNGE_OK;
  const size_t b = n / q;
  size_t cells = 0;
  DATAMUNGE_TRY(product(q, q, &cells));
  out->block_dimension = (int)b;
  if (count > SIZE_MAX / sizeof(double)) return no_memory();
  datamunge_status status = DATAMUNGE_OK;
  double* a = (double*)datamunge_alloc(count * sizeof(double));
  double* v = (double*)datamunge_alloc(count * sizeof(double));
  double* next_a = (double*)datamunge_alloc(count * sizeof(double));
  double* next_b = (double*)datamunge_alloc(count * sizeof(double));
  size_t *owner_a = NULL, *owner_b = NULL, *next_owner_a = NULL, *next_owner_b = NULL;
  out->output = (double*)datamunge_calloc(count, sizeof(double));
  if (!a || !v || !next_a || !next_b || !out->output) goto oom;
  if (record) {
    owner_a = (size_t*)datamunge_alloc(cells * sizeof(size_t));
    owner_b = (size_t*)datamunge_alloc(cells * sizeof(size_t));
    next_owner_a = (size_t*)datamunge_alloc(cells * sizeof(size_t));
    next_owner_b = (size_t*)datamunge_alloc(cells * sizeof(size_t));
    out->rounds = (datamunge_algorithms_CannonRound*)datamunge_calloc(q, sizeof *out->rounds);
    if (!owner_a || !owner_b || !next_owner_a || !next_owner_b || !out->rounds) goto oom;
    out->cell_count = cells;
  }
  for (size_t i = 0; i < q; ++i)
    for (size_t j = 0; j < q; ++j) {
      const size_t k = cyclic_add(i, j, q), cell = i * q + j;
      if (record) {
        owner_a[cell] = i * q + k;
        owner_b[cell] = k * q + j;
      }
      for (size_t r = 0; r < b; ++r)
        for (size_t c = 0; c < b; ++c) {
          const size_t destination = (i * b + r) * n + j * b + c;
          a[destination] = A[(i * b + r) * n + k * b + c];
          ++out->work.skew_copies;
          v[destination] = B[(k * b + r) * n + j * b + c];
          ++out->work.skew_copies;
        }
    }
  for (size_t step = 0; step < q; ++step) {
    for (size_t i = 0; i < q; ++i)
      for (size_t j = 0; j < q; ++j) {
        ++out->work.block_updates;
        for (size_t r = 0; r < b; ++r)
          for (size_t k = 0; k < b; ++k)
            for (size_t c = 0; c < b; ++c) {
              out->output[(i * b + r) * n + j * b + c] += a[(i * b + r) * n + j * b + k] * v[(i * b + k) * n + j * b + c];
              ++out->work.multiply_adds;
            }
      }
    if (record) {
      datamunge_algorithms_CannonRound* round = &out->rounds[out->round_count++];
      round->step = step;
      round->a_sources = (size_t*)copy_bytes(owner_a, cells * sizeof(size_t));
      round->b_sources = (size_t*)copy_bytes(owner_b, cells * sizeof(size_t));
      round->partial = (double*)copy_bytes(out->output, count * sizeof(double));
      if (!round->a_sources || !round->b_sources || !round->partial) goto oom;
    }
    for (size_t i = 0; i < q; ++i)
      for (size_t j = 0; j < q; ++j) {
        const size_t right = cyclic_add(j, q == 1 ? 0 : 1, q), down = cyclic_add(i, q == 1 ? 0 : 1, q), cell = i * q + j;
        if (record) {
          next_owner_a[cell] = owner_a[i * q + right];
          next_owner_b[cell] = owner_b[down * q + j];
        }
        for (size_t r = 0; r < b; ++r)
          for (size_t c = 0; c < b; ++c) {
            const size_t destination = (i * b + r) * n + j * b + c;
            next_a[destination] = a[(i * b + r) * n + right * b + c];
            ++out->work.shift_copies;
            next_b[destination] = v[(down * b + r) * n + j * b + c];
            ++out->work.shift_copies;
          }
      }
    double* t = a;
    a = next_a;
    next_a = t;
    t = v;
    v = next_b;
    next_b = t;
    if (record) {
      size_t* u = owner_a;
      owner_a = next_owner_a;
      next_owner_a = u;
      u = owner_b;
      owner_b = next_owner_b;
      next_owner_b = u;
    }
  }
  if (record) {
    out->final_a_sources = owner_a;
    out->final_b_sources = owner_b;
    owner_a = owner_b = NULL;
  }
  goto done;
oom:
  status = no_memory();
  datamunge_algorithms_CannonTrace_free(out);
done:
  datamunge_free(a);
  datamunge_free(v);
  datamunge_free(next_a);
  datamunge_free(next_b);
  datamunge_free(owner_a);
  datamunge_free(owner_b);
  datamunge_free(next_owner_a);
  datamunge_free(next_owner_b);
  return status;
}

datamunge_status datamunge_algorithms_cannon_block_matmul(const double* A, size_t a_count, const double* B, size_t b_count,
                                                          int n, int mesh_dimension, size_t max_block_updates, double** out) {
  datamunge_algorithms_CannonTrace trace;
  *out = NULL;
  DATAMUNGE_TRY(run(A, a_count, B, b_count, n, mesh_dimension, max_block_updates, false, &trace));
  *out = trace.output;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_cannon_matmul_trace(const double* A, size_t a_count, const double* B, size_t b_count,
                                                          int n, int mesh_dimension, size_t max_block_updates,
                                                          datamunge_algorithms_CannonTrace* out) {
  return run(A, a_count, B, b_count, n, mesh_dimension, max_block_updates, true, out);
}
