/** @file burrows_wheeler.c
 *  @brief Cyclic BWT by merge-sorted rotation starts, and stable LF inversion (see burrows_wheeler.h). */
#include <datamunge/algorithms/burrows_wheeler.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_BWTForwardTrace fwd_trace;

/** @brief Rotation comparator state. */
typedef struct bwt_cmp {
  const unsigned char* text;
  size_t n;
  fwd_trace* t; /* NULL: no counting */
  size_t budget;
} bwt_cmp;

/** @brief Checked increment. */
static datamunge_status bwt_inc(size_t* c) {
  if (*c == SIZE_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "BWT trace counter overflow");
  ++*c;
  return DATAMUNGE_OK;
}

/** @brief Whether rotation a precedes rotation b. */
static datamunge_status bwt_less(bwt_cmp* c, size_t a, size_t b, int* out) {
  fwd_trace* t = c->t;
  if (t) DATAMUNGE_TRY(bwt_inc(&t->rotation_comparisons));
  size_t left = a, right = b;
  for (size_t k = 0; k < c->n; ++k) {
    if (t) {
      if (c->budget && t->byte_comparisons >= c->budget)
        return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "BWT byte-comparison budget exceeded");
      DATAMUNGE_TRY(bwt_inc(&t->byte_comparisons));
    }
    const unsigned char ca = c->text[left], cb = c->text[right];
    if (ca != cb) {
      *out = ca < cb;
      return DATAMUNGE_OK;
    }
    if (++left == c->n) left = 0;
    if (++right == c->n) right = 0;
  }
  if (t) DATAMUNGE_TRY(bwt_inc(&t->equal_rotation_comparisons));
  *out = a < b;
  return DATAMUNGE_OK;
}

/** @brief Top-down merge sort of a[lo,hi) using scratch tmp. */
static datamunge_status bwt_msort(bwt_cmp* c, size_t* a, size_t* tmp, size_t lo, size_t hi) {
  if (hi - lo < 2) return DATAMUNGE_OK;
  const size_t mid = lo + (hi - lo) / 2;
  DATAMUNGE_TRY(bwt_msort(c, a, tmp, lo, mid));
  DATAMUNGE_TRY(bwt_msort(c, a, tmp, mid, hi));
  size_t i = lo, j = mid, k = lo;
  while (i < mid && j < hi) {
    int right_first = 0;
    DATAMUNGE_TRY(bwt_less(c, a[j], a[i], &right_first));
    tmp[k++] = right_first ? a[j++] : a[i++];
  }
  while (i < mid) tmp[k++] = a[i++];
  while (j < hi) tmp[k++] = a[j++];
  memcpy(a + lo, tmp + lo, (hi - lo) * sizeof *a);
  return DATAMUNGE_OK;
}

/** @brief Shared forward kernel; @p t may be NULL. */
static datamunge_status bwt_forward(datamunge_text text, size_t budget, fwd_trace* t, datamunge_algorithms_BWTResult* r,
                                    size_t** starts) {
  const size_t n = text.size;
  memset(r, 0, sizeof *r);
  r->transformed = datamunge_alloc(n + 1);
  if (!r->transformed) return DATAMUNGE_NO_MEMORY;
  r->transformed[n] = '\0';
  if (!n) return DATAMUNGE_OK;
  size_t* rot = datamunge_alloc(n * sizeof *rot);
  size_t* tmp = datamunge_alloc(n * sizeof *tmp);
  datamunge_status s = rot && tmp ? DATAMUNGE_OK : DATAMUNGE_NO_MEMORY;
  if (s == DATAMUNGE_OK) {
    for (size_t i = 0; i < n; ++i) rot[i] = i;
    bwt_cmp c = {(const unsigned char*)text.data, n, t, budget};
    s = bwt_msort(&c, rot, tmp, 0, n);
  }
  datamunge_free(tmp);
  if (s != DATAMUNGE_OK) {
    datamunge_free(rot);
    datamunge_algorithms_BWTResult_free(r);
    return s;
  }
  r->size = n;
  for (size_t row = 0; row < n; ++row) {
    const size_t start = rot[row];
    r->transformed[row] = text.data[start ? start - 1 : n - 1];
    if (!start) r->index = row;
  }
  if (starts) *starts = rot;
  else datamunge_free(rot);
  return DATAMUNGE_OK;
}

void datamunge_algorithms_BWTResult_free(datamunge_algorithms_BWTResult* r) {
  if (!r) return;
  datamunge_free(r->transformed);
  memset(r, 0, sizeof *r);
}

datamunge_status datamunge_algorithms_bwt_transform(datamunge_text text, datamunge_algorithms_BWTResult* out) {
  return bwt_forward(text, 0, NULL, out, NULL);
}

void datamunge_algorithms_BWTForwardTrace_free(fwd_trace* t) {
  if (!t) return;
  datamunge_free(t->input);
  datamunge_algorithms_BWTResult_free(&t->result);
  datamunge_free(t->rotation_starts);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_bwt_transform_trace(datamunge_text text, datamunge_algorithms_BWTForwardOptions options,
                                                          fwd_trace* out) {
  memset(out, 0, sizeof *out);
  out->input = datamunge_alloc(text.size + 1);
  if (!out->input) return DATAMUNGE_NO_MEMORY;
  if (text.size) memcpy(out->input, text.data, text.size);
  out->input[text.size] = '\0';
  out->input_size = text.size;
  const datamunge_status s = bwt_forward(text, options.max_byte_comparisons, out, &out->result, &out->rotation_starts);
  if (s != DATAMUNGE_OK) datamunge_algorithms_BWTForwardTrace_free(out);
  return s;
}

/** @brief Shared LF builder. */
static datamunge_status bwt_map(datamunge_text last, int record, datamunge_algorithms_BWTLFMapping* m) {
  const size_t n = last.size;
  const unsigned char* L = (const unsigned char*)last.data;
  memset(m, 0, sizeof *m);
  for (size_t i = 0; i < n; ++i) ++m->counts[L[i]];
  for (size_t c = 1; c < 256; ++c) m->starts[c] = m->starts[c - 1] + m->counts[c - 1];
  m->lf = datamunge_alloc((n ? n : 1) * sizeof(size_t));
  if (record) {
    m->first_column = datamunge_alloc(n + 1);
    m->occurrence_rank = datamunge_alloc((n ? n : 1) * sizeof(size_t));
  }
  if (!m->lf || (record && (!m->first_column || !m->occurrence_rank))) {
    datamunge_algorithms_BWTLFMapping_free(m);
    return DATAMUNGE_NO_MEMORY;
  }
  size_t occurrence[256];
  memset(occurrence, 0, sizeof occurrence);
  for (size_t i = 0; i < n; ++i) {
    const unsigned char c = L[i];
    m->lf[i] = m->starts[c] + occurrence[c];
    if (record) {
      m->occurrence_rank[i] = occurrence[c];
      m->first_column[m->lf[i]] = last.data[i];
    }
    ++occurrence[c];
  }
  if (record) m->first_column[n] = '\0';
  m->size = n;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_BWTLFMapping_free(datamunge_algorithms_BWTLFMapping* m) {
  if (!m) return;
  datamunge_free(m->first_column);
  datamunge_free(m->occurrence_rank);
  datamunge_free(m->lf);
  memset(m, 0, sizeof *m);
}

datamunge_status datamunge_algorithms_bwt_lf_mapping(datamunge_text last, datamunge_algorithms_BWTLFMapping* out) {
  return bwt_map(last, 1, out);
}

/** @brief Primary-row check. */
static datamunge_status bwt_validate(datamunge_text last, size_t index) {
  if (last.size == 0 ? index != 0 : index >= last.size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BWT primary index is outside the last column");
  return DATAMUNGE_OK;
}

/** @brief LF walk writing out[n-1..0]; records steps when @p steps is not NULL. */
static void bwt_walk(datamunge_text last, size_t index, const size_t* lf, char* out, datamunge_algorithms_BWTInverseStep* steps) {
  const size_t n = last.size;
  size_t row = index;
  for (size_t k = 0; k < n; ++k) {
    const size_t next = lf[row];
    const unsigned char value = (unsigned char)last.data[row];
    out[n - 1 - k] = (char)value;
    if (steps) {
      steps[k].row = row;
      steps[k].next_row = next;
      steps[k].output_index = n - 1 - k;
      steps[k].value = value;
    }
    row = next;
  }
  out[n] = '\0';
}

datamunge_status datamunge_algorithms_bwt_inverse(datamunge_text last, size_t index, char** out, size_t* out_size) {
  *out = NULL;
  *out_size = 0;
  DATAMUNGE_TRY(bwt_validate(last, index));
  datamunge_algorithms_BWTLFMapping m;
  DATAMUNGE_TRY(bwt_map(last, 0, &m));
  char* o = datamunge_alloc(last.size + 1);
  if (!o) {
    datamunge_algorithms_BWTLFMapping_free(&m);
    return DATAMUNGE_NO_MEMORY;
  }
  bwt_walk(last, index, m.lf, o, NULL);
  datamunge_algorithms_BWTLFMapping_free(&m);
  *out = o;
  *out_size = last.size;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_BWTInverseTrace_free(datamunge_algorithms_BWTInverseTrace* t) {
  if (!t) return;
  datamunge_algorithms_BWTResult_free(&t->input);
  datamunge_algorithms_BWTLFMapping_free(&t->mapping);
  datamunge_free(t->output);
  datamunge_free(t->steps);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_bwt_inverse_trace(datamunge_text last, size_t index,
                                                        datamunge_algorithms_BWTInverseTrace* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(bwt_validate(last, index));
  const size_t n = last.size;
  out->input.transformed = datamunge_alloc(n + 1);
  if (!out->input.transformed) return DATAMUNGE_NO_MEMORY;
  if (n) memcpy(out->input.transformed, last.data, n);
  out->input.transformed[n] = '\0';
  out->input.size = n;
  out->input.index = index;
  datamunge_status s = bwt_map(last, 1, &out->mapping);
  if (s == DATAMUNGE_OK) {
    out->output = datamunge_alloc(n + 1);
    out->steps = datamunge_alloc((n ? n : 1) * sizeof *out->steps);
    s = out->output && out->steps ? DATAMUNGE_OK : DATAMUNGE_NO_MEMORY;
  }
  if (s != DATAMUNGE_OK) {
    datamunge_algorithms_BWTInverseTrace_free(out);
    return s;
  }
  bwt_walk(last, index, out->mapping.lf, out->output, out->steps);
  out->output_size = n;
  out->step_count = n;
  return DATAMUNGE_OK;
}
