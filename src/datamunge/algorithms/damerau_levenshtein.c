/** @file damerau_levenshtein.c
 *  @brief Checked Lowrance-Wagner recurrence, OSA comparison and executable byte scripts (see damerau_levenshtein.h). */
#include <datamunge/algorithms/damerau_levenshtein.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

/** @brief Checked size sum. */
static datamunge_status dl_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Damerau: size sum overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

/** @brief Checked size product. */
static datamunge_status dl_mul(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Damerau: cell product overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

/** @brief min(a+b, bound) without overflow. */
static size_t dl_capped(size_t a, size_t b, size_t bound) { return a >= bound || b >= bound - a ? bound : a + b; }

/** @brief Increments a work counter. */
static datamunge_status dl_tick(size_t* count) {
  if (*count == SIZE_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "Damerau: work overflow");
  ++*count;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_damerau_shape(size_t n, size_t m, datamunge_algorithms_DamerauShape* out) {
  datamunge_algorithms_DamerauShape p;
  DATAMUNGE_TRY(dl_add(n, 2, &p.rows));
  DATAMUNGE_TRY(dl_add(m, 2, &p.columns));
  DATAMUNGE_TRY(dl_mul(p.rows, p.columns, &p.cells));
  DATAMUNGE_TRY(dl_mul(n, m, &p.interior_cells));
  DATAMUNGE_TRY(dl_add(n, m, &p.bound));
  *out = p;
  return DATAMUNGE_OK;
}

/** @brief The full-table recurrence into @p h; @p cells and @p work capture when non-NULL. */
static datamunge_status dl_run(datamunge_text a, datamunge_text b, const datamunge_algorithms_DamerauShape* p, size_t* h,
                               datamunge_algorithms_DamerauCell* cells, datamunge_algorithms_DamerauWork* work,
                               size_t* distance) {
  const size_t n = a.size, m = b.size, cols = p->columns, inf = p->bound;
  memset(h, 0, p->cells * sizeof(size_t));
  h[0] = inf;
  for (size_t i = 0; i <= n; ++i) {
    h[(i + 1) * cols] = inf;
    h[(i + 1) * cols + 1] = i;
  }
  for (size_t j = 0; j <= m; ++j) {
    h[j + 1] = inf;
    h[cols + j + 1] = j;
  }
  size_t last[256] = {0};
  size_t k = 0;
  for (size_t i = 1; i <= n; ++i) {
    size_t column = 0;
    for (size_t j = 1; j <= m; ++j) {
      datamunge_algorithms_DamerauCell c;
      c.source_prefix = i;
      c.target_prefix = j;
      c.last_source = last[(unsigned char)b.data[j - 1]];
      c.last_target = column;
      const int equal = a.data[i - 1] == b.data[j - 1];
      if (equal) column = j;
      c.diagonal = dl_capped(h[i * cols + j], equal ? 0 : 1, inf);
      c.insertion = dl_capped(h[(i + 1) * cols + j], 1, inf);
      c.deletion = dl_capped(h[i * cols + j + 1], 1, inf);
      c.transposition = inf;
      if (c.last_source && c.last_target) {
        c.transposition = dl_capped(h[c.last_source * cols + c.last_target], i - c.last_source - 1, inf);
        c.transposition = dl_capped(c.transposition, 1, inf);
        c.transposition = dl_capped(c.transposition, j - c.last_target - 1, inf);
        if (work) DATAMUNGE_TRY(dl_tick(&work->eligible_transpositions));
      }
      c.value = c.diagonal;
      c.choice = equal ? DATAMUNGE_ALGORITHMS_DAMERAU_MATCH : DATAMUNGE_ALGORITHMS_DAMERAU_SUBSTITUTE;
      if (c.insertion < c.value) {
        c.value = c.insertion;
        c.choice = DATAMUNGE_ALGORITHMS_DAMERAU_INSERT;
      }
      if (c.deletion < c.value) {
        c.value = c.deletion;
        c.choice = DATAMUNGE_ALGORITHMS_DAMERAU_ERASE;
      }
      if (c.transposition < c.value) {
        c.value = c.transposition;
        c.choice = DATAMUNGE_ALGORITHMS_DAMERAU_TRANSPOSE;
      }
      h[(i + 1) * cols + j + 1] = c.value;
      if (work) {
        DATAMUNGE_TRY(dl_tick(&work->cells_evaluated));
        DATAMUNGE_TRY(dl_tick(&work->byte_comparisons));
        if (equal) DATAMUNGE_TRY(dl_tick(&work->byte_matches));
        if (c.choice == DATAMUNGE_ALGORITHMS_DAMERAU_TRANSPOSE) DATAMUNGE_TRY(dl_tick(&work->selected_transpositions));
      }
      if (cells) cells[k++] = c;
    }
    last[(unsigned char)a.data[i - 1]] = i;
    if (work) DATAMUNGE_TRY(dl_tick(&work->last_row_updates));
  }
  *distance = h[(n + 1) * cols + m + 1];
  return DATAMUNGE_OK;
}

/** @brief Allocates @p n elements of @p size bytes (std::vector limits; at least one byte). */
static datamunge_status dl_alloc(size_t n, size_t size, void** out) {
  *out = NULL;
  if (n > (size_t)PTRDIFF_MAX / size)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cannot create std::vector larger than max_size()");
  *out = datamunge_alloc(n ? n * size : 1);
  return *out ? DATAMUNGE_OK : DATAMUNGE_NO_MEMORY;
}

datamunge_status datamunge_algorithms_damerau_levenshtein_distance(datamunge_text a, datamunge_text b, size_t* out) {
  datamunge_algorithms_DamerauShape p;
  DATAMUNGE_TRY(datamunge_algorithms_damerau_shape(a.size, b.size, &p));
  void* h = NULL;
  DATAMUNGE_TRY(dl_alloc(p.cells, sizeof(size_t), &h));
  datamunge_status s = dl_run(a, b, &p, h, NULL, NULL, out);
  datamunge_free(h);
  return s;
}

datamunge_status datamunge_algorithms_damerau_levenshtein_trace(datamunge_text a, datamunge_text b, size_t max_cells,
                                                                datamunge_algorithms_DamerauTrace* out) {
  memset(out, 0, sizeof *out);
  datamunge_algorithms_DamerauShape p;
  DATAMUNGE_TRY(datamunge_algorithms_damerau_shape(a.size, b.size, &p));
  if (max_cells && p.cells > max_cells) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Damerau: complete cell cap exceeded");
  char* src = datamunge_alloc(a.size ? a.size : 1);
  char* dst = datamunge_alloc(b.size ? b.size : 1);
  out->source = src;
  out->target = dst;
  if (!src || !dst) {
    datamunge_algorithms_DamerauTrace_free(out);
    return DATAMUNGE_NO_MEMORY;
  }
  if (a.size) memcpy(src, a.data, a.size);
  if (b.size) memcpy(dst, b.data, b.size);
  out->source_size = a.size;
  out->target_size = b.size;
  out->shape = p;
  void* table = NULL;
  void* cells = NULL;
  datamunge_status s = dl_alloc(p.cells, sizeof(size_t), &table);
  out->table = table;
  if (s == DATAMUNGE_OK) s = dl_alloc(p.interior_cells, sizeof(datamunge_algorithms_DamerauCell), &cells);
  out->cells = cells;
  if (s == DATAMUNGE_OK) {
    out->table_size = p.cells;
    out->cell_count = p.interior_cells;
    s = dl_run(a, b, &p, table, cells, &out->work, &out->distance);
  }
  if (s != DATAMUNGE_OK) datamunge_algorithms_DamerauTrace_free(out);
  return s;
}

void datamunge_algorithms_DamerauTrace_free(datamunge_algorithms_DamerauTrace* t) {
  if (!t) return;
  datamunge_free((void*)t->source);
  datamunge_free((void*)t->target);
  datamunge_free((void*)t->table);
  datamunge_free((void*)t->cells);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_damerau_prefix_distance(const datamunge_algorithms_DamerauTrace* t, size_t i,
                                                              size_t j, size_t* out) {
  if (i > t->source_size || j > t->target_size)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Damerau: prefix outside input");
  datamunge_algorithms_DamerauShape p;
  DATAMUNGE_TRY(datamunge_algorithms_damerau_shape(t->source_size, t->target_size, &p));
  if (t->table_size != p.cells) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Damerau: malformed table size");
  *out = t->table[(i + 1) * p.columns + j + 1];
  return DATAMUNGE_OK;
}

/** @brief One traceback block. */
typedef struct dl_block {
  size_t source_begin, target_begin, source_length, target_length;
  datamunge_algorithms_DamerauMove move;
} dl_block;

/** @brief Invalid-argument error with @p message. */
static datamunge_status dl_invalid(const char* message) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", message);
}

/** @brief Validated traceback into @p blocks (reverse order); returns the block count in @p count. */
static datamunge_status dl_traceback(const datamunge_algorithms_DamerauTrace* t, const datamunge_algorithms_DamerauShape* p,
                                     dl_block* blocks, size_t* count) {
  const size_t m = t->target_size;
  size_t i = t->source_size, j = m, cost = 0, nb = 0;
  while (i || j) {
    const size_t current = t->table[(i + 1) * p->columns + j + 1];
    size_t pi = i, pj = j, step = 0;
    datamunge_algorithms_DamerauMove move;
    if (!i) {
      move = DATAMUNGE_ALGORITHMS_DAMERAU_INSERT;
      --pj;
      step = 1;
      if (current != j) return dl_invalid("Damerau: malformed insertion border");
    } else if (!j) {
      move = DATAMUNGE_ALGORITHMS_DAMERAU_ERASE;
      --pi;
      step = 1;
      if (current != i) return dl_invalid("Damerau: malformed deletion border");
    } else {
      const datamunge_algorithms_DamerauCell* c = &t->cells[(i - 1) * m + j - 1];
      const size_t longer = i < j ? j : i;
      if (c->source_prefix != i || c->target_prefix != j || c->value != current || current > longer)
        return dl_invalid("Damerau: malformed visited cell");
      move = c->choice;
      switch (move) {
        case DATAMUNGE_ALGORITHMS_DAMERAU_MATCH:
        case DATAMUNGE_ALGORITHMS_DAMERAU_SUBSTITUTE:
          if ((t->source[i - 1] == t->target[j - 1]) != (move == DATAMUNGE_ALGORITHMS_DAMERAU_MATCH))
            return dl_invalid("Damerau: invalid diagonal witness");
          --pi;
          --pj;
          step = move == DATAMUNGE_ALGORITHMS_DAMERAU_MATCH ? 0 : 1;
          break;
        case DATAMUNGE_ALGORITHMS_DAMERAU_INSERT:
          --pj;
          step = 1;
          break;
        case DATAMUNGE_ALGORITHMS_DAMERAU_ERASE:
          --pi;
          step = 1;
          break;
        case DATAMUNGE_ALGORITHMS_DAMERAU_TRANSPOSE:
          if (!c->last_source || !c->last_target || c->last_source >= i || c->last_target >= j ||
              t->source[c->last_source - 1] != t->target[j - 1] || t->source[i - 1] != t->target[c->last_target - 1])
            return dl_invalid("Damerau: invalid crossed-byte witness");
          pi = c->last_source - 1;
          pj = c->last_target - 1;
          DATAMUNGE_TRY(dl_add(i - c->last_source - 1, j - c->last_target - 1, &step));
          DATAMUNGE_TRY(dl_add(step, 1, &step));
          break;
        default:
          return dl_invalid("Damerau: invalid witness move");
      }
    }
    const size_t previous = t->table[(pi + 1) * p->columns + pj + 1];
    if (previous > p->bound || step > p->bound - previous || previous + step != current)
      return dl_invalid("Damerau: inconsistent witness recurrence");
    DATAMUNGE_TRY(dl_add(cost, step, &cost));
    const dl_block block = {pi, pj, i - pi, j - pj, move};
    blocks[nb++] = block;
    i = pi;
    j = pj;
  }
  if (cost != t->distance) return dl_invalid("Damerau: inconsistent total script cost");
  *count = nb;
  return DATAMUNGE_OK;
}

/** @brief Appends one edit with its texts copied into the pool. */
static void dl_emit(datamunge_algorithms_ByteEditScript* s, size_t* used, datamunge_algorithms_DamerauMove kind,
                    size_t position, const char* before, size_t before_size, const char* after, size_t after_size) {
  datamunge_algorithms_ByteEdit* e = &s->edits[s->count++];
  e->kind = kind;
  e->position = position;
  char* b = s->bytes + *used;
  if (before_size) memcpy(b, before, before_size);
  *used += before_size;
  char* a = s->bytes + *used;
  if (after_size) memcpy(a, after, after_size);
  *used += after_size;
  e->before = datamunge_text_n(b, before_size);
  e->after = datamunge_text_n(a, after_size);
}

datamunge_status datamunge_algorithms_damerau_edit_script(const datamunge_algorithms_DamerauTrace* t, size_t max_edits,
                                                          datamunge_algorithms_ByteEditScript* out) {
  memset(out, 0, sizeof *out);
  const size_t n = t->source_size, m = t->target_size;
  datamunge_algorithms_DamerauShape p;
  DATAMUNGE_TRY(datamunge_algorithms_damerau_shape(n, m, &p));
  const size_t longer = n < m ? m : n;
  if (t->table_size != p.cells || t->cell_count != p.interior_cells || t->distance > longer || t->table[p.columns + 1] != 0 ||
      t->table[(n + 1) * p.columns + m + 1] != t->distance)
    return dl_invalid("Damerau: malformed trace shape/distance");
  if (max_edits && t->distance > max_edits) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Damerau: complete edit cap exceeded");
  const size_t cost = t->distance;
  dl_block* blocks = datamunge_alloc((n + m + 1) * sizeof *blocks);
  out->edits = datamunge_alloc((cost ? cost : 1) * sizeof *out->edits);
  out->bytes = datamunge_alloc(cost ? 4 * cost : 1);
  datamunge_status s = DATAMUNGE_NO_MEMORY;
  size_t nb = 0;
  if (blocks && out->edits && out->bytes) s = dl_traceback(t, &p, blocks, &nb);
  if (s == DATAMUNGE_OK) {
    size_t used = 0;
    for (size_t r = nb; r-- > 0;) {
      const dl_block* block = &blocks[r];
      const size_t pos = block->target_begin;
      switch (block->move) {
        case DATAMUNGE_ALGORITHMS_DAMERAU_MATCH: break;
        case DATAMUNGE_ALGORITHMS_DAMERAU_SUBSTITUTE:
          dl_emit(out, &used, block->move, pos, t->source + block->source_begin, 1, t->target + pos, 1);
          break;
        case DATAMUNGE_ALGORITHMS_DAMERAU_INSERT:
          dl_emit(out, &used, block->move, pos, NULL, 0, t->target + pos, 1);
          break;
        case DATAMUNGE_ALGORITHMS_DAMERAU_ERASE:
          dl_emit(out, &used, block->move, pos, t->source + block->source_begin, 1, NULL, 0);
          break;
        case DATAMUNGE_ALGORITHMS_DAMERAU_TRANSPOSE: {
          for (size_t k = 1; k + 1 < block->source_length; ++k)
            dl_emit(out, &used, DATAMUNGE_ALGORITHMS_DAMERAU_ERASE, pos + 1, t->source + block->source_begin + k, 1, NULL, 0);
          const char before[2] = {t->source[block->source_begin], t->source[block->source_begin + block->source_length - 1]};
          const char after[2] = {before[1], before[0]};
          dl_emit(out, &used, DATAMUNGE_ALGORITHMS_DAMERAU_TRANSPOSE, pos, before, 2, after, 2);
          for (size_t k = 1; k + 1 < block->target_length; ++k)
            dl_emit(out, &used, DATAMUNGE_ALGORITHMS_DAMERAU_INSERT, pos + k, NULL, 0, t->target + pos + k, 1);
          break;
        }
      }
    }
  }
  datamunge_free(blocks);
  if (s != DATAMUNGE_OK) datamunge_algorithms_ByteEditScript_free(out);
  return s;
}

void datamunge_algorithms_ByteEditScript_free(datamunge_algorithms_ByteEditScript* script) {
  if (!script) return;
  datamunge_free(script->edits);
  datamunge_free(script->bytes);
  memset(script, 0, sizeof *script);
}

/** @brief Whether two texts hold the same bytes. */
static int dl_same(datamunge_text a, datamunge_text b) {
  return a.size == b.size && (a.size == 0 || memcmp(a.data, b.data, a.size) == 0);
}

datamunge_status datamunge_algorithms_apply_byte_edits(datamunge_text source, const datamunge_algorithms_ByteEdit* edits,
                                                       size_t count, char** out, size_t* out_size) {
  *out = NULL;
  *out_size = 0;
  size_t capacity = source.size + 1;
  for (size_t k = 0; k < count; ++k) capacity += edits[k].after.size; /* growth bound (sizes are checked below) */
  char* s = datamunge_alloc(capacity ? capacity : 1);
  if (!s) return DATAMUNGE_NO_MEMORY;
  if (source.size) memcpy(s, source.data, source.size);
  size_t size = source.size;
  for (size_t k = 0; k < count; ++k) {
    const datamunge_algorithms_ByteEdit* e = &edits[k];
    int valid = 0;
    switch (e->kind) {
      case DATAMUNGE_ALGORITHMS_DAMERAU_MATCH: valid = e->before.size == 1 && dl_same(e->after, e->before); break;
      case DATAMUNGE_ALGORITHMS_DAMERAU_SUBSTITUTE:
        valid = e->before.size == 1 && e->after.size == 1 && !dl_same(e->before, e->after);
        break;
      case DATAMUNGE_ALGORITHMS_DAMERAU_INSERT: valid = e->before.size == 0 && e->after.size == 1; break;
      case DATAMUNGE_ALGORITHMS_DAMERAU_ERASE: valid = e->before.size == 1 && e->after.size == 0; break;
      case DATAMUNGE_ALGORITHMS_DAMERAU_TRANSPOSE:
        valid = e->before.size == 2 && e->after.size == 2 && e->before.data[0] == e->after.data[1] &&
                e->before.data[1] == e->after.data[0];
        break;
    }
    datamunge_status st = DATAMUNGE_OK;
    if (!valid) st = dl_invalid("ByteEdit: invalid kind/payload");
    else if (e->position > size || e->before.size > size - e->position)
      st = datamunge_error(DATAMUNGE_OUT_OF_RANGE, "ByteEdit: current position/span outside string");
    else if (e->before.size && memcmp(s + e->position, e->before.data, e->before.size) != 0)
      st = dl_invalid("ByteEdit: expected bytes differ");
    if (st != DATAMUNGE_OK) {
      datamunge_free(s);
      return st;
    }
    const size_t tail = size - e->position - e->before.size;
    memmove(s + e->position + e->after.size, s + e->position + e->before.size, tail);
    if (e->after.size) memcpy(s + e->position, e->after.data, e->after.size);
    size = size - e->before.size + e->after.size;
  }
  s[size] = '\0';
  *out = s;
  *out_size = size;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_optimal_string_alignment_distance(datamunge_text a, datamunge_text b, size_t* out) {
  const datamunge_text s = a.size <= b.size ? a : b;
  const datamunge_text t = a.size <= b.size ? b : a;
  size_t columns = 0, bound = 0;
  DATAMUNGE_TRY(dl_add(s.size, 1, &columns));
  DATAMUNGE_TRY(dl_add(a.size, b.size, &bound));
  void* mem = NULL;
  if (columns > SIZE_MAX / 3) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cannot create std::vector larger than max_size()");
  DATAMUNGE_TRY(dl_alloc(3 * columns, sizeof(size_t), &mem));
  size_t* prev2 = mem;
  size_t* prev = prev2 + columns;
  size_t* curr = prev + columns;
  for (size_t j = 0; j < columns; ++j) {
    prev2[j] = 0;
    curr[j] = 0;
    prev[j] = j;
  }
  for (size_t i = 1; i <= t.size; ++i) {
    curr[0] = i;
    for (size_t j = 1; j < columns; ++j) {
      size_t v = dl_capped(prev[j - 1], s.data[j - 1] == t.data[i - 1] ? 0 : 1, bound);
      const size_t ins = dl_capped(prev[j], 1, bound), del = dl_capped(curr[j - 1], 1, bound);
      if (ins < v) v = ins;
      if (del < v) v = del;
      curr[j] = v;
      if (i > 1 && j > 1 && t.data[i - 1] == s.data[j - 2] && t.data[i - 2] == s.data[j - 1]) {
        const size_t tr = dl_capped(prev2[j - 2], 1, bound);
        if (tr < curr[j]) curr[j] = tr;
      }
    }
    size_t* tmp = prev2;
    prev2 = prev;
    prev = curr;
    curr = tmp;
  }
  *out = prev[s.size];
  datamunge_free(mem);
  return DATAMUNGE_OK;
}
