/** @file formula.c
 *  @brief R-style model formulas: parsing, term expansion, factor coding and model matrices
 *         (C port of formula.cpp). */
#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/stats/formula.h>

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ---- Arena: every library-built result owns one; released all at once. ---- */

typedef struct fm_block {
  struct fm_block* next;
  size_t size;
  size_t used;
} fm_block;

typedef struct fm_arena {
  fm_block* head;
} fm_arena;

#define FM_ALIGN 16u
#define FM_HEADER ((sizeof(fm_block) + FM_ALIGN - 1) / FM_ALIGN * FM_ALIGN)
#define FM_BLOCK_SIZE 8192u

static datamunge_status fm_nomem(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "Formula: out of memory"); }

static fm_arena* fm_arena_new(void) {
  fm_arena* a = (fm_arena*)datamunge_alloc(sizeof *a);
  if (a) a->head = NULL;
  return a;
}

static void fm_arena_free(fm_arena* a) {
  if (!a) return;
  fm_block* b = a->head;
  while (b) {
    fm_block* next = b->next;
    datamunge_free(b);
    b = next;
  }
  datamunge_free(a);
}

static void* fm_alloc(fm_arena* a, size_t n) {
  if (n > SIZE_MAX - FM_HEADER - FM_ALIGN) return NULL;
  n = n == 0 ? FM_ALIGN : (n + FM_ALIGN - 1) / FM_ALIGN * FM_ALIGN;
  if (!a->head || a->head->size - a->head->used < n) {
    const size_t size = n > FM_BLOCK_SIZE ? n : FM_BLOCK_SIZE;
    fm_block* b = (fm_block*)datamunge_alloc(FM_HEADER + size);
    if (!b) return NULL;
    b->size = size;
    b->used = 0;
    if (a->head && n > FM_BLOCK_SIZE) {
      /* Keep the current block open for small allocations. */
      b->next = a->head->next;
      a->head->next = b;
      b->used = n;
      return (char*)b + FM_HEADER;
    }
    b->next = a->head;
    a->head = b;
  }
  void* p = (char*)a->head + FM_HEADER + a->head->used;
  a->head->used += n;
  return p;
}

/* Grows *data (of *cap elements) to hold one more; old buffers stay in the arena. */
static datamunge_status fm_reserve(fm_arena* a, void** data, size_t size, size_t* cap, size_t elem) {
  if (size < *cap) return DATAMUNGE_OK;
  const size_t new_cap = *cap ? *cap * 2 : 8;
  if (new_cap < *cap || new_cap > SIZE_MAX / elem) return fm_nomem();
  void* p = fm_alloc(a, new_cap * elem);
  if (!p) return fm_nomem();
  if (size) memcpy(p, *data, size * elem);
  *data = p;
  *cap = new_cap;
  return DATAMUNGE_OK;
}

/* ---- Text helpers ---- */

typedef struct fm_texts {
  datamunge_text* data;
  size_t size;
  size_t cap;
} fm_texts;

static datamunge_status fm_texts_push(fm_arena* a, fm_texts* v, datamunge_text t) {
  DATAMUNGE_TRY(fm_reserve(a, (void**)&v->data, v->size, &v->cap, sizeof *v->data));
  v->data[v->size++] = t;
  return DATAMUNGE_OK;
}

static datamunge_text fm_sub(datamunge_text s, size_t begin, size_t end) {
  datamunge_text t;
  t.data = s.data ? s.data + begin : s.data;
  t.size = end - begin;
  return t;
}

static datamunge_text fm_trim(datamunge_text s) {
  size_t begin = 0;
  size_t end = s.size;
  while (begin < end && isspace((unsigned char)s.data[begin])) ++begin;
  while (end > begin && isspace((unsigned char)s.data[end - 1])) --end;
  return fm_sub(s, begin, end);
}

static int fm_eq(datamunge_text a, datamunge_text b) {
  return a.size == b.size && (a.size == 0 || memcmp(a.data, b.data, a.size) == 0);
}

static int fm_eq_c(datamunge_text a, const char* s) { return fm_eq(a, datamunge_text_of(s)); }

/* Bytewise order of std::string's operator<. */
static int fm_cmp(datamunge_text a, datamunge_text b) {
  const size_t n = a.size < b.size ? a.size : b.size;
  const int c = n ? memcmp(a.data, b.data, n) : 0;
  if (c != 0) return c;
  return a.size < b.size ? -1 : (a.size > b.size ? 1 : 0);
}

static int fm_contains(const datamunge_text* v, size_t n, datamunge_text t) {
  for (size_t i = 0; i < n; ++i)
    if (fm_eq(v[i], t)) return 1;
  return 0;
}

/* Concatenates @p n parts into a NUL-terminated arena string. */
static datamunge_status fm_concat(fm_arena* a, const datamunge_text* parts, size_t n, datamunge_text* out) {
  size_t total = 0;
  for (size_t i = 0; i < n; ++i) {
    if (parts[i].size > SIZE_MAX - 1 - total) return fm_nomem();
    total += parts[i].size;
  }
  char* p = (char*)fm_alloc(a, total + 1);
  if (!p) return fm_nomem();
  size_t k = 0;
  for (size_t i = 0; i < n; ++i) {
    if (parts[i].size) memcpy(p + k, parts[i].data, parts[i].size);
    k += parts[i].size;
  }
  p[k] = '\0';
  out->data = p;
  out->size = total;
  return DATAMUNGE_OK;
}

static datamunge_status fm_dup(fm_arena* a, datamunge_text t, datamunge_text* out) { return fm_concat(a, &t, 1, out); }

static datamunge_text fm_size_text(size_t v, char* buffer, size_t cap) {
  char tmp[32];
  size_t n = 0;
  do {
    tmp[n++] = (char)('0' + (int)(v % 10));
    v /= 10;
  } while (v);
  size_t k = 0;
  while (n && k + 1 < cap) buffer[k++] = tmp[--n];
  buffer[k] = '\0';
  return datamunge_text_n(buffer, k);
}

static datamunge_text fm_int_text(int v, char* buffer, size_t cap) {
  if (v >= 0) return fm_size_text((size_t)v, buffer, cap);
  buffer[0] = '-';
  const datamunge_text t = fm_size_text((size_t)(-(long long)v), buffer + 1, cap - 1);
  return datamunge_text_n(buffer, t.size + 1);
}

#define FM_ARG(t) (int)(t).size, (t).data ? (t).data : ""

/* ---- Splitting ---- */

/* Splits on top-level @p delim ('(' / ')' are depth markers); every part is trimmed. */
static datamunge_status fm_split_top_level(fm_arena* a, datamunge_text s, char delim, fm_texts* out) {
  int depth = 0;
  size_t start = 0;
  out->data = NULL;
  out->size = out->cap = 0;
  for (size_t i = 0; i < s.size; ++i) {
    const char c = s.data[i];
    if (c == '(') ++depth;
    else if (c == ')') --depth;
    if (depth == 0 && c == delim) {
      DATAMUNGE_TRY(fm_texts_push(a, out, fm_trim(fm_sub(s, start, i))));
      start = i + 1;
    }
  }
  return fm_texts_push(a, out, fm_trim(fm_sub(s, start, s.size)));
}

typedef struct fm_signed_terms {
  datamunge_text* terms;
  char* signs;
  size_t size;
  size_t cap;
  size_t sign_cap;
} fm_signed_terms;

/* Splits a right-hand side on top-level '+' / '-', keeping each term's preceding sign. */
static datamunge_status fm_split_signed_terms(fm_arena* a, datamunge_text s, fm_signed_terms* out) {
  int depth = 0;
  size_t start = 0;
  char pending_sign = '+';
  memset(out, 0, sizeof *out);
  for (size_t i = 0; i <= s.size; ++i) {
    const int at_end = i == s.size;
    const char c = at_end ? '\0' : s.data[i];
    if (!at_end && c == '(') ++depth;
    else if (!at_end && c == ')') --depth;
    const int is_split = !at_end && depth == 0 && (c == '+' || c == '-');
    if (is_split || at_end) {
      const datamunge_text term = fm_trim(fm_sub(s, start, i));
      if (term.size != 0) {
        DATAMUNGE_TRY(fm_reserve(a, (void**)&out->terms, out->size, &out->cap, sizeof *out->terms));
        DATAMUNGE_TRY(fm_reserve(a, (void**)&out->signs, out->size, &out->sign_cap, sizeof *out->signs));
        out->terms[out->size] = term;
        out->signs[out->size] = pending_sign;
        ++out->size;
      }
      start = i + 1;
      if (is_split) pending_sign = c;
    }
  }
  return DATAMUNGE_OK;
}

static int fm_popcount(unsigned v) {
  int n = 0;
  while (v) {
    v &= v - 1;
    ++n;
  }
  return n;
}

/* a*b*... -> main effects, then pairs, then triples, ... (R's order for crossing). */
static datamunge_status fm_expand_crossing(fm_arena* a, datamunge_text raw, fm_texts* out) {
  fm_texts factors;
  DATAMUNGE_TRY(fm_split_top_level(a, raw, '*', &factors));
  out->data = NULL;
  out->size = out->cap = 0;
  if (factors.size == 1) return fm_texts_push(a, out, factors.data[0]);
  const size_t n = factors.size;
  /* The C++ shifted 1u by n (undefined for n >= 32; x86 uses the count modulo 32). */
  const unsigned limit = 1u << (n & 31u);
  datamunge_text* parts = (datamunge_text*)fm_alloc(a, 2 * n * sizeof *parts);
  if (!parts) return fm_nomem();
  const datamunge_text colon = datamunge_text_of(":");
  const int max_pc = n < 32 ? (int)n : 32;
  for (int pc = 1; pc <= max_pc; ++pc) {
    for (unsigned mask = 1; mask < limit; ++mask) {
      if (fm_popcount(mask) != pc) continue;
      size_t k = 0;
      for (size_t i = 0; i < n; ++i) {
        if (mask & (1u << (i & 31u))) {
          if (k) parts[k++] = colon;
          parts[k++] = factors.data[i];
        }
      }
      datamunge_text term;
      DATAMUNGE_TRY(fm_concat(a, parts, k, &term));
      DATAMUNGE_TRY(fm_texts_push(a, out, term));
    }
  }
  return DATAMUNGE_OK;
}

/* Removes every element equal to @p t (std::erase). */
static void fm_texts_erase(fm_texts* v, datamunge_text t) {
  size_t k = 0;
  for (size_t i = 0; i < v->size; ++i)
    if (!fm_eq(v->data[i], t)) v->data[k++] = v->data[i];
  v->size = k;
}

/* ---- Parsing ---- */

static datamunge_status fm_parse(fm_arena* a, datamunge_text text, datamunge_stats_Formula* out) {
  const char* tilde_ptr = text.size ? (const char*)memchr(text.data, '~', text.size) : NULL;
  if (!tilde_ptr) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Formula: missing '~' in \"%.*s\"", FM_ARG(text));
  const size_t tilde = (size_t)(tilde_ptr - text.data);
  const datamunge_text response = fm_trim(fm_sub(text, 0, tilde));
  if (response.size == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Formula: missing response variable before '~' in \"%.*s\"",
                           FM_ARG(text));
  const datamunge_text rhs = fm_trim(fm_sub(text, tilde + 1, text.size));
  if (rhs.size == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Formula: empty right-hand side in \"%.*s\"", FM_ARG(text));

  fm_signed_terms signed_terms;
  DATAMUNGE_TRY(fm_split_signed_terms(a, rhs, &signed_terms));
  if (signed_terms.size == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Formula: no terms found in \"%.*s\"", FM_ARG(text));

  int has_intercept = 1;
  fm_texts ordered = {NULL, 0, 0};
  fm_texts removed = {NULL, 0, 0};
  for (size_t t = 0; t < signed_terms.size; ++t) {
    const char sign = signed_terms.signs[t];
    const datamunge_text raw = signed_terms.terms[t];
    if (fm_eq_c(raw, "1")) {
      has_intercept = sign != '-';
      continue;
    }
    if (fm_eq_c(raw, "0")) {
      has_intercept = 0;
      continue;
    }
    fm_texts expanded;
    DATAMUNGE_TRY(fm_expand_crossing(a, raw, &expanded));
    for (size_t e = 0; e < expanded.size; ++e) {
      const datamunge_text term = expanded.data[e];
      if (sign == '+') {
        if (!fm_contains(ordered.data, ordered.size, term)) DATAMUNGE_TRY(fm_texts_push(a, &ordered, term));
        fm_texts_erase(&removed, term);
      } else {
        for (size_t i = 0; i < ordered.size; ++i) {
          if (fm_eq(ordered.data[i], term)) {
            memmove(ordered.data + i, ordered.data + i + 1, (ordered.size - i - 1) * sizeof *ordered.data);
            --ordered.size;
            break;
          }
        }
        if (!fm_contains(removed.data, removed.size, term)) DATAMUNGE_TRY(fm_texts_push(a, &removed, term));
      }
    }
  }
  if (ordered.size == 0 && !has_intercept)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Formula: model has no terms and no intercept in \"%.*s\"",
                           FM_ARG(text));

  datamunge_text response_copy;
  DATAMUNGE_TRY(fm_dup(a, response, &response_copy));
  for (size_t i = 0; i < ordered.size; ++i) DATAMUNGE_TRY(fm_dup(a, ordered.data[i], &ordered.data[i]));
  for (size_t i = 0; i < removed.size; ++i) DATAMUNGE_TRY(fm_dup(a, removed.data[i], &removed.data[i]));
  out->text = text;
  out->response_name = response_copy;
  out->intercept_requested = has_intercept;
  out->terms = ordered.data;
  out->term_count = ordered.size;
  out->removed_terms = removed.data;
  out->removed_count = removed.size;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_formula_parse(datamunge_text text, datamunge_stats_Formula* out) {
  memset(out, 0, sizeof *out);
  fm_arena* a = fm_arena_new();
  if (!a) return fm_nomem();
  const datamunge_status s = fm_parse(a, text, out);
  if (s != DATAMUNGE_OK) {
    fm_arena_free(a);
    memset(out, 0, sizeof *out);
    return s;
  }
  out->storage = a;
  return DATAMUNGE_OK;
}

void datamunge_stats_Formula_free(datamunge_stats_Formula* formula) {
  if (!formula) return;
  fm_arena_free((fm_arena*)formula->storage);
  memset(formula, 0, sizeof *formula);
}

/* ---- I(...) expression parser: + - (left), * / (left), ^ (right), unary -, parens ---- */

typedef struct fm_expr_parser {
  fm_arena* arena;
  datamunge_text text;
  size_t pos;
} fm_expr_parser;

static void fm_skip_ws(fm_expr_parser* p) {
  while (p->pos < p->text.size && isspace((unsigned char)p->text.data[p->pos])) ++p->pos;
}

static char fm_peek(fm_expr_parser* p) {
  fm_skip_ws(p);
  return p->pos < p->text.size ? p->text.data[p->pos] : '\0';
}

static datamunge_status fm_make(fm_expr_parser* p, datamunge_stats_ExprOp op, const datamunge_stats_ExprNode* left,
                                const datamunge_stats_ExprNode* right, const datamunge_stats_ExprNode** out) {
  datamunge_stats_ExprNode* node = (datamunge_stats_ExprNode*)fm_alloc(p->arena, sizeof *node);
  if (!node) return fm_nomem();
  node->op = op;
  node->literal = 0.0;
  node->column = datamunge_text_n(NULL, 0);
  node->left = left;
  node->right = right;
  *out = node;
  return DATAMUNGE_OK;
}

static datamunge_status fm_parse_expr(fm_expr_parser* p, const datamunge_stats_ExprNode** out);

static datamunge_status fm_parse_primary(fm_expr_parser* p, const datamunge_stats_ExprNode** out) {
  fm_skip_ws(p);
  if (p->pos >= p->text.size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Formula: unexpected end of I(%.*s) expression",
                           FM_ARG(p->text));
  const char c = p->text.data[p->pos];
  if (c == '(') {
    ++p->pos;
    DATAMUNGE_TRY(fm_parse_expr(p, out));
    fm_skip_ws(p);
    if (p->pos >= p->text.size || p->text.data[p->pos] != ')')
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Formula: missing ')' in I(%.*s) expression",
                             FM_ARG(p->text));
    ++p->pos;
    return DATAMUNGE_OK;
  }
  if (isdigit((unsigned char)c) || c == '.') {
    const size_t start = p->pos;
    while (p->pos < p->text.size && (isdigit((unsigned char)p->text.data[p->pos]) || p->text.data[p->pos] == '.'))
      ++p->pos;
    /* std::stod: strtod on the literal; no conversion is invalid_argument, ERANGE out_of_range. */
    datamunge_text literal;
    DATAMUNGE_TRY(fm_dup(p->arena, fm_sub(p->text, start, p->pos), &literal));
    char* end = NULL;
    const int saved = errno;
    errno = 0;
    const double value = datamunge_text_strtod(literal.data, &end); /* '.' whatever the locale */
    const int range = errno == ERANGE;
    errno = saved;
    if (end == literal.data) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "stod");
    if (range) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "stod");
    datamunge_stats_ExprNode* node = (datamunge_stats_ExprNode*)fm_alloc(p->arena, sizeof *node);
    if (!node) return fm_nomem();
    node->op = DATAMUNGE_STATS_EXPR_LITERAL;
    node->literal = value;
    node->column = datamunge_text_n(NULL, 0);
    node->left = node->right = NULL;
    *out = node;
    return DATAMUNGE_OK;
  }
  if (isalpha((unsigned char)c) || c == '_') {
    const size_t start = p->pos;
    while (p->pos < p->text.size && (isalnum((unsigned char)p->text.data[p->pos]) || p->text.data[p->pos] == '_' ||
                                     p->text.data[p->pos] == '.'))
      ++p->pos;
    datamunge_stats_ExprNode* node = (datamunge_stats_ExprNode*)fm_alloc(p->arena, sizeof *node);
    if (!node) return fm_nomem();
    node->op = DATAMUNGE_STATS_EXPR_COLUMN;
    node->literal = 0.0;
    DATAMUNGE_TRY(fm_dup(p->arena, fm_sub(p->text, start, p->pos), &node->column));
    node->left = node->right = NULL;
    *out = node;
    return DATAMUNGE_OK;
  }
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Formula: unexpected character '%c' in I(%.*s) expression", c,
                         FM_ARG(p->text));
}

static datamunge_status fm_parse_unary(fm_expr_parser* p, const datamunge_stats_ExprNode** out) {
  if (fm_peek(p) == '-') {
    ++p->pos;
    const datamunge_stats_ExprNode* operand = NULL;
    DATAMUNGE_TRY(fm_parse_unary(p, &operand));
    return fm_make(p, DATAMUNGE_STATS_EXPR_NEGATE, operand, NULL, out);
  }
  if (fm_peek(p) == '+') {
    ++p->pos;
    return fm_parse_unary(p, out);
  }
  return fm_parse_primary(p, out);
}

static datamunge_status fm_parse_power(fm_expr_parser* p, const datamunge_stats_ExprNode** out) {
  const datamunge_stats_ExprNode* node = NULL;
  DATAMUNGE_TRY(fm_parse_unary(p, &node));
  if (fm_peek(p) == '^') {
    ++p->pos;
    const datamunge_stats_ExprNode* right = NULL;
    DATAMUNGE_TRY(fm_parse_power(p, &right));
    DATAMUNGE_TRY(fm_make(p, DATAMUNGE_STATS_EXPR_POWER, node, right, &node));
  }
  *out = node;
  return DATAMUNGE_OK;
}

static datamunge_status fm_parse_term(fm_expr_parser* p, const datamunge_stats_ExprNode** out) {
  const datamunge_stats_ExprNode* node = NULL;
  DATAMUNGE_TRY(fm_parse_power(p, &node));
  for (;;) {
    const char c = fm_peek(p);
    if (c != '*' && c != '/') break;
    ++p->pos;
    const datamunge_stats_ExprNode* right = NULL;
    DATAMUNGE_TRY(fm_parse_power(p, &right));
    DATAMUNGE_TRY(fm_make(p, c == '*' ? DATAMUNGE_STATS_EXPR_MULTIPLY : DATAMUNGE_STATS_EXPR_DIVIDE, node, right, &node));
  }
  *out = node;
  return DATAMUNGE_OK;
}

static datamunge_status fm_parse_expr(fm_expr_parser* p, const datamunge_stats_ExprNode** out) {
  const datamunge_stats_ExprNode* node = NULL;
  DATAMUNGE_TRY(fm_parse_term(p, &node));
  for (;;) {
    const char c = fm_peek(p);
    if (c != '+' && c != '-') break;
    ++p->pos;
    const datamunge_stats_ExprNode* right = NULL;
    DATAMUNGE_TRY(fm_parse_term(p, &right));
    DATAMUNGE_TRY(fm_make(p, c == '+' ? DATAMUNGE_STATS_EXPR_ADD : DATAMUNGE_STATS_EXPR_SUBTRACT, node, right, &node));
  }
  *out = node;
  return DATAMUNGE_OK;
}

static datamunge_status fm_expr_parse_into(fm_arena* a, datamunge_text text, const datamunge_stats_ExprNode** out) {
  fm_expr_parser p;
  p.arena = a;
  p.text = text;
  p.pos = 0;
  DATAMUNGE_TRY(fm_parse_expr(&p, out));
  fm_skip_ws(&p);
  if (p.pos != text.size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Formula: unexpected character in I(%.*s) at position %zu",
                           FM_ARG(text), p.pos);
  return DATAMUNGE_OK;
}

/* A standalone tree: the arena lives in front of a copy of the root node. */
typedef struct fm_expr_holder {
  fm_arena* arena;
  datamunge_stats_ExprNode root;
} fm_expr_holder;

datamunge_status datamunge_stats_expr_parse(datamunge_text text, const datamunge_stats_ExprNode** root) {
  *root = NULL;
  fm_arena* a = fm_arena_new();
  if (!a) return fm_nomem();
  const datamunge_stats_ExprNode* node = NULL;
  datamunge_status s = fm_expr_parse_into(a, text, &node);
  if (s == DATAMUNGE_OK) {
    fm_expr_holder* h = (fm_expr_holder*)fm_alloc(a, sizeof *h);
    if (!h) {
      s = fm_nomem();
    } else {
      h->arena = a;
      h->root = *node;
      *root = &h->root;
      return DATAMUNGE_OK;
    }
  }
  fm_arena_free(a);
  return s;
}

void datamunge_stats_expr_free(const datamunge_stats_ExprNode* root) {
  if (!root) return;
  const fm_expr_holder* h = (const fm_expr_holder*)(const void*)((const char*)root - offsetof(fm_expr_holder, root));
  fm_arena_free(h->arena);
}

/* ---- Frame access (DataFrame::optional_double_at / optional_string_at semantics) ---- */

typedef struct fm_frame {
  const datamunge_stats_FormulaFrame* f;
  size_t* sorted; /* name order for binary search, or NULL for a linear scan */
} fm_frame;

static int fm_frame_find(const fm_frame* fr, datamunge_text name, size_t* index) {
  const datamunge_stats_FormulaFrame* f = fr->f;
  if (fr->sorted) {
    size_t lo = 0, hi = f->ncols;
    while (lo < hi) {
      const size_t mid = lo + (hi - lo) / 2;
      const int c = fm_cmp(f->names[fr->sorted[mid]], name);
      if (c == 0) {
        *index = fr->sorted[mid];
        return 1;
      }
      if (c < 0) lo = mid + 1;
      else hi = mid;
    }
    return 0;
  }
  for (size_t i = 0; i < f->ncols; ++i) {
    if (fm_eq(f->names[i], name)) {
      *index = i;
      return 1;
    }
  }
  return 0;
}

static void fm_merge_sort(size_t* v, size_t* tmp, size_t n, const datamunge_text* names) {
  if (n < 2) return;
  const size_t h = n / 2;
  fm_merge_sort(v, tmp, h, names);
  fm_merge_sort(v + h, tmp, n - h, names);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = fm_cmp(names[v[j]], names[v[i]]) < 0 ? v[j++] : v[i++];
  while (i < h) tmp[k++] = v[i++];
  while (j < n) tmp[k++] = v[j++];
  memcpy(v, tmp, n * sizeof *v);
}

static datamunge_status fm_frame_init(fm_frame* fr, const datamunge_stats_FormulaFrame* f) {
  fr->f = f;
  fr->sorted = NULL;
  if (f->ncols <= 8) return DATAMUNGE_OK;
  if (f->ncols > SIZE_MAX / (2 * sizeof(size_t))) return fm_nomem();
  size_t* v = (size_t*)datamunge_alloc(2 * f->ncols * sizeof *v);
  if (!v) return fm_nomem();
  for (size_t i = 0; i < f->ncols; ++i) v[i] = i;
  fm_merge_sort(v, v + f->ncols, f->ncols, f->names);
  fr->sorted = v;
  return DATAMUNGE_OK;
}

static void fm_frame_release(fm_frame* fr) {
  datamunge_free(fr->sorted);
  fr->sorted = NULL;
}

static datamunge_status fm_typed_column(const fm_frame* fr, datamunge_text name, int want_string,
                                        const datamunge_dstruct_ColumnView** out) {
  size_t index = 0;
  if (!fm_frame_find(fr, name, &index))
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "DataFrame missing column: %.*s", FM_ARG(name));
  const datamunge_dstruct_ColumnView* col = &fr->f->columns[index];
  if ((col->is_string != 0) != (want_string != 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DataFrame column has wrong type, expected %s: %.*s",
                           want_string ? "string" : "numeric", FM_ARG(name));
  *out = col;
  return DATAMUNGE_OK;
}

static datamunge_status fm_cell_index(const fm_frame* fr, const datamunge_dstruct_ColumnView* col, size_t row,
                                      size_t* index) {
  if (row < fr->f->first_row || row - fr->f->first_row >= col->size)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "NullableColumn index out of range");
  *index = row - fr->f->first_row;
  return DATAMUNGE_OK;
}

static datamunge_status fm_number(const fm_frame* fr, datamunge_text name, size_t row, int* valid, double* value) {
  const datamunge_dstruct_ColumnView* col = NULL;
  size_t i = 0;
  DATAMUNGE_TRY(fm_typed_column(fr, name, 0, &col));
  DATAMUNGE_TRY(fm_cell_index(fr, col, row, &i));
  *valid = col->valid ? col->valid[i] != 0 : 1;
  if (*valid) *value = col->numbers[i];
  return DATAMUNGE_OK;
}

static datamunge_status fm_string(const fm_frame* fr, datamunge_text name, size_t row, int* valid,
                                  datamunge_text* value) {
  const datamunge_dstruct_ColumnView* col = NULL;
  size_t i = 0;
  DATAMUNGE_TRY(fm_typed_column(fr, name, 1, &col));
  DATAMUNGE_TRY(fm_cell_index(fr, col, row, &i));
  *valid = col->valid ? col->valid[i] != 0 : 1;
  if (*valid) *value = col->strings[i];
  return DATAMUNGE_OK;
}

/* ---- Evaluation ---- */

/* A caller-built tree or column without its subtree / basis (undefined behaviour in the C++). */
static datamunge_status fm_missing_part(const char* what) {
  return datamunge_error(DATAMUNGE_LOGIC_ERROR, "ResolvedColumn::evaluate: missing %s", what);
}

double datamunge_stats_expr_apply(datamunge_stats_ExprOp op, double l, double r) {
  switch (op) {
    case DATAMUNGE_STATS_EXPR_ADD: return l + r;
    case DATAMUNGE_STATS_EXPR_SUBTRACT: return l - r;
    case DATAMUNGE_STATS_EXPR_MULTIPLY: return l * r;
    case DATAMUNGE_STATS_EXPR_DIVIDE: return l / r;
    case DATAMUNGE_STATS_EXPR_POWER: return pow(l, r);
    case DATAMUNGE_STATS_EXPR_NEGATE: return -l;
    default: return 0.0;
  }
}

static datamunge_status fm_expr_eval(const fm_frame* fr, const datamunge_stats_ExprNode* node, size_t row,
                                     double* out) {
  double l = 0.0, r = 0.0;
  switch (node->op) {
    case DATAMUNGE_STATS_EXPR_LITERAL: *out = node->literal; return DATAMUNGE_OK;
    case DATAMUNGE_STATS_EXPR_COLUMN: {
      int valid = 0;
      double v = 0.0;
      DATAMUNGE_TRY(fm_number(fr, node->column, row, &valid, &v));
      *out = valid ? v : (double)NAN;
      return DATAMUNGE_OK;
    }
    case DATAMUNGE_STATS_EXPR_NEGATE:
      if (!node->left) return fm_missing_part("expression operand");
      DATAMUNGE_TRY(fm_expr_eval(fr, node->left, row, &l));
      *out = datamunge_stats_expr_apply(node->op, l, 0.0);
      return DATAMUNGE_OK;
    case DATAMUNGE_STATS_EXPR_ADD:
    case DATAMUNGE_STATS_EXPR_SUBTRACT:
    case DATAMUNGE_STATS_EXPR_MULTIPLY:
    case DATAMUNGE_STATS_EXPR_DIVIDE:
    case DATAMUNGE_STATS_EXPR_POWER: break;
    default: *out = 0.0; return DATAMUNGE_OK;
  }
  if (!node->left || !node->right) return fm_missing_part("expression operand");
  /* Operand order only shows in which cell-access error wins. The C++ (GCC) evaluated the two
   * operands of + - * / left first and the two arguments of std::pow right first. */
  if (node->op == DATAMUNGE_STATS_EXPR_POWER) {
    DATAMUNGE_TRY(fm_expr_eval(fr, node->right, row, &r));
    DATAMUNGE_TRY(fm_expr_eval(fr, node->left, row, &l));
  } else {
    DATAMUNGE_TRY(fm_expr_eval(fr, node->left, row, &l));
    DATAMUNGE_TRY(fm_expr_eval(fr, node->right, row, &r));
  }
  *out = datamunge_stats_expr_apply(node->op, l, r);
  return DATAMUNGE_OK;
}

static datamunge_status fm_domain(const char* fn, datamunge_text column, const char* what, size_t row) {
  return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "%s(%.*s): %s value at row %zu", fn, FM_ARG(column), what, row);
}

double datamunge_stats_formula_dummy_code(datamunge_text value, datamunge_text level, int has_negative_level,
                                          datamunge_text negative_level) {
  return fm_eq(value, level) ? 1.0 : (has_negative_level && fm_eq(value, negative_level) ? -1.0 : 0.0);
}

datamunge_status datamunge_stats_formula_apply_function(datamunge_text function_name, int poly_degree,
                                                        datamunge_text source_column, double x, size_t row,
                                                        double* out) {
  const datamunge_text fn = function_name;
  if (fm_eq_c(fn, "poly")) {
    *out = pow(x, (double)poly_degree);
  } else if (fm_eq_c(fn, "log")) {
    if (!(x > 0.0)) return fm_domain("log", source_column, "non-positive", row);
    *out = log(x);
  } else if (fm_eq_c(fn, "log10")) {
    if (!(x > 0.0)) return fm_domain("log10", source_column, "non-positive", row);
    *out = log10(x);
  } else if (fm_eq_c(fn, "log2")) {
    if (!(x > 0.0)) return fm_domain("log2", source_column, "non-positive", row);
    *out = log2(x);
  } else if (fm_eq_c(fn, "sqrt")) {
    if (x < 0.0) return fm_domain("sqrt", source_column, "negative", row);
    *out = sqrt(x);
  } else if (fm_eq_c(fn, "exp")) {
    *out = exp(x);
  } else if (fm_eq_c(fn, "abs")) {
    *out = fabs(x);
  } else {
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "ResolvedColumn::evaluate: unknown function %.*s", FM_ARG(fn));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_formula_bspline_value(const datamunge_stats_FormulaBSpline* bspline,
                                                       const double* point, size_t dims, size_t component,
                                                       double* out) {
  size_t* indices = NULL;
  double* values = NULL;
  size_t count = 0;
  if (!bspline) return fm_missing_part("B-spline basis");
  const datamunge_status s = datamunge_fda_bspline_evaluate_point(bspline->bases, bspline->strides, bspline->dims,
                                                                  point, dims, &indices, &values, &count);
  if (s == DATAMUNGE_OK) {
    double value = 0.0;
    for (size_t i = 0; i < count; ++i) {
      if (indices[i] == component) {
        value = values[i];
        break;
      }
    }
    *out = value;
  }
  datamunge_free(indices);
  datamunge_free(values);
  return s;
}

static datamunge_status fm_column_eval(const fm_frame* fr, const datamunge_stats_ResolvedColumn* col, size_t row,
                                       double* out, int* ok) {
  *ok = 0;
  switch (col->kind) {
    case DATAMUNGE_STATS_COLUMN_NUMERIC: {
      int valid = 0;
      double v = 0.0;
      DATAMUNGE_TRY(fm_number(fr, col->source_column, row, &valid, &v));
      if (!valid) return DATAMUNGE_OK;
      *out = v;
      *ok = 1;
      return DATAMUNGE_OK;
    }
    case DATAMUNGE_STATS_COLUMN_CATEGORICAL_DUMMY: {
      int valid = 0;
      datamunge_text v = {NULL, 0};
      DATAMUNGE_TRY(fm_string(fr, col->source_column, row, &valid, &v));
      if (!valid) return DATAMUNGE_OK;
      *out = datamunge_stats_formula_dummy_code(v, col->level, col->has_negative_level, col->negative_level);
      *ok = 1;
      return DATAMUNGE_OK;
    }
    case DATAMUNGE_STATS_COLUMN_FUNCTION: {
      int valid = 0;
      double x = 0.0;
      DATAMUNGE_TRY(fm_number(fr, col->source_column, row, &valid, &x));
      if (!valid) return DATAMUNGE_OK;
      DATAMUNGE_TRY(datamunge_stats_formula_apply_function(col->function_name, col->poly_degree, col->source_column, x,
                                                          row, out));
      *ok = 1;
      return DATAMUNGE_OK;
    }
    case DATAMUNGE_STATS_COLUMN_BSPLINE: {
      double small[8];
      double* point = small;
      const size_t dims = col->bspline_column_count;
      if (dims > 8) {
        if (dims > SIZE_MAX / sizeof(double)) return fm_nomem();
        point = (double*)datamunge_alloc(dims * sizeof *point);
        if (!point) return fm_nomem();
      }
      datamunge_status s = DATAMUNGE_OK;
      int all = 1;
      for (size_t d = 0; d < dims && s == DATAMUNGE_OK; ++d) {
        int valid = 0;
        s = fm_number(fr, col->bspline_columns[d], row, &valid, &point[d]);
        if (s == DATAMUNGE_OK && !valid) all = 0;
        if (!all) break;
      }
      if (s == DATAMUNGE_OK && all) {
        s = datamunge_stats_formula_bspline_value(col->bspline, point, dims, col->bspline_component, out);
        if (s == DATAMUNGE_OK) *ok = 1;
      }
      if (point != small) datamunge_free(point);
      return s;
    }
    case DATAMUNGE_STATS_COLUMN_INTERACTION: {
      double product = 1.0;
      for (size_t i = 0; i < col->interaction_part_count; ++i) {
        double value = 0.0;
        int part_ok = 0;
        DATAMUNGE_TRY(fm_column_eval(fr, &col->interaction_parts[i], row, &value, &part_ok));
        if (!part_ok) return DATAMUNGE_OK;
        product *= value;
      }
      *out = product;
      *ok = 1;
      return DATAMUNGE_OK;
    }
    case DATAMUNGE_STATS_COLUMN_EXPRESSION: {
      double value = 0.0;
      if (!col->expression) return fm_missing_part("expression");
      DATAMUNGE_TRY(fm_expr_eval(fr, col->expression, row, &value));
      if (isnan(value)) return DATAMUNGE_OK;
      *out = value;
      *ok = 1;
      return DATAMUNGE_OK;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_expr_evaluate(const datamunge_stats_ExprNode* node,
                                               const datamunge_stats_FormulaFrame* data, size_t row, double* out) {
  fm_frame fr;
  DATAMUNGE_TRY(fm_frame_init(&fr, data));
  const datamunge_status s = fm_expr_eval(&fr, node, row, out);
  fm_frame_release(&fr);
  return s;
}

datamunge_status datamunge_stats_resolved_column_evaluate(const datamunge_stats_ResolvedColumn* column,
                                                          const datamunge_stats_FormulaFrame* data, size_t row,
                                                          double* out, int* ok) {
  fm_frame fr;
  DATAMUNGE_TRY(fm_frame_init(&fr, data));
  const datamunge_status s = fm_column_eval(&fr, column, row, out, ok);
  fm_frame_release(&fr);
  return s;
}

/* ---- Resolution ---- */

typedef struct fm_columns {
  datamunge_stats_ResolvedColumn* data;
  size_t size;
  size_t cap;
} fm_columns;

static datamunge_status fm_columns_push(fm_arena* a, fm_columns* v, const datamunge_stats_ResolvedColumn* c) {
  DATAMUNGE_TRY(fm_reserve(a, (void**)&v->data, v->size, &v->cap, sizeof *v->data));
  v->data[v->size++] = *c;
  return DATAMUNGE_OK;
}

typedef struct fm_resolver {
  fm_arena* arena;
  const fm_frame* frame;
  const datamunge_stats_FormulaContrast* contrasts;
  size_t contrast_count;
  datamunge_stats_CategoricalLevels* levels;
  size_t level_count;
  size_t level_cap;
} fm_resolver;

static void fm_column_init(datamunge_stats_ResolvedColumn* c, datamunge_stats_ResolvedColumnKind kind) {
  memset(c, 0, sizeof *c);
  c->kind = kind;
}

static datamunge_status fm_require_numeric(const fm_resolver* r, datamunge_text column, datamunge_text fn) {
  size_t index = 0;
  if (!fm_frame_find(r->frame, column, &index))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Formula: unknown column in %.*s(): %.*s", FM_ARG(fn),
                           FM_ARG(column));
  if (r->frame->f->columns[index].is_string)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Formula: %.*s() requires a numeric column, got categorical: %.*s",
                           FM_ARG(fn), FM_ARG(column));
  return DATAMUNGE_OK;
}

static datamunge_status fm_validate_expression(const fm_resolver* r, const datamunge_stats_ExprNode* node) {
  if (node->op == DATAMUNGE_STATS_EXPR_COLUMN) return fm_require_numeric(r, node->column, datamunge_text_of("I"));
  if (node->left) DATAMUNGE_TRY(fm_validate_expression(r, node->left));
  if (node->right) DATAMUNGE_TRY(fm_validate_expression(r, node->right));
  return DATAMUNGE_OK;
}

static int fm_text_less(const void* a, const void* b) {
  return fm_cmp(*(const datamunge_text*)a, *(const datamunge_text*)b);
}

static uint64_t fm_hash(datamunge_text t) {
  uint64_t h = 1469598103934665603ull; /* FNV-1a */
  for (size_t i = 0; i < t.size; ++i) h = (h ^ (unsigned char)t.data[i]) * 1099511628211ull;
  return h;
}

/* Sorted distinct non-null values of a string column (value_counts keys, sorted). */
static datamunge_status fm_levels_of(fm_resolver* r, const datamunge_dstruct_ColumnView* col, fm_texts* out) {
  out->data = NULL;
  out->size = out->cap = 0;
  if (col->size == 0) return DATAMUNGE_OK;
  if (!col->strings) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Formula: factor cells were not supplied");
  /* Open-addressing set of distinct values (indices into the column), load factor <= 1/2. */
  size_t cap = 16;
  while (cap / 2 < col->size) {
    if (cap > SIZE_MAX / 4 / sizeof(size_t)) return fm_nomem();
    cap *= 2;
  }
  size_t* slots = (size_t*)datamunge_alloc(cap * sizeof *slots);
  datamunge_text* distinct = (datamunge_text*)datamunge_alloc(col->size * sizeof *distinct);
  if (!slots || !distinct) {
    datamunge_free(slots);
    datamunge_free(distinct);
    return fm_nomem();
  }
  for (size_t i = 0; i < cap; ++i) slots[i] = SIZE_MAX;
  size_t n = 0;
  for (size_t i = 0; i < col->size; ++i) {
    if (col->valid && !col->valid[i]) continue;
    const datamunge_text v = col->strings[i];
    size_t k = (size_t)fm_hash(v) & (cap - 1);
    while (slots[k] != SIZE_MAX && !fm_eq(distinct[slots[k]], v)) k = (k + 1) & (cap - 1);
    if (slots[k] == SIZE_MAX) {
      slots[k] = n;
      distinct[n++] = v;
    }
  }
  datamunge_free(slots);
  /* Distinct keys: any sort gives the one bytewise order. */
  qsort(distinct, n, sizeof *distinct, fm_text_less);
  datamunge_status s = DATAMUNGE_OK;
  for (size_t i = 0; i < n && s == DATAMUNGE_OK; ++i) {
    datamunge_text copy;
    s = fm_dup(r->arena, distinct[i], &copy);
    if (s == DATAMUNGE_OK) s = fm_texts_push(r->arena, out, copy);
  }
  datamunge_free(distinct);
  return s;
}

typedef struct fm_choices {
  datamunge_stats_ResolvedColumn* data;
  size_t size;
} fm_choices;

static datamunge_status fm_single(fm_resolver* r, const datamunge_stats_ResolvedColumn* c, fm_choices* out) {
  out->data = (datamunge_stats_ResolvedColumn*)fm_alloc(r->arena, sizeof *out->data);
  if (!out->data) return fm_nomem();
  out->data[0] = *c;
  out->size = 1;
  return DATAMUNGE_OK;
}

static datamunge_status fm_resolve_bs(fm_resolver* r, datamunge_text args, fm_choices* out) {
  fm_texts parts;
  DATAMUNGE_TRY(fm_split_top_level(r->arena, args, ',', &parts));
  if (parts.size == 0 || parts.size > 4)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Formula: bs() requires between 1 and 4 numeric column names");
  const size_t degree = 3;
  const size_t basis_size = 6;
  const size_t dims = parts.size;
  datamunge_text* columns = (datamunge_text*)fm_alloc(r->arena, dims * sizeof *columns);
  double mins[4], maxs[4];
  if (!columns) return fm_nomem();
  for (size_t d = 0; d < dims; ++d) {
    const datamunge_text column = fm_trim(parts.data[d]);
    if (column.size == 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Formula: bs() arguments must be column names");
    DATAMUNGE_TRY(fm_require_numeric(r, column, datamunge_text_of("bs")));
    int has_value = 0;
    double min_value = 0.0, max_value = 0.0;
    for (size_t row = 0; row < r->frame->f->nrows; ++row) {
      int valid = 0;
      double v = 0.0;
      DATAMUNGE_TRY(fm_number(r->frame, column, row, &valid, &v));
      if (!valid) continue;
      if (!has_value) {
        min_value = max_value = v;
        has_value = 1;
      } else {
        min_value = v < min_value ? v : min_value;
        max_value = max_value < v ? v : max_value;
      }
    }
    if (!has_value || !(min_value < max_value))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "Formula: bs() requires '%.*s' to have at least two distinct values", FM_ARG(column));
    DATAMUNGE_TRY(fm_dup(r->arena, column, &columns[d]));
    mins[d] = min_value;
    maxs[d] = max_value;
  }

  datamunge_fda_BSplineBasisView* bases = (datamunge_fda_BSplineBasisView*)fm_alloc(r->arena, dims * sizeof *bases);
  size_t* strides = (size_t*)fm_alloc(r->arena, dims * sizeof *strides);
  datamunge_stats_FormulaBSpline* spline = (datamunge_stats_FormulaBSpline*)fm_alloc(r->arena, sizeof *spline);
  if (!bases || !strides || !spline) return fm_nomem();
  size_t sizes[4];
  for (size_t d = 0; d < dims; ++d) {
    double* raw = NULL;
    size_t count = 0;
    DATAMUNGE_TRY(datamunge_fda_bspline_open_uniform_knots(degree, basis_size, mins[d], maxs[d], &raw, &count));
    double* knots = (double*)fm_alloc(r->arena, count * sizeof *knots);
    if (!knots) {
      datamunge_free(raw);
      return fm_nomem();
    }
    memcpy(knots, raw, count * sizeof *knots);
    datamunge_free(raw);
    size_t size = 0;
    DATAMUNGE_TRY(datamunge_fda_bspline_basis_check(degree, knots, count, &size));
    bases[d].degree = degree;
    bases[d].knots = knots;
    bases[d].knot_count = count;
    bases[d].basis_size = size;
    sizes[d] = size;
  }
  size_t total = 0;
  DATAMUNGE_TRY(datamunge_fda_bspline_strides(sizes, dims, strides, &total));
  spline->dims = dims;
  spline->bases = bases;
  spline->strides = strides;
  spline->basis_size = total;

  /* label = "bs(" + columns joined by "," + ")" */
  datamunge_text label;
  {
    datamunge_text pieces[2 + 2 * 4];
    size_t k = 0;
    pieces[k++] = datamunge_text_of("bs(");
    for (size_t d = 0; d < dims; ++d) {
      if (d) pieces[k++] = datamunge_text_of(",");
      pieces[k++] = columns[d];
    }
    pieces[k++] = datamunge_text_of(")");
    DATAMUNGE_TRY(fm_concat(r->arena, pieces, k, &label));
  }
  /* The tensor basis partitions unity: like R's bs(), leave the first basis column out. */
  out->size = total - 1;
  out->data = (datamunge_stats_ResolvedColumn*)fm_alloc(r->arena, (total - 1) * sizeof *out->data);
  if (!out->data) return fm_nomem();
  for (size_t component = 1; component < total; ++component) {
    datamunge_stats_ResolvedColumn* c = &out->data[component - 1];
    fm_column_init(c, DATAMUNGE_STATS_COLUMN_BSPLINE);
    char digits[32];
    const datamunge_text pieces[4] = {label, datamunge_text_of("["), fm_size_text(component + 1, digits, sizeof digits),
                                      datamunge_text_of("]")};
    DATAMUNGE_TRY(fm_concat(r->arena, pieces, 4, &c->name));
    c->bspline_columns = columns;
    c->bspline_column_count = dims;
    c->bspline = spline;
    c->bspline_component = component;
  }
  return DATAMUNGE_OK;
}

static datamunge_status fm_resolve_poly(fm_resolver* r, datamunge_text args, fm_choices* out) {
  fm_texts parts;
  DATAMUNGE_TRY(fm_split_top_level(r->arena, args, ',', &parts));
  if (parts.size != 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Formula: poly() requires exactly 2 arguments: poly(x, degree)");
  const datamunge_text colname = fm_trim(parts.data[0]);
  /* std::stoi: strtol base 10; no digits, ERANGE or a value outside int all fail. */
  datamunge_text digits;
  DATAMUNGE_TRY(fm_dup(r->arena, fm_trim(parts.data[1]), &digits));
  char* end = NULL;
  const int saved = errno;
  errno = 0;
  const long value = strtol(digits.data, &end, 10);
  const int range = errno == ERANGE;
  errno = saved;
  if (end == digits.data || range || value < INT_MIN || value > INT_MAX)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Formula: poly() degree must be an integer literal");
  const int degree = (int)value;
  if (degree < 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Formula: poly() degree must be >= 1");
  DATAMUNGE_TRY(fm_require_numeric(r, colname, datamunge_text_of("poly")));
  datamunge_text source;
  DATAMUNGE_TRY(fm_dup(r->arena, colname, &source));
  if ((size_t)degree > SIZE_MAX / sizeof *out->data) return fm_nomem();
  out->data = (datamunge_stats_ResolvedColumn*)fm_alloc(r->arena, (size_t)degree * sizeof *out->data);
  if (!out->data) return fm_nomem();
  out->size = (size_t)degree;
  char degree_text[32];
  const datamunge_text dt = fm_int_text(degree, degree_text, sizeof degree_text);
  for (int d = 1; d <= degree; ++d) {
    datamunge_stats_ResolvedColumn* c = &out->data[d - 1];
    fm_column_init(c, DATAMUNGE_STATS_COLUMN_FUNCTION);
    c->source_column = source;
    c->function_name = datamunge_text_of("poly");
    c->poly_degree = d;
    char dtext[32];
    const datamunge_text pieces[6] = {datamunge_text_of("poly("), source, datamunge_text_of(","), dt,
                                      datamunge_text_of(")"), fm_int_text(d, dtext, sizeof dtext)};
    DATAMUNGE_TRY(fm_concat(r->arena, pieces, 6, &c->name));
  }
  return DATAMUNGE_OK;
}

static datamunge_status fm_resolve_categorical(fm_resolver* r, datamunge_text colname,
                                               const datamunge_dstruct_ColumnView* view, fm_choices* out) {
  const datamunge_stats_CategoricalLevels* entry = NULL;
  for (size_t i = 0; i < r->level_count; ++i)
    if (fm_eq(r->levels[i].column, colname)) entry = &r->levels[i];
  if (!entry) {
    fm_texts levels;
    DATAMUNGE_TRY(fm_levels_of(r, view, &levels));
    DATAMUNGE_TRY(fm_reserve(r->arena, (void**)&r->levels, r->level_count, &r->level_cap, sizeof *r->levels));
    datamunge_stats_CategoricalLevels* e = &r->levels[r->level_count];
    DATAMUNGE_TRY(fm_dup(r->arena, colname, &e->column));
    e->levels = levels.data;
    e->level_count = levels.size;
    ++r->level_count;
    entry = e;
  }
  if (entry->level_count < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Formula: categorical column '%.*s' needs at least 2 distinct levels",
                           FM_ARG(colname));
  int sum = 0;
  for (size_t i = 0; i < r->contrast_count; ++i) {
    if (fm_eq(r->contrasts[i].column, colname)) {
      sum = r->contrasts[i].coding == DATAMUNGE_STATS_FACTOR_CONTRAST_SUM;
      break;
    }
  }
  const size_t n = entry->level_count - 1;
  out->data = (datamunge_stats_ResolvedColumn*)fm_alloc(r->arena, n * sizeof *out->data);
  if (!out->data) return fm_nomem();
  out->size = n;
  for (size_t i = 0; i < n; ++i) {
    datamunge_stats_ResolvedColumn* c = &out->data[i];
    fm_column_init(c, DATAMUNGE_STATS_COLUMN_CATEGORICAL_DUMMY);
    c->source_column = entry->column;
    c->level = entry->levels[sum ? i : i + 1];
    const datamunge_text pieces[2] = {entry->column, c->level};
    DATAMUNGE_TRY(fm_concat(r->arena, pieces, 2, &c->name));
    if (sum) {
      c->has_negative_level = 1;
      c->negative_level = entry->levels[entry->level_count - 1];
    }
  }
  return DATAMUNGE_OK;
}

/* Expands one formula factor into its coded predictor columns. */
static datamunge_status fm_resolve_factor(fm_resolver* r, datamunge_text factor, fm_choices* out) {
  const char* open_ptr = factor.size ? (const char*)memchr(factor.data, '(', factor.size) : NULL;
  if (open_ptr && factor.size != 0 && factor.data[factor.size - 1] == ')') {
    const size_t open = (size_t)(open_ptr - factor.data);
    const datamunge_text fname = fm_trim(fm_sub(factor, 0, open));
    const datamunge_text args = fm_sub(factor, open + 1, factor.size - 1);

    if (fm_eq_c(fname, "I")) {
      const datamunge_stats_ExprNode* expression = NULL;
      DATAMUNGE_TRY(fm_expr_parse_into(r->arena, args, &expression));
      DATAMUNGE_TRY(fm_validate_expression(r, expression));
      datamunge_stats_ResolvedColumn c;
      fm_column_init(&c, DATAMUNGE_STATS_COLUMN_EXPRESSION);
      const datamunge_text pieces[3] = {datamunge_text_of("I("), fm_trim(args), datamunge_text_of(")")};
      DATAMUNGE_TRY(fm_concat(r->arena, pieces, 3, &c.name));
      c.expression = expression;
      return fm_single(r, &c, out);
    }
    if (fm_eq_c(fname, "bs")) return fm_resolve_bs(r, args, out);
    if (fm_eq_c(fname, "poly")) return fm_resolve_poly(r, args, out);

    static const char* const unary_functions[] = {"log", "log10", "log2", "sqrt", "exp", "abs"};
    for (size_t f = 0; f < sizeof unary_functions / sizeof unary_functions[0]; ++f) {
      if (!fm_eq_c(fname, unary_functions[f])) continue;
      const datamunge_text colname = fm_trim(args);
      int bad = colname.size == 0;
      for (size_t i = 0; i < colname.size && !bad; ++i)
        if (colname.data[i] != '\0' && strchr("+-*/^(),", colname.data[i])) bad = 1;
      if (bad)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                               "Formula: %.*s() only accepts a single column name; use I(...) for expressions",
                               FM_ARG(fname));
      DATAMUNGE_TRY(fm_require_numeric(r, colname, fname));
      datamunge_stats_ResolvedColumn c;
      fm_column_init(&c, DATAMUNGE_STATS_COLUMN_FUNCTION);
      DATAMUNGE_TRY(fm_dup(r->arena, colname, &c.source_column));
      c.function_name = datamunge_text_of(unary_functions[f]);
      const datamunge_text pieces[4] = {fname, datamunge_text_of("("), colname, datamunge_text_of(")")};
      DATAMUNGE_TRY(fm_concat(r->arena, pieces, 4, &c.name));
      return fm_single(r, &c, out);
    }
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "Formula: unknown function: %.*s() (supported: I, bs, poly, log, log10, log2, sqrt, exp, abs)",
                           FM_ARG(fname));
  }

  const datamunge_text colname = fm_trim(factor);
  if (colname.size == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Formula: empty term in formula");
  size_t index = 0;
  if (!fm_frame_find(r->frame, colname, &index))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Formula: unknown column: %.*s", FM_ARG(colname));
  const datamunge_dstruct_ColumnView* view = &r->frame->f->columns[index];
  if (!view->is_string) {
    datamunge_stats_ResolvedColumn c;
    fm_column_init(&c, DATAMUNGE_STATS_COLUMN_NUMERIC);
    DATAMUNGE_TRY(fm_dup(r->arena, colname, &c.source_column));
    c.name = c.source_column;
    return fm_single(r, &c, out);
  }
  return fm_resolve_categorical(r, colname, view, out);
}

/* Every combination of one choice per factor (last factor fastest), named "a:b:...". */
static datamunge_status fm_cartesian(fm_resolver* r, const fm_choices* choices, size_t k, fm_columns* columns,
                                     size_t* added) {
  size_t total = 1;
  for (size_t f = 0; f < k; ++f) {
    if (choices[f].size != 0 && total > SIZE_MAX / choices[f].size) return fm_nomem();
    total *= choices[f].size;
  }
  *added = total;
  if (total == 0) return DATAMUNGE_OK;
  size_t* digit = (size_t*)fm_alloc(r->arena, k * sizeof *digit);
  datamunge_text* pieces = (datamunge_text*)fm_alloc(r->arena, 2 * k * sizeof *pieces);
  if (!digit || !pieces) return fm_nomem();
  for (size_t idx = 0; idx < total; ++idx) {
    size_t rest = idx;
    for (size_t f = k; f-- > 0;) {
      digit[f] = rest % choices[f].size;
      rest /= choices[f].size;
    }
    if (k == 1) {
      DATAMUNGE_TRY(fm_columns_push(r->arena, columns, &choices[0].data[digit[0]]));
      continue;
    }
    datamunge_stats_ResolvedColumn c;
    fm_column_init(&c, DATAMUNGE_STATS_COLUMN_INTERACTION);
    datamunge_stats_ResolvedColumn* parts = (datamunge_stats_ResolvedColumn*)fm_alloc(r->arena, k * sizeof *parts);
    if (!parts) return fm_nomem();
    size_t np = 0;
    size_t name_size = 0;
    for (size_t f = 0; f < k; ++f) {
      const datamunge_stats_ResolvedColumn* choice = &choices[f].data[digit[f]];
      parts[f] = *choice;
      /* name = name.empty() ? choice.name : name + ":" + choice.name */
      if (name_size == 0) {
        np = 0;
        pieces[np++] = choice->name;
        name_size = choice->name.size;
      } else {
        pieces[np++] = datamunge_text_of(":");
        pieces[np++] = choice->name;
        name_size += 1 + choice->name.size;
      }
    }
    DATAMUNGE_TRY(fm_concat(r->arena, pieces, np, &c.name));
    c.interaction_parts = parts;
    c.interaction_part_count = k;
    DATAMUNGE_TRY(fm_columns_push(r->arena, columns, &c));
  }
  return DATAMUNGE_OK;
}

static datamunge_status fm_resolve(fm_arena* a, const datamunge_stats_Formula* formula, const fm_frame* fr,
                                   int response_kind, int force_no_intercept,
                                   const datamunge_stats_FormulaContrast* contrasts, size_t contrast_count,
                                   datamunge_stats_DesignInfo* out) {
  const datamunge_stats_FormulaFrame* data = fr->f;
  const datamunge_text response = formula->response_name;
  size_t response_index = 0;
  if (!fm_frame_find(fr, response, &response_index))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Formula: response column not found: %.*s", FM_ARG(response));
  const int is_string = data->columns[response_index].is_string != 0;
  if (response_kind == DATAMUNGE_STATS_RESPONSE_NUMERIC && is_string)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Formula: response column must be numeric: %.*s",
                           FM_ARG(response));
  if (response_kind == DATAMUNGE_STATS_RESPONSE_CATEGORICAL && !is_string)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Formula: response column must be categorical (string): %.*s",
                           FM_ARG(response));

  fm_texts terms = {NULL, 0, 0};
  for (size_t t = 0; t < formula->term_count; ++t) {
    const datamunge_text raw = formula->terms[t];
    if (fm_eq_c(raw, ".")) {
      for (size_t c = 0; c < data->ncols; ++c) {
        const datamunge_text col = data->names[c];
        if (fm_eq(col, response)) continue;
        /* R: "y ~ . - x" drops x from the columns that "." stands for. */
        if (fm_contains(formula->removed_terms, formula->removed_count, col)) continue;
        if (!fm_contains(terms.data, terms.size, col)) DATAMUNGE_TRY(fm_texts_push(a, &terms, col));
      }
    } else if (!fm_contains(terms.data, terms.size, raw)) {
      DATAMUNGE_TRY(fm_texts_push(a, &terms, raw));
    }
  }
  if (terms.size == 0 && !formula->intercept_requested)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Formula: model has no terms and no intercept: \"%.*s\"",
                           FM_ARG(formula->text));

  fm_resolver r;
  memset(&r, 0, sizeof r);
  r.arena = a;
  r.frame = fr;
  r.contrasts = contrasts;
  r.contrast_count = contrast_count;

  const int has_intercept = response_kind == DATAMUNGE_STATS_RESPONSE_NUMERIC && formula->intercept_requested &&
                            !force_no_intercept;
  fm_columns columns = {NULL, 0, 0};
  datamunge_stats_TermGroup* groups = NULL;
  size_t group_count = 0, group_cap = 0;

  for (size_t t = 0; t < terms.size; ++t) {
    const datamunge_text term = terms.data[t];
    fm_texts factors;
    DATAMUNGE_TRY(fm_split_top_level(a, term, ':', &factors));
    fm_choices* choices = (fm_choices*)fm_alloc(a, factors.size * sizeof *choices);
    if (!choices) return fm_nomem();
    for (size_t f = 0; f < factors.size; ++f) DATAMUNGE_TRY(fm_resolve_factor(&r, factors.data[f], &choices[f]));

    DATAMUNGE_TRY(fm_reserve(a, (void**)&groups, group_count, &group_cap, sizeof *groups));
    datamunge_stats_TermGroup* g = &groups[group_count];
    memset(g, 0, sizeof *g);
    DATAMUNGE_TRY(fm_dup(a, term, &g->label));
    datamunge_text* sorted = (datamunge_text*)fm_alloc(a, factors.size * sizeof *sorted);
    if (!sorted) return fm_nomem();
    for (size_t f = 0; f < factors.size; ++f) DATAMUNGE_TRY(fm_dup(a, factors.data[f], &sorted[f]));
    /* Insertion sort (stable; equal factor strings are indistinguishable anyway). */
    for (size_t i = 1; i < factors.size; ++i) {
      const datamunge_text key = sorted[i];
      size_t j = i;
      while (j > 0 && fm_cmp(key, sorted[j - 1]) < 0) {
        sorted[j] = sorted[j - 1];
        --j;
      }
      sorted[j] = key;
    }
    g->factors = sorted;
    g->factor_count = factors.size;

    const size_t first = columns.size;
    size_t added = 0;
    DATAMUNGE_TRY(fm_cartesian(&r, choices, factors.size, &columns, &added));
    size_t* indices = (size_t*)fm_alloc(a, added * sizeof *indices);
    if (!indices) return fm_nomem();
    for (size_t i = 0; i < added; ++i) indices[i] = first + i;
    g->column_indices = indices;
    g->column_index_count = added;
    ++group_count;
  }

  for (size_t i = 0; i < contrast_count; ++i) {
    int known = 0;
    for (size_t k = 0; k < r.level_count; ++k)
      if (fm_eq(r.levels[k].column, contrasts[i].column)) known = 1;
    if (!known || (contrasts[i].coding != DATAMUNGE_STATS_FACTOR_CONTRAST_TREATMENT &&
                   contrasts[i].coding != DATAMUNGE_STATS_FACTOR_CONTRAST_SUM))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Formula: invalid contrast for categorical predictor %.*s",
                             FM_ARG(contrasts[i].column));
  }

  const size_t ncoef = columns.size + (has_intercept ? 1u : 0u);
  datamunge_text* names = (datamunge_text*)fm_alloc(a, ncoef * sizeof *names);
  if (!names) return fm_nomem();
  size_t k = 0;
  if (has_intercept) names[k++] = datamunge_text_of("(Intercept)");
  for (size_t i = 0; i < columns.size; ++i) names[k++] = columns.data[i].name;

  DATAMUNGE_TRY(fm_dup(a, response, &out->response_name));
  out->has_intercept = has_intercept;
  out->columns = columns.data;
  out->column_count = columns.size;
  out->coefficient_names = names;
  out->coefficient_count = ncoef;
  out->term_groups = groups;
  out->term_group_count = group_count;
  out->categorical_levels = r.levels;
  out->categorical_count = r.level_count;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_formula_resolve(const datamunge_stats_Formula* formula,
                                                 const datamunge_stats_FormulaFrame* data, int response_kind,
                                                 int force_no_intercept,
                                                 const datamunge_stats_FormulaContrast* contrasts,
                                                 size_t contrast_count, datamunge_stats_DesignInfo* out) {
  memset(out, 0, sizeof *out);
  fm_arena* a = fm_arena_new();
  if (!a) return fm_nomem();
  fm_frame fr;
  datamunge_status s = fm_frame_init(&fr, data);
  if (s == DATAMUNGE_OK) {
    s = fm_resolve(a, formula, &fr, response_kind, force_no_intercept, contrasts, contrast_count, out);
    fm_frame_release(&fr);
  }
  if (s != DATAMUNGE_OK) {
    fm_arena_free(a);
    memset(out, 0, sizeof *out);
    return s;
  }
  out->storage = a;
  return DATAMUNGE_OK;
}

void datamunge_stats_DesignInfo_free(datamunge_stats_DesignInfo* info) {
  if (!info) return;
  fm_arena_free((fm_arena*)info->storage);
  memset(info, 0, sizeof *info);
}

/* ---- Model matrices ---- */

typedef struct fm_matrix {
  double* x;
  size_t* rows;
  double* y;
  size_t n;
  size_t cap;
} fm_matrix;

static void fm_matrix_free(fm_matrix* m) {
  datamunge_free(m->x);
  datamunge_free(m->rows);
  datamunge_free(m->y);
  memset(m, 0, sizeof *m);
}

/* Appends one row of @p p values (and a response when @p with_y). */
static datamunge_status fm_matrix_push(fm_matrix* m, const double* values, size_t p, size_t row, int with_y,
                                       double y) {
  if (m->n == m->cap) {
    const size_t cap = m->cap ? m->cap * 2 : 16;
    if (cap < m->cap || (p && cap > SIZE_MAX / sizeof(double) / p) || cap > SIZE_MAX / sizeof(double))
      return fm_nomem();
    double* x = (double*)datamunge_realloc(m->x, (p ? cap * p : 1) * sizeof *x);
    if (!x) return fm_nomem();
    m->x = x;
    size_t* rows = (size_t*)datamunge_realloc(m->rows, cap * sizeof *rows);
    if (!rows) return fm_nomem();
    m->rows = rows;
    if (with_y) {
      double* ys = (double*)datamunge_realloc(m->y, cap * sizeof *ys);
      if (!ys) return fm_nomem();
      m->y = ys;
    }
    m->cap = cap;
  }
  if (p) memcpy(m->x + m->n * p, values, p * sizeof *values);
  m->rows[m->n] = row;
  if (with_y) m->y[m->n] = y;
  ++m->n;
  return DATAMUNGE_OK;
}

typedef enum fm_response_mode { FM_RESPONSE_NONE, FM_RESPONSE_NUMERIC, FM_RESPONSE_STRING } fm_response_mode;

static datamunge_status fm_build(const datamunge_stats_DesignInfo* info, const fm_frame* fr, fm_response_mode mode,
                                 int intercept, fm_matrix* m) {
  const size_t ncols = info->column_count;
  const size_t p = ncols + (intercept ? 1u : 0u);
  if (p < ncols || p > SIZE_MAX / sizeof(double)) return fm_nomem();
  double* values = (double*)datamunge_alloc((p ? p : 1) * sizeof *values);
  if (!values) return fm_nomem();
  datamunge_status s = DATAMUNGE_OK;
  const size_t offset = intercept ? 1u : 0u;
  if (intercept) values[0] = 1.0;
  for (size_t r = 0; r < fr->f->nrows && s == DATAMUNGE_OK; ++r) {
    int ok = 1;
    for (size_t c = 0; c < ncols; ++c) {
      int col_ok = 0;
      s = fm_column_eval(fr, &info->columns[c], r, &values[offset + c], &col_ok);
      if (s != DATAMUNGE_OK || !col_ok) {
        ok = 0;
        break;
      }
    }
    if (s != DATAMUNGE_OK) break;
    double response = 0.0;
    if (ok && mode == FM_RESPONSE_NUMERIC) {
      int valid = 0;
      s = fm_number(fr, info->response_name, r, &valid, &response);
      if (s != DATAMUNGE_OK) break;
      if (!valid) ok = 0;
    } else if (ok && mode == FM_RESPONSE_STRING) {
      int valid = 0;
      datamunge_text label;
      s = fm_string(fr, info->response_name, r, &valid, &label);
      if (s != DATAMUNGE_OK) break;
      if (!valid) ok = 0;
    }
    if (!ok) continue;
    s = fm_matrix_push(m, values, p, r, mode == FM_RESPONSE_NUMERIC, response);
  }
  datamunge_free(values);
  return s;
}

datamunge_status datamunge_stats_DesignInfo_build_matrix(const datamunge_stats_DesignInfo* info,
                                                         const datamunge_stats_FormulaFrame* data,
                                                         int require_response, double** x, double** y, size_t** rows,
                                                         size_t* n) {
  *x = NULL;
  *y = NULL;
  *rows = NULL;
  *n = 0;
  fm_frame fr;
  DATAMUNGE_TRY(fm_frame_init(&fr, data));
  size_t index = 0;
  if (require_response && !fm_frame_find(&fr, info->response_name, &index)) {
    fm_frame_release(&fr);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DesignInfo::build_matrix: missing response column: %.*s",
                           FM_ARG(info->response_name));
  }
  fm_matrix m;
  memset(&m, 0, sizeof m);
  datamunge_status s =
      fm_build(info, &fr, require_response ? FM_RESPONSE_NUMERIC : FM_RESPONSE_NONE, info->has_intercept != 0, &m);
  fm_frame_release(&fr);
  if (s == DATAMUNGE_OK && m.n == 0)
    s = datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                        "DesignInfo::build_matrix: no complete rows remain after dropping missing values");
  if (s != DATAMUNGE_OK) {
    fm_matrix_free(&m);
    return s;
  }
  *x = m.x;
  *y = m.y;
  *rows = m.rows;
  *n = m.n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_DesignInfo_build_classification_matrix(const datamunge_stats_DesignInfo* info,
                                                                        const datamunge_stats_FormulaFrame* data,
                                                                        double** x, size_t** rows, size_t* n) {
  *x = NULL;
  *rows = NULL;
  *n = 0;
  fm_frame fr;
  DATAMUNGE_TRY(fm_frame_init(&fr, data));
  size_t index = 0;
  if (!fm_frame_find(&fr, info->response_name, &index)) {
    fm_frame_release(&fr);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "DesignInfo::build_classification_matrix: missing response column: %.*s",
                           FM_ARG(info->response_name));
  }
  fm_matrix m;
  memset(&m, 0, sizeof m);
  datamunge_status s = fm_build(info, &fr, FM_RESPONSE_STRING, 0, &m);
  fm_frame_release(&fr);
  if (s == DATAMUNGE_OK && m.n == 0)
    s = datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                        "DesignInfo::build_classification_matrix: no complete rows remain after dropping missing values");
  if (s != DATAMUNGE_OK) {
    fm_matrix_free(&m);
    return s;
  }
  *x = m.x;
  *rows = m.rows;
  *n = m.n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_formula_validate_levels(const datamunge_stats_FormulaFrame* data,
                                                         datamunge_text caller,
                                                         const datamunge_stats_CategoricalLevels* levels,
                                                         size_t count) {
  fm_frame fr;
  DATAMUNGE_TRY(fm_frame_init(&fr, data));
  datamunge_status s = DATAMUNGE_OK;
  for (size_t e = 0; e < count && s == DATAMUNGE_OK; ++e) {
    size_t index = 0;
    if (!fm_frame_find(&fr, levels[e].column, &index)) continue;
    for (size_t row = 0; row < data->nrows; ++row) {
      int valid = 0;
      datamunge_text value = {NULL, 0};
      s = fm_string(&fr, levels[e].column, row, &valid, &value);
      if (s != DATAMUNGE_OK) break;
      if (!valid) continue;
      if (!fm_contains(levels[e].levels, levels[e].level_count, value)) {
        s = datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                            "%.*s: column '%.*s' has unseen level '%.*s' that was not present when the model was fit",
                            FM_ARG(caller), FM_ARG(levels[e].column), FM_ARG(value));
        break;
      }
    }
  }
  fm_frame_release(&fr);
  return s;
}
