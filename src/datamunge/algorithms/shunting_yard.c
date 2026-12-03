/** @file shunting_yard.c
 *  @brief Strict producing parser and checked postfix stack execution. */
#include <datamunge/algorithms/shunting_yard.h>
#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int is_op(char c) { return c == '+' || c == '-' || c == '*' || c == '/' || c == '^'; }
static int precedence(char c) { return c == '^' ? 3 : (c == '*' || c == '/') ? 2 : 1; }
static datamunge_status nomem(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

/* Validates and converts a finite decimal token [s, s+n). */
static datamunge_status number(const char* s, size_t n, int sign, double* out) {
  const char* t = s;
  size_t tn = n;
  if (sign && tn && (t[0] == '+' || t[0] == '-')) {
    ++t;
    --tn;
  }
  int digit = 0, dot = 0;
  for (size_t i = 0; i < tn; ++i) {
    const char c = t[i];
    if (c >= '0' && c <= '9')
      digit = 1;
    else if (c == '.' && !dot)
      dot = 1;
    else
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "parser: decimal token");
  }
  if (!digit) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "parser: missing digits");
  if (s[0] == '+') {
    ++s;
    --n;
  }
  char small[64];
  char* buf = n < sizeof small ? small : (char*)datamunge_alloc(n + 1);
  if (!buf) return nomem();
  memcpy(buf, s, n);
  buf[n] = '\0';
  char* stop = buf;
  const int saved = errno;
  errno = 0;
  const double value = datamunge_text_strtod(buf, &stop); /* '.' whatever the locale */
  const int err = errno;
  errno = saved;
  const size_t consumed = (size_t)(stop - buf);
  if (buf != small) datamunge_free(buf);
  /* Like std::from_chars: out of range (overflow, or underflow to zero) is an error. */
  if (consumed != n || (err == ERANGE && (value == 0 || !isfinite(value))) || !isfinite(value))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "parser: finite decimal");
  *out = value;
  return DATAMUNGE_OK;
}

static datamunge_status budget(size_t* retained, size_t extra, size_t limit) {
  if (extra > SIZE_MAX - *retained) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "parser: history capacity");
  *retained += extra;
  if (limit && *retained > limit) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "parser: history policy");
  return DATAMUNGE_OK;
}

/* Growable byte string (NUL-terminated). */
typedef struct sy_str {
  char* data;
  size_t size, cap;
} sy_str;

static datamunge_status str_push(sy_str* s, const char* p, size_t n) {
  if (s->size + n + 1 > s->cap) {
    size_t c = s->cap ? s->cap : 32;
    while (c < s->size + n + 1) c *= 2;
    char* d = (char*)datamunge_realloc(s->data, c);
    if (!d) return nomem();
    s->data = d;
    s->cap = c;
  }
  if (n) memcpy(s->data + s->size, p, n);
  s->size += n;
  s->data[s->size] = '\0';
  return DATAMUNGE_OK;
}

static char* dup_n(const char* p, size_t n) {
  char* d = (char*)datamunge_alloc(n + 1);
  if (!d) return NULL;
  if (n) memcpy(d, p, n);
  d[n] = '\0';
  return d;
}

typedef struct sy_conv {
  datamunge_algorithms_ShuntingYardRun* r;
  datamunge_algorithms_ShuntingYardOptions o;
  int capture;
  sy_str postfix, ops;
  size_t retained, conv_cap;
} sy_conv;

static datamunge_status emit(sy_conv* c, const char* t, size_t n) {
  if (c->postfix.size) DATAMUNGE_TRY(str_push(&c->postfix, " ", 1));
  return str_push(&c->postfix, t, n);
}

static datamunge_status pop_op(sy_conv* c) {
  const char op = c->ops.data[c->ops.size - 1];
  DATAMUNGE_TRY(emit(c, &op, 1));
  c->ops.data[--c->ops.size] = '\0';
  ++c->r->operator_pops;
  return DATAMUNGE_OK;
}

static datamunge_status record(sy_conv* c, const char* t, size_t n) {
  if (!c->capture) return DATAMUNGE_OK;
  const size_t limit = c->o.max_history_values;
  DATAMUNGE_TRY(budget(&c->retained, 1, limit));
  DATAMUNGE_TRY(budget(&c->retained, n, limit));
  DATAMUNGE_TRY(budget(&c->retained, c->ops.size, limit));
  DATAMUNGE_TRY(budget(&c->retained, c->postfix.size, limit));
  datamunge_algorithms_ShuntingYardRun* r = c->r;
  if (r->conversion_size == c->conv_cap) {
    const size_t cap = c->conv_cap ? 2 * c->conv_cap : 8;
    datamunge_algorithms_ShuntingYardStep* p =
        (datamunge_algorithms_ShuntingYardStep*)datamunge_realloc(r->conversion, cap * sizeof *p);
    if (!p) return nomem();
    r->conversion = p;
    c->conv_cap = cap;
  }
  datamunge_algorithms_ShuntingYardStep* s = &r->conversion[r->conversion_size];
  s->token = dup_n(t, n);
  s->operators = dup_n(c->ops.data ? c->ops.data : "", c->ops.size);
  s->output = dup_n(c->postfix.data ? c->postfix.data : "", c->postfix.size);
  ++r->conversion_size; /* counted even when partial, so free() releases what was allocated */
  if (!s->token || !s->operators || !s->output) return nomem();
  return DATAMUNGE_OK;
}

static datamunge_status convert(datamunge_text text, datamunge_algorithms_ShuntingYardOptions o, int capture,
                                datamunge_algorithms_ShuntingYardRun* r) {
  if (o.max_bytes && text.size > o.max_bytes) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "parser: bytes");
  sy_conv c;
  memset(&c, 0, sizeof c);
  c.r = r;
  c.o = o;
  c.capture = capture;
  datamunge_status st = DATAMUNGE_OK;
  int operand = 1;
  const char* s = text.data;
#define SY_FAIL(code, msg)               \
  do {                                   \
    st = datamunge_error(code, "%s", msg); \
    goto done;                           \
  } while (0)
#define SY_TRY(expr)                              \
  do {                                            \
    if ((st = (expr)) != DATAMUNGE_OK) goto done; \
  } while (0)
  for (size_t i = 0; i < text.size;) {
    const unsigned char ch = (unsigned char)s[i];
    if (isspace(ch)) {
      ++i;
      continue;
    }
    const char* tok;
    size_t tok_n;
    char single;
    if (isdigit(ch) || ch == '.') {
      if (!operand) SY_FAIL(DATAMUNGE_INVALID_ARGUMENT, "parser: missing operator");
      const size_t first = i;
      while (i < text.size && (isdigit((unsigned char)s[i]) || s[i] == '.')) ++i;
      tok = s + first;
      tok_n = i - first;
      double ignored;
      SY_TRY(number(tok, tok_n, 0, &ignored));
      SY_TRY(emit(&c, tok, tok_n));
      operand = 0;
    } else if (ch == '(') {
      if (!operand) SY_FAIL(DATAMUNGE_INVALID_ARGUMENT, "parser: implicit product");
      tok = "(";
      tok_n = 1;
      SY_TRY(str_push(&c.ops, "(", 1));
      ++i;
    } else if (ch == ')') {
      if (operand) SY_FAIL(DATAMUNGE_INVALID_ARGUMENT, "parser: missing operand");
      tok = ")";
      tok_n = 1;
      while (c.ops.size && c.ops.data[c.ops.size - 1] != '(') SY_TRY(pop_op(&c));
      if (!c.ops.size) SY_FAIL(DATAMUNGE_INVALID_ARGUMENT, "parser: unmatched close");
      c.ops.data[--c.ops.size] = '\0';
      ++i;
    } else if (is_op((char)ch)) {
      if (operand) SY_FAIL(DATAMUNGE_INVALID_ARGUMENT, "parser: binary operator");
      single = (char)ch;
      tok = &single;
      tok_n = 1;
      while (c.ops.size && is_op(c.ops.data[c.ops.size - 1]) &&
             (precedence(c.ops.data[c.ops.size - 1]) > precedence((char)ch) ||
              (precedence(c.ops.data[c.ops.size - 1]) == precedence((char)ch) && ch != '^')))
        SY_TRY(pop_op(&c));
      SY_TRY(str_push(&c.ops, &single, 1));
      operand = 1;
      ++i;
    } else
      SY_FAIL(DATAMUNGE_INVALID_ARGUMENT, "parser: unknown character");
    ++r->tokens;
    SY_TRY(record(&c, tok, tok_n));
  }
  if (operand) SY_FAIL(DATAMUNGE_INVALID_ARGUMENT, "parser: incomplete expression");
  while (c.ops.size) {
    if (c.ops.data[c.ops.size - 1] == '(') SY_FAIL(DATAMUNGE_INVALID_ARGUMENT, "parser: unmatched open");
    SY_TRY(pop_op(&c));
  }
  SY_TRY(record(&c, "flush", 5));
  if (!c.postfix.data) SY_TRY(str_push(&c.postfix, "", 0));
  r->postfix = c.postfix.data;
  c.postfix.data = NULL;
done:
  datamunge_free(c.postfix.data);
  datamunge_free(c.ops.data);
  return st;
}

static int is_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r'; }

/* Evaluates postfix; with steps != NULL each state is appended to steps/steps_size. */
static datamunge_status evaluate(datamunge_text text, datamunge_algorithms_ShuntingYardOptions o,
                                 datamunge_algorithms_RpnStep** steps, size_t* steps_size, double* out) {
  if (o.max_bytes && text.size > o.max_bytes) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "rpn: bytes");
  double* stack = NULL;
  size_t size = 0, cap = 0, steps_cap = 0, retained = 0;
  datamunge_status st = DATAMUNGE_OK;
  const char* s = text.data;
  size_t i = 0;
  for (;;) {
    while (i < text.size && is_ws(s[i])) ++i;
    if (i >= text.size) break;
    const size_t first = i;
    while (i < text.size && !is_ws(s[i])) ++i;
    const char* tok = s + first;
    const size_t tok_n = i - first;
    if (size == cap) {
      const size_t c2 = cap ? 2 * cap : 16;
      double* p = (double*)datamunge_realloc(stack, c2 * sizeof(double));
      if (!p) SY_FAIL(DATAMUNGE_NO_MEMORY, "out of memory");
      stack = p;
      cap = c2;
    }
    if (tok_n == 1 && is_op(tok[0])) {
      if (size < 2) SY_FAIL(DATAMUNGE_INVALID_ARGUMENT, "rpn: operands");
      const double b = stack[--size];
      const double a = stack[--size];
      double value = 0;
      switch (tok[0]) {
        case '+': value = a + b; break;
        case '-': value = a - b; break;
        case '*': value = a * b; break;
        case '/':
          if (b == 0) SY_FAIL(DATAMUNGE_DOMAIN_ERROR, "rpn: zero divisor");
          value = a / b;
          break;
        default: value = pow(a, b); break;
      }
      if (!isfinite(value)) SY_FAIL(DATAMUNGE_DOMAIN_ERROR, "rpn: nonfinite result");
      stack[size++] = value;
    } else {
      double value;
      SY_TRY(number(tok, tok_n, 1, &value));
      stack[size++] = value;
    }
    if (steps) {
      SY_TRY(budget(&retained, 1, o.max_history_values));
      SY_TRY(budget(&retained, tok_n, o.max_history_values));
      SY_TRY(budget(&retained, size, o.max_history_values));
      if (*steps_size == steps_cap) {
        const size_t c2 = steps_cap ? 2 * steps_cap : 8;
        datamunge_algorithms_RpnStep* p = (datamunge_algorithms_RpnStep*)datamunge_realloc(*steps, c2 * sizeof *p);
        if (!p) SY_FAIL(DATAMUNGE_NO_MEMORY, "out of memory");
        *steps = p;
        steps_cap = c2;
      }
      datamunge_algorithms_RpnStep* e = &(*steps)[*steps_size];
      e->token = dup_n(tok, tok_n);
      e->stack = (double*)datamunge_alloc(size * sizeof(double));
      e->stack_size = size;
      ++*steps_size;
      if (!e->token || !e->stack) SY_FAIL(DATAMUNGE_NO_MEMORY, "out of memory");
      memcpy(e->stack, stack, size * sizeof(double));
    }
  }
  if (size != 1) SY_FAIL(DATAMUNGE_INVALID_ARGUMENT, "rpn: final arity");
  *out = stack[0];
done:
  datamunge_free(stack);
  return st;
#undef SY_FAIL
#undef SY_TRY
}

datamunge_status datamunge_algorithms_shunting_yard_run(datamunge_text infix, datamunge_algorithms_ShuntingYardOptions o,
                                                        int capture, datamunge_algorithms_ShuntingYardRun* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = convert(infix, o, capture, out);
  if (st == DATAMUNGE_OK) {
    datamunge_algorithms_ShuntingYardOptions eval = o;
    eval.max_bytes = 0;
    st = evaluate(datamunge_text_of(out->postfix), eval, capture ? &out->evaluation : NULL, &out->evaluation_size,
                  &out->value);
  }
  if (st != DATAMUNGE_OK) datamunge_algorithms_ShuntingYardRun_free(out);
  return st;
}

void datamunge_algorithms_ShuntingYardRun_free(datamunge_algorithms_ShuntingYardRun* run) {
  if (!run) return;
  datamunge_free(run->postfix);
  for (size_t i = 0; i < run->conversion_size; ++i) {
    datamunge_free(run->conversion[i].token);
    datamunge_free(run->conversion[i].operators);
    datamunge_free(run->conversion[i].output);
  }
  datamunge_free(run->conversion);
  for (size_t i = 0; i < run->evaluation_size; ++i) {
    datamunge_free(run->evaluation[i].token);
    datamunge_free(run->evaluation[i].stack);
  }
  datamunge_free(run->evaluation);
  memset(run, 0, sizeof *run);
}

datamunge_status datamunge_algorithms_shunting_yard_to_postfix(datamunge_text infix, char** out) {
  datamunge_algorithms_ShuntingYardRun r;
  memset(&r, 0, sizeof r);
  const datamunge_status st = convert(infix, datamunge_algorithms_ShuntingYardOptions_default(), 0, &r);
  if (st == DATAMUNGE_OK) {
    *out = r.postfix;
    r.postfix = NULL;
  }
  datamunge_algorithms_ShuntingYardRun_free(&r);
  return st;
}

datamunge_status datamunge_algorithms_evaluate_rpn(datamunge_text postfix, double* out) {
  return evaluate(postfix, datamunge_algorithms_ShuntingYardOptions_default(), NULL, NULL, out);
}
