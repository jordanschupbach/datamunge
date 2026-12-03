/** @file pratt_parser.c
 *  @brief Recursive precedence-climbing evaluator with checked work, depth and history caps
 *         (see pratt_parser.h). */
#include <datamunge/algorithms/pratt_parser.h>
#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/** @brief Evaluator state. */
typedef struct pp_ctx {
  const char* text;
  size_t size;
  datamunge_algorithms_PrattOptions options;
  datamunge_algorithms_PrattTrace* out;
  bool capture;
  size_t pos, depth, event_cap;
} pp_ctx;

/** @brief Admits one frame/event action. */
static datamunge_status pp_tick(pp_ctx* c) {
  datamunge_algorithms_PrattRun* r = &c->out->run;
  if (r->operations == SIZE_MAX || (c->options.max_operations && r->operations >= c->options.max_operations))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "pratt work cap");
  ++r->operations;
  return DATAMUNGE_OK;
}

/** @brief Records a completed event. */
static datamunge_status pp_record(pp_ctx* c, datamunge_algorithms_PrattEvent e) {
  DATAMUNGE_TRY(pp_tick(c));
  e.end = c->pos;
  e.depth = c->depth;
  if (c->capture) {
    datamunge_algorithms_PrattTrace* t = c->out;
    if (c->options.max_trace_records && t->event_count >= c->options.max_trace_records)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "pratt trace cap");
    if (t->event_count == c->event_cap) {
      const size_t grow = c->event_cap ? c->event_cap * 2 : 16;
      if (grow > SIZE_MAX / sizeof *t->events) return datamunge_error(DATAMUNGE_NO_MEMORY, "pratt: out of memory");
      datamunge_algorithms_PrattEvent* p =
          (datamunge_algorithms_PrattEvent*)datamunge_realloc(t->events, grow * sizeof *p);
      if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "pratt: out of memory");
      t->events = p;
      c->event_cap = grow;
    }
    t->events[t->event_count++] = e;
  }
  return DATAMUNGE_OK;
}

/** @brief Enters a recursive frame. */
static datamunge_status pp_enter(pp_ctx* c) {
  DATAMUNGE_TRY(pp_tick(c));
  if (c->depth == SIZE_MAX || (c->options.max_depth && c->depth >= c->options.max_depth))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "pratt depth cap");
  ++c->depth;
  if (c->depth > c->out->run.maximum_depth) c->out->run.maximum_depth = c->depth;
  return DATAMUNGE_OK;
}

static void pp_whitespace(pp_ctx* c) {
  while (c->pos < c->size && isspace((unsigned char)c->text[c->pos])) ++c->pos;
}

static char pp_peek(pp_ctx* c) {
  pp_whitespace(c);
  return c->pos < c->size ? c->text[c->pos] : '\0';
}

static int pp_lbp(char op) {
  switch (op) {
    case '+':
    case '-': return 10;
    case '*':
    case '/': return 20;
    case '^': return 30;
    default: return 0;
  }
}

static int pp_rbp(char op) { return op == '^' ? 29 : pp_lbp(op); }

static datamunge_status pp_finite(double v, double* out) {
  if (!isfinite(v)) return datamunge_error(DATAMUNGE_OVERFLOW, "pratt nonfinite arithmetic");
  *out = v;
  return DATAMUNGE_OK;
}

/** @brief Builds an event with the given fields (end/depth filled by pp_record). */
static datamunge_algorithms_PrattEvent pp_event(datamunge_algorithms_PrattEventKind kind, size_t offset, int minimum,
                                                char op, int left, int right, bool descend, double lhs, double rhs,
                                                double value) {
  datamunge_algorithms_PrattEvent e;
  memset(&e, 0, sizeof e);
  e.kind = kind;
  e.offset = offset;
  e.minimum_binding_power = minimum;
  e.op = op;
  e.left_binding_power = left;
  e.right_binding_power = right;
  e.descend = descend;
  e.lhs = lhs;
  e.rhs = rhs;
  e.value = value;
  return e;
}

static datamunge_status pp_atom(pp_ctx* c, double* out);
static datamunge_status pp_expression(pp_ctx* c, int minimum, double* out);

/** @brief Parses one binding context (frame body). */
static datamunge_status pp_expression_body(pp_ctx* c, int minimum, double* out) {
  double lhs = 0;
  DATAMUNGE_TRY(pp_atom(c, &lhs));
  for (;;) {
    const char op = pp_peek(c);
    const size_t offset = c->pos;
    const int left = pp_lbp(op), right = pp_rbp(op);
    const bool descend = left != 0 && left > minimum;
    ++c->out->run.binding_checks;
    DATAMUNGE_TRY(pp_record(
        c, pp_event(DATAMUNGE_ALGORITHMS_PRATT_BINDING, offset, minimum, op, left, right, descend, 0, 0, 0)));
    if (!descend) break;
    ++c->pos;
    double rhs = 0;
    DATAMUNGE_TRY(pp_expression(c, right, &rhs));
    const double before = lhs;
    switch (op) {
      case '+': DATAMUNGE_TRY(pp_finite(lhs + rhs, &lhs)); break;
      case '-': DATAMUNGE_TRY(pp_finite(lhs - rhs, &lhs)); break;
      case '*': DATAMUNGE_TRY(pp_finite(lhs * rhs, &lhs)); break;
      case '/': DATAMUNGE_TRY(pp_finite(lhs / rhs, &lhs)); break;
      case '^': DATAMUNGE_TRY(pp_finite(pow(lhs, rhs), &lhs)); break;
      default: break;
    }
    ++c->out->run.infix_operations;
    DATAMUNGE_TRY(pp_record(
        c, pp_event(DATAMUNGE_ALGORITHMS_PRATT_INFIX, offset, minimum, op, left, right, true, before, rhs, lhs)));
  }
  *out = lhs;
  return DATAMUNGE_OK;
}

/** @brief Parses one binding context inside its own frame. */
static datamunge_status pp_expression(pp_ctx* c, int minimum, double* out) {
  DATAMUNGE_TRY(pp_enter(c));
  const datamunge_status st = pp_expression_body(c, minimum, out);
  --c->depth;
  return st;
}

/** @brief Converts the decimal token [begin, end) like std::stod. */
static datamunge_status pp_convert(pp_ctx* c, size_t begin, size_t end, double* out) {
  const size_t len = end - begin;
  char* buf = (char*)datamunge_alloc(len + 1);
  if (!buf) return datamunge_error(DATAMUNGE_NO_MEMORY, "pratt: out of memory");
  memcpy(buf, c->text + begin, len);
  buf[len] = '\0';
  char* stop = buf;
  const int saved = errno;
  errno = 0;
  const double value = datamunge_text_strtod(buf, &stop); /* '.' whatever the locale */
  const int err = errno;
  errno = saved;
  const size_t consumed = (size_t)(stop - buf);
  datamunge_free(buf);
  if (consumed == 0 || err == ERANGE) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "pratt decimal conversion failed");
  if (consumed != len || !isfinite(value))
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "pratt incomplete decimal conversion");
  *out = value;
  return DATAMUNGE_OK;
}

/** @brief Parses a number, prefix atom or group (frame body). */
static datamunge_status pp_atom_body(pp_ctx* c, double* out) {
  const char ch0 = pp_peek(c);
  const size_t offset = c->pos;
  if (ch0 == '(') {
    ++c->pos;
    double value = 0;
    DATAMUNGE_TRY(pp_expression(c, 0, &value));
    if (pp_peek(c) != ')') return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "pratt expected closing parenthesis");
    ++c->pos;
    ++c->out->run.groups;
    DATAMUNGE_TRY(pp_record(c, pp_event(DATAMUNGE_ALGORITHMS_PRATT_GROUP, offset, 0, '(', 0, 0, false, 0, 0, value)));
    *out = value;
    return DATAMUNGE_OK;
  }
  if (ch0 == '+' || ch0 == '-') {
    ++c->pos;
    double operand = 0;
    DATAMUNGE_TRY(pp_atom(c, &operand));
    const double value = ch0 == '-' ? -operand : operand;
    ++c->out->run.prefix_operations;
    DATAMUNGE_TRY(
        pp_record(c, pp_event(DATAMUNGE_ALGORITHMS_PRATT_PREFIX, offset, 0, ch0, 0, 0, false, 0, operand, value)));
    *out = value;
    return DATAMUNGE_OK;
  }
  const size_t begin = c->pos;
  bool dot = false, digit = false;
  while (c->pos < c->size) {
    const char ch = c->text[c->pos];
    if (ch >= '0' && ch <= '9') {
      digit = true;
      ++c->pos;
    } else if (ch == '.' && !dot) {
      dot = true;
      ++c->pos;
    } else {
      break;
    }
  }
  if (!digit) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "pratt expected decimal number");
  double value = 0;
  DATAMUNGE_TRY(pp_convert(c, begin, c->pos, &value));
  ++c->out->run.numbers;
  DATAMUNGE_TRY(pp_record(c, pp_event(DATAMUNGE_ALGORITHMS_PRATT_NUMBER, begin, 0, 0, 0, 0, false, 0, 0, value)));
  *out = value;
  return DATAMUNGE_OK;
}

/** @brief Parses an atom inside its own frame. */
static datamunge_status pp_atom(pp_ctx* c, double* out) {
  DATAMUNGE_TRY(pp_enter(c));
  const datamunge_status st = pp_atom_body(c, out);
  --c->depth;
  return st;
}

/** @brief Evaluates the whole input. */
static datamunge_status pp_run(const char* expression, size_t n, datamunge_algorithms_PrattOptions options,
                               bool capture, datamunge_algorithms_PrattTrace* out) {
  memset(out, 0, sizeof *out);
  if (n && memchr(expression, 0, n)) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "pratt embedded NUL");
  pp_ctx c = {expression, n, options, out, capture, 0, 0, 0};
  double value = 0;
  DATAMUNGE_TRY(pp_expression(&c, 0, &value));
  out->run.value = value;
  pp_whitespace(&c);
  if (c.pos != n) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "pratt trailing bytes");
  out->run.bytes_consumed = c.pos;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_pratt_run(const char* expression, size_t n,
                                                datamunge_algorithms_PrattOptions options,
                                                datamunge_algorithms_PrattRun* out) {
  datamunge_algorithms_PrattTrace t;
  const datamunge_status st = pp_run(expression, n, options, false, &t);
  *out = t.run;
  return st;
}

datamunge_status datamunge_algorithms_pratt_trace(const char* expression, size_t n,
                                                  datamunge_algorithms_PrattOptions options,
                                                  datamunge_algorithms_PrattTrace* out) {
  const datamunge_status st = pp_run(expression, n, options, true, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_PrattTrace_free(out);
  return st;
}

void datamunge_algorithms_PrattTrace_free(datamunge_algorithms_PrattTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->events);
  memset(trace, 0, sizeof *trace);
}
