/** @file recursive_descent_parser.c
 *  @brief Guarded recursive-descent producer and syntax-tree diagram (C port of the C++
 *         recursive_descent_parser.cpp). */

#include <datamunge/algorithms/recursive_descent_parser.h>

#include <datamunge/base/alloc.h>

#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#define NONE SIZE_MAX

datamunge_algorithms_RecursiveDescentOptions datamunge_algorithms_RecursiveDescentOptions_default(void) {
  datamunge_algorithms_RecursiveDescentOptions o;
  o.max_bytes = 1000000, o.max_depth = 512, o.max_calls = 1000000, o.max_nodes = 1000000;
  return o;
}

void datamunge_algorithms_RecursiveDescentResult_free(datamunge_algorithms_RecursiveDescentResult* r) {
  if (!r) return;
  datamunge_free(r->expression);
  datamunge_free(r->nodes);
  memset(r, 0, sizeof *r);
  r->root = NONE;
}

/** @brief Completed value, node id and source span passed between nonterminals. */
typedef struct value {
  double value; /**< Finite scalar. */
  size_t node;  /**< Captured node, or NONE. */
  size_t begin; /**< Inclusive span start. */
  size_t end;   /**< Exclusive span end. */
} value;

/** @brief Per-call parser state. */
typedef struct parser {
  const char* text;                                 /**< Source bytes. */
  size_t size;                                      /**< Source length. */
  const datamunge_algorithms_RecursiveDescentOptions* o; /**< Policies. */
  int capture;                                      /**< Retain nodes. */
  size_t pos;                                       /**< Next unread byte. */
  size_t depth;                                     /**< Simultaneous grammar frames. */
  size_t capacity;                                  /**< Allocated node slots. */
  datamunge_algorithms_RecursiveDescentResult r;    /**< Accumulated result. */
} parser;

static datamunge_status expr(parser* p, value* out);

/** @brief Admits one grammar frame (the C++ Frame constructor); the caller decrements depth. */
static datamunge_status enter(parser* p) {
  if (p->r.calls == SIZE_MAX || (p->o->max_calls && p->r.calls >= p->o->max_calls) ||
      (p->o->max_depth && p->depth >= p->o->max_depth))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "recursive descent: call/depth policy");
  ++p->r.calls;
  ++p->depth;
  if (p->r.max_depth < p->depth) p->r.max_depth = p->depth;
  return DATAMUNGE_OK;
}

static void skip(parser* p) {
  while (p->pos < p->size && isspace((unsigned char)p->text[p->pos])) ++p->pos;
}

static char peek(parser* p) {
  skip(p);
  return p->pos == p->size ? (char)0 : p->text[p->pos];
}

/** @brief Checks and (when capturing) retains one completed operation. */
static datamunge_status store(parser* p, datamunge_algorithms_RecursiveNodeKind kind, char operation, size_t left,
                              size_t right, size_t begin, size_t end, double v, value* out) {
  size_t node = NONE;
  if (!isfinite(v)) return datamunge_error(DATAMUNGE_OVERFLOW, "recursive descent: nonfinite arithmetic");
  if (p->capture) {
    datamunge_algorithms_RecursiveNode* n;
    if (p->o->max_nodes && p->r.n_nodes >= p->o->max_nodes)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "recursive descent: node policy");
    if (p->r.n_nodes == p->capacity) {
      const size_t cap = p->capacity ? 2 * p->capacity : 16;
      datamunge_algorithms_RecursiveNode* grown;
      if (cap > SIZE_MAX / sizeof *grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "recursive descent: out of memory");
      grown = (datamunge_algorithms_RecursiveNode*)datamunge_realloc(p->r.nodes, cap * sizeof *grown);
      if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "recursive descent: out of memory");
      p->r.nodes = grown, p->capacity = cap;
    }
    node = p->r.n_nodes;
    n = &p->r.nodes[p->r.n_nodes++];
    n->kind = kind, n->operation = operation, n->begin = begin, n->end = end, n->left = left, n->right = right;
    n->value = v;
  }
  out->value = v, out->node = node, out->begin = begin, out->end = end;
  return DATAMUNGE_OK;
}

/** @brief Scans and converts one decimal token. */
static datamunge_status number(parser* p, value* out) {
  size_t begin;
  int point = 0, digit = 0, nonzero = 0;
  double v;
  char small[64];
  char* token = small;
  datamunge_status st = enter(p);
  if (st) return st;
  skip(p);
  begin = p->pos;
  while (p->pos < p->size) {
    const char c = p->text[p->pos];
    if (c >= '0' && c <= '9') {
      digit = 1;
      nonzero |= c != '0';
      ++p->pos;
    } else if (c == '.' && !point) {
      point = 1;
      ++p->pos;
    } else
      break;
  }
  if (!digit) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "recursive descent: expected decimal number");
  {
    const size_t len = p->pos - begin;
    char* end = NULL;
    if (len >= sizeof small) {
      token = (char*)datamunge_alloc(len + 1);
      if (!token) return datamunge_error(DATAMUNGE_NO_MEMORY, "recursive descent: out of memory");
    }
    memcpy(token, p->text + begin, len);
    token[len] = 0;
    v = datamunge_text_strtod(token, &end);
    const bool complete = end == token + len;
    if (token != small) datamunge_free(token);
    /* std::from_chars reports out of range when the result overflows to infinity or underflows
       to zero from a nonzero token; subnormal results are accepted. */
    if (isinf(v) || (v == 0 && nonzero))
      return datamunge_error(DATAMUNGE_OVERFLOW, "recursive descent: decimal outside finite double range");
    if (!complete) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "recursive descent: incomplete decimal token");
  }
  ++p->r.numbers;
  st = store(p, DATAMUNGE_ALGORITHMS_RECURSIVE_NODE_NUMBER, (char)0, NONE, NONE, begin, p->pos, v, out);
  --p->depth;
  return st;
}

/** @brief Parses prefix signs, groups or decimal atoms. */
static datamunge_status factor(parser* p, value* out) {
  char op;
  size_t begin;
  value child;
  datamunge_status st = enter(p);
  if (st) return st;
  op = peek(p);
  begin = p->pos;
  if (op == '+' || op == '-') {
    ++p->pos;
    if ((st = factor(p, &child)) != DATAMUNGE_OK) return st;
    ++p->r.unary_operations;
    st = store(p, DATAMUNGE_ALGORITHMS_RECURSIVE_NODE_UNARY, op, child.node, NONE, begin, child.end,
               op == '-' ? -child.value : child.value, out);
  } else if (op == '(') {
    ++p->pos;
    if ((st = expr(p, &child)) != DATAMUNGE_OK) return st;
    if (peek(p) != ')') return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "recursive descent: expected closing parenthesis");
    ++p->pos;
    ++p->r.groups;
    st = store(p, DATAMUNGE_ALGORITHMS_RECURSIVE_NODE_GROUP, '(', child.node, NONE, begin, p->pos, child.value, out);
  } else
    st = number(p, out);
  --p->depth;
  return st;
}

/** @brief Parses multiplicative left-associative operations. */
static datamunge_status term(parser* p, value* out) {
  value left, right;
  datamunge_status st = enter(p);
  if (st) return st;
  if ((st = factor(p, &left)) != DATAMUNGE_OK) return st;
  for (;;) {
    const char op = peek(p);
    if (op != '*' && op != '/') break;
    ++p->pos;
    if ((st = factor(p, &right)) != DATAMUNGE_OK) return st;
    ++p->r.binary_operations;
    if ((st = store(p, DATAMUNGE_ALGORITHMS_RECURSIVE_NODE_BINARY, op, left.node, right.node, left.begin, right.end,
                    op == '*' ? left.value * right.value : left.value / right.value, &left)) != DATAMUNGE_OK)
      return st;
  }
  *out = left;
  --p->depth;
  return DATAMUNGE_OK;
}

static datamunge_status expr(parser* p, value* out) {
  value left, right;
  datamunge_status st = enter(p);
  if (st) return st;
  if ((st = term(p, &left)) != DATAMUNGE_OK) return st;
  for (;;) {
    const char op = peek(p);
    if (op != '+' && op != '-') break;
    ++p->pos;
    if ((st = term(p, &right)) != DATAMUNGE_OK) return st;
    ++p->r.binary_operations;
    if ((st = store(p, DATAMUNGE_ALGORITHMS_RECURSIVE_NODE_BINARY, op, left.node, right.node, left.begin, right.end,
                    op == '+' ? left.value + right.value : left.value - right.value, &left)) != DATAMUNGE_OK)
      return st;
  }
  *out = left;
  --p->depth;
  return DATAMUNGE_OK;
}

static datamunge_status run(datamunge_text text, const datamunge_algorithms_RecursiveDescentOptions* options, int capture,
                            datamunge_algorithms_RecursiveDescentResult* out) {
  datamunge_algorithms_RecursiveDescentOptions defaults = datamunge_algorithms_RecursiveDescentOptions_default();
  parser p;
  value v;
  datamunge_status st;
  memset(&p, 0, sizeof p);
  p.text = text.size ? text.data : "";
  p.size = text.size;
  p.o = options ? options : &defaults;
  p.capture = capture;
  p.r.root = NONE;
  if (p.o->max_bytes && p.size > p.o->max_bytes)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "recursive descent: byte policy");
  if (p.size && memchr(p.text, 0, p.size))
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "recursive descent: embedded NUL");
  st = expr(&p, &v);
  if (st == DATAMUNGE_OK) {
    skip(&p);
    if (p.pos != p.size) st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "recursive descent: trailing source");
  }
  if (st == DATAMUNGE_OK) {
    p.r.value = v.value;
    p.r.root = v.node;
    st = datamunge_text_dup(datamunge_text_n(p.text, p.size), &p.r.expression);
    if (st == DATAMUNGE_OK) {
      p.r.expression_size = p.size;
      *out = p.r;
      return DATAMUNGE_OK;
    }
  }
  datamunge_algorithms_RecursiveDescentResult_free(&p.r);
  return st;
}

datamunge_status datamunge_algorithms_recursive_descent_run(datamunge_text expression,
                                                            const datamunge_algorithms_RecursiveDescentOptions* options,
                                                            datamunge_algorithms_RecursiveDescentResult* out) {
  return run(expression, options, 0, out);
}

datamunge_status datamunge_algorithms_recursive_descent_trace(datamunge_text expression,
                                                              const datamunge_algorithms_RecursiveDescentOptions* options,
                                                              datamunge_algorithms_RecursiveDescentResult* out) {
  return run(expression, options, 1, out);
}

datamunge_status datamunge_algorithms_recursive_descent_eval(datamunge_text expression, double* out) {
  datamunge_algorithms_RecursiveDescentResult r;
  DATAMUNGE_TRY(run(expression, NULL, 0, &r));
  *out = r.value;
  datamunge_algorithms_RecursiveDescentResult_free(&r);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_recursive_descent_diagram(datamunge_text expression,
                                                                const datamunge_algorithms_RecursiveNode* nodes,
                                                                size_t n, size_t root, size_t max_nodes,
                                                                datamunge_plot_Diagram** out) {
  size_t *parents = NULL, *label_end = NULL, *order = NULL, *stack = NULL, *display_id = NULL, *display_parents = NULL;
  datamunge_text* display_labels = NULL;
  datamunge_text_buffer labels = {0};
  size_t i, count = 0, top = 0;
  datamunge_status st = DATAMUNGE_OK;
  if (!n || root >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "recursive descent diagram: no captured tree");
  if (max_nodes && n > max_nodes) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "recursive descent diagram: node policy");
  if (n > SIZE_MAX / sizeof(size_t) / 2) return datamunge_error(DATAMUNGE_NO_MEMORY, "recursive descent diagram: out of memory");
  parents = (size_t*)datamunge_alloc(n * sizeof *parents);
  label_end = (size_t*)datamunge_alloc(n * sizeof *label_end);
  order = (size_t*)datamunge_alloc(n * sizeof *order);
  stack = (size_t*)datamunge_alloc(2 * n * sizeof *stack);
  display_id = (size_t*)datamunge_alloc(n * sizeof *display_id);
  display_parents = (size_t*)datamunge_alloc(n * sizeof *display_parents);
  display_labels = (datamunge_text*)datamunge_alloc(n * sizeof *display_labels);
  if (!parents || !label_end || !order || !stack || !display_id || !display_parents || !display_labels) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "recursive descent diagram: out of memory");
    goto done;
  }
  for (i = 0; i < n; ++i) parents[i] = NONE;
  for (i = 0; i < n; ++i) {
    const datamunge_algorithms_RecursiveNode* node = &nodes[i];
    if (node->begin > node->end || node->end > expression.size || !isfinite(node->value)) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "recursive descent diagram: span/value");
      goto done;
    }
    if (node->kind == DATAMUNGE_ALGORITHMS_RECURSIVE_NODE_NUMBER) {
      if (node->left != NONE || node->right != NONE) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "recursive descent diagram: number children");
        goto done;
      }
      datamunge_text_append(&labels, datamunge_text_n(expression.data + node->begin, node->end - node->begin));
    } else if (node->kind == DATAMUNGE_ALGORITHMS_RECURSIVE_NODE_UNARY ||
               node->kind == DATAMUNGE_ALGORITHMS_RECURSIVE_NODE_BINARY ||
               node->kind == DATAMUNGE_ALGORITHMS_RECURSIVE_NODE_GROUP) {
      const int binary = node->kind == DATAMUNGE_ALGORITHMS_RECURSIVE_NODE_BINARY;
      size_t c;
      if (node->kind == DATAMUNGE_ALGORITHMS_RECURSIVE_NODE_GROUP)
        datamunge_text_append(&labels, datamunge_text_of("group"));
      else
        datamunge_text_append(&labels, datamunge_text_n(&node->operation, 1));
      if (node->left == NONE || (binary && node->right == NONE) || (!binary && node->right != NONE)) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "recursive descent diagram: child shape");
        goto done;
      }
      for (c = 0; c < 2; ++c) {
        const size_t child = c ? node->right : node->left;
        if (child == NONE) continue;
        if (child >= i || parents[child] != NONE) {
          st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "recursive descent diagram: child ordering/ownership");
          goto done;
        }
        parents[child] = i;
      }
    } else {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "recursive descent diagram: node kind");
      goto done;
    }
    /* std::to_string(double) is "%f". */
    datamunge_text_appendf(&labels, "\nvalue %f", node->value);
    label_end[i] = labels.size;
  }
  if (labels.failed) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "recursive descent diagram: out of memory");
    goto done;
  }
  if (root != n - 1 || parents[root] != NONE) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "recursive descent diagram: root parent");
    goto done;
  }
  /* Preserve operand order while adapting parser postorder to root-first display ids. */
  stack[top++] = root;
  while (top) {
    const size_t id = stack[--top];
    const datamunge_algorithms_RecursiveNode* node = &nodes[id];
    display_id[id] = count;
    order[count++] = id;
    if (node->right != NONE) stack[top++] = node->right;
    if (node->left != NONE) stack[top++] = node->left;
  }
  if (count != n) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "recursive descent diagram: disconnected node");
    goto done;
  }
  for (i = 0; i < n; ++i) {
    const size_t id = order[i], start = id ? label_end[id - 1] : 0;
    display_parents[i] = parents[id] == NONE ? NONE : display_id[parents[id]];
    display_labels[i] = datamunge_text_n(labels.data + start, label_end[id] - start);
  }
  st = datamunge_plot_Diagram_rooted_tree(display_parents, n, display_labels, n,
                                          datamunge_text_of("Actual producing arithmetic syntax tree"), max_nodes, out);
done:
  datamunge_text_buffer_free(&labels);
  datamunge_free(parents);
  datamunge_free(label_end);
  datamunge_free(order);
  datamunge_free(stack);
  datamunge_free(display_id);
  datamunge_free(display_parents);
  datamunge_free(display_labels);
  return st;
}
