/** @file expression.c
 *  @brief Reference-counted symbolic expression trees (expression.h).
 *
 *  Literal port of the former header-only C++ Expr. Internal routines return a new reference
 *  or NULL after recording the failure in a Ctx (status plus a literal message), so caught
 *  failures (the tabular integration-by-parts fallback) never touch the thread-local message;
 *  only the public entry points report it. Where the C++ original built a node from two
 *  recursive calls passed as function arguments, the right one ran first (GCC's argument
 *  order); integrate() and the evaluation of powers keep that order because the two calls can
 *  fail with different messages (built-in operators evaluated the left operand first).
 */
#include <datamunge/algebra/expression.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "../base/platform/atomic.h"

typedef datamunge_algebra_ExprNode N;
typedef datamunge_algebra_ExprOp Op;

struct datamunge_algebra_ExprNode {
  DATAMUNGE_ATOMIC(size_t) refs; /**< Reference count. */
  Op op;               /**< Operation. */
  double value;        /**< CONST value. */
  N* left;             /**< Left / only operand (owned reference). */
  N* right;            /**< Right operand (owned reference). */
  N* next;             /**< Release worklist link. */
  size_t name_size;    /**< VAR name length. */
  char name[];         /**< VAR name, NUL-terminated (empty otherwise). */
};

/** @brief Failure record of an internal computation. */
typedef struct Ctx {
  datamunge_text var;      /**< Differentiation/integration variable. */
  datamunge_status status; /**< Failure status (DATAMUNGE_OK while none). */
  const char* message;     /**< Literal failure message. */
} Ctx;

/** @brief Records an allocation failure.  @param c Context.  @return NULL. */
static N* oom(Ctx* c) {
  c->status = DATAMUNGE_NO_MEMORY;
  c->message = "expression: out of memory";
  return NULL;
}

/** @brief Records an invalid-argument failure.  @param c Context.  @param m Message.  @return NULL. */
static N* fail(Ctx* c, const char* m) {
  c->status = DATAMUNGE_INVALID_ARGUMENT;
  c->message = m;
  return NULL;
}

/** @brief Publishes a context failure as the last error.  @param c Context.  @return Its status. */
static datamunge_status report(const Ctx* c) { return datamunge_error(c->status, "%s", c->message); }

/** @brief Allocates a node with one reference.  @return The node or NULL. */
static N* alloc_node(Op op, const char* name, size_t name_size) {
  N* n;
  if (name_size > (size_t)-1 - sizeof(N) - 1) return NULL;
  n = (N*)datamunge_alloc(sizeof(N) + name_size + 1);
  if (!n) return NULL;
  atomic_init(&n->refs, 1);
  n->op = op;
  n->value = 0.0;
  n->left = n->right = n->next = NULL;
  n->name_size = name_size;
  if (name_size) memcpy(n->name, name, name_size);
  n->name[name_size] = '\0';
  return n;
}

void datamunge_algebra_ExprNode_retain(N* node) {
  if (node) atomic_fetch_add_explicit(&node->refs, 1, memory_order_relaxed);
}

/** @brief Drops one reference; returns whether it was the last.  @param n Node. */
static int drop(N* n) { return atomic_fetch_sub_explicit(&n->refs, 1, memory_order_acq_rel) == 1; }

void datamunge_algebra_ExprNode_release(N* node) {
  N* pending;
  if (!node || !drop(node)) return;
  pending = node;
  node->next = NULL;
  while (pending) {
    N* n = pending;
    pending = n->next;
    if (n->left && drop(n->left)) {
      n->left->next = pending;
      pending = n->left;
    }
    if (n->right && drop(n->right)) {
      n->right->next = pending;
      pending = n->right;
    }
    datamunge_free(n);
  }
}

/** @brief A new reference to @p n.  @param n Node.  @return n. */
static N* ret(const N* n) {
  datamunge_algebra_ExprNode_retain((N*)n);
  return (N*)n;
}

/** @brief Constant leaf.  @return New node or NULL. */
static N* mk_const(Ctx* c, double v) {
  N* n = alloc_node(DATAMUNGE_ALGEBRA_EXPR_CONST, NULL, 0);
  if (!n) return oom(c);
  n->value = v;
  return n;
}

/** @brief Variable leaf named @p name.  @return New node or NULL. */
static N* mk_var(Ctx* c, datamunge_text name) {
  N* n = alloc_node(DATAMUNGE_ALGEBRA_EXPR_VAR, name.data, name.size);
  return n ? n : oom(c);
}

/** @brief Unary node consuming @p a (NULL propagates).  @return New node or NULL. */
static N* mk1(Ctx* c, Op op, N* a) {
  N* n;
  if (!a) return NULL;
  n = alloc_node(op, NULL, 0);
  if (!n) {
    datamunge_algebra_ExprNode_release(a);
    return oom(c);
  }
  n->left = a;
  return n;
}

/** @brief Binary node consuming @p a and @p b (a NULL propagates).  @return New node or NULL. */
static N* mk2(Ctx* c, Op op, N* a, N* b) {
  N* n;
  if (!a || !b) {
    datamunge_algebra_ExprNode_release(a);
    datamunge_algebra_ExprNode_release(b);
    return NULL;
  }
  n = alloc_node(op, NULL, 0);
  if (!n) {
    datamunge_algebra_ExprNode_release(a);
    datamunge_algebra_ExprNode_release(b);
    return oom(c);
  }
  n->left = a;
  n->right = b;
  return n;
}

/** @brief Whether @p n is a binary operation.  @param op Operation. */
static int is_binary(Op op) { return op >= DATAMUNGE_ALGEBRA_EXPR_ADD && op <= DATAMUNGE_ALGEBRA_EXPR_POW; }

/** @brief Whether @p n is a unary operation.  @param op Operation. */
static int is_unary(Op op) { return op >= DATAMUNGE_ALGEBRA_EXPR_NEG && op <= DATAMUNGE_ALGEBRA_EXPR_LOG; }

/** @brief Whether @p n is a constant equal to @p v. */
static int is_const(const N* n, double v) { return n->op == DATAMUNGE_ALGEBRA_EXPR_CONST && n->value == v; }

/** @brief Whether @p n is the variable @p var. */
static int is_named(const N* n, datamunge_text var) {
  return n->name_size == var.size && (var.size == 0 || memcmp(n->name, var.data, var.size) == 0);
}

datamunge_status datamunge_algebra_ExprNode_constant(double value, N** out) {
  Ctx c = {{NULL, 0}, DATAMUNGE_OK, ""};
  *out = mk_const(&c, value);
  return *out ? DATAMUNGE_OK : report(&c);
}

datamunge_status datamunge_algebra_ExprNode_variable(datamunge_text name, N** out) {
  Ctx c = {{NULL, 0}, DATAMUNGE_OK, ""};
  *out = mk_var(&c, name);
  return *out ? DATAMUNGE_OK : report(&c);
}

datamunge_status datamunge_algebra_ExprNode_unary(Op op, N* operand, N** out) {
  Ctx c = {{NULL, 0}, DATAMUNGE_OK, ""};
  *out = NULL;
  if (!is_unary(op) || !operand)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "expression: unary node needs a unary op and an operand");
  *out = mk1(&c, op, ret(operand));
  return *out ? DATAMUNGE_OK : report(&c);
}

datamunge_status datamunge_algebra_ExprNode_binary(Op op, N* left, N* right, N** out) {
  Ctx c = {{NULL, 0}, DATAMUNGE_OK, ""};
  *out = NULL;
  if (!is_binary(op) || !left || !right)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "expression: binary node needs a binary op and two operands");
  *out = mk2(&c, op, ret(left), ret(right));
  return *out ? DATAMUNGE_OK : report(&c);
}

Op datamunge_algebra_ExprNode_op(const N* node) { return node->op; }
double datamunge_algebra_ExprNode_value(const N* node) { return node->value; }
datamunge_text datamunge_algebra_ExprNode_name(const N* node) { return datamunge_text_n(node->name, node->name_size); }
N* datamunge_algebra_ExprNode_left(const N* node) { return node->left; }
N* datamunge_algebra_ExprNode_right(const N* node) { return node->right; }

/* ---- evaluation ---------------------------------------------------------------------------- */

/** @brief Variable bindings. */
typedef struct Bindings {
  const datamunge_text* names; /**< Names. */
  const double* values;        /**< Values. */
  size_t count;                /**< Number of bindings. */
} Bindings;

/** @brief Applies a binary operation to two numbers. */
static double apply2(Op op, double a, double b) {
  switch (op) {
    case DATAMUNGE_ALGEBRA_EXPR_ADD: return a + b;
    case DATAMUNGE_ALGEBRA_EXPR_SUB: return a - b;
    case DATAMUNGE_ALGEBRA_EXPR_MUL: return a * b;
    case DATAMUNGE_ALGEBRA_EXPR_DIV: return a / b;
    default: return pow(a, b);
  }
}

/** @brief Applies a unary operation to a number. */
static double apply1(Op op, double a) {
  switch (op) {
    case DATAMUNGE_ALGEBRA_EXPR_NEG: return -a;
    case DATAMUNGE_ALGEBRA_EXPR_SIN: return sin(a);
    case DATAMUNGE_ALGEBRA_EXPR_COS: return cos(a);
    case DATAMUNGE_ALGEBRA_EXPR_EXP: return exp(a);
    default: return log(a);
  }
}

/** @brief Evaluates @p n (left operand first, except the base of a power after its exponent);
 *  on an unbound variable returns its node. */
static const N* eval(const N* n, const Bindings* b, double* out) {
  double l, r;
  const N* bad;
  switch (n->op) {
    case DATAMUNGE_ALGEBRA_EXPR_CONST: *out = n->value; return NULL;
    case DATAMUNGE_ALGEBRA_EXPR_VAR: {
      size_t i;
      for (i = 0; i < b->count; ++i)
        if (is_named(n, b->names[i])) {
          *out = b->values[i];
          return NULL;
        }
      return n;
    }
    default: break;
  }
  if (n->op == DATAMUNGE_ALGEBRA_EXPR_POW) { /* C++ std::pow(eval(l), eval(r)): GCC ran r first */
    if ((bad = eval(n->right, b, &r)) != NULL) return bad;
    if ((bad = eval(n->left, b, &l)) != NULL) return bad;
    *out = pow(l, r);
    return NULL;
  }
  if ((bad = eval(n->left, b, &l)) != NULL) return bad;
  if (is_unary(n->op)) {
    *out = apply1(n->op, l);
    return NULL;
  }
  if ((bad = eval(n->right, b, &r)) != NULL) return bad;
  *out = apply2(n->op, l, r);
  return NULL;
}

datamunge_status datamunge_algebra_ExprNode_evaluate(const N* node, const datamunge_text* names, size_t names_count,
                                                     const double* values, size_t values_count, double* out,
                                                     const N** unbound) {
  Bindings b;
  const N* bad;
  if (unbound) *unbound = NULL;
  if (names_count != values_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "names/values must be the same size");
  b.names = names;
  b.values = values;
  b.count = names_count;
  bad = eval(node, &b, out);
  if (!bad) return DATAMUNGE_OK;
  if (unbound) *unbound = bad;
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "no binding provided for variable '%.*s'", (int)bad->name_size,
                         bad->name);
}

/* ---- differentiation and simplification ---------------------------------------------------- */

/** @brief d/dvar of @p n.  @return New tree or NULL. */
static N* diff(const N* n, Ctx* c) {
  N *dl, *dr;
  switch (n->op) {
    case DATAMUNGE_ALGEBRA_EXPR_CONST: return mk_const(c, 0.0);
    case DATAMUNGE_ALGEBRA_EXPR_VAR: return mk_const(c, is_named(n, c->var) ? 1.0 : 0.0);
    case DATAMUNGE_ALGEBRA_EXPR_POW: {
      double e;
      if (n->right->op != DATAMUNGE_ALGEBRA_EXPR_CONST)
        return fail(c, "differentiation of a non-constant exponent is not supported");
      e = n->right->value;
      if (!(dl = diff(n->left, c))) return NULL;
      /* c * f^(c-1) * f' */
      return mk2(c, DATAMUNGE_ALGEBRA_EXPR_MUL,
                 mk2(c, DATAMUNGE_ALGEBRA_EXPR_MUL, mk_const(c, e),
                     mk2(c, DATAMUNGE_ALGEBRA_EXPR_POW, ret(n->left), mk_const(c, e - 1.0))),
                 dl);
    }
    case DATAMUNGE_ALGEBRA_EXPR_NEG: return mk1(c, DATAMUNGE_ALGEBRA_EXPR_NEG, diff(n->left, c));
    case DATAMUNGE_ALGEBRA_EXPR_SIN:
    case DATAMUNGE_ALGEBRA_EXPR_COS:
    case DATAMUNGE_ALGEBRA_EXPR_EXP:
    case DATAMUNGE_ALGEBRA_EXPR_LOG: {
      N* outer;
      if (!(dl = diff(n->left, c))) return NULL;
      switch (n->op) {
        case DATAMUNGE_ALGEBRA_EXPR_SIN: outer = mk1(c, DATAMUNGE_ALGEBRA_EXPR_COS, ret(n->left)); break;
        case DATAMUNGE_ALGEBRA_EXPR_COS:
          outer = mk1(c, DATAMUNGE_ALGEBRA_EXPR_NEG, mk1(c, DATAMUNGE_ALGEBRA_EXPR_SIN, ret(n->left)));
          break;
        case DATAMUNGE_ALGEBRA_EXPR_EXP: outer = mk1(c, DATAMUNGE_ALGEBRA_EXPR_EXP, ret(n->left)); break;
        default: return mk2(c, DATAMUNGE_ALGEBRA_EXPR_DIV, dl, ret(n->left)); /* f' / f */
      }
      return mk2(c, DATAMUNGE_ALGEBRA_EXPR_MUL, outer, dl);
    }
    default: break; /* ADD, SUB, MUL, DIV */
  }
  if (!(dr = diff(n->right, c))) return NULL;
  if (!(dl = diff(n->left, c))) {
    datamunge_algebra_ExprNode_release(dr);
    return NULL;
  }
  switch (n->op) {
    case DATAMUNGE_ALGEBRA_EXPR_ADD:
    case DATAMUNGE_ALGEBRA_EXPR_SUB: return mk2(c, n->op, dl, dr);
    case DATAMUNGE_ALGEBRA_EXPR_MUL: /* f'g + fg' */
      return mk2(c, DATAMUNGE_ALGEBRA_EXPR_ADD, mk2(c, DATAMUNGE_ALGEBRA_EXPR_MUL, dl, ret(n->right)),
                 mk2(c, DATAMUNGE_ALGEBRA_EXPR_MUL, ret(n->left), dr));
    default: /* (f'g - fg') / (g g) */
      return mk2(c, DATAMUNGE_ALGEBRA_EXPR_DIV,
                 mk2(c, DATAMUNGE_ALGEBRA_EXPR_SUB, mk2(c, DATAMUNGE_ALGEBRA_EXPR_MUL, dl, ret(n->right)),
                     mk2(c, DATAMUNGE_ALGEBRA_EXPR_MUL, ret(n->left), dr)),
                 mk2(c, DATAMUNGE_ALGEBRA_EXPR_MUL, ret(n->right), ret(n->right)));
  }
}

/** @brief Simplified copy of @p n (leaves shared).  @return New reference or NULL. */
static N* simplify(const N* n, Ctx* c) {
  N *l, *r;
  if (n->op == DATAMUNGE_ALGEBRA_EXPR_CONST || n->op == DATAMUNGE_ALGEBRA_EXPR_VAR) return ret(n);
  if (n->right) {
    if (!(l = simplify(n->left, c))) return NULL;
    if (!(r = simplify(n->right, c))) {
      datamunge_algebra_ExprNode_release(l);
      return NULL;
    }
    if (l->op == DATAMUNGE_ALGEBRA_EXPR_CONST && r->op == DATAMUNGE_ALGEBRA_EXPR_CONST) {
      const double v = apply2(n->op, l->value, r->value);
      datamunge_algebra_ExprNode_release(l);
      datamunge_algebra_ExprNode_release(r);
      return mk_const(c, v);
    }
    switch (n->op) {
      case DATAMUNGE_ALGEBRA_EXPR_ADD:
        if (is_const(l, 0.0)) goto keep_r;
        if (is_const(r, 0.0)) goto keep_l;
        break;
      case DATAMUNGE_ALGEBRA_EXPR_SUB:
        if (is_const(r, 0.0)) goto keep_l;
        break;
      case DATAMUNGE_ALGEBRA_EXPR_MUL:
        if (is_const(l, 0.0) || is_const(r, 0.0)) {
          datamunge_algebra_ExprNode_release(l);
          datamunge_algebra_ExprNode_release(r);
          return mk_const(c, 0.0);
        }
        if (is_const(l, 1.0)) goto keep_r;
        if (is_const(r, 1.0)) goto keep_l;
        break;
      case DATAMUNGE_ALGEBRA_EXPR_DIV:
        if (is_const(r, 1.0)) goto keep_l;
        break;
      case DATAMUNGE_ALGEBRA_EXPR_POW:
        if (is_const(r, 1.0)) goto keep_l;
        if (is_const(r, 0.0)) {
          datamunge_algebra_ExprNode_release(l);
          datamunge_algebra_ExprNode_release(r);
          return mk_const(c, 1.0);
        }
        break;
      default: break;
    }
    return mk2(c, n->op, l, r);
  keep_l:
    datamunge_algebra_ExprNode_release(r);
    return l;
  keep_r:
    datamunge_algebra_ExprNode_release(l);
    return r;
  }
  if (!(l = simplify(n->left, c))) return NULL;
  if (l->op == DATAMUNGE_ALGEBRA_EXPR_CONST) {
    const double v = apply1(n->op, l->value);
    datamunge_algebra_ExprNode_release(l);
    return mk_const(c, v);
  }
  return mk1(c, n->op, l);
}

datamunge_status datamunge_algebra_ExprNode_differentiate(const N* node, datamunge_text var, N** out) {
  Ctx c = {{NULL, 0}, DATAMUNGE_OK, ""};
  c.var = var;
  *out = diff(node, &c);
  return *out ? DATAMUNGE_OK : report(&c);
}

datamunge_status datamunge_algebra_ExprNode_simplify(const N* node, N** out) {
  Ctx c = {{NULL, 0}, DATAMUNGE_OK, ""};
  *out = simplify(node, &c);
  return *out ? DATAMUNGE_OK : report(&c);
}

/* ---- integration --------------------------------------------------------------------------- */

/** @brief Whether @p n mentions the variable c->var. */
static int contains_var(const N* n, datamunge_text var) {
  switch (n->op) {
    case DATAMUNGE_ALGEBRA_EXPR_CONST: return 0;
    case DATAMUNGE_ALGEBRA_EXPR_VAR: return is_named(n, var);
    default:
      if (is_unary(n->op)) return contains_var(n->left, var);
      return contains_var(n->left, var) || contains_var(n->right, var);
  }
}

/** @brief @p n with every Var(c->var) replaced by Const(@p value).  @return New tree or NULL. */
static N* substitute_const(const N* n, Ctx* c, double value) {
  N *l, *r;
  if (n->op == DATAMUNGE_ALGEBRA_EXPR_VAR) return is_named(n, c->var) ? mk_const(c, value) : ret(n);
  if (n->op == DATAMUNGE_ALGEBRA_EXPR_CONST) return ret(n);
  if (n->right) {
    if (!(r = substitute_const(n->right, c, value))) return NULL;
    if (!(l = substitute_const(n->left, c, value))) {
      datamunge_algebra_ExprNode_release(r);
      return NULL;
    }
    return mk2(c, n->op, l, r);
  }
  return mk1(c, n->op, substitute_const(n->left, c, value));
}

/** @brief Whether @p n is a*var + b (see the C++ try_linear_form).
 *  @return 1 with @p a and @p b set, 0 if not affine, -1 on failure (recorded in @p c). */
static int linear_form(const N* n, Ctx* c, double* a, double* b) {
  N *d, *s, *t;
  if (!(t = diff(n, c))) return -1;
  d = simplify(t, c);
  datamunge_algebra_ExprNode_release(t);
  if (!d) return -1;
  if (d->op != DATAMUNGE_ALGEBRA_EXPR_CONST) {
    datamunge_algebra_ExprNode_release(d);
    return 0;
  }
  *a = d->value;
  datamunge_algebra_ExprNode_release(d);
  if (!(t = substitute_const(n, c, 0.0))) return -1;
  s = simplify(t, c);
  datamunge_algebra_ExprNode_release(t);
  if (!s) return -1;
  if (s->op != DATAMUNGE_ALGEBRA_EXPR_CONST) {
    datamunge_algebra_ExprNode_release(s);
    return 0;
  }
  *b = s->value;
  datamunge_algebra_ExprNode_release(s);
  return 1;
}

enum { MAX_INTEGRATION_BY_PARTS_TERMS = 15 };

static N* integrate(const N* n, Ctx* c);

/** @brief Clears a caught invalid-argument failure.  @return 1 if it was one, else 0. */
static int catch_invalid(Ctx* c) {
  if (c->status != DATAMUNGE_INVALID_ARGUMENT) return 0;
  c->status = DATAMUNGE_OK;
  return 1;
}

/** @brief Tabular integration by parts of p * t (see the C++ try_tabular_by_parts).
 *  @return 1 with @p out set, 0 if the method does not apply, -1 on failure. */
static int tabular_by_parts(const N* p, const N* t, Ctx* c, N** out) {
  N *t_integral, *p_i, *result = NULL;
  double sign = 1.0;
  int i;
  if (!(t_integral = integrate(t, c))) return catch_invalid(c) ? 0 : -1;
  p_i = ret(p);
  for (i = 0; i < MAX_INTEGRATION_BY_PARTS_TERMS; ++i) {
    N *signed_p, *term, *d, *p_next, *next_integral;
    signed_p = sign > 0.0 ? ret(p_i) : mk1(c, DATAMUNGE_ALGEBRA_EXPR_NEG, ret(p_i));
    term = mk2(c, DATAMUNGE_ALGEBRA_EXPR_MUL, signed_p, ret(t_integral));
    if (!term) goto failed;
    result = result ? mk2(c, DATAMUNGE_ALGEBRA_EXPR_ADD, result, term) : term;
    if (!result) goto failed;
    if (!(d = diff(p_i, c))) goto failed;
    p_next = simplify(d, c);
    datamunge_algebra_ExprNode_release(d);
    if (!p_next) goto failed;
    if (is_const(p_next, 0.0)) {
      datamunge_algebra_ExprNode_release(p_next);
      datamunge_algebra_ExprNode_release(p_i);
      datamunge_algebra_ExprNode_release(t_integral);
      *out = result;
      return 1;
    }
    next_integral = integrate(t_integral, c);
    if (!next_integral) {
      datamunge_algebra_ExprNode_release(p_next);
      if (catch_invalid(c)) break;
      goto failed;
    }
    datamunge_algebra_ExprNode_release(t_integral);
    t_integral = next_integral;
    datamunge_algebra_ExprNode_release(p_i);
    p_i = p_next;
    sign = -sign;
  }
  datamunge_algebra_ExprNode_release(result);
  datamunge_algebra_ExprNode_release(p_i);
  datamunge_algebra_ExprNode_release(t_integral);
  return 0;
failed:
  datamunge_algebra_ExprNode_release(result);
  datamunge_algebra_ExprNode_release(p_i);
  datamunge_algebra_ExprNode_release(t_integral);
  return -1;
}

/** @brief Antiderivative of @p n with respect to c->var.  @return New tree or NULL. */
static N* integrate(const N* n, Ctx* c) {
  double a = 0.0, b = 0.0;
  int k;
  if (!contains_var(n, c->var)) return mk2(c, DATAMUNGE_ALGEBRA_EXPR_MUL, ret(n), mk_var(c, c->var));

  switch (n->op) {
    case DATAMUNGE_ALGEBRA_EXPR_CONST:
    case DATAMUNGE_ALGEBRA_EXPR_VAR:
      return mk2(c, DATAMUNGE_ALGEBRA_EXPR_DIV, mk2(c, DATAMUNGE_ALGEBRA_EXPR_POW, ret(n), mk_const(c, 2.0)),
                 mk_const(c, 2.0));
    case DATAMUNGE_ALGEBRA_EXPR_ADD:
    case DATAMUNGE_ALGEBRA_EXPR_SUB: {
      N *l, *r;
      if (!(r = integrate(n->right, c))) return NULL;
      if (!(l = integrate(n->left, c))) {
        datamunge_algebra_ExprNode_release(r);
        return NULL;
      }
      return mk2(c, n->op, l, r);
    }
    case DATAMUNGE_ALGEBRA_EXPR_NEG: return mk1(c, DATAMUNGE_ALGEBRA_EXPR_NEG, integrate(n->left, c));
    case DATAMUNGE_ALGEBRA_EXPR_MUL: {
      N* out = NULL;
      if (!contains_var(n->left, c->var))
        return mk2(c, DATAMUNGE_ALGEBRA_EXPR_MUL, ret(n->left), integrate(n->right, c));
      if (!contains_var(n->right, c->var))
        return mk2(c, DATAMUNGE_ALGEBRA_EXPR_MUL, integrate(n->left, c), ret(n->right));
      if ((k = tabular_by_parts(n->left, n->right, c, &out)) != 0) return k > 0 ? out : NULL;
      if ((k = tabular_by_parts(n->right, n->left, c, &out)) != 0) return k > 0 ? out : NULL;
      return fail(c, "Expr::integrate: unsupported product of two var-dependent factors");
    }
    case DATAMUNGE_ALGEBRA_EXPR_DIV:
      if (!contains_var(n->right, c->var))
        return mk2(c, DATAMUNGE_ALGEBRA_EXPR_DIV, integrate(n->left, c), ret(n->right));
      if (!contains_var(n->left, c->var)) {
        if ((k = linear_form(n->right, c, &a, &b)) < 0) return NULL;
        if (k && a != 0.0)
          return mk2(c, DATAMUNGE_ALGEBRA_EXPR_MUL, mk2(c, DATAMUNGE_ALGEBRA_EXPR_DIV, ret(n->left), mk_const(c, a)),
                     mk1(c, DATAMUNGE_ALGEBRA_EXPR_LOG, ret(n->right)));
      }
      return fail(c, "Expr::integrate: division by a non-constant, non-affine denominator is not supported");
    case DATAMUNGE_ALGEBRA_EXPR_POW: {
      double e;
      if (n->right->op != DATAMUNGE_ALGEBRA_EXPR_CONST)
        return fail(c, "Expr::integrate: integration of a non-constant exponent is not supported");
      if ((k = linear_form(n->left, c, &a, &b)) < 0) return NULL;
      if (!k) return fail(c, "Expr::integrate: power of a non-affine base is not supported");
      e = n->right->value;
      if (e == -1.0)
        return mk2(c, DATAMUNGE_ALGEBRA_EXPR_DIV, mk1(c, DATAMUNGE_ALGEBRA_EXPR_LOG, ret(n->left)), mk_const(c, a));
      return mk2(c, DATAMUNGE_ALGEBRA_EXPR_DIV,
                 mk2(c, DATAMUNGE_ALGEBRA_EXPR_POW, ret(n->left), mk_const(c, e + 1.0)), mk_const(c, a * (e + 1.0)));
    }
    case DATAMUNGE_ALGEBRA_EXPR_SIN:
      if ((k = linear_form(n->left, c, &a, &b)) < 0) return NULL;
      if (!k) return fail(c, "Expr::integrate: sin of a non-affine argument is not supported");
      return mk2(c, DATAMUNGE_ALGEBRA_EXPR_DIV,
                 mk1(c, DATAMUNGE_ALGEBRA_EXPR_NEG, mk1(c, DATAMUNGE_ALGEBRA_EXPR_COS, ret(n->left))), mk_const(c, a));
    case DATAMUNGE_ALGEBRA_EXPR_COS:
      if ((k = linear_form(n->left, c, &a, &b)) < 0) return NULL;
      if (!k) return fail(c, "Expr::integrate: cos of a non-affine argument is not supported");
      return mk2(c, DATAMUNGE_ALGEBRA_EXPR_DIV, mk1(c, DATAMUNGE_ALGEBRA_EXPR_SIN, ret(n->left)), mk_const(c, a));
    case DATAMUNGE_ALGEBRA_EXPR_EXP:
      if ((k = linear_form(n->left, c, &a, &b)) < 0) return NULL;
      if (!k) return fail(c, "Expr::integrate: exp of a non-affine argument is not supported");
      return mk2(c, DATAMUNGE_ALGEBRA_EXPR_DIV, mk1(c, DATAMUNGE_ALGEBRA_EXPR_EXP, ret(n->left)), mk_const(c, a));
    case DATAMUNGE_ALGEBRA_EXPR_LOG:
      if ((k = linear_form(n->left, c, &a, &b)) < 0) return NULL;
      if (!k) return fail(c, "Expr::integrate: log of a non-affine argument is not supported");
      /* (u / a) * (log(u) - 1) */
      return mk2(c, DATAMUNGE_ALGEBRA_EXPR_MUL, mk2(c, DATAMUNGE_ALGEBRA_EXPR_DIV, ret(n->left), mk_const(c, a)),
                 mk2(c, DATAMUNGE_ALGEBRA_EXPR_SUB, mk1(c, DATAMUNGE_ALGEBRA_EXPR_LOG, ret(n->left)),
                     mk_const(c, 1.0)));
  }
  return fail(c, "unreachable");
}

datamunge_status datamunge_algebra_ExprNode_integrate(const N* node, datamunge_text var, N** out) {
  Ctx c = {{NULL, 0}, DATAMUNGE_OK, ""};
  c.var = var;
  *out = integrate(node, &c);
  return *out ? DATAMUNGE_OK : report(&c);
}

/* ---- text ---------------------------------------------------------------------------------- */

/** @brief Appends @p value like `std::ostream << double` in the classic locale ("%.6g"). */
static void append_number(datamunge_text_buffer* buf, double value) {
  datamunge_text_appendf(buf, "%.6g", value);
}

/** @brief Appends the text of @p n. */
static void append_expr(datamunge_text_buffer* buf, const N* n) {
  const char* infix = NULL;
  const char* prefix = NULL;
  if (buf->failed) return;
  switch (n->op) {
    case DATAMUNGE_ALGEBRA_EXPR_CONST: append_number(buf, n->value); return;
    case DATAMUNGE_ALGEBRA_EXPR_VAR: datamunge_text_append(buf, datamunge_text_n(n->name, n->name_size)); return;
    case DATAMUNGE_ALGEBRA_EXPR_ADD: infix = " + "; break;
    case DATAMUNGE_ALGEBRA_EXPR_SUB: infix = " - "; break;
    case DATAMUNGE_ALGEBRA_EXPR_MUL: infix = " * "; break;
    case DATAMUNGE_ALGEBRA_EXPR_DIV: infix = " / "; break;
    case DATAMUNGE_ALGEBRA_EXPR_POW: infix = " ^ "; break;
    case DATAMUNGE_ALGEBRA_EXPR_NEG: prefix = "-("; break;
    case DATAMUNGE_ALGEBRA_EXPR_SIN: prefix = "sin("; break;
    case DATAMUNGE_ALGEBRA_EXPR_COS: prefix = "cos("; break;
    case DATAMUNGE_ALGEBRA_EXPR_EXP: prefix = "exp("; break;
    case DATAMUNGE_ALGEBRA_EXPR_LOG: prefix = "log("; break;
  }
  datamunge_text_append(buf, datamunge_text_of(prefix ? prefix : "("));
  append_expr(buf, n->left);
  if (infix) {
    datamunge_text_append(buf, datamunge_text_of(infix));
    append_expr(buf, n->right);
  }
  datamunge_text_append(buf, datamunge_text_of(")"));
}

datamunge_status datamunge_algebra_ExprNode_to_string(const N* node, char** out, size_t* size) {
  datamunge_text_buffer buf = {0};
  size_t n;
  append_expr(&buf, node);
  n = buf.size;
  if (datamunge_text_take(&buf, out) != DATAMUNGE_OK)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "expression: out of memory");
  if (size) *size = n;
  return DATAMUNGE_OK;
}
