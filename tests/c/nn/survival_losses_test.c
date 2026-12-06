/** @file survival_losses_test.c
 *  @brief Execute native Cox and DeepHit formulas with a small C matrix backend. */

#include <datamunge/nn/survival_losses.h>
#include <math.h>

#include "../check.h"

typedef struct block {
  double  values[16];
  int64_t shape[2];
  size_t  rank;
  int     dtype;
} block;

typedef struct workspace {
  block  slots[DATAMUNGE_NN_SURVIVAL_SLOTS];
  block  likelihood[3], prefix[3];
  size_t likelihood_count, prefix_count;
} workspace;

static int64_t rows(const block* b) {
  return b->rank == 2 ? b->shape[0] : 1;
}
static int64_t columns(const block* b) {
  return b->rank > 0 ? b->shape[b->rank - 1] : 1;
}

static double read(const block* b, int64_t row, int64_t col) {
  const int64_t width = columns(b);
  return b->values[(rows(b) == 1 ? 0 : row) * width + (width == 1 ? 0 : col)];
}

static datamunge_status layout(void* user, size_t slot, datamunge_nn_FormulaLayout* out) {
  const block* b = &((workspace*)user)->slots[slot];
  *out           = (datamunge_nn_FormulaLayout){{b->shape, b->rank}, b->dtype};
  return DATAMUNGE_OK;
}

static datamunge_status all_values(void* user, size_t slot, bool* out) {
  const block* b = &((workspace*)user)->slots[slot];
  *out           = true;
  for (int64_t i = 0; i < rows(b) * columns(b); ++i)
    *out = *out && b->values[i] != 0;
  return DATAMUNGE_OK;
}

static block join(const block* parts, size_t count) {
  block out = {{0}, {rows(&parts[0]), 0}, 2, DATAMUNGE_NN_BOOL};
  for (size_t i = 0; i < count; ++i)
    out.shape[1] += columns(&parts[i]);
  for (int64_t row = 0; row < out.shape[0]; ++row) {
    int64_t dest = row * out.shape[1];
    for (size_t i = 0; i < count; ++i)
      for (int64_t col = 0; col < columns(&parts[i]); ++col)
        out.values[dest++] = read(&parts[i], row, col);
  }
  return out;
}

static datamunge_status elementwise(
    const datamunge_nn_SurvivalStep* s,
    const block*                     a,
    const block*                     b,
    const block*                     c,
    block*                           out) {
  out->rank      = a->rank > b->rank ? a->rank : b->rank;
  out->dtype     = a->dtype;
  int64_t height = rows(a) > rows(b) ? rows(a) : rows(b);
  int64_t width  = columns(a) > columns(b) ? columns(a) : columns(b);
  if (s->op == DATAMUNGE_NN_SURVIVAL_WHERE) {
    if (rows(c) > height)
      height = rows(c);
    if (columns(c) > width)
      width = columns(c);
    if (c->rank > out->rank)
      out->rank = c->rank;
  }
  out->shape[0] = out->rank == 2 ? height : width;
  out->shape[1] = width;
  for (int64_t row = 0; row < height; ++row)
    for (int64_t col = 0; col < width; ++col) {
      const double x = read(a, row, col), y = read(b, row, col);
      double       result;
      switch (s->op) {
        case DATAMUNGE_NN_SURVIVAL_GE:
          result = x >= y;
          break;
        case DATAMUNGE_NN_SURVIVAL_GT:
          result = x > y;
          break;
        case DATAMUNGE_NN_SURVIVAL_LE:
          result = x <= y;
          break;
        case DATAMUNGE_NN_SURVIVAL_EQUAL:
          result = x == y;
          break;
        case DATAMUNGE_NN_SURVIVAL_GE_NUMBER:
          result = x >= s->number;
          break;
        case DATAMUNGE_NN_SURVIVAL_LE_NUMBER:
          result = x <= s->number;
          break;
        case DATAMUNGE_NN_SURVIVAL_GT_NUMBER:
          result = x > s->number;
          break;
        case DATAMUNGE_NN_SURVIVAL_EQUAL_NUMBER:
          result = x == s->number;
          break;
        case DATAMUNGE_NN_SURVIVAL_AND:
          result = x != 0 && y != 0;
          break;
        case DATAMUNGE_NN_SURVIVAL_WHERE:
          result = x != 0 ? y : read(c, row, col);
          break;
        case DATAMUNGE_NN_SURVIVAL_WHERE_NUMBER:
          result = x != 0 ? y : s->number;
          break;
        case DATAMUNGE_NN_SURVIVAL_SUBTRACT:
          result = x - y;
          break;
        case DATAMUNGE_NN_SURVIVAL_MULTIPLY:
          result = x * y;
          break;
        case DATAMUNGE_NN_SURVIVAL_DIVIDE:
          result = x / y;
          break;
        case DATAMUNGE_NN_SURVIVAL_DIVIDE_NUMBER:
          result = x / s->number;
          break;
        case DATAMUNGE_NN_SURVIVAL_MAXIMUM:
          result = fmax(x, y);
          break;
        case DATAMUNGE_NN_SURVIVAL_ONES_LIKE:
          result = 1;
          break;
        case DATAMUNGE_NN_SURVIVAL_ZEROS_LIKE:
          result = 0;
          break;
        case DATAMUNGE_NN_SURVIVAL_FULL_LIKE:
          result = s->number;
          break;
        case DATAMUNGE_NN_SURVIVAL_CLIP:
          result = fmin(fmax(x, 0), s->number);
          break;
        case DATAMUNGE_NN_SURVIVAL_LOG:
          result = log(x);
          break;
        case DATAMUNGE_NN_SURVIVAL_EXP:
          result = exp(x);
          break;
        case DATAMUNGE_NN_SURVIVAL_NEGATE:
          result = -x;
          break;
        default:
          return DATAMUNGE_INVALID_ARGUMENT;
      }
      out->values[row * width + col] = result;
    }
  return DATAMUNGE_OK;
}

static datamunge_status apply(void* user, const datamunge_nn_SurvivalStep* s) {
  workspace*    w      = user;
  const block*  a      = &w->slots[s->a];
  const block*  b      = &w->slots[s->b];
  const block*  c      = &w->slots[s->c];
  block         out    = *a;
  const int64_t height = rows(a), width = columns(a);
  switch (s->op) {
    case DATAMUNGE_NN_SURVIVAL_EXPAND:
      out.rank     = 2;
      out.shape[0] = s->integer == 0 ? 1 : width;
      out.shape[1] = s->integer == 0 ? width : 1;
      break;
    case DATAMUNGE_NN_SURVIVAL_BROADCAST:
      out.shape[0] = out.shape[1] = s->integer;
      for (int64_t i = 0; i < s->integer; ++i)
        for (int64_t j = 0; j < s->integer; ++j)
          out.values[i * s->integer + j] = read(a, i, j);
      break;
    case DATAMUNGE_NN_SURVIVAL_CAST_LIKE:
      out.dtype = b->dtype;
      break;
    case DATAMUNGE_NN_SURVIVAL_CAST_INT64:
      out.dtype = DATAMUNGE_NN_INT64;
      for (int64_t i = 0; i < height * width; ++i)
        out.values[i] = trunc(a->values[i]);
      break;
    case DATAMUNGE_NN_SURVIVAL_ARANGE:
      out.rank     = 1;
      out.shape[0] = s->integer;
      for (int64_t i = 0; i < s->integer; ++i)
        out.values[i] = (double)i;
      break;
    case DATAMUNGE_NN_SURVIVAL_SUM:
    case DATAMUNGE_NN_SURVIVAL_MEAN:
      out.rank      = 0;
      out.values[0] = 0;
      for (int64_t i = 0; i < height * width; ++i)
        out.values[0] += a->values[i];
      if (s->op == DATAMUNGE_NN_SURVIVAL_MEAN)
        out.values[0] /= (double)(height * width);
      break;
    case DATAMUNGE_NN_SURVIVAL_SUM_COLUMNS:
    case DATAMUNGE_NN_SURVIVAL_SUM_COLUMNS_KEEP:
    case DATAMUNGE_NN_SURVIVAL_LOGSUMEXP:
      out.rank     = s->op == DATAMUNGE_NN_SURVIVAL_SUM_COLUMNS_KEEP ? 2 : 1;
      out.shape[0] = height;
      out.shape[1] = 1;
      for (int64_t i = 0; i < height; ++i) {
        double sum = 0;
        for (int64_t j = 0; j < width; ++j)
          sum += s->op == DATAMUNGE_NN_SURVIVAL_LOGSUMEXP ? exp(read(a, i, j)) : read(a, i, j);
        out.values[i] = s->op == DATAMUNGE_NN_SURVIVAL_LOGSUMEXP ? log(sum) : sum;
      }
      break;
    case DATAMUNGE_NN_SURVIVAL_APPEND_LIKELIHOOD:
      w->likelihood[w->likelihood_count++] = *a;
      return DATAMUNGE_OK;
    case DATAMUNGE_NN_SURVIVAL_APPEND_PREFIX:
      w->prefix[w->prefix_count++] = *a;
      return DATAMUNGE_OK;
    case DATAMUNGE_NN_SURVIVAL_JOIN_LIKELIHOOD:
      out = join(w->likelihood, w->likelihood_count);
      break;
    case DATAMUNGE_NN_SURVIVAL_JOIN_PREFIX:
      out = join(w->prefix, w->prefix_count);
      break;
    case DATAMUNGE_NN_SURVIVAL_MATMUL_NT:
      out.shape[1] = rows(b);
      for (int64_t i = 0; i < height; ++i)
        for (int64_t j = 0; j < rows(b); ++j) {
          double sum = 0;
          for (int64_t k = 0; k < width; ++k)
            sum += read(a, i, k) * read(b, j, k);
          out.values[i * rows(b) + j] = sum;
        }
      break;
    default:
      DATAMUNGE_TRY(elementwise(s, a, b, c, &out));
      break;
  }
  w->slots[s->dest] = out;
  return DATAMUNGE_OK;
}

int main(void) {
  enum {
    input = DATAMUNGE_NN_SURVIVAL_INPUT,
    time  = DATAMUNGE_NN_SURVIVAL_TIME,
    event = DATAMUNGE_NN_SURVIVAL_EVENT,
    loss  = DATAMUNGE_NN_SURVIVAL_NLL,
    rank  = DATAMUNGE_NN_SURVIVAL_RANKING
  };
  workspace w = {
      .slots =
          {
              [input] = {{0, 0, 0}, {3}, 1, DATAMUNGE_NN_FLOAT64},
              [time]  = {{1, 1, 2}, {3}, 1, DATAMUNGE_NN_FLOAT64},
              [event] = {{1, 1, 0}, {3}, 1, DATAMUNGE_NN_INT64},
          },
  };
  const datamunge_nn_SurvivalBackend backend = {&w, layout, apply, all_values};
  CHECK_OK(datamunge_nn_cox_partial_nll(&backend));
  CHECK(fabs(w.slots[loss].values[0] - log(3.)) < 1e-15);
  w.slots[event].values[0] = w.slots[event].values[1] = 0;
  CHECK_OK(datamunge_nn_cox_partial_nll(&backend));
  CHECK(w.slots[loss].values[0] == 0);

  w.slots[input] =
      (block){{.4, .1, .2, .1, .2, .2, .3, .1, .2, .2}, {2, 5}, 2, DATAMUNGE_NN_FLOAT64};
  w.slots[time]  = (block){{.4, 1.2}, {2}, 1, DATAMUNGE_NN_FLOAT64};
  w.slots[event] = (block){{1, 0}, {2}, 1, DATAMUNGE_NN_INT64};
  CHECK_OK(datamunge_nn_deep_hit_loss(&backend, 2, 2));
  CHECK(fabs(w.slots[loss].values[0] + (log(.4) + log(.2)) / 2) < 1e-15);
  CHECK(fabs(w.slots[rank].values[0] - exp(-.8)) < 1e-15);
  CHECK(w.likelihood_count == 3 && w.prefix_count == 3);
  w.slots[event].values[1] = 3;
  CHECK(datamunge_nn_deep_hit_loss(&backend, 2, 2) == DATAMUNGE_INVALID_ARGUMENT);
  CHECK(w.likelihood_count == 3 && w.prefix_count == 3);
  return check_finish();
}
