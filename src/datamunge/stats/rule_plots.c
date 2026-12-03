/** @file rule_plots.c
 *  @brief Rule tables for rule-based classifiers (C port of rule_plots.cpp).
 */
#include <datamunge/stats/rule_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/table_figure.h>

#include <stdarg.h>
#include <stdint.h>
#include <string.h>

/** @brief Room for one formatted number cell. */
#define NUMBER_SIZE 48
/** @brief Maximum number of columns of a rule table. */
#define MAX_COLS 11

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "rule plots: out of memory"); }

datamunge_stats_RuleListOptions datamunge_stats_RuleListOptions_default(void) {
  datamunge_stats_RuleListOptions o;
  o.title = datamunge_text_of("Rule list");
  o.show_test = false;
  return o;
}

/** @brief Totals of one rule list (C++ `Totals`). */
typedef struct totals {
  size_t n, ok, tn, tok;
} totals;

static datamunge_status get_totals(const datamunge_stats_RuleRow* rules, size_t m, totals* t) {
  size_t i;
  if (m == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_rule_list: no rules");
  t->n = t->ok = t->tn = t->tok = 0;
  for (i = 0; i < m; ++i) {
    const datamunge_stats_RuleRow* r = &rules[i];
    if (r->correct > r->covered || r->test_correct > r->test_covered)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_rule_list: correct exceeds covered");
    t->n += r->covered, t->ok += r->correct, t->tn += r->test_covered, t->tok += r->test_correct;
  }
  if (t->n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_rule_list: no training row is covered");
  return DATAMUNGE_OK;
}

static void accuracy_text(datamunge_text_buffer* b, const totals* t, bool show_test) {
  char v[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_plot_format_value((double)t->ok / (double)t->n, 4, v, sizeof v);
  datamunge_text_appendf(b, "train %s (%zu of %zu)", v, t->ok, t->n);
  if (show_test && t->tn) {
    datamunge_plot_format_value((double)t->tok / (double)t->tn, 4, v, sizeof v);
    datamunge_text_appendf(b, ", test %s (%zu of %zu)", v, t->tok, t->tn);
  }
}

/** @brief Formats a number cell into @p slot and returns its view. */
static datamunge_text number(char* slot, const char* format, ...)
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((format(printf, 2, 3)))
#endif
    ;

static datamunge_text number(char* slot, const char* format, ...) {
  int len;
  va_list args;
  va_start(args, format);
  len = datamunge_text_vsnprintf(slot, NUMBER_SIZE, format, args);
  va_end(args);
  return datamunge_text_n(slot, len < 0 ? 0 : (size_t)len < NUMBER_SIZE ? (size_t)len : NUMBER_SIZE - 1);
}

/** @brief "x.xxx" of c / k, or an en dash when k is 0. */
static datamunge_text acc(char* slot, size_t c, size_t k) {
  if (!k) return datamunge_text_of("\xe2\x80\x93");
  return number(slot, "%.3f", (double)c / (double)k);
}

static datamunge_status rule_table(datamunge_plot_PlotBuilder* p, const datamunge_stats_RuleModelView* models,
                                   size_t n_models, const datamunge_stats_RuleListOptions* o, bool model_column) {
  static const char* const base_header[8] = {"#", "IF", "THEN", "covered", "share", "correct", "accuracy",
                                             "cumulative share"};
  static const char base_right[8] = {1, 0, 0, 1, 1, 1, 1, 1};
  datamunge_text header[MAX_COLS];
  char right[MAX_COLS];
  size_t cols = 0, rows = 0, m, i, q, nlow = 0, row = 0;
  datamunge_text* cells = NULL;
  size_t *sizes = NULL, *low = NULL;
  char* store = NULL;
  datamunge_text_buffer sub = {0};
  datamunge_plot_TableFigureOptions to = datamunge_plot_TableFigureOptions_default();
  datamunge_status st = DATAMUNGE_OK;
  if (model_column) header[cols] = datamunge_text_of("model"), right[cols++] = 0;
  for (i = 0; i < 8; ++i) header[cols] = datamunge_text_of(base_header[i]), right[cols++] = base_right[i];
  if (o->show_test) {
    header[cols] = datamunge_text_of("test covered"), right[cols++] = 1;
    header[cols] = datamunge_text_of("test accuracy"), right[cols++] = 1;
  }
  for (m = 0; m < n_models; ++m) {
    if (models[m].n_rules > SIZE_MAX / (MAX_COLS * NUMBER_SIZE) - rows) return no_memory();
    rows += models[m].n_rules;
  }
  cells = (datamunge_text*)datamunge_alloc(rows * cols * sizeof(datamunge_text) + 1);
  sizes = (size_t*)datamunge_alloc(rows * sizeof(size_t) + 1);
  low = (size_t*)datamunge_alloc(rows * sizeof(size_t) + 1);
  store = (char*)datamunge_alloc(rows * MAX_COLS * NUMBER_SIZE + 1);
  if (!cells || !sizes || !low || !store) {
    st = no_memory();
    goto done;
  }
  for (m = 0; m < n_models; ++m) {
    const datamunge_stats_RuleModelView mv = models[m];
    totals t = {0, 0, 0, 0};
    double overall;
    size_t cum = 0;
    if ((st = get_totals(mv.rules, mv.n_rules, &t)) != DATAMUNGE_OK) goto done;
    overall = (double)t.ok / (double)t.n;
    if (m) datamunge_text_appendf(&sub, " | ");
    if (model_column) {
      datamunge_text_append(&sub, mv.name);
      datamunge_text_appendf(&sub, ": ");
    }
    accuracy_text(&sub, &t, o->show_test);
    for (i = 0; i < mv.n_rules; ++i) {
      const datamunge_stats_RuleRow* r = &mv.rules[i];
      datamunge_text* c = cells + row * cols;
      char* slot = store + row * MAX_COLS * NUMBER_SIZE;
      q = 0;
      cum += r->covered;
      if (model_column) c[q++] = i == 0 ? mv.name : datamunge_text_of("");
      c[q++] = number(slot, "%zu", i + 1), slot += NUMBER_SIZE;
      c[q++] = r->condition;
      c[q++] = r->prediction;
      c[q++] = number(slot, "%zu", r->covered), slot += NUMBER_SIZE;
      c[q++] = number(slot, "%.3f", (double)r->covered / (double)t.n), slot += NUMBER_SIZE;
      c[q++] = number(slot, "%zu", r->correct), slot += NUMBER_SIZE;
      c[q++] = acc(slot, r->correct, r->covered), slot += NUMBER_SIZE;
      c[q++] = number(slot, "%.3f", (double)cum / (double)t.n), slot += NUMBER_SIZE;
      if (o->show_test) {
        c[q++] = number(slot, "%zu", r->test_covered), slot += NUMBER_SIZE;
        c[q++] = acc(slot, r->test_correct, r->test_covered);
      }
      if (r->covered && (double)r->correct / (double)r->covered < overall - 1e-12) low[nlow++] = row;
      sizes[row++] = cols;
    }
  }
  if (nlow)
    datamunge_text_appendf(&sub, "%s", model_column ? " | orange: below the model's accuracy"
                                                    : "; orange: below the overall accuracy");
  if (sub.failed) {
    st = no_memory();
    goto done;
  }
  to.title = o->title;
  to.subtitle = datamunge_text_n(sub.data ? sub.data : "", sub.size);
  to.right_align = right;
  to.n_right_align = cols;
  to.highlight_rows = low;
  to.n_highlight_rows = nlow;
  st = datamunge_plot_table_figure(p, header, cols, cells, sizes, rows, &to);
done:
  datamunge_text_buffer_free(&sub);
  datamunge_free(cells);
  datamunge_free(sizes);
  datamunge_free(low);
  datamunge_free(store);
  return st;
}

datamunge_status datamunge_stats_plot_rule_list(datamunge_plot_PlotBuilder* p, const datamunge_stats_RuleRow* rules,
                                               size_t n, const datamunge_stats_RuleListOptions* options) {
  const datamunge_stats_RuleListOptions o = options ? *options : datamunge_stats_RuleListOptions_default();
  datamunge_stats_RuleModelView model;
  model.name = datamunge_text_of("");
  model.rules = rules;
  model.n_rules = n;
  return rule_table(p, &model, 1, &o, false);
}

datamunge_status datamunge_stats_plot_rule_lists(datamunge_plot_PlotBuilder* p, const datamunge_stats_RuleModelView* models,
                                                size_t n, const datamunge_stats_RuleListOptions* options) {
  const datamunge_stats_RuleListOptions o = options ? *options : datamunge_stats_RuleListOptions_default();
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_rule_lists: no models");
  return rule_table(p, models, n, &o, true);
}

void datamunge_stats_RuleRowList_free(datamunge_stats_RuleRowList* list) {
  size_t i;
  if (!list) return;
  for (i = 0; i < list->size; ++i) {
    datamunge_free((void*)(uintptr_t)list->rows[i].condition.data);
    datamunge_free((void*)(uintptr_t)list->rows[i].prediction.data);
  }
  datamunge_free(list->rows);
  list->rows = NULL, list->size = 0;
}

/** @brief Sets @p out to an owned copy of the printf-formatted text. */
static datamunge_status owned(datamunge_text* out, const char* format, ...)
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((format(printf, 2, 3)))
#endif
    ;

static datamunge_status owned(datamunge_text* out, const char* format, ...) {
  datamunge_text_buffer b = {0};
  char* s = NULL;
  va_list args;
  va_start(args, format);
  datamunge_text_vappendf(&b, format, args);
  va_end(args);
  if (datamunge_text_take(&b, &s) != DATAMUNGE_OK) return no_memory();
  *out = datamunge_text_of(s);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_one_r_rule_rows(const datamunge_algorithms_OneRTrace* t, const datamunge_text* names,
                                                size_t n_names, const datamunge_cvec_i32* tx, size_t n_test,
                                                const int* ty, size_t n_test_labels, datamunge_stats_RuleRowList* out) {
  const datamunge_algorithms_OneRFeature* chosen = NULL;
  const datamunge_algorithms_OneRBucket* buckets;
  size_t f, c, b, i, nb;
  datamunge_status st = DATAMUNGE_OK;
  out->rows = NULL, out->size = 0;
  if (t->model.total == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "one_r_rule_rows: empty model");
  f = t->model.feature;
  if (f >= n_names) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "one_r_rule_rows: no name for the chosen feature");
  if (n_test != n_test_labels)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "one_r_rule_rows: one test label per test row");
  for (c = 0; c < t->candidate_count; ++c)
    if (t->candidates[c].feature == f) chosen = &t->candidates[c];
  if (!chosen)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "one_r_rule_rows: trace has no candidate for the chosen feature");
  buckets = t->buckets + chosen->first_bucket;
  nb = chosen->bucket_count;
  if (nb > SIZE_MAX / sizeof(datamunge_stats_RuleRow) - 1) return no_memory();
  out->rows = (datamunge_stats_RuleRow*)datamunge_alloc((nb + 1) * sizeof(datamunge_stats_RuleRow));
  if (!out->rows) return no_memory();
  for (b = 0; b <= nb; ++b) {
    datamunge_stats_RuleRow* r = &out->rows[b];
    r->condition = datamunge_text_n(NULL, 0), r->prediction = datamunge_text_n(NULL, 0);
    r->covered = r->correct = r->test_covered = r->test_correct = 0;
  }
  out->size = nb + 1;
  for (b = 0; b < nb; ++b) {
    datamunge_stats_RuleRow* r = &out->rows[b];
    datamunge_text_buffer cond = {0};
    char* s = NULL;
    size_t len;
    datamunge_text_append(&cond, names[f]);
    datamunge_text_appendf(&cond, " = %d", buckets[b].value);
    len = cond.size;
    if (datamunge_text_take(&cond, &s) != DATAMUNGE_OK) {
      st = no_memory();
      goto done;
    }
    r->condition = datamunge_text_n(s, len);
    if ((st = owned(&r->prediction, "%d", buckets[b].prediction)) != DATAMUNGE_OK) goto done;
    r->covered = buckets[b].total, r->correct = buckets[b].total - buckets[b].errors;
  }
  if ((st = owned(&out->rows[nb].condition, "otherwise")) != DATAMUNGE_OK) goto done;
  if ((st = owned(&out->rows[nb].prediction, "%d", t->model.default_class)) != DATAMUNGE_OK) goto done;
  for (i = 0; i < n_test; ++i) {
    size_t k = nb;
    int v, pred;
    if (f >= tx[i].size) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "one_r_rule_rows: test row lacks the chosen feature");
      goto done;
    }
    v = datamunge_cvec_i32_get(tx[i], f);
    for (b = 0; b < nb; ++b)
      if (buckets[b].value == v) k = b;
    pred = k == nb ? t->model.default_class : buckets[k].prediction;
    ++out->rows[k].test_covered;
    out->rows[k].test_correct += pred == ty[i];
  }
done:
  if (st != DATAMUNGE_OK) datamunge_stats_RuleRowList_free(out);
  return st;
}
