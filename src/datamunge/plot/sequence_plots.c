/** @file sequence_plots.c
 *  @brief Sequence losses and diagnostic plot layouts.
 */
#include <datamunge/plot/sequence_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/heatmap.h>

#include <fenv.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Dark green for matching predictions. */
static const datamunge_plot_RGB green = {22, 163, 74, 1};
/** @brief Dark red for wrong predictions and attention outlines. */
static const datamunge_plot_RGB red = {220, 38, 38, 1};
/** @brief Muted slate for token row labels. */
static const datamunge_plot_RGB slate = {100, 116, 139, 1};
/** @brief Default ink used by Diagram labels. */
static const datamunge_plot_RGB ink = {15, 23, 42, 1};

datamunge_status datamunge_plot_token_losses(const datamunge_cvec_f64* logits, size_t rows,
    const int* targets, size_t count, double* out) {
  if (rows != count || (count && (!logits || !targets || !out)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "token_losses: one target per position");
  for (size_t t = 0; t < count; ++t) {
    const datamunge_cvec_f64 row = logits[t];
    if (!row.data || targets[t] < 0 || (size_t)targets[t] >= row.size)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "token_losses: target out of range");
    double largest = -INFINITY;
    for (size_t j = 0; j < row.size; ++j) {
      const double value = datamunge_cvec_f64_get(row, j);
      if (!isfinite(value)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "token_losses: scores must be finite");
      if (largest < value) largest = value;
    }
    double sum = 0;
    for (size_t j = 0; j < row.size; ++j) sum += exp(datamunge_cvec_f64_get(row, j) - largest);
    out[t] = largest + log(sum) - datamunge_cvec_f64_get(row, (size_t)targets[t]);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_alignment_on_expected(const datamunge_cvec_f64* weights, size_t rows,
    const int* expected, size_t count, double* out) {
  if (rows != count || !out || (count && (!weights || !expected)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "alignment_on_expected: one expectation per output position");
  double sum = 0;
  size_t used = 0;
  for (size_t t = 0; t < count; ++t) {
    if (expected[t] < 0) continue;
    if (!weights[t].data || (size_t)expected[t] >= weights[t].size)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "alignment_on_expected: expected index out of range");
    sum += datamunge_cvec_f64_get(weights[t], (size_t)expected[t]);
    ++used;
  }
  *out = used ? sum / (double)used : NAN;
  return DATAMUNGE_OK;
}

/** @brief Compares a prediction with its corresponding target using the complete token bytes. */
static bool token_matches(const datamunge_plot_TokenSequences* example, size_t index) {
  if (index >= example->target.count || index >= example->predicted.count) return false;
  const datamunge_text predicted = example->predicted.tokens[index], target = example->target.tokens[index];
  return predicted.size == target.size && (!target.size || !memcmp(predicted.data, target.data, target.size));
}

/** @brief Returns the rows of one diagram block in drawing order. */
static void token_lists(const datamunge_plot_TokenSequences* example, datamunge_plot_TokenList lists[3]) {
  lists[0] = example->input;
  lists[1] = example->target;
  lists[2] = example->predicted;
}

/** @brief Finds the largest token count and measures the common box width. */
static datamunge_status token_grid(const datamunge_plot_TokenSequences* examples, size_t count,
    double* columns, double* cell) {
  size_t longest = 1, targets = 0;
  for (size_t i = 0; i < count; ++i) {
    if (!examples[i].target.count)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_token_comparison: empty target");
    if (examples[i].target.count > SIZE_MAX - targets)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot_token_comparison: too many target tokens");
    targets += examples[i].target.count;
    datamunge_plot_TokenList lists[3];
    token_lists(&examples[i], lists);
    for (size_t l = 0; l < 3; ++l) {
      if (lists[l].count && !lists[l].tokens)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_token_comparison: missing token list");
      if (longest < lists[l].count) longest = lists[l].count;
    }
  }
  *cell = .5;
  for (size_t i = 0; i < count; ++i) {
    datamunge_plot_TokenList lists[3];
    token_lists(&examples[i], lists);
    for (size_t l = 0; l < 3; ++l) {
      for (size_t t = 0; t < lists[l].count; ++t) {
        double text_width;
        DATAMUNGE_TRY(datamunge_plot_Diagram_measure_text(lists[l].tokens[t], 12, &text_width));
        const double width = text_width / 64.0 + .2;
        if (*cell < width) *cell = width;
      }
    }
  }
  *columns = (double)longest;
  return DATAMUNGE_OK;
}

/** @brief Draws the token boxes and counts correct predictions in one block. */
static datamunge_status token_block(datamunge_plot_Diagram* diagram, const datamunge_plot_TokenSequences* example,
    double top, double cell, size_t* right, bool* exact) {
  const char* const names[] = {"input", "target", "predicted"};
  datamunge_plot_TokenList lists[3];
  token_lists(example, lists);
  *right = 0;
  for (size_t l = 0; l < 3; ++l) {
    const double y = top - (double)l * .36;
    DATAMUNGE_TRY(datamunge_plot_Diagram_label(diagram, (datamunge_plot_DiagramPoint){.6, y},
        datamunge_text_of(names[l]), 10, slate));
    for (size_t t = 0; t < lists[l].count; ++t) {
      const double x = 2.0 + (double)t * (cell + .06) + cell / 2;
      const datamunge_plot_DiagramPoint box[] = {{x - cell / 2, y + .15}, {x + cell / 2, y + .15},
          {x + cell / 2, y - .15}, {x - cell / 2, y - .15}};
      datamunge_plot_DiagramStroke stroke = {{148, 163, 184, 1}, .7, false, false};
      datamunge_plot_RGB fill = {248, 250, 252, 1}, text = {51, 65, 85, 1};
      if (l == 2) {
        const bool ok = token_matches(example, t);
        *right += ok;
        stroke.color = text = ok ? green : red;
        stroke.width = 1.4;
        fill = ok ? (datamunge_plot_RGB){220, 252, 231, 1} : (datamunge_plot_RGB){254, 226, 226, 1};
      }
      DATAMUNGE_TRY(datamunge_plot_Diagram_polygon(diagram, box, 4, fill, &stroke));
      DATAMUNGE_TRY(datamunge_plot_Diagram_text(diagram, (datamunge_plot_DiagramPoint){x, y}, lists[l].tokens[t], 12, text));
    }
  }
  *exact = *right == example->target.count && example->predicted.count == example->target.count;
  DATAMUNGE_TRY(datamunge_plot_Diagram_label(diagram, (datamunge_plot_DiagramPoint){1.45, top - .36}, example->label, 11, ink));
  char score[64];
  datamunge_text_snprintf(score, sizeof(score), "%zu/%zu right", *right, example->target.count);
  return datamunge_plot_Diagram_label(diagram, (datamunge_plot_DiagramPoint){1.45, top - 2 * .36},
      datamunge_text_of(score), 10, *exact ? green : red);
}

/** @brief Draws token comparisons and their summary into a fresh diagram. */
static datamunge_status token_comparison(datamunge_plot_Diagram* diagram, const datamunge_plot_TokenSequences* examples,
    size_t count, double cell, double columns, datamunge_text title) {
  const double width = 2.0 + columns * (cell + .06);
  if (title.size)
    DATAMUNGE_TRY(datamunge_plot_Diagram_label(diagram, (datamunge_plot_DiagramPoint){width / 2, .55}, title, 20, ink));
  double top = -.25;
  const double line_height = .36;
  const double block_height = 3 * line_height + .35;
  size_t right_all = 0, total = 0, exact_all = 0;
  for (size_t i = 0; i < count; ++i) {
    size_t right = 0;
    bool exact = false;
    DATAMUNGE_TRY(token_block(diagram, &examples[i], top, cell, &right, &exact));
    right_all += right;
    total += examples[i].target.count;
    exact_all += exact;
    top -= block_height;
  }
  char hit[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], exact[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  char subtitle[sizeof(hit) + sizeof(exact) + 80];
  datamunge_plot_format_value(100.0 * (double)right_all / (double)total, 1, hit, sizeof(hit));
  datamunge_plot_format_value(100.0 * (double)exact_all / (double)count, 1, exact, sizeof(exact));
  datamunge_text_snprintf(subtitle, sizeof(subtitle), "tokens right %s%%, exact %s%% (%zu examples)", hit, exact, count);
  return datamunge_plot_Diagram_label(diagram, (datamunge_plot_DiagramPoint){width / 2, .15}, datamunge_text_of(subtitle), 12, slate);
}

datamunge_status datamunge_plot_token_comparison(const datamunge_plot_TokenSequences* examples,
    size_t count, datamunge_text title, datamunge_plot_Diagram** out) {
  if (!count || !examples) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_token_comparison: no examples");
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_token_comparison: missing output");
  *out = NULL;
  double cell = 0.0, columns = 0.0;
  DATAMUNGE_TRY(token_grid(examples, count, &columns, &cell));
  datamunge_plot_Diagram* diagram;
  DATAMUNGE_TRY(datamunge_plot_Diagram_create(64, 1300, &diagram));
  const datamunge_status status = token_comparison(diagram, examples, count, cell, columns, title);
  if (status == DATAMUNGE_OK) *out = diagram;
  else datamunge_plot_Diagram_free(diagram);
  return status;
}

/** @brief Sets the titles and axis labels shared by the sequence panel builders. */
static datamunge_status panel_text(datamunge_plot_PlotBuilder* plot, const char* title, const char* subtitle,
    const char* x, const char* y) {
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of(title)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(subtitle)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of(x)));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of(y));
}

/** @brief Draws colored cells in row order, with target position zero at the top. */
static datamunge_status alignment_cells(datamunge_plot_PlotBuilder* plot, const datamunge_cvec_f64* weights,
    size_t rows, size_t cols) {
  const datamunge_plot_RGB colors[] = {{248, 250, 252, 1}, {30, 64, 175, 1}};
  datamunge_plot_ColorScale scale;
  DATAMUNGE_TRY(datamunge_plot_ColorScale_sequential(0, 1, colors, 2, &scale));
  for (size_t t = 0; t < rows; ++t) {
    const double y = (double)(rows - 1 - t);
    for (size_t s = 0; s < cols; ++s) {
      const double x = (double)s, weight = datamunge_cvec_f64_get(weights[t], s);
      const double value = weight < 0 ? 0 : weight > 1 ? 1 : weight;
      const double px[] = {x - .5, x + .5, x + .5, x - .5}, py[] = {y - .5, y - .5, y + .5, y + .5};
      datamunge_plot_RGB color;
      DATAMUNGE_TRY(datamunge_plot_ColorScale_color(&scale, value, &color));
      DATAMUNGE_TRY(datamunge_plot_polygon(plot, px, 4, py, 4, color, true));
      char text[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
      datamunge_plot_format_value(weight, 2, text, sizeof(text));
      const datamunge_plot_RGB fg = weight > .5 ? (datamunge_plot_RGB){255, 255, 255, 1} : (datamunge_plot_RGB){30, 41, 59, 1};
      DATAMUNGE_TRY(datamunge_plot_text(plot, x, y, datamunge_text_of(text), fg, 10, .5));
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Draws the expected positions and formats the attention subtitle. */
static datamunge_status alignment_caption(datamunge_plot_PlotBuilder* plot, const datamunge_cvec_f64* weights,
    size_t rows, const int* expected, size_t n_expected, double peak, char* caption, size_t capacity) {
  bool drawn = false;
  for (size_t t = 0; t < n_expected; ++t) {
    if (expected[t] < 0) continue;
    const double x = (double)expected[t], y = (double)(rows - 1 - t);
    const double px[] = {x - .45, x + .45, x + .45, x - .45, x - .45};
    const double py[] = {y - .45, y - .45, y + .45, y + .45, y - .45};
    DATAMUNGE_TRY(datamunge_plot_line(plot, px, 5, py, 5, datamunge_text_of(drawn ? "" : "expected"), red, 2.0));
    drawn = true;
  }
  if (drawn) {
    double mean = 0;
    DATAMUNGE_TRY(datamunge_plot_alignment_on_expected(weights, rows, expected, n_expected, &mean));
    const double percent = 100.0 * mean;
    /* Match fixed-precision std::format without changing the caller's rounding mode. */
    const int rounding = fegetround();
    const bool restore = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
    datamunge_text_snprintf(caption, capacity, "%.1f%% of attention on the expected input", percent);
    if (restore) (void)fesetround(rounding);
  } else {
    char value[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
    datamunge_plot_format_value(peak, 3, value, sizeof(value));
    datamunge_text_snprintf(caption, capacity, "largest weight %s", value);
  }
  return DATAMUNGE_OK;
}

/** @brief Draws both plot panels using a shared scratch buffer for ticks and bar coordinates. */
static datamunge_status alignment_panels(datamunge_plot_PlotBuilder* left, datamunge_plot_PlotBuilder* right,
    const datamunge_cvec_f64* weights, datamunge_plot_TokenList input, datamunge_plot_TokenList target,
    const double* losses, const bool* correct, const int* expected, size_t n_expected, double peak, double* scratch) {
  const size_t rows = target.count, cols = input.count;
  DATAMUNGE_TRY(alignment_cells(left, weights, rows, cols));
  char caption[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE + 64];
  DATAMUNGE_TRY(alignment_caption(left, weights, rows, expected, n_expected, peak, caption, sizeof(caption)));
  for (size_t i = 0; i < cols; ++i) scratch[i] = (double)i;
  DATAMUNGE_TRY(datamunge_plot_x_ticks(left, scratch, cols, input.tokens, cols));
  for (size_t i = 0; i < rows; ++i) scratch[i] = (double)(rows - 1 - i);
  DATAMUNGE_TRY(datamunge_plot_y_ticks(left, scratch, rows, target.tokens, rows));
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(left);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, -.5, (double)cols - .5));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(settings, -.5, (double)rows - .5 + .9));
  DATAMUNGE_TRY(panel_text(left, "Alignment", caption, "input token", "target token (first at top)"));

  double* x[2] = {scratch, scratch + rows}, *y[2] = {scratch + 2 * rows, scratch + 3 * rows};
  size_t n[2] = {0, 0};
  double maximum = losses[0], sum = 0;
  for (size_t i = 0; i < rows; ++i) {
    if (!isfinite(losses[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_alignment_and_loss: losses must be finite");
    const size_t group = correct[i] ? 0 : 1;
    x[group][n[group]] = (double)i;
    y[group][n[group]++] = losses[i];
    sum += losses[i];
    if (maximum < losses[i]) maximum = losses[i];
  }
  if (n[0]) DATAMUNGE_TRY(datamunge_plot_bars(right, x[0], n[0], y[0], n[0], datamunge_text_of("arg-max right"), green, .7));
  if (n[1]) DATAMUNGE_TRY(datamunge_plot_bars(right, x[1], n[1], y[1], n[1], datamunge_text_of("arg-max wrong"), red, .7));
  for (size_t i = 0; i < rows; ++i) scratch[i] = (double)i;
  DATAMUNGE_TRY(datamunge_plot_x_ticks(right, scratch, rows, target.tokens, rows));
  settings = datamunge_plot_settings(right);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, -.6, (double)rows - .4));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(settings, 0, 1.4 * (maximum < 1e-9 ? 1e-9 : maximum)));
  char mean[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_plot_format_value(sum / (double)rows, 3, mean, sizeof(mean));
  datamunge_text_snprintf(caption, sizeof(caption), "%zu/%zu right; mean loss %s nats", n[0], rows, mean);
  return panel_text(right, "Loss per target token", caption, "target token", "cross-entropy (nats)");
}

datamunge_status datamunge_plot_alignment_and_loss(datamunge_plot_PlotBuilder* alignment,
    datamunge_plot_PlotBuilder* loss, const datamunge_cvec_f64* weights, size_t rows,
    datamunge_plot_TokenList input, datamunge_plot_TokenList target, const double* losses, const bool* correct,
    const int* expected, size_t n_expected) {
  if (!alignment || !loss || !weights || !losses || !correct || !input.tokens || !target.tokens ||
      !input.count || !target.count || rows != target.count || (n_expected && (!expected || n_expected != rows)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_alignment_and_loss: sizes must match the target and input tokens");
  double peak = 0;
  for (size_t t = 0; t < rows; ++t) {
    if (weights[t].size != input.count || !weights[t].data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_alignment_and_loss: weights must be outputs × inputs");
    for (size_t s = 0; s < input.count; ++s) {
      const double weight = datamunge_cvec_f64_get(weights[t], s);
      if (peak < weight) peak = weight;
    }
  }
  if (rows > SIZE_MAX / sizeof(double) / 4 || input.count > SIZE_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot_alignment_and_loss: too many tokens");
  const size_t length = input.count > 4 * rows ? input.count : 4 * rows;
  double* scratch = datamunge_alloc(length * sizeof(*scratch));
  if (!scratch) return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate sequence panel coordinates");
  const datamunge_status status =
      alignment_panels(alignment, loss, weights, input, target, losses, correct, expected, n_expected, peak, scratch);
  datamunge_free(scratch);
  return status;
}
