/** @file sequence_plots.h
 *  @brief Native sequence losses, token comparisons and attention diagnostics.
 *  C++: datamunge/plot/sequence_plots.hpp.
 */
#ifndef DATAMUNGE_PLOT_SEQUENCE_PLOTS_H
#define DATAMUNGE_PLOT_SEQUENCE_PLOTS_H

#include <datamunge/plot/diagram.h>

DATAMUNGE_C_BEGIN

/** @brief A borrowed list of token texts, in sequence order. */
typedef struct datamunge_plot_TokenList {
  const datamunge_text* tokens; /**< Token views, required when count is nonzero. */
  size_t count; /**< Number of tokens. */
} datamunge_plot_TokenList;

/** @brief Input, target and predicted tokens for one comparison row group. */
typedef struct datamunge_plot_TokenSequences {
  datamunge_plot_TokenList input; /**< Input tokens. */
  datamunge_plot_TokenList target; /**< Nonempty target sequence. */
  datamunge_plot_TokenList predicted; /**< Predictions, possibly shorter or longer than the target. */
  datamunge_text label; /**< Optional example label. */
} datamunge_plot_TokenSequences;

/** @brief Computes cross-entropy per position using a shifted log-sum-exp.
 *  @param logits Borrowed scores, one nonempty row of finite scores per position.
 *  @param rows Number of score rows.
 *  @param targets Borrowed per-row indices into the score rows.
 *  @param count Number of targets, equal to rows.
 *  @param out Receives count losses. Earlier positions may be written on failure.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  const double score[] = {0, 0};
 *  const datamunge_cvec_f64 row = datamunge_cvec_f64_of(score, 2);
 *  const int target = 1;
 *  double loss;
 *  datamunge_plot_token_losses(&row, 1, &target, 1, &loss); // log(2)
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_token_losses(const datamunge_cvec_f64* logits, size_t rows,
    const int* targets, size_t count, double* out);

/** @brief Draws the three token sequences for each example and summarizes their accuracy.
 *  @param examples Borrowed token sequences.
 *  @param count Positive number of examples.
 *  @param title Optional diagram title.
 *  @param out Receives the diagram on success. Release it with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  const datamunge_text token = datamunge_text_of("yes");
 *  const datamunge_plot_TokenList one = {&token, 1};
 *  const datamunge_plot_TokenSequences example = {.target = one, .predicted = one};
 *  datamunge_plot_Diagram* diagram;
 *  if (datamunge_plot_token_comparison(&example, 1, (datamunge_text){0}, &diagram) == DATAMUNGE_OK)
 *    datamunge_plot_Diagram_free(diagram);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_token_comparison(const datamunge_plot_TokenSequences* examples,
    size_t count, datamunge_text title, datamunge_plot_Diagram** out);

/** @brief Averages the attention weights assigned to expected input positions.
 *  @param weights Borrowed attention rows, one per output position.
 *  @param rows Number of weight rows.
 *  @param expected Input indices, with negative values skipped.
 *  @param count Number of expectations, equal to rows.
 *  @param out Receives the mean, or NaN if all positions are skipped.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  const double weights[] = {.25, .75};
 *  const datamunge_cvec_f64 row = datamunge_cvec_f64_of(weights, 2);
 *  const int expected = 1;
 *  double mean;
 *  datamunge_plot_alignment_on_expected(&row, 1, &expected, 1, &mean); // .75
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_alignment_on_expected(const datamunge_cvec_f64* weights, size_t rows,
    const int* expected, size_t count, double* out);

/** @brief Draws an attention heatmap and a per-target loss chart into two builders.
 *  @param alignment Destination for the heatmap.
 *  @param loss Destination for the loss chart.
 *  @param weights Borrowed attention rows, in target-by-input order.
 *  @param rows Number of weight rows, equal to target.count.
 *  @param input Input-axis tokens.
 *  @param target Target-axis tokens.
 *  @param losses One finite loss per target.
 *  @param correct One correctness flag per target.
 *  @param expected Optional expected input indices, with negative values skipped.
 *  @param n_expected Number of expectations, zero or target.count.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY,
 *          or a builder error. A failure may leave partial layers in the destinations.
 *  @par Example
 *  @code{.c}
 *  const datamunge_text token = datamunge_text_of("yes");
 *  const datamunge_plot_TokenList one = {&token, 1};
 *  const double value = 1;
 *  const datamunge_cvec_f64 row = datamunge_cvec_f64_of(&value, 1);
 *  const bool correct = true;
 *  datamunge_plot_alignment_and_loss(&left, &right, &row, 1, one, one,
 *      &value, &correct, NULL, 0);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_alignment_and_loss(datamunge_plot_PlotBuilder* alignment,
    datamunge_plot_PlotBuilder* loss, const datamunge_cvec_f64* weights, size_t rows,
    datamunge_plot_TokenList input, datamunge_plot_TokenList target, const double* losses, const bool* correct,
    const int* expected, size_t n_expected);

DATAMUNGE_C_END
#endif
