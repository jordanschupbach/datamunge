/** @file hmm_plots.c
 *  @brief Hidden Markov model graphics using native diagram and plot primitives. */
#include <datamunge/algorithms/hmm_plots.h>
#include <datamunge/base/alloc.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/palette.h>
#include <math.h>

typedef datamunge_algorithms_HMMPlotNames Names;
typedef datamunge_plot_Diagram            Diagram;
typedef datamunge_plot_DiagramPoint       Point;
typedef datamunge_plot_DiagramStroke      Stroke;
typedef datamunge_plot_PlotBuilder        Plot;
typedef datamunge_plot_RGB                RGB;
typedef datamunge_text_buffer             Text;

/** @brief Angular period constant for state placements and transition loops. */
static const double pi = 3.141592653589793238462643383279502884;
/** @brief State node radius in diagram units. */
static const double state_radius = 1.15;
/** @brief Trellis node radius in diagram units. */
static const double trellis_radius = 0.55;
static const RGB    ink            = {15, 23, 42, 1};
static const RGB    note           = {71, 85, 105, 1};
static const RGB    muted          = {100, 116, 139, 1};

/** @brief True for an absent list or a complete nonempty name array. */
static bool names_match(Names names, size_t count) {
  return !names.count || (names.names && names.count == count);
}

/** @brief Append a user state name or the historical indexed fallback. */
static void append_state(Text* text, Names names, size_t state) {
  if (names.count)
    datamunge_text_append(text, names.names[state]);
  else
    datamunge_text_appendf(text, "state %zu", state);
}

/** @brief Convert the reusable formatting buffer to a borrowed label. */
static datamunge_text text_view(const Text* text) {
  return datamunge_text_n(text->data, text->size);
}

/** @brief Draw the prepared label, propagating formatting allocation failures. */
static datamunge_status label(Diagram* d, Point at, const Text* text, double size, RGB color) {
  if (text->failed)
    return DATAMUNGE_NO_MEMORY;
  return datamunge_plot_Diagram_label(d, at, text_view(text), size, color);
}

/** @brief Add two offsets in diagram coordinates. */
static Point add(Point a, Point b) {
  return (Point){a.x + b.x, a.y + b.y};
}

/** @brief Scale a direction or displacement. */
static Point scale(double s, Point a) {
  return (Point){s * a.x, s * a.y};
}

/** @brief Draw a transition loop outside its state and put its label beyond the loop. */
static datamunge_status
loop(Diagram* d, Point center, Point u, const Stroke* stroke, const Text* text) {
  const Point  ctr  = add(center, scale(state_radius + 0.35, u));
  const double base = atan2(u.y, u.x) + pi;
  Point        points[25];
  for (size_t k = 0; k < 25; ++k) {
    const double a = base + 0.55 + (2 * pi - 1.1) * (double)k / 24.0;
    points[k]      = add(ctr, scale(0.55, (Point){cos(a), sin(a)}));
  }
  DATAMUNGE_TRY(datamunge_plot_Diagram_path(d, points, 25, stroke));
  return label(d, add(ctr, u), text, 15, ink);
}

/** @brief Draw an edge clipped to its circles and offset when the reverse edge is present. */
static datamunge_status transition_edge(
    Diagram*      d,
    Point         from,
    Point         to,
    bool          reciprocal,
    const Stroke* stroke,
    const Text*   text) {
  const double dx = to.x - from.x, dy = to.y - from.y, length = hypot(dx, dy);
  const Point  u        = {dx / length, dy / length};
  const Point  normal   = {-u.y, u.x};
  const double off      = reciprocal ? 0.28 : 0;
  const Point  points[] = {
      add(add(from, scale(state_radius + 0.05, u)), scale(off, normal)),
      add(add(to, scale(-(state_radius + 0.12), u)), scale(off, normal))};
  DATAMUNGE_TRY(datamunge_plot_Diagram_path(d, points, 2, stroke));
  const Point mid =
      add(scale(0.5, add(points[0], points[1])), scale(off > 0 ? 0.42 : 0.35, normal));
  return label(d, mid, text, 15, ink);
}

/** @brief Draw transitions in row-major order behind the state disks. */
static datamunge_status transitions(
    Diagram*                  d,
    const datamunge_cvec_f64* transition,
    const Point*              centers,
    size_t                    states,
    double                    radius,
    double                    min_probability,
    Text*                     text,
    size_t*                   omitted) {
  for (size_t i = 0; i < states; ++i)
    for (size_t j = 0; j < states; ++j) {
      const double probability = datamunge_cvec_f64_get(transition[i], j);
      if (probability < min_probability) {
        *omitted += probability > 0;
        continue;
      }
      const Stroke stroke = {{51, 65, 85, 1}, 1.0 + 5.0 * probability, true, false};
      text->size          = 0;
      datamunge_text_appendf(text, "%.2f", probability);
      if (i == j) {
        const Point u =
            states == 1 ? (Point){0, 1} : (Point){centers[i].x / radius, centers[i].y / radius};
        DATAMUNGE_TRY(loop(d, centers[i], u, &stroke, text));
      } else {
        const bool reciprocal = datamunge_cvec_f64_get(transition[j], i) >= min_probability;
        DATAMUNGE_TRY(transition_edge(d, centers[i], centers[j], reciprocal, &stroke, text));
      }
    }
  return DATAMUNGE_OK;
}

/** @brief Draw the dashed start arrow and its probability label at one state. */
static datamunge_status
start_arrow(Diagram* d, Point center, Point u, double probability, Text* text) {
  const Stroke stroke   = {{148, 163, 184, 1}, 1.4, true, true};
  const Point  points[] = {
      add(center, scale(state_radius + 0.9, u)), add(center, scale(state_radius + 0.08, u))};
  DATAMUNGE_TRY(datamunge_plot_Diagram_path(d, points, 2, &stroke));
  text->size = 0;
  datamunge_text_appendf(text, "start %.2f", probability);
  return label(d, add(center, scale(state_radius + 1.3, u)), text, 13, muted);
}

/** @brief Draw each state disk, user labels, and optional start arrow. */
static datamunge_status states_draw(
    Diagram*           d,
    const Point*       centers,
    size_t             n,
    double             radius,
    Names              names,
    Names              emission,
    datamunge_cvec_f64 initial,
    Text*              text) {
  const RGB*   palette;
  const size_t colors = datamunge_plot_class_palette(&palette);
  for (size_t i = 0; i < n; ++i) {
    RGB color      = palette[i % colors];
    color.alpha    = 1;
    const RGB fill = {
        (uint8_t)((color.r + 3 * 255) / 4),
        (uint8_t)((color.g + 3 * 255) / 4),
        (uint8_t)((color.b + 3 * 255) / 4),
        1};
    const Stroke stroke = {color, 2.5, false, false};
    DATAMUNGE_TRY(
        datamunge_plot_Diagram_ellipse(d, centers[i], state_radius, state_radius, fill, &stroke));
    const bool has_emission = emission.count && emission.names[i].size;
    text->size              = 0;
    append_state(text, names, i);
    DATAMUNGE_TRY(label(d, add(centers[i], (Point){0, has_emission ? 0.3 : 0}), text, 19, ink));
    if (has_emission)
      DATAMUNGE_TRY(datamunge_plot_Diagram_label(
          d, add(centers[i], (Point){0, -0.35}), emission.names[i], 12, note));
    if (initial.size) {
      const Point u =
          n == 1 ? (Point){-1, 0} : (Point){-centers[i].y / radius, centers[i].x / radius};
      DATAMUNGE_TRY(start_arrow(d, centers[i], u, datamunge_cvec_f64_get(initial, i), text));
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Validate shape, then probability values and row totals before drawing. */
static datamunge_status check_transition(const datamunge_cvec_f64* a, size_t states) {
  if (!states)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "hmm_state_diagram: need at least one state");
  for (size_t i = 0; i < states; ++i) {
    if (!a || a[i].size != states || !a[i].data)
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "hmm_state_diagram: transition matrix must be square");
    double sum = 0;
    for (size_t j = 0; j < states; ++j) {
      const double probability = datamunge_cvec_f64_get(a[i], j);
      if (!(probability >= 0))
        return datamunge_error(
            DATAMUNGE_INVALID_ARGUMENT, "hmm_state_diagram: negative transition probability");
      sum += probability;
    }
    if (fabs(sum - 1) > 1e-6)
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "hmm_state_diagram: transition rows must sum to 1");
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_hmm_state_diagram(
    const datamunge_cvec_f64* transition,
    size_t                    states,
    Names                     names,
    Names                     emission,
    datamunge_cvec_f64        initial,
    double                    min_probability,
    Diagram**                 out) {
  DATAMUNGE_TRY(check_transition(transition, states));
  if (!names_match(names, states) || !names_match(emission, states) ||
      (initial.size && (initial.size != states || !initial.data)))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "hmm_state_diagram: one name, emission summary and initial probability per state");
  if (states > (size_t)PTRDIFF_MAX / sizeof(Point) || states > SIZE_MAX / states)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "hmm_state_diagram: transition extent");
  Point* centers = datamunge_alloc(states * sizeof *centers);
  if (!centers)
    return DATAMUNGE_NO_MEMORY;
  const double radius = states == 1 ? 0 : fmax(3.2, 1.25 * (double)states);
  for (size_t i = 0; i < states; ++i) {
    const double a =
        states == 2 ? pi * (double)(1 - i) : pi / 2 + 2 * pi * (double)i / (double)states;
    centers[i] = (Point){radius * cos(a), radius * sin(a)};
  }
  Diagram*         d       = NULL;
  Text             text    = {0};
  size_t           omitted = 0;
  datamunge_status status  = datamunge_plot_Diagram_create(60, 1000, &d);
  if (status == DATAMUNGE_OK)
    status = transitions(d, transition, centers, states, radius, min_probability, &text, &omitted);
  if (status == DATAMUNGE_OK)
    status = states_draw(d, centers, states, radius, names, emission, initial, &text);
  if (status == DATAMUNGE_OK && omitted) {
    char cutoff[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
    datamunge_plot_format_value(min_probability, 3, cutoff, sizeof cutoff);
    text.size = 0;
    datamunge_text_appendf(&text, "%zu transition(s) below %s not drawn", omitted, cutoff);
    status = label(d, (Point){0, -(radius + state_radius + 1.6)}, &text, 13, muted);
  }
  datamunge_text_buffer_free(&text);
  datamunge_free(centers);
  if (status == DATAMUNGE_OK)
    *out = d;
  else
    datamunge_plot_Diagram_free(d);
  return status;
}

/** @brief Fixed observation range, retaining the first minimum and last maximum. */
static void observation_range(const double* x, size_t n, double* low, double* high) {
  *low = *high = x[0];
  if (n == 1)
    return;
  if (x[1] < x[0])
    *low = x[1];
  else
    *high = x[1];
  size_t i = 2;
  for (; i + 1 < n; i += 2) {
    double a = x[i], b = x[i + 1];
    if (b < a) {
      a = b;
      b = x[i];
    }
    if (a < *low)
      *low = a;
    if (!(b < *high))
      *high = b;
  }
  if (i != n) {
    if (x[i] < *low)
      *low = x[i];
    else if (!(x[i] < *high))
      *high = x[i];
  }
}

/** @brief Set limits and texts for a panel after its layers are attached. */
static datamunge_status panel_title(
    Plot*       plot,
    const char* title,
    const Text* sub,
    const char* y,
    double      low,
    double      high) {
  if (sub->failed)
    return DATAMUNGE_NO_MEMORY;
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(plot), low, high));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of(title)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, text_view(sub)));
  DATAMUNGE_TRY(
      datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("time step")));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of(y));
}

/** @brief Decoding summaries used in the captions and optional error markers. */
typedef struct Counts {
  size_t segments, agree, match, unsure;
} Counts;

/** @brief Measure path runs and agreement, resolving posterior ties by the first state. */
static Counts
summaries(const datamunge_cvec_f64* posterior, datamunge_cvec_sz path, datamunge_cvec_sz truth) {
  Counts counts = {.segments = 1};
  for (size_t t = 0; t < path.size; ++t) {
    const size_t state = datamunge_cvec_sz_get(path, t);
    if (t && state != datamunge_cvec_sz_get(path, t - 1))
      ++counts.segments;
    const datamunge_cvec_f64 row  = posterior[t];
    size_t                   arg  = 0;
    double                   best = datamunge_cvec_f64_get(row, 0);
    for (size_t k = 1; k < row.size; ++k) {
      const double value = datamunge_cvec_f64_get(row, k);
      if (best < value) {
        arg  = k;
        best = value;
      }
    }
    counts.agree += arg == state;
    counts.unsure += best < 0.9;
    if (truth.size)
      counts.match += datamunge_cvec_sz_get(truth, t) == state;
  }
  return counts;
}

/** @brief Reused coordinates for observations, points, and each posterior series. */
typedef struct Coordinates {
  double *time, *x, *px, *py;
} Coordinates;

/** @brief Draw observations and state subsets in model state order. */
static datamunge_status observations_panel(
    Plot*             top,
    Coordinates       work,
    datamunge_cvec_sz path,
    Names             names,
    size_t            states,
    bool              truth,
    Counts            counts,
    Text*             text) {
  const RGB*   palette;
  const size_t colors = datamunge_plot_class_palette(&palette);
  const size_t steps  = path.size;
  DATAMUNGE_TRY(datamunge_plot_line(
      top, work.time, steps, work.x, steps, datamunge_text_of(""), (RGB){203, 213, 225, 1}, 1));
  for (size_t k = 0; k < states; ++k) {
    size_t n = 0;
    for (size_t t = 0; t < steps; ++t)
      if (datamunge_cvec_sz_get(path, t) == k) {
        work.px[n]   = work.time[t];
        work.py[n++] = work.x[t];
      }
    if (n) {
      text->size = 0;
      datamunge_text_append(text, datamunge_text_of("decoded "));
      append_state(text, names, k);
      if (text->failed)
        return DATAMUNGE_NO_MEMORY;
      DATAMUNGE_TRY(datamunge_plot_points(
          top, work.px, n, work.py, n, text_view(text), palette[k % colors], 4.5));
    }
  }
  text->size = 0;
  datamunge_text_appendf(
      text,
      "Viterbi path: %zu segments; agrees with the posterior argmax at %.1f%% of steps",
      counts.segments,
      100.0 * (double)counts.agree / (double)steps);
  if (truth)
    datamunge_text_appendf(
        text, "; matches the true states at %.1f%%", 100.0 * (double)counts.match / (double)steps);
  double lo, hi;
  observation_range(work.x, steps, &lo, &hi);
  return panel_title(
      top,
      "Observations and decoded states",
      text,
      "observation",
      lo - 0.05 * (hi - lo + 1e-12),
      hi + 0.35 * (hi - lo + 1e-12));
}

/** @brief Draw posterior series and mark steps where the decoding misses a supplied true state. */
static datamunge_status posterior_panel(
    Plot*                     bottom,
    Coordinates               work,
    const datamunge_cvec_f64* posterior,
    datamunge_cvec_sz         path,
    datamunge_cvec_sz         truth,
    Names                     names,
    size_t                    unsure,
    Text*                     text) {
  const RGB*   palette;
  const size_t colors = datamunge_plot_class_palette(&palette);
  const size_t steps  = path.size;
  for (size_t k = 0; k < posterior[0].size; ++k) {
    for (size_t t = 0; t < steps; ++t)
      work.py[t] = datamunge_cvec_f64_get(posterior[t], k);
    text->size = 0;
    datamunge_text_append(text, datamunge_text_of("P("));
    append_state(text, names, k);
    datamunge_text_append(text, datamunge_text_of(" | all data)"));
    if (text->failed)
      return DATAMUNGE_NO_MEMORY;
    DATAMUNGE_TRY(datamunge_plot_line(
        bottom, work.time, steps, work.py, steps, text_view(text), palette[k % colors], 1.8));
  }
  size_t errors = 0;
  for (size_t t = 0; t < truth.size; ++t)
    if (datamunge_cvec_sz_get(truth, t) != datamunge_cvec_sz_get(path, t)) {
      work.px[errors]   = work.time[t];
      work.py[errors++] = 1.06;
    }
  if (errors)
    DATAMUNGE_TRY(datamunge_plot_points(
        bottom,
        work.px,
        errors,
        work.py,
        errors,
        datamunge_text_of("decoding error"),
        (RGB){17, 24, 39, 1},
        4));
  text->size = 0;
  datamunge_text_appendf(text, "%zu of %zu steps have max posterior below 0.9", unsure, steps);
  return panel_title(bottom, "Posterior state probabilities", text, "probability", 0, 1.45);
}

datamunge_status datamunge_algorithms_plot_hmm_decoding(
    datamunge_cvec_f64        x,
    const datamunge_cvec_f64* posterior,
    size_t                    steps,
    datamunge_cvec_sz         path,
    Names                     names,
    datamunge_cvec_sz         truth,
    Plot*                     top,
    Plot*                     bottom) {
  if (!steps || x.size != steps || !x.data || !posterior || path.size != steps || !path.data ||
      (truth.size && (truth.size != steps || !truth.data)))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "plot_hmm_decoding: observations, posterior, path and truth need one entry per step");
  const size_t states = posterior[0].size;
  if (!states || !names_match(names, states))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_hmm_decoding: one name per state");
  for (size_t t = 0; t < steps; ++t)
    if (posterior[t].size != states || !posterior[t].data ||
        datamunge_cvec_sz_get(path, t) >= states ||
        (truth.size && datamunge_cvec_sz_get(truth, t) >= states))
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "plot_hmm_decoding: state index out of range");

  if (steps > (size_t)PTRDIFF_MAX / (4 * sizeof(double)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot_hmm_decoding: coordinate extent");
  double* scratch = datamunge_alloc(4 * steps * sizeof *scratch);
  if (!scratch)
    return DATAMUNGE_NO_MEMORY;
  const Coordinates work = {scratch, scratch + steps, scratch + 2 * steps, scratch + 3 * steps};
  for (size_t t = 0; t < steps; ++t) {
    work.time[t] = (double)t;
    work.x[t]    = datamunge_cvec_f64_get(x, t);
  }
  const Counts     counts = summaries(posterior, path, truth);
  Text             text   = {0};
  datamunge_status status =
      observations_panel(top, work, path, names, states, truth.size != 0, counts, &text);
  if (status == DATAMUNGE_OK)
    status = posterior_panel(bottom, work, posterior, path, truth, names, counts.unsure, &text);
  datamunge_text_buffer_free(&text);
  datamunge_free(scratch);
  return status;
}

/** @brief Node center of one time/state pair in trellis coordinates. */
static Point at(size_t time, size_t state) {
  return (Point){2.9 * (double)time, -1.7 * (double)state};
}

/** @brief Draw one clipped transition between neighboring trellis columns. */
static datamunge_status
segment(Diagram* d, size_t time, size_t from, size_t to, const Stroke* stroke) {
  const Point  a = at(time - 1, from), b = at(time, to);
  const double length   = hypot(b.x - a.x, b.y - a.y);
  const Point  u        = {(b.x - a.x) / length, (b.y - a.y) / length};
  const Point  points[] = {
      add(a, scale(trellis_radius, u)), add(b, scale(-(trellis_radius + 0.06), u))};
  return datamunge_plot_Diagram_path(d, points, 2, stroke);
}

/** @brief Add background, surviving predecessor, and selected path edges in that order. */
static datamunge_status trellis_edges(
    Diagram*                 d,
    size_t                   steps,
    size_t                   states,
    const datamunge_cvec_sz* predecessor,
    datamunge_cvec_sz        path) {
  const Stroke base     = {{226, 232, 240, 1}, 1, false, false},
               survivor = {{100, 116, 139, 1}, 1.8, true, false},
               selected = {{220, 38, 38, 1}, 3.6, true, false};
  for (size_t t = 1; t < steps; ++t)
    for (size_t i = 0; i < states; ++i)
      for (size_t j = 0; j < states; ++j)
        DATAMUNGE_TRY(segment(d, t, i, j, &base));
  if (predecessor)
    for (size_t t = 1; t < steps; ++t)
      for (size_t j = 0; j < states; ++j)
        DATAMUNGE_TRY(segment(d, t, datamunge_cvec_sz_get(predecessor[t], j), j, &survivor));
  for (size_t t = 1; t < path.size; ++t)
    DATAMUNGE_TRY(segment(
        d, t, datamunge_cvec_sz_get(path, t - 1), datamunge_cvec_sz_get(path, t), &selected));
  return DATAMUNGE_OK;
}

/** @brief Add score disks, step headings and the state labels along the left of the trellis. */
static datamunge_status trellis_nodes(
    Diagram*                  d,
    const datamunge_cvec_f64* scores,
    size_t                    steps,
    datamunge_cvec_sz         path,
    Names                     names,
    Names                     observations,
    int                       digits,
    Text*                     text) {
  const size_t states = scores[0].size;
  for (size_t t = 0; t < steps; ++t) {
    const Point heading = add(at(t, 0), (Point){0, 1.05});
    if (observations.count)
      DATAMUNGE_TRY(datamunge_plot_Diagram_label(d, heading, observations.names[t], 15, note));
    else {
      text->size = 0;
      datamunge_text_appendf(text, "t = %zu", t);
      DATAMUNGE_TRY(label(d, heading, text, 15, note));
    }
    for (size_t i = 0; i < states; ++i) {
      const bool   on     = path.size && datamunge_cvec_sz_get(path, t) == i;
      const Point  center = at(t, i);
      const RGB    fill   = on ? (RGB){254, 226, 226, 1} : (RGB){241, 245, 249, 1};
      const Stroke stroke = {on ? (RGB){220, 38, 38, 1} : muted, on ? 2.6 : 1.4, false, false};
      DATAMUNGE_TRY(
          datamunge_plot_Diagram_ellipse(d, center, trellis_radius, trellis_radius, fill, &stroke));
      text->size = 0;
      datamunge_text_appendf(text, "%.*f", digits, datamunge_cvec_f64_get(scores[t], i));
      DATAMUNGE_TRY(label(d, center, text, 13, ink));
    }
  }
  for (size_t i = 0; i < states; ++i) {
    text->size = 0;
    append_state(text, names, i);
    DATAMUNGE_TRY(label(d, add(at(0, i), (Point){-1.55, 0}), text, 16, ink));
  }
  return DATAMUNGE_OK;
}

/** @brief Check lattice dimensions and predecessor/path indices before rendering. */
static datamunge_status trellis_check(
    const datamunge_cvec_f64* scores,
    size_t                    steps,
    const datamunge_cvec_sz*  pred,
    size_t                    pred_steps,
    datamunge_cvec_sz         path,
    Names                     names,
    Names                     obs) {
  if (!steps || !scores || !scores[0].size)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "hmm_trellis_diagram: need at least one step and one state");
  const size_t states = scores[0].size;
  for (size_t t = 0; t < steps; ++t)
    if (scores[t].size != states || !scores[t].data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hmm_trellis_diagram: ragged scores");
  if (pred_steps) {
    if (pred_steps != steps || !pred)
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "hmm_trellis_diagram: one predecessor row per step");
    for (size_t t = 1; t < steps; ++t) {
      if (pred[t].size != states || !pred[t].data)
        return datamunge_error(
            DATAMUNGE_INVALID_ARGUMENT, "hmm_trellis_diagram: ragged predecessors");
      for (size_t i = 0; i < states; ++i)
        if (datamunge_cvec_sz_get(pred[t], i) >= states)
          return datamunge_error(
              DATAMUNGE_INVALID_ARGUMENT, "hmm_trellis_diagram: predecessor out of range");
    }
  }
  if (path.size && (path.size != steps || !path.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hmm_trellis_diagram: path length differs");
  for (size_t t = 0; t < path.size; ++t)
    if (datamunge_cvec_sz_get(path, t) >= states)
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "hmm_trellis_diagram: path state out of range");
  if (!names_match(names, states) || !names_match(obs, steps))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "hmm_trellis_diagram: one name per state and one observation label per step");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_hmm_trellis_diagram(
    const datamunge_cvec_f64* scores,
    size_t                    steps,
    const datamunge_cvec_sz*  predecessor,
    size_t                    pred_steps,
    datamunge_cvec_sz         path,
    Names                     names,
    Names                     observations,
    int                       digits,
    Diagram**                 out) {
  DATAMUNGE_TRY(trellis_check(scores, steps, predecessor, pred_steps, path, names, observations));
  if (digits < 0)
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "hmm_trellis_diagram: negative score precision");
  Diagram* d = NULL;
  DATAMUNGE_TRY(datamunge_plot_Diagram_create(64, 1100, &d));
  Text             text = {0};
  datamunge_status status =
      trellis_edges(d, steps, scores[0].size, pred_steps ? predecessor : NULL, path);
  if (status == DATAMUNGE_OK)
    status = trellis_nodes(d, scores, steps, path, names, observations, digits, &text);
  datamunge_text_buffer_free(&text);
  if (status == DATAMUNGE_OK)
    *out = d;
  else
    datamunge_plot_Diagram_free(d);
  return status;
}
