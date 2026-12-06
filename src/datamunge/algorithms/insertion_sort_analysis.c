/** @file insertion_sort_analysis.c
 *  @brief Checked input families, measured work, and native insertion-step graphics. */
#include <datamunge/algorithms/insertion_sort_analysis.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <stdint.h>

typedef datamunge_algorithms_InsertionSortProfile    Profile;
typedef datamunge_algorithms_InsertionSortProfileRow ProfileRow;
typedef datamunge_algorithms_InsertionSortStep       Step;
typedef datamunge_algorithms_InsertionSortStepView   States;

/** @brief Admit the entire retained arithmetic progression before generating any inputs. */
static datamunge_status
profile_size(size_t maximum, size_t step, size_t cap, size_t* count, size_t* total) {
  if (!step)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "insertion profile positive step");
  if (maximum > INT_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "insertion profile int keys");
  const size_t q = maximum / step;
  size_t       a = q, b = q + 1;
  if (a % 2 == 0)
    a /= 2;
  else
    b /= 2;
  if (a && b > SIZE_MAX / a)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "insertion profile count");
  const size_t sum = a * b;
  if (sum && step > SIZE_MAX / sum)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "insertion profile count");
  if (cap && step * sum > cap)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "insertion complete profile cap");
  *count = q;
  *total = step * sum;
  return DATAMUNGE_OK;
}

/** @brief Run the canonical sort once and retain only its work counters. */
static datamunge_status
work(const int* values, size_t n, datamunge_algorithms_InsertionSortWork* out) {
  datamunge_algorithms_InsertionSortRun result = {0};
  DATAMUNGE_TRY(datamunge_algorithms_insertion_sort_run(
      values, n, (datamunge_algorithms_InsertionSortOptions){0}, &result));
  *out = result.work;
  datamunge_algorithms_InsertionSortRun_free(&result);
  return DATAMUNGE_OK;
}

/** @brief Generate one [0,n) input and measure its three actual orders. */
static datamunge_status profile_row(
    ProfileRow*                           row,
    int*                                  shuffled,
    int*                                  scratch,
    size_t                                n,
    datamunge_algorithms_InsertionShuffle shuffle,
    void*                                 user) {
  row->n        = n;
  row->shuffled = shuffled;
  for (size_t j = 0; j < n; ++j)
    shuffled[j] = (int)j;
  DATAMUNGE_TRY(shuffle(user, shuffled, n));
  DATAMUNGE_TRY(work(shuffled, n, &row->random));
  for (size_t j = 0; j < n; ++j)
    scratch[j] = (int)j;
  DATAMUNGE_TRY(work(scratch, n, &row->sorted));
  for (size_t j = 0; j < n; ++j)
    scratch[j] = (int)(n - 1 - j);
  return work(scratch, n, &row->reversed);
}

datamunge_status datamunge_algorithms_insertion_sort_example_profile(
    size_t                                maximum,
    size_t                                step,
    size_t                                max_values,
    datamunge_algorithms_InsertionShuffle shuffle,
    void*                                 user,
    Profile*                              out) {
  size_t count = 0, total = 0;
  DATAMUNGE_TRY(profile_size(maximum, step, max_values, &count, &total));
  if (!count) {
    *out = (Profile){0};
    return DATAMUNGE_OK;
  }
  if (!shuffle)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "insertion profile shuffle callback");
  if (count > (size_t)PTRDIFF_MAX / sizeof(ProfileRow) || total > (size_t)PTRDIFF_MAX / sizeof(int))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "insertion profile count");
  Profile result = {
      .count    = count,
      .rows     = datamunge_alloc(count * sizeof(ProfileRow)),
      .shuffled = datamunge_alloc(total * sizeof(int))};
  int*             scratch = datamunge_alloc((count * step) * sizeof *scratch);
  datamunge_status status  = DATAMUNGE_NO_MEMORY;
  if (result.rows && result.shuffled && scratch) {
    status    = DATAMUNGE_OK;
    size_t at = 0;
    for (size_t i = 1; i <= count && status == DATAMUNGE_OK; ++i) {
      const size_t n = i * step;
      status = profile_row(&result.rows[i - 1], result.shuffled + at, scratch, n, shuffle, user);
      at += n;
    }
  }
  datamunge_free(scratch);
  if (status == DATAMUNGE_OK)
    *out = result;
  else
    datamunge_algorithms_InsertionSortProfile_free(&result);
  return status;
}

void datamunge_algorithms_InsertionSortProfile_free(Profile* profile) {
  if (profile) {
    datamunge_free(profile->rows);
    datamunge_free(profile->shuffled);
    *profile = (Profile){0};
  }
}

/** @brief Check one complete original-identity permutation and its bound values. */
static datamunge_status validate_identities(const int* original, size_t n, States states) {
  unsigned char* seen = datamunge_calloc(n, sizeof *seen);
  if (!seen)
    return DATAMUNGE_NO_MEMORY;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < n; ++i) {
    const size_t id = states.identities[i];
    if (id >= n || seen[id] || states.after[i] != original[id]) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "insertion diagram identities");
      break;
    }
    seen[id] = 1;
  }
  datamunge_free(seen);
  return status;
}

/** @brief Produce the historical decimal array display for values. */
static void append_values(datamunge_text_buffer* text, const int* values, size_t count) {
  datamunge_text_append(text, datamunge_text_n("[", 1));
  for (size_t i = 0; i < count; ++i)
    datamunge_text_appendf(text, "%s%d", i ? ", " : "", values[i]);
  datamunge_text_append(text, datamunge_text_n("]", 1));
}

/** @brief Produce the historical decimal array display for original identities. */
static void append_ids(datamunge_text_buffer* text, const size_t* values, size_t count) {
  datamunge_text_append(text, datamunge_text_n("[", 1));
  for (size_t i = 0; i < count; ++i)
    datamunge_text_appendf(text, "%s%zu", i ? ", " : "", values[i]);
  datamunge_text_append(text, datamunge_text_n("]", 1));
}

/** @brief Add one prepared, possibly wide label as a native diagram node. */
static datamunge_status node(
    datamunge_plot_Diagram*                d,
    datamunge_text                         id,
    double                                 x,
    datamunge_text_buffer*                 label,
    const datamunge_plot_DiagramNodeStyle* style) {
  if (label->failed)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "insertion diagram label");
  return datamunge_plot_Diagram_node(
      d,
      id,
      (datamunge_plot_DiagramPoint){x, 0},
      datamunge_text_n(label->data, label->size),
      style);
}

/** @brief Render the before vector, actual held key and placement, and after vector/identities. */
static datamunge_status
draw(datamunge_plot_Diagram* d, const Step* s, States states, datamunge_text_buffer* label) {
  const datamunge_text a = datamunge_text_of("before"), b = datamunge_text_of("key"),
                       c = datamunge_text_of("after"), empty = datamunge_text_n("", 0);
  datamunge_plot_DiagramNodeStyle style = DATAMUNGE_PLOT_DIAGRAM_NODE_STYLE_INIT;
  style.width                           = 5.5;
  datamunge_text_appendf(label, "Before insertion %zu\n", s->index);
  append_values(label, states.before, states.before_count);
  DATAMUNGE_TRY(node(d, a, 0, label, &style));
  label->size = 0;
  datamunge_text_appendf(
      label,
      "Held key %d (id %zu)\nslot %zu -> %zu\ncomparisons %zu, shifts %zu",
      s->key,
      s->key_identity,
      s->index,
      s->destination,
      s->comparisons,
      s->shifts);
  DATAMUNGE_TRY(node(d, b, 8, label, &style));
  label->size = 0;
  datamunge_text_append(label, datamunge_text_of("After placement\n"));
  append_values(label, states.after, states.after_count);
  datamunge_text_append(label, datamunge_text_of("\nids "));
  append_ids(label, states.identities, states.identity_count);
  DATAMUNGE_TRY(node(d, c, 16, label, &style));
  DATAMUNGE_TRY(datamunge_plot_Diagram_edge(d, a, b, empty, NULL));
  return datamunge_plot_Diagram_edge(d, b, c, empty, NULL);
}

datamunge_status datamunge_algorithms_insertion_sort_step_diagram(
    const int*               original,
    size_t                   n,
    const Step*              s,
    size_t                   index,
    States                   states,
    size_t                   max_elements,
    datamunge_plot_Diagram** out) {
  if (!s || index == SIZE_MAX)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "insertion absent step");
  if (max_elements && n > max_elements)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "insertion complete display cap");
  if (s->index != index + 1 || s->index >= n || s->destination > s->index ||
      s->shifts != s->index - s->destination || s->key_identity >= n ||
      original[s->key_identity] != s->key)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "insertion diagram step");
  if (states.before_count != n || states.after_count != n || states.identity_count != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "insertion diagram dimensions");
  DATAMUNGE_TRY(validate_identities(original, n, states));
  datamunge_plot_Diagram* diagram = NULL;
  DATAMUNGE_TRY(datamunge_plot_Diagram_create(64, 1100, &diagram));
  datamunge_text_buffer  text   = {0};
  const datamunge_status status = draw(diagram, s, states, &text);
  datamunge_text_buffer_free(&text);
  if (status == DATAMUNGE_OK)
    *out = diagram;
  else
    datamunge_plot_Diagram_free(diagram);
  return status;
}
