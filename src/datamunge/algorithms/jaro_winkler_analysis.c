/** @file jaro_winkler_analysis.c
 *  @brief Native name fixture, accepted byte-match diagrams, and deterministic ranking. */
#include <datamunge/algorithms/jaro_winkler_analysis.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>

typedef datamunge_algorithms_JaroWinklerNamePair   Pair;
typedef datamunge_algorithms_JaroWinklerReadEvent  Read;
typedef datamunge_algorithms_JaroWinklerRankedName Ranked;

const Pair* datamunge_algorithms_jaro_winkler_name_pairs(size_t* count) {
  static const Pair names[] = {
      {{"MARTHA", 6}, {"MARHTA", 6}},
      {{"DIXON", 5}, {"DICKSONX", 8}},
      {{"DWAYNE", 6}, {"DUANE", 5}},
      {{"MARTHA", 6}, {"MARDHA", 6}},
      {{"abcde", 5}, {"fghij", 5}}};
  *count = sizeof names / sizeof *names;
  return names;
}

/** @brief Retain one accepted event's actual endpoint indices. */
typedef struct {
  size_t a, b;
} Match;

/** @brief Validate the one-to-one accepted events in their actual order. */
static datamunge_status collect(
    datamunge_text first,
    datamunge_text second,
    size_t         expected,
    size_t         count,
    Read           read,
    const void*    user,
    unsigned char* used_a,
    Match*         edges) {
  unsigned char* used_b  = used_a + first.size;
  size_t         matches = 0;
  for (size_t i = 0; i < count; ++i) {
    const datamunge_algorithms_JaroWinklerEvent e = read(user, i);
    if (e.phase != DATAMUNGE_ALGORITHMS_JARO_WINKLER_CANDIDATE || !e.compared || !e.equal)
      continue;
    const size_t a = e.first_index, b = e.second_index;
    if (a >= first.size || b >= second.size || e.occupied || used_a[a] || used_b[b] ||
        e.first_byte != (uint8_t)first.data[a] || e.second_byte != (uint8_t)second.data[b] ||
        e.first_byte != e.second_byte)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Jaro diagram accepted match metadata");
    used_a[a] = used_b[b] = 1;
    edges[matches++]      = (Match){a, b};
  }
  if (matches != expected)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Jaro diagram actual match count");
  return DATAMUNGE_OK;
}

/** @brief Use a locale-independent alphanumeric check for display bytes. */
static bool ascii_alnum(unsigned c) {
  return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
}

enum { ID_SIZE = sizeof(size_t) * CHAR_BIT + 2 };

/** @brief Place each input byte at its original index, abbreviating non-ASCII labels in hex. */
static datamunge_status draw_row(
    datamunge_plot_Diagram*                diagram,
    datamunge_text                         bytes,
    char                                   row,
    double                                 y,
    const datamunge_plot_DiagramNodeStyle* style) {
  for (size_t i = 0; i < bytes.size; ++i) {
    const unsigned c = (unsigned char)bytes.data[i];
    char           id[ID_SIZE], label[ID_SIZE + sizeof(unsigned char) * CHAR_BIT + 6];
    const int      a = datamunge_text_snprintf(id, sizeof id, "%c%zu", row, i);
    const int      b = ascii_alnum(c)
                           ? datamunge_text_snprintf(label, sizeof label, "%c[%zu]\n%c", row, i, (int)c)
                           : datamunge_text_snprintf(label, sizeof label, "%c[%zu]\n%02X", row, i, c);
    if (a < 0 || b < 0)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "Jaro diagram byte label");
    DATAMUNGE_TRY(datamunge_plot_Diagram_node(
        diagram,
        datamunge_text_of(id),
        (datamunge_plot_DiagramPoint){2. * (double)i, y},
        datamunge_text_of(label),
        style));
  }
  return DATAMUNGE_OK;
}

/** @brief Draw both byte rows and connect actual accepted partners. */
static datamunge_status draw(
    datamunge_plot_Diagram* diagram,
    datamunge_text          first,
    datamunge_text          second,
    const Match*            edges,
    size_t                  count) {
  datamunge_plot_DiagramNodeStyle style = DATAMUNGE_PLOT_DIAGRAM_NODE_STYLE_INIT;
  style.width                           = 1.5;
  DATAMUNGE_TRY(draw_row(diagram, first, 'a', 3, &style));
  DATAMUNGE_TRY(draw_row(diagram, second, 'b', 0, &style));
  for (size_t i = 0; i < count; ++i) {
    char a[ID_SIZE], b[ID_SIZE];
    if (datamunge_text_snprintf(a, sizeof a, "a%zu", edges[i].a) < 0 ||
        datamunge_text_snprintf(b, sizeof b, "b%zu", edges[i].b) < 0)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "Jaro diagram match label");
    DATAMUNGE_TRY(datamunge_plot_Diagram_edge(
        diagram, datamunge_text_of(a), datamunge_text_of(b), datamunge_text_n("", 0), NULL));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_jaro_winkler_match_diagram(
    datamunge_text           first,
    datamunge_text           second,
    size_t                   matches,
    size_t                   event_count,
    Read                     read,
    const void*              user,
    size_t                   max_total_bytes,
    datamunge_plot_Diagram** out) {
  const size_t n = first.size, m = second.size;
  if (n > SIZE_MAX - m || (max_total_bytes && n + m > max_total_bytes))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Jaro diagram complete byte cap");
  if (!n || !m)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Jaro diagram nonempty inputs");
  if (event_count && !read)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Jaro diagram accepted match metadata");
  size_t capacity = n < m ? n : m;
  if (capacity > event_count)
    capacity = event_count;
  if (n + m > (size_t)PTRDIFF_MAX || capacity > (size_t)PTRDIFF_MAX / sizeof(Match))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Jaro diagram display capacity");
  unsigned char*          used    = datamunge_calloc(n + m, sizeof *used);
  Match*                  edges   = capacity ? datamunge_alloc(capacity * sizeof *edges) : NULL;
  datamunge_plot_Diagram* diagram = NULL;
  datamunge_status        status  = DATAMUNGE_NO_MEMORY;
  if (used && (!capacity || edges)) {
    status = collect(first, second, matches, event_count, read, user, used, edges);
    if (status == DATAMUNGE_OK)
      status = datamunge_plot_Diagram_create(64, 1100, &diagram);
    if (status == DATAMUNGE_OK)
      status = draw(diagram, first, second, edges, matches);
  }
  datamunge_free(used);
  datamunge_free(edges);
  if (status == DATAMUNGE_OK)
    *out = diagram;
  else
    datamunge_plot_Diagram_free(diagram);
  return status;
}

/** @brief Admit the whole candidate set before producing any scores. */
static datamunge_status validate_rank(
    const datamunge_text*                      names,
    size_t                                     count,
    datamunge_text                             query,
    double                                     scale,
    datamunge_algorithms_JaroWinklerRankLimits limits) {
  if (!isfinite(scale) || scale < 0 || scale > .25)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Winkler rank scale");
  if (limits.max_candidates && count > limits.max_candidates)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Winkler complete candidate cap");
  size_t bytes = query.size;
  for (size_t i = 0; i < count; ++i) {
    if (names[i].size > SIZE_MAX - bytes)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Winkler rank byte count");
    bytes += names[i].size;
  }
  if (limits.max_total_bytes && bytes > limits.max_total_bytes)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Winkler complete ranking bytes");
  return DATAMUNGE_OK;
}

/** @brief Sort by decreasing score and then increasing original row. */
static int order(const void* lhs, const void* rhs) {
  const Ranked* a = lhs;
  const Ranked* b = rhs;
  if (a->score.winkler != b->score.winkler)
    return a->score.winkler > b->score.winkler ? -1 : 1;
  return (a->index > b->index) - (a->index < b->index);
}

datamunge_status datamunge_algorithms_jaro_winkler_rank(
    const datamunge_text*                      names,
    size_t                                     count,
    datamunge_text                             query,
    size_t                                     k,
    double                                     prefix_scale,
    datamunge_algorithms_JaroWinklerRankLimits limits,
    Ranked**                                   out,
    size_t*                                    result_count) {
  DATAMUNGE_TRY(validate_rank(names, count, query, prefix_scale, limits));
  if (!k || !count) {
    *out          = NULL;
    *result_count = 0;
    return DATAMUNGE_OK;
  }
  if (count > (size_t)PTRDIFF_MAX / sizeof(Ranked))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Winkler rank storage capacity");
  Ranked* rows = datamunge_alloc(count * sizeof *rows);
  if (!rows)
    return DATAMUNGE_NO_MEMORY;
  for (size_t i = 0; i < count; ++i) {
    rows[i].index                 = i;
    const datamunge_status status = datamunge_algorithms_jaro_winkler_run(
        query,
        names[i],
        prefix_scale,
        (datamunge_algorithms_JaroWinklerOptions){0},
        &rows[i].score);
    if (status != DATAMUNGE_OK) {
      datamunge_free(rows);
      return status;
    }
  }
  if (count > 1)
    qsort(rows, count, sizeof *rows, order);
  *out          = rows;
  *result_count = k < count ? k : count;
  return DATAMUNGE_OK;
}
