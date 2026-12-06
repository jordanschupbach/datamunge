/** @file network_data.c
 *  @brief Bounded native GML lexer, topology parser and original karate-club metadata. */
#include "network_data_impl.h"

#include <datamunge/base/alloc.h>
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>

/** @brief The graph owns its vertex map and mapped edges. */
struct datamunge_datasets_GMLGraph {
  int64_t* ids;                       /**< Native-to-original vertex mapping. */
  datamunge_datasets_GMLEdge* edges;   /**< Edges in original order. */
  size_t vertex_count;               /**< Number of IDs. */
  size_t edge_count;                 /**< Number of mapped edges. */
  bool directed;                     /**< Directed metadata or false when absent. */
};

/** @brief Categories of tokens recognized by the bounded lexer. */
typedef enum Kind {
  END,    /**< End of input. */
  WORD,   /**< Borrowed bare attribute or scalar. */
  QUOTED, /**< Quoted scalar, skipped after scanning the escapes. */
  OPEN,   /**< Opening list bracket. */
  CLOSE   /**< Closing list bracket. */
} Kind;

/** @brief One-token lookahead in the original GML bytes. */
typedef struct Lexer {
  datamunge_text input; /**< Borrowed original bytes. */
  size_t offset;        /**< Offset of the next unread byte. */
  Kind kind;            /**< Current token category. */
  datamunge_text word;  /**< Current bare token, valid when kind is WORD. */
} Lexer;

/** @brief Endpoints before mapping from source IDs to native indices. */
typedef struct RawEdge {
  int64_t source; /**< Original source ID. */
  int64_t target; /**< Original target ID. */
} RawEdge;

/** @brief Partial topology and growth capacity for one parse. */
typedef struct Parser {
  Lexer lexer;                        /**< Current token stream. */
  datamunge_datasets_GMLLimits limits; /**< Requested ingress quotas. */
  datamunge_datasets_GMLGraph* graph;  /**< Unpublished result. */
  RawEdge* raw;                       /**< Edges before vertex mapping. */
  size_t node_capacity;               /**< Allocated slots for IDs. */
  size_t edge_capacity;               /**< Allocated slots for raw edges. */
} Parser;

/** @brief Advance the lexer, ignoring comments, spaces and unused quoted text. */
static datamunge_status next(Lexer* lexer) {
  const char* data = lexer->input.data;
  const size_t size = lexer->input.size;
  size_t at = lexer->offset;
  while (at < size) {
    const unsigned char ch = (unsigned char)data[at];
    if (isspace(ch)) {
      ++at;
    } else if (ch == '#') {
      while (at < size && data[at] != '\n') ++at;
    } else {
      break;
    }
  }
  lexer->kind = END;
  if (at < size) {
    const char ch = data[at++];
    if (ch == '[' || ch == ']') {
      lexer->kind = ch == '[' ? OPEN : CLOSE;
    } else if (ch == '"') {
      lexer->kind = QUOTED;
      while (at < size && data[at] != '"') {
        if (data[at++] == '\\' && at < size) ++at;
      }
      if (at == size) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GML: unterminated string");
      ++at;
    } else {
      const size_t start = at - 1;
      lexer->kind = WORD;
      while (at < size) {
        const unsigned char current = (unsigned char)data[at];
        if (isspace(current) || current == '[' || current == ']' || current == '#' || current == '"') break;
        ++at;
      }
      lexer->word = datamunge_text_n(data + start, at - start);
    }
  }
  lexer->offset = at;
  return DATAMUNGE_OK;
}

/** @brief Consume a required list delimiter. */
static datamunge_status expect(Lexer* lexer, Kind kind) {
  if (lexer->kind != kind) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GML: unexpected token");
  return next(lexer);
}

/** @brief Borrow the current attribute name and advance to its value. */
static datamunge_status key(Lexer* lexer, datamunge_text* out) {
  if (lexer->kind != WORD) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GML: attribute key required");
  *out = lexer->word;
  return next(lexer);
}

/** @brief Compare the entire borrowed token with a literal. */
static bool equals(datamunge_text word, const char* literal) {
  return word.size == strlen(literal) && memcmp(word.data, literal, word.size) == 0;
}

/** @brief Parse one strict signed decimal scalar without assuming a NUL terminator. */
static datamunge_status integer(Lexer* lexer, int64_t* out) {
  if (lexer->kind != WORD) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GML: integer required");
  const datamunge_text word = lexer->word;
  const bool minus = word.data[0] == '-';
  const uint64_t limit = (uint64_t)INT64_MAX + minus;
  uint64_t value = 0;
  if (word.size == (size_t)minus)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GML: invalid integer");
  for (size_t i = (size_t)minus; i < word.size; ++i) {
    const char ch = word.data[i];
    if (ch < '0' || ch > '9') return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GML: invalid integer");
    const uint64_t digit = (uint64_t)(ch - '0');
    if (value > (limit - digit) / 10) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "GML: int64 capacity");
    value = value * 10 + digit;
  }
  *out = minus ? (value == limit ? INT64_MIN : -(int64_t)value) : (int64_t)value;
  return next(lexer);
}

/** @brief Skip an unused token or balanced list without recursion. */
static datamunge_status skip(Lexer* lexer) {
  if (lexer->kind == WORD || lexer->kind == QUOTED) return next(lexer);
  if (lexer->kind != OPEN) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GML: attribute value required");
  size_t depth = 0;
  do {
    if (lexer->kind == END) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GML: unclosed list");
    if (lexer->kind == OPEN) {
      if (depth == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "GML: nesting capacity");
      ++depth;
    } else if (lexer->kind == CLOSE) {
      --depth;
    }
    DATAMUNGE_TRY(next(lexer));
  } while (depth);
  return DATAMUNGE_OK;
}

/** @brief Reserve space for the next complete record, preserving storage on failure. */
static datamunge_status room(void* data, size_t* capacity, size_t count, size_t quota, size_t width, void** out) {
  size_t maximum = (size_t)PTRDIFF_MAX / width;
  if (quota && quota < maximum) maximum = quota;
  if (count >= maximum) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "GML: complete record quota/capacity");
  if (count == *capacity) {
    const size_t hinted = count ? count + count / 2 + 1 : 8;
    const size_t grow = hinted < maximum ? hinted : maximum;
    void* resized = datamunge_realloc(data, grow * width);
    if (!resized) return datamunge_error(DATAMUNGE_NO_MEMORY, "GML: cannot allocate graph records");
    *capacity = grow;
    data = resized;
  }
  *out = data;
  return DATAMUNGE_OK;
}

/** @brief Read a required integer field exactly once. */
static datamunge_status field(Lexer* lexer, int64_t* value, bool* present, const char* duplicate) {
  if (*present) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", duplicate);
  DATAMUNGE_TRY(integer(lexer, value));
  *present = true;
  return DATAMUNGE_OK;
}

/** @brief Read a node or edge record, append only after its closing bracket. */
static datamunge_status record(Parser* parser, bool node) {
  Lexer* lexer = &parser->lexer;
  DATAMUNGE_TRY(expect(lexer, OPEN));
  bool have_id = false, have_source = false, have_target = false;
  int64_t id = 0;
  RawEdge edge = {0};
  while (lexer->kind != CLOSE) {
    datamunge_text name = {0};
    DATAMUNGE_TRY(key(lexer, &name));
    if (node && equals(name, "id")) {
      DATAMUNGE_TRY(field(lexer, &id, &have_id, "GML: duplicate node id attribute"));
    } else if (!node && equals(name, "source")) {
      DATAMUNGE_TRY(field(lexer, &edge.source, &have_source, "GML: duplicate edge source"));
    } else if (!node && equals(name, "target")) {
      DATAMUNGE_TRY(field(lexer, &edge.target, &have_target, "GML: duplicate edge target"));
    } else {
      DATAMUNGE_TRY(skip(lexer));
    }
  }
  DATAMUNGE_TRY(expect(lexer, CLOSE));
  datamunge_datasets_GMLGraph* graph = parser->graph;
  void* resized = NULL;
  if (node) {
    if (!have_id) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GML: node id missing");
    DATAMUNGE_TRY(room(graph->ids, &parser->node_capacity, graph->vertex_count, parser->limits.vertices,
                       sizeof *graph->ids, &resized));
    graph->ids = (int64_t*)resized;
    graph->ids[graph->vertex_count++] = id;
  } else {
    if (!have_source || !have_target) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GML: edge endpoint missing");
    DATAMUNGE_TRY(room(parser->raw, &parser->edge_capacity, graph->edge_count, parser->limits.edges,
                       sizeof *parser->raw, &resized));
    parser->raw = (RawEdge*)resized;
    parser->raw[graph->edge_count++] = edge;
  }
  return DATAMUNGE_OK;
}

/** @brief Consume the graph block and its optional directed flag. */
static datamunge_status graph_block(Parser* parser) {
  Lexer* lexer = &parser->lexer;
  bool directed_seen = false;
  DATAMUNGE_TRY(expect(lexer, OPEN));
  while (lexer->kind != CLOSE) {
    datamunge_text name = {0};
    DATAMUNGE_TRY(key(lexer, &name));
    if (equals(name, "directed")) {
      if (directed_seen) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GML: duplicate directed flag");
      directed_seen = true;
      int64_t value = 0;
      DATAMUNGE_TRY(integer(lexer, &value));
      if (value != 0 && value != 1)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GML: directed must be0 or1");
      parser->graph->directed = value != 0;
    } else if (equals(name, "node")) {
      DATAMUNGE_TRY(record(parser, true));
    } else if (equals(name, "edge")) {
      DATAMUNGE_TRY(record(parser, false));
    } else {
      DATAMUNGE_TRY(skip(lexer));
    }
  }
  return expect(lexer, CLOSE);
}

/** @brief Find the single top-level graph while skipping other attributes. */
static datamunge_status document(Parser* parser) {
  Lexer* lexer = &parser->lexer;
  DATAMUNGE_TRY(next(lexer));
  bool found = false;
  while (lexer->kind != END) {
    datamunge_text name = {0};
    DATAMUNGE_TRY(key(lexer, &name));
    if (equals(name, "graph")) {
      if (found) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GML: multiple graph blocks");
      found = true;
      DATAMUNGE_TRY(graph_block(parser));
    } else {
      DATAMUNGE_TRY(skip(lexer));
    }
  }
  return found ? DATAMUNGE_OK : datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GML: graph block missing");
}

/** @brief Compare two original IDs without subtracting signed integers. */
static int compare_ids(const void* left, const void* right) {
  const int64_t a = *(const int64_t*)left, b = *(const int64_t*)right;
  return (a > b) - (a < b);
}

/** @brief Resolve an original ID in the sorted mapping or return vertex_count. */
static size_t native_id(const datamunge_datasets_GMLGraph* graph, int64_t id) {
  size_t first = 0, last = graph->vertex_count;
  while (first < last) {
    const size_t mid = first + (last - first) / 2;
    if (graph->ids[mid] < id) first = mid + 1;
    else last = mid;
  }
  return first < graph->vertex_count && graph->ids[first] == id ? first : graph->vertex_count;
}

/** @brief Sort IDs, reject duplicate nodes, and map every edge in source order. */
static datamunge_status map_topology(datamunge_datasets_GMLGraph* graph, const RawEdge* raw) {
  if (graph->vertex_count > 1) qsort(graph->ids, graph->vertex_count, sizeof *graph->ids, compare_ids);
  for (size_t i = 1; i < graph->vertex_count; ++i)
    if (graph->ids[i - 1] == graph->ids[i])
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GML: duplicate node ids");
  if (!graph->edge_count) return DATAMUNGE_OK;
  graph->edges = (datamunge_datasets_GMLEdge*)datamunge_calloc(graph->edge_count, sizeof *graph->edges);
  if (!graph->edges) return datamunge_error(DATAMUNGE_NO_MEMORY, "GML: cannot allocate mapped edges");
  for (size_t i = 0; i < graph->edge_count; ++i) {
    const size_t from = native_id(graph, raw[i].source), to = native_id(graph, raw[i].target);
    if (from == graph->vertex_count || to == graph->vertex_count)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GML: edge references unknown node");
    graph->edges[i] = (datamunge_datasets_GMLEdge){from, to};
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_datasets_GMLGraph_parse(
    datamunge_text text, datamunge_datasets_GMLLimits limits, datamunge_datasets_GMLGraph** out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GML: missing output");
  *out = NULL;
  if (text.size && !text.data) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GML: missing input");
  if (limits.bytes && text.size > limits.bytes)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "GML: source byte quota/capacity");
  datamunge_datasets_GMLGraph* graph = (datamunge_datasets_GMLGraph*)datamunge_calloc(1, sizeof *graph);
  if (!graph) return datamunge_error(DATAMUNGE_NO_MEMORY, "GML: cannot allocate graph");
  Parser parser = {.lexer = {.input = text}, .limits = limits, .graph = graph};
  datamunge_status status = document(&parser);
  if (status == DATAMUNGE_OK) status = map_topology(graph, parser.raw);
  datamunge_free(parser.raw);
  if (status == DATAMUNGE_OK) *out = graph;
  else datamunge_datasets_GMLGraph_free(graph);
  return status;
}

datamunge_status datamunge_datasets_GMLGraph_read(
    const char* path, datamunge_datasets_GMLLimits limits, datamunge_datasets_GMLGraph** out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GML: missing output");
  *out = NULL;
  if (!path) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GML: missing input path");
  FILE* file = fopen(path, "rb");
  if (!file) return datamunge_error(DATAMUNGE_IO_ERROR, "GML: cannot open %s", path);
  char block[4096];
  datamunge_text_buffer text = {0};
  datamunge_status status = DATAMUNGE_OK;
  for (;;) {
    const size_t count = fread(block, 1, sizeof block, file);
    if (count > (size_t)PTRDIFF_MAX - text.size - 1 || (limits.bytes && count > limits.bytes - text.size)) {
      status = datamunge_error(DATAMUNGE_LENGTH_ERROR, "GML: source byte quota/capacity");
      break;
    }
    datamunge_text_append(&text, datamunge_text_n(block, count));
    if (text.failed) {
      status = datamunge_error(DATAMUNGE_NO_MEMORY, "GML: cannot allocate source bytes");
      break;
    }
    if (count < sizeof block) {
      if (ferror(file)) status = datamunge_error(DATAMUNGE_IO_ERROR, "GML: read failed %s", path);
      break;
    }
  }
  fclose(file);
  if (status == DATAMUNGE_OK)
    status = datamunge_datasets_GMLGraph_parse(datamunge_text_n(text.data, text.size), limits, out);
  datamunge_text_buffer_free(&text);
  return status;
}

datamunge_datasets_GMLView datamunge_datasets_GMLGraph_view(const datamunge_datasets_GMLGraph* graph) {
  return graph ? (datamunge_datasets_GMLView){graph->ids, graph->edges, graph->vertex_count, graph->edge_count,
                                             graph->directed}
               : (datamunge_datasets_GMLView){0};
}

void datamunge_datasets_GMLGraph_free(datamunge_datasets_GMLGraph* graph) {
  if (!graph) return;
  datamunge_free(graph->ids);
  datamunge_free(graph->edges);
  datamunge_free(graph);
}

const datamunge_datasets_KarateSource* datamunge_datasets_karate_source(void) {
  /** @brief Original archive and both member digests, used for cache verification. */
  static const datamunge_datasets_KarateSource source = {
      "https://websites.umich.edu/~mejn/netdata/karate.zip",
      "karate.zip", "e182d7fabbd44f3c75d307c1cf5259f0c4506954d63c37b9f30e629c78c578f6", 970,
      "karate.gml", "f05e321c94b00a5cceab44671a65c34632aac7b152479ba619354be149ba8beb",
      "karate.txt", "42b1769e51ae6dd09644f71357afadfc18128a29bad3d9c110664d3a75d08566",
      16384,
  };
  return &source;
}

datamunge_status datamunge_datasets_karate_prepare(
    const datamunge_datasets_KarateCacheOps* ops, void* context) {
  if (!ops || !ops->fetch || !ops->member || !ops->extract)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "karate_club: missing acquisition callbacks");
  const datamunge_datasets_KarateSource* source = datamunge_datasets_karate_source();
  bool graph = false, readme = false;
  DATAMUNGE_TRY(ops->fetch(context, source));
  DATAMUNGE_TRY(ops->member(context, source->graph_name, source->graph_sha, &graph));
  DATAMUNGE_TRY(ops->member(context, source->readme_name, source->readme_sha, &readme));
  if (!graph || !readme) DATAMUNGE_TRY(ops->extract(context, source));
  DATAMUNGE_TRY(ops->member(context, source->graph_name, source->graph_sha, &graph));
  if (graph) DATAMUNGE_TRY(ops->member(context, source->readme_name, source->readme_sha, &readme));
  return graph && readme ? DATAMUNGE_OK
                         : datamunge_error(DATAMUNGE_RUNTIME_ERROR, "karate_club: missing verified source members");
}

datamunge_status datamunge_datasets_read_karate_gml(const char* path, datamunge_datasets_GMLGraph** out) {
  const datamunge_datasets_GMLLimits limits = {datamunge_datasets_karate_source()->unpacked_limit, 34, 78};
  DATAMUNGE_TRY(datamunge_datasets_GMLGraph_read(path, limits, out));
  const datamunge_datasets_GMLGraph* graph = *out;
  datamunge_status status = DATAMUNGE_OK;
  if (graph->directed || graph->vertex_count != 34 || graph->edge_count != 78) {
    status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "karate_club: unexpected pinned topology");
  } else {
    for (size_t i = 0; i < graph->vertex_count; ++i) {
      if (graph->ids[i] != (int64_t)(i + 1)) {
        status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "karate_club: unexpected source ids");
        break;
      }
    }
  }
  if (status != DATAMUNGE_OK) {
    datamunge_datasets_GMLGraph_free(*out);
    *out = NULL;
  }
  return status;
}
