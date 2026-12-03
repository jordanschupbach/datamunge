/** @file shamos_hoey.c
 *  @brief Shamos-Hoey sweep with an AVL status (C port of shamos_hoey.cpp).
 *
 *  std::sort of the events is replaced by a stable merge sort with the same comparator; the
 *  keys end in the unique segment id, so the order is unchanged.
 */
#include <datamunge/geometry/shamos_hoey.h>
#include <datamunge/base/alloc.h>
#include <datamunge/geometry/orientation.h>
#include <datamunge/geometry/segment_intersection.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_geometry_Point2D pt;

/* std::vector<std::pair<Point2D, Point2D>>::max_size() of the reference implementation (32-byte elements). */
#define SHAMOS_MAX_PAIRS ((size_t)PTRDIFF_MAX / 32)

static datamunge_status oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

datamunge_geometry_ShamosOptions datamunge_geometry_ShamosOptions_default(void) {
  const datamunge_geometry_ShamosOptions o = {1000000, 10000000, 10000000, 1000000};
  return o;
}

void datamunge_geometry_ShamosRun_free(datamunge_geometry_ShamosRun* r) {
  if (!r) return;
  datamunge_free(r->events);
  datamunge_free(r->heights);
  datamunge_free(r->pairs);
  memset(r, 0, sizeof *r);
}

typedef struct seg {
  pt p, q;
  bool vertical;
} seg;

typedef struct event {
  double x;
  datamunge_geometry_ShamosEventKind kind;
  size_t id;
} event;

typedef struct node {
  int left, right, parent, height;
  size_t id;
} node;

typedef struct sweep {
  datamunge_geometry_ShamosOptions options;
  bool capture;
  seg* segments;
  node* nodes;
  size_t node_count;
  int* where;
  int root;
  size_t active, retained;
  size_t event_cap, height_cap, pair_cap;
  datamunge_geometry_ShamosRun out;
} sweep;

static datamunge_status admit(size_t used, size_t n, size_t cap) {
  if (n > SIZE_MAX - used || (cap && (used > cap || n > cap - used)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Shamos-Hoey: capacity/policy");
  return DATAMUNGE_OK;
}

static datamunge_status record(sweep* s) {
  if (s->capture) {
    DATAMUNGE_TRY(admit(s->retained, 1, s->options.max_trace_entries));
    ++s->retained;
  }
  return DATAMUNGE_OK;
}

static datamunge_status grow(void** data, size_t size, size_t* cap, size_t elem) {
  if (size < *cap) return DATAMUNGE_OK;
  const size_t c = *cap ? 2 * *cap : 16;
  void* d = datamunge_realloc(*data, c * elem);
  if (!d) return oom();
  *data = d;
  *cap = c;
  return DATAMUNGE_OK;
}

static int height(const sweep* s, int x) { return x < 0 ? 0 : s->nodes[x].height; }

static void update(sweep* s, int x) {
  const int l = height(s, s->nodes[x].left), r = height(s, s->nodes[x].right);
  s->nodes[x].height = 1 + (l < r ? r : l);
}

static int rotate(sweep* s, int x, bool left) {
  node* n = s->nodes;
  const int y = left ? n[x].right : n[x].left, p = n[x].parent, middle = left ? n[y].left : n[y].right;
  if (p < 0) s->root = y;
  else if (n[p].left == x) n[p].left = y;
  else n[p].right = y;
  n[y].parent = p;
  if (left) {
    n[x].right = middle;
    n[y].left = x;
  } else {
    n[x].left = middle;
    n[y].right = x;
  }
  if (middle >= 0) n[middle].parent = x;
  n[x].parent = y;
  update(s, x);
  update(s, y);
  ++s->out.rotations;
  return y;
}

static void balance(sweep* s, int x) {
  node* n = s->nodes;
  while (x >= 0) {
    update(s, x);
    const int delta = height(s, n[x].left) - height(s, n[x].right);
    if (delta > 1) {
      const int child = n[x].left;
      if (height(s, n[child].right) > height(s, n[child].left)) rotate(s, child, true);
      x = rotate(s, x, false);
    } else if (delta < -1) {
      const int child = n[x].right;
      if (height(s, n[child].left) > height(s, n[child].right)) rotate(s, child, false);
      x = rotate(s, x, true);
    }
    x = n[x].parent;
  }
}

static datamunge_status compare(sweep* s, size_t id, size_t other, pt point, int* sign) {
  DATAMUNGE_TRY(admit(s->out.height_tests, 1, s->options.max_height_tests));
  DATAMUNGE_TRY(record(s));
  ++s->out.height_tests;
  DATAMUNGE_TRY(datamunge_geometry_orientation_sign(s->segments[other].p, s->segments[other].q, point, sign));
  if (s->capture) {
    DATAMUNGE_TRY(grow((void**)&s->out.heights, s->out.height_count, &s->height_cap, sizeof(*s->out.heights)));
    datamunge_geometry_ShamosHeightTest* h = &s->out.heights[s->out.height_count++];
    h->segment = id;
    h->other = other;
    h->sign = *sign;
  }
  return DATAMUNGE_OK;
}

static datamunge_status hit(sweep* s, size_t a, size_t b, bool* value) {
  DATAMUNGE_TRY(admit(s->out.pair_tests, 1, s->options.max_pair_tests));
  DATAMUNGE_TRY(record(s));
  ++s->out.pair_tests;
  datamunge_geometry_SegmentIntersectionRun r;
  DATAMUNGE_TRY(datamunge_geometry_segment_intersection_run(s->segments[a].p, s->segments[a].q, s->segments[b].p,
                                                            s->segments[b].q, 0, &r));
  const bool v = r.contact != DATAMUNGE_GEOMETRY_SEGMENT_CONTACT_NONE;
  if (s->capture) {
    DATAMUNGE_TRY(grow((void**)&s->out.pairs, s->out.pair_count, &s->pair_cap, sizeof(*s->out.pairs)));
    datamunge_geometry_ShamosPairTest* t = &s->out.pairs[s->out.pair_count++];
    t->first = a;
    t->second = b;
    t->intersects = v;
  }
  if (v) {
    s->out.found = true;
    s->out.first = a;
    s->out.second = b;
  }
  if (value) *value = v;
  return DATAMUNGE_OK;
}

static int neighbor(const sweep* s, int x, bool next) {
  const node* n = s->nodes;
  const int child = next ? n[x].right : n[x].left;
  if (child >= 0) {
    x = child;
    while ((next ? n[x].left : n[x].right) >= 0) x = next ? n[x].left : n[x].right;
    return x;
  }
  int parent = n[x].parent;
  while (parent >= 0 && (next ? n[parent].right : n[parent].left) == x) {
    x = parent;
    parent = n[x].parent;
  }
  return parent;
}

static datamunge_status insert(sweep* s, size_t id) {
  int current = s->root, parent = -1;
  bool right = false;
  while (current >= 0) {
    parent = current;
    int sign = 0;
    DATAMUNGE_TRY(compare(s, id, s->nodes[current].id, s->segments[id].p, &sign));
    if (!sign) return hit(s, id, s->nodes[current].id, NULL);
    right = sign > 0;
    current = right ? s->nodes[current].right : s->nodes[current].left;
  }
  const int index = (int)s->node_count++;
  node* nd = &s->nodes[index];
  nd->left = -1;
  nd->right = -1;
  nd->parent = parent;
  nd->height = 1;
  nd->id = id;
  s->where[id] = index;
  if (parent < 0) s->root = index;
  else if (right) s->nodes[parent].right = index;
  else s->nodes[parent].left = index;
  ++s->active;
  balance(s, parent);
  const int below = neighbor(s, index, false), above = neighbor(s, index, true);
  if (below >= 0) {
    bool v = false;
    DATAMUNGE_TRY(hit(s, s->nodes[below].id, id, &v));
    if (v) return DATAMUNGE_OK;
  }
  if (above >= 0) DATAMUNGE_TRY(hit(s, id, s->nodes[above].id, NULL));
  return DATAMUNGE_OK;
}

static datamunge_status remove_segment(sweep* s, size_t id) {
  int index = s->where[id];
  if (index < 0) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Shamos-Hoey: missing active identity");
  node* n = s->nodes;
  const int below = neighbor(s, index, false), above = neighbor(s, index, true);
  if (below >= 0 && above >= 0) {
    bool v = false;
    DATAMUNGE_TRY(hit(s, n[below].id, n[above].id, &v));
    if (v) return DATAMUNGE_OK;
  }
  if (n[index].left >= 0 && n[index].right >= 0) {
    const int successor = neighbor(s, index, true);
    const size_t t = n[index].id;
    n[index].id = n[successor].id;
    n[successor].id = t;
    s->where[n[index].id] = index;
    s->where[n[successor].id] = successor;
    index = successor;
  }
  const int child = n[index].left >= 0 ? n[index].left : n[index].right, parent = n[index].parent;
  if (child >= 0) n[child].parent = parent;
  if (parent < 0) s->root = child;
  else if (n[parent].left == index) n[parent].left = child;
  else n[parent].right = child;
  s->where[id] = -1;
  --s->active;
  balance(s, parent);
  return DATAMUNGE_OK;
}

static datamunge_status vertical(sweep* s, size_t id) {
  int current = s->root, candidate = -1;
  while (current >= 0) {
    int sign = 0;
    DATAMUNGE_TRY(compare(s, id, s->nodes[current].id, s->segments[id].p, &sign));
    if (sign > 0) current = s->nodes[current].right;
    else {
      candidate = current;
      current = s->nodes[current].left;
    }
  }
  if (candidate >= 0) DATAMUNGE_TRY(hit(s, id, s->nodes[candidate].id, NULL));
  return DATAMUNGE_OK;
}

static int earlier(const seg* segments, const event* a, const event* b) {
  if (a->x != b->x) return a->x < b->x;
  if (a->kind != b->kind) return a->kind < b->kind;
  if (a->kind == DATAMUNGE_GEOMETRY_SHAMOS_VERTICAL && segments[a->id].p.y != segments[b->id].p.y)
    return segments[a->id].p.y < segments[b->id].p.y;
  return a->id < b->id;
}

static void sort_events(const seg* segments, event* v, event* tmp, size_t n) {
  if (n < 2) return;
  const size_t h = n / 2;
  sort_events(segments, v, tmp, h);
  sort_events(segments, v + h, tmp, n - h);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = earlier(segments, &v[j], &v[i]) ? v[j++] : v[i++];
  while (i < h) tmp[k++] = v[i++];
  while (j < n) tmp[k++] = v[j++];
  memcpy(v, tmp, n * sizeof(event));
}

static datamunge_status run(sweep* s, const pt* in, size_t n, event* events) {
  size_t m = 0;
  for (size_t i = 0; i < n; ++i) {
    pt p = in[2 * i], q = in[2 * i + 1];
    if (!isfinite(p.x) || !isfinite(p.y) || !isfinite(q.x) || !isfinite(q.y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Shamos-Hoey: finite coordinates required");
    if (q.x < p.x || (q.x == p.x && q.y < p.y)) {
      const pt t = p;
      p = q;
      q = t;
    }
    const bool vert = p.x == q.x;
    s->segments[i].p = p;
    s->segments[i].q = q;
    s->segments[i].vertical = vert;
    if (vert) {
      events[m].x = p.x;
      events[m].kind = DATAMUNGE_GEOMETRY_SHAMOS_VERTICAL;
      events[m++].id = i;
    } else {
      events[m].x = p.x;
      events[m].kind = DATAMUNGE_GEOMETRY_SHAMOS_START;
      events[m++].id = i;
      events[m].x = q.x;
      events[m].kind = DATAMUNGE_GEOMETRY_SHAMOS_END;
      events[m++].id = i;
    }
  }
  sort_events(s->segments, events, events + 2 * n, m);
  size_t previous_vertical = SIZE_MAX;
  double previous_x = 0;
  bool first = true;
  for (size_t k = 0; k < m; ++k) {
    const event e = events[k];
    if (first || e.x != previous_x) {
      previous_vertical = SIZE_MAX;
      previous_x = e.x;
      first = false;
    }
    DATAMUNGE_TRY(record(s));
    ++s->out.events_processed;
    if (e.kind == DATAMUNGE_GEOMETRY_SHAMOS_START) DATAMUNGE_TRY(insert(s, e.id));
    else if (e.kind == DATAMUNGE_GEOMETRY_SHAMOS_END) DATAMUNGE_TRY(remove_segment(s, e.id));
    else {
      if (previous_vertical != SIZE_MAX) DATAMUNGE_TRY(hit(s, previous_vertical, e.id, NULL));
      if (!s->out.found) DATAMUNGE_TRY(vertical(s, e.id));
      previous_vertical = e.id;
    }
    if (s->capture) {
      DATAMUNGE_TRY(grow((void**)&s->out.events, s->out.event_count, &s->event_cap, sizeof(*s->out.events)));
      datamunge_geometry_ShamosEvent* r = &s->out.events[s->out.event_count++];
      r->x = e.x;
      r->kind = e.kind;
      r->segment = e.id;
      r->active_after = s->active;
      r->tree_height_after = height(s, s->root);
    }
    if (s->out.found) break;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_shamos_hoey_run(const pt* endpoints, size_t n,
                                                    const datamunge_geometry_ShamosOptions* options, bool trace,
                                                    datamunge_geometry_ShamosRun* out) {
  memset(out, 0, sizeof *out);
  sweep s;
  memset(&s, 0, sizeof s);
  s.options = options ? *options : datamunge_geometry_ShamosOptions_default();
  s.capture = trace;
  s.root = -1;
  s.out.first = SIZE_MAX;
  s.out.second = SIZE_MAX;
  DATAMUNGE_TRY(admit(0, n, s.options.max_segments));
  if (n > (size_t)INT_MAX || n > SIZE_MAX / 2)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Shamos-Hoey: complete event/node geometry");
  event* events = NULL;
  datamunge_status st = DATAMUNGE_OK;
  if (n) {
    s.segments = (seg*)datamunge_alloc(n * sizeof(seg));
    s.nodes = (node*)datamunge_alloc(n * sizeof(node));
    s.where = (int*)datamunge_alloc(n * sizeof(int));
    events = (event*)datamunge_alloc(4 * n * sizeof(event)); /* events and merge buffer */
    if (!s.segments || !s.nodes || !s.where || !events) st = oom();
    else
      for (size_t i = 0; i < n; ++i) s.where[i] = -1;
  }
  if (st == DATAMUNGE_OK) st = run(&s, endpoints, n, events);
  datamunge_free(s.segments);
  datamunge_free(s.nodes);
  datamunge_free(s.where);
  datamunge_free(events);
  if (st != DATAMUNGE_OK) {
    datamunge_geometry_ShamosRun_free(&s.out);
    return st;
  }
  *out = s.out;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_shamos_horizontal_segments(size_t count, double gap, double length, size_t cap,
                                                               pt** out) {
  *out = NULL;
  if (!isfinite(gap) || gap <= 0 || !isfinite(length) || length <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "horizontal segments: positive finite dimensions");
  if ((cap && count > cap) || count > SHAMOS_MAX_PAIRS)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "horizontal segments: complete geometry");
  if (!count) return DATAMUNGE_OK;
  pt* p = (pt*)datamunge_alloc(2 * count * sizeof(pt));
  if (!p) return oom();
  double previous = -1;
  for (size_t i = 0; i < count; ++i) {
    const long double wide = (long double)i * gap;
    if (!isfinite(wide) || wide > DBL_MAX) {
      datamunge_free(p);
      return datamunge_error(DATAMUNGE_OVERFLOW, "horizontal segments: y range");
    }
    const double y = (double)wide;
    if (i && !(y > previous)) {
      datamunge_free(p);
      return datamunge_error(DATAMUNGE_OVERFLOW, "horizontal segments: distinct y range");
    }
    p[2 * i].x = 0;
    p[2 * i].y = y;
    p[2 * i + 1].x = length;
    p[2 * i + 1].y = y;
    previous = y;
  }
  *out = p;
  return DATAMUNGE_OK;
}
