/** @file nagle.c
 *  @brief Checked sender event producer with state capture.
 */
#include <datamunge/algorithms/nagle.h>
#include <datamunge/base/alloc.h>

#include <string.h>

typedef datamunge_algorithms_NagleAnalysis nagle_analysis;

static datamunge_status nagle_validate(const datamunge_algorithms_NagleEvent* events, size_t n, int mss) {
  if (mss <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Nagle: positive MSS required");
  for (size_t i = 0; i < n; ++i)
    if ((events[i].type != DATAMUNGE_ALGORITHMS_NAGLE_WRITE && events[i].type != DATAMUNGE_ALGORITHMS_NAGLE_ACK) ||
        events[i].bytes < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Nagle: invalid event");
  return DATAMUNGE_OK;
}

static datamunge_status nagle_add(uint64_t* value, uint64_t amount) {
  if (amount > UINT64_MAX - *value) return datamunge_error(DATAMUNGE_OVERFLOW, "Nagle: byte count overflow");
  *value += amount;
  return DATAMUNGE_OK;
}

typedef struct nagle_state {
  nagle_analysis* a;
  size_t packet_cap;
  datamunge_algorithms_NagleTrace* out;
  size_t cap;
  int mss;
} nagle_state;

static datamunge_status nagle_emit(nagle_state* s, size_t event, int bytes, unsigned reason) {
  nagle_analysis* a = s->a;
  datamunge_algorithms_NagleTrace* out = s->out;
  if (a->packet_count == s->packet_cap) {
    size_t nc = s->packet_cap ? s->packet_cap * 2 : 16;
    int* p = (int*)datamunge_realloc(a->packets, nc * sizeof(int));
    if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "Nagle: out of memory");
    a->packets = p;
    if (out) {
      datamunge_algorithms_NagleEmission* e =
          (datamunge_algorithms_NagleEmission*)datamunge_realloc(out->emissions, nc * sizeof *e);
      if (!e) return datamunge_error(DATAMUNGE_NO_MEMORY, "Nagle: out of memory");
      out->emissions = e;
    }
    s->packet_cap = nc;
  }
  if (out) {
    if (out->captured_entries > SIZE_MAX - 2 ||
        (s->cap && (out->captured_entries > s->cap || 2 > s->cap - out->captured_entries)))
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Nagle: packet capture quota exceeded");
    out->captured_entries += 2;
    out->emissions[a->packet_count].event = event;
    out->emissions[a->packet_count].bytes = bytes;
    out->emissions[a->packet_count].reason = reason;
  }
  DATAMUNGE_TRY(nagle_add(&a->sent, (uint64_t)bytes));
  DATAMUNGE_TRY(nagle_add(&a->unacked, (uint64_t)bytes));
  a->packets[a->packet_count++] = bytes;
  if (bytes == s->mss) ++a->full_packets;
  else ++a->partial_packets;
  return DATAMUNGE_OK;
}

static datamunge_status nagle_run(const datamunge_algorithms_NagleEvent* events, size_t n, int mss, bool enabled,
                                  datamunge_algorithms_NagleTrace* out, size_t cap, nagle_analysis* a) {
  nagle_state s;
  s.a = a;
  s.packet_cap = 0;
  s.out = out;
  s.cap = cap;
  s.mss = mss;
  const uint64_t umss = (uint64_t)mss;
  for (size_t i = 0; i < n; ++i) {
    const datamunge_algorithms_NagleEvent e = events[i];
    datamunge_algorithms_NagleStep step;
    memset(&step, 0, sizeof step);
    step.buffer_before = a->buffered;
    step.unacked_before = a->unacked;
    step.first_packet = a->packet_count;
    if (e.type == DATAMUNGE_ALGORITHMS_NAGLE_WRITE) {
      DATAMUNGE_TRY(nagle_add(&a->written, (uint64_t)e.bytes));
      DATAMUNGE_TRY(nagle_add(&a->buffered, (uint64_t)e.bytes));
      if (!enabled) {
        while (a->buffered) {
          int bytes = (int)(umss < a->buffered ? umss : a->buffered);
          DATAMUNGE_TRY(nagle_emit(&s, i, bytes, 3));
          a->buffered -= (uint64_t)bytes;
        }
      } else {
        while (a->buffered >= umss) {
          DATAMUNGE_TRY(nagle_emit(&s, i, mss, 0));
          a->buffered -= umss;
        }
        if (a->buffered && a->unacked == 0) {
          int bytes = (int)a->buffered;
          DATAMUNGE_TRY(nagle_emit(&s, i, bytes, 1));
          a->buffered = 0;
        }
      }
    } else {
      step.ack_applied = (uint64_t)e.bytes < a->unacked ? (uint64_t)e.bytes : a->unacked;
      a->unacked -= step.ack_applied;
      DATAMUNGE_TRY(nagle_add(&a->acknowledged, step.ack_applied));
      if (enabled && a->unacked == 0 && a->buffered) {
        int bytes = (int)a->buffered;
        DATAMUNGE_TRY(nagle_emit(&s, i, bytes, 2));
        a->buffered = 0;
      }
    }
    step.buffer_after = a->buffered;
    step.unacked_after = a->unacked;
    step.packet_count = a->packet_count - step.first_packet;
    if (out) out->steps[out->step_count++] = step;
  }
  return DATAMUNGE_OK;
}

void datamunge_algorithms_NagleAnalysis_free(nagle_analysis* a) {
  if (!a) return;
  datamunge_free(a->packets);
  memset(a, 0, sizeof *a);
}

datamunge_status datamunge_algorithms_nagle_analyze(const datamunge_algorithms_NagleEvent* events, size_t n, int mss,
                                                    bool enabled, nagle_analysis* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(nagle_validate(events, n, mss));
  datamunge_status st = nagle_run(events, n, mss, enabled, NULL, 0, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_NagleAnalysis_free(out);
  return st;
}

void datamunge_algorithms_NagleTrace_free(datamunge_algorithms_NagleTrace* t) {
  if (!t) return;
  datamunge_free(t->steps);
  datamunge_free(t->emissions);
  datamunge_algorithms_NagleAnalysis_free(&t->result);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_nagle_trace(const datamunge_algorithms_NagleEvent* events, size_t n, int mss,
                                                  bool enabled, size_t cap, datamunge_algorithms_NagleTrace* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(nagle_validate(events, n, mss));
  if (n > (SIZE_MAX - 2) / 2) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Nagle: capture geometry overflow");
  out->captured_entries = 2 + 2 * n;
  if (cap && out->captured_entries > cap) {
    out->captured_entries = 0;
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Nagle: capture quota exceeded");
  }
  out->steps = (datamunge_algorithms_NagleStep*)datamunge_alloc((n ? n : 1) * sizeof(datamunge_algorithms_NagleStep));
  if (!out->steps) {
    datamunge_algorithms_NagleTrace_free(out);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "Nagle: out of memory");
  }
  datamunge_status st = nagle_run(events, n, mss, enabled, out, cap, &out->result);
  if (st != DATAMUNGE_OK) datamunge_algorithms_NagleTrace_free(out);
  return st;
}

size_t datamunge_algorithms_nagle_demo_events(bool drain, datamunge_algorithms_NagleEvent* e) {
  static const datamunge_algorithms_NagleEvent demo[9] = {
      {DATAMUNGE_ALGORITHMS_NAGLE_WRITE, 100}, {DATAMUNGE_ALGORITHMS_NAGLE_WRITE, 100},
      {DATAMUNGE_ALGORITHMS_NAGLE_WRITE, 100}, {DATAMUNGE_ALGORITHMS_NAGLE_WRITE, 100},
      {DATAMUNGE_ALGORITHMS_NAGLE_ACK, 100},   {DATAMUNGE_ALGORITHMS_NAGLE_WRITE, 100},
      {DATAMUNGE_ALGORITHMS_NAGLE_WRITE, 100}, {DATAMUNGE_ALGORITHMS_NAGLE_ACK, 300},
      {DATAMUNGE_ALGORITHMS_NAGLE_ACK, 200}};
  const size_t count = drain ? 9 : 7;
  memcpy(e, demo, count * sizeof *e);
  return count;
}

datamunge_status datamunge_algorithms_nagle_header_bytes(size_t packet_count, uint64_t bytes, uint64_t* out) {
  if (bytes && (uint64_t)packet_count > UINT64_MAX / bytes)
    return datamunge_error(DATAMUNGE_OVERFLOW, "nagle_header_bytes: product overflow");
  *out = (uint64_t)packet_count * bytes;
  return DATAMUNGE_OK;
}
