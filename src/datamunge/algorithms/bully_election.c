/** @file bully_election.c
 *  @brief Bully election phases over a liveness snapshot, with optional records. */
#include <datamunge/algorithms/bully_election.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <stdint.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "bully election: out of memory"); }

static int grow(void** data, size_t* capacity, size_t need, size_t size) {
  if (need <= *capacity) return 1;
  size_t c = *capacity ? *capacity * 2 : 16;
  if (c < need) c = need;
  void* p = datamunge_realloc(*data, c * size);
  if (!p) return 0;
  *data = p;
  *capacity = c;
  return 1;
}

static datamunge_status validate(size_t n, const char* alive, size_t alive_count, int initiator, bool* active) {
  if (n > (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "bully process ids do not fit int");
  if (alive_count < n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bully liveness vector is shorter than process count");
  if (initiator == -1) {
    for (size_t i = 0; i < n; ++i)
      if (alive[i])
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bully election needs a live initiator when any process is up");
    *active = false;
    return DATAMUNGE_OK;
  }
  if (initiator < 0 || (size_t)initiator >= n || !alive[initiator])
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bully initiator must be a live in-range process");
  *active = true;
  return DATAMUNGE_OK;
}

typedef struct run_state {
  datamunge_algorithms_BullyTrace* trace;
  bool record;
  datamunge_algorithms_BullyTraceOptions options;
  size_t message_capacity;
} run_state;

static datamunge_status send_message(run_state* s, datamunge_algorithms_BullyMessageKind kind, int sender, int receiver, bool delivered,
                             size_t phase) {
  datamunge_algorithms_BullyTrace* t = s->trace;
  if (s->options.max_messages && t->total_messages >= s->options.max_messages)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "bully message budget exceeded");
  if (t->total_messages == SIZE_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "bully message count overflow");
  if (s->record && s->options.record_messages) {
    if (!grow((void**)&t->messages, &s->message_capacity, t->message_count + 1, sizeof *t->messages)) return no_memory();
    datamunge_algorithms_BullyMessage* m = &t->messages[t->message_count++];
    m->kind = kind;
    m->sender = sender;
    m->receiver = receiver;
    m->delivered = delivered;
    m->phase = phase;
  }
  ++t->total_messages;
  if (delivered) ++t->delivered_messages;
  if (kind == DATAMUNGE_ALGORITHMS_BULLY_ELECTION) ++t->result.election_messages;
  else if (kind == DATAMUNGE_ALGORITHMS_BULLY_ANSWER) ++t->result.answer_messages;
  else ++t->result.coordinator_messages;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_BullyTrace_free(datamunge_algorithms_BullyTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->rounds);
  datamunge_free(trace->messages);
  datamunge_free(trace->learned_leader);
  memset(trace, 0, sizeof *trace);
}

static datamunge_status run(size_t n, const char* alive, size_t alive_count, int initiator, bool record, bool fanout,
                            datamunge_algorithms_BullyTraceOptions options, datamunge_algorithms_BullyTrace* trace) {
  memset(trace, 0, sizeof *trace);
  trace->result.leader = -1;
  bool active = false;
  DATAMUNGE_TRY(validate(n, alive, alive_count, initiator, &active));
  trace->initiator = initiator;
  trace->fanout = fanout;
  datamunge_status status = DATAMUNGE_OK;
  char* activated = NULL;
  int* candidates = NULL;
  if (record) {
    trace->learned_leader = (int*)datamunge_alloc((n ? n : 1) * sizeof(int));
    if (!trace->learned_leader) goto oom;
    for (size_t i = 0; i < n; ++i) trace->learned_leader[i] = -1;
    trace->process_count = n;
  }
  if (!active) return DATAMUNGE_OK;
  activated = (char*)datamunge_calloc(n, 1);
  candidates = (int*)datamunge_alloc(n * sizeof(int));
  if (!activated || !candidates) goto oom;
  activated[initiator] = 1;
  size_t candidate_count = 0;
  candidates[candidate_count++] = initiator;
  run_state s = {trace, record, options, 0};
  size_t round_capacity = 0;
  for (size_t phase = 0; phase < candidate_count; ++phase) {
    const int current = candidates[phase];
    datamunge_algorithms_BullyRound round = {current, -1, 0, 0, 0};
    for (int higher = current + 1; higher < (int)n; ++higher) {
      if ((status = send_message(&s, DATAMUNGE_ALGORITHMS_BULLY_ELECTION, current, higher, alive[higher] != 0, phase)) != DATAMUNGE_OK)
        goto fail;
      ++round.election_messages;
      if (alive[higher]) {
        if ((status = send_message(&s, DATAMUNGE_ALGORITHMS_BULLY_ANSWER, higher, current, true, phase)) != DATAMUNGE_OK) goto fail;
        ++round.answer_messages;
        round.highest_responder = higher;
        if (fanout && !activated[higher]) {
          candidates[candidate_count++] = higher;
          activated[higher] = 1;
          ++round.candidates_started;
        }
      }
    }
    if (round.highest_responder < 0) trace->result.leader = current;
    else if (!fanout) {
      candidates[candidate_count++] = round.highest_responder;
      activated[round.highest_responder] = 1;
      ++round.candidates_started;
    }
    if (record) {
      if (!grow((void**)&trace->rounds, &round_capacity, trace->round_count + 1, sizeof round)) goto oom;
      trace->rounds[trace->round_count++] = round;
    }
  }
  {
    const int winner = trace->result.leader;
    if (record) trace->learned_leader[winner] = winner;
    for (int lower = 0; lower < winner; ++lower) {
      if ((status = send_message(&s, DATAMUNGE_ALGORITHMS_BULLY_COORDINATOR, winner, lower, alive[lower] != 0, candidate_count)) !=
          DATAMUNGE_OK)
        goto fail;
      if (record && alive[lower]) trace->learned_leader[lower] = winner;
    }
  }
  datamunge_free(activated);
  datamunge_free(candidates);
  return DATAMUNGE_OK;
oom:
  status = no_memory();
fail:
  datamunge_free(activated);
  datamunge_free(candidates);
  datamunge_algorithms_BullyTrace_free(trace);
  return status;
}

static datamunge_status elect(size_t n, const char* alive, size_t alive_count, int initiator, bool fanout,
                              datamunge_algorithms_BullyResult* out) {
  datamunge_algorithms_BullyTrace trace;
  datamunge_algorithms_BullyTraceOptions options = {0, false};
  DATAMUNGE_TRY(run(n, alive, alive_count, initiator, false, fanout, options, &trace));
  *out = trace.result;
  datamunge_algorithms_BullyTrace_free(&trace);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_bully_elect(size_t num_processes, const char* alive, size_t alive_count, int initiator,
                                                  datamunge_algorithms_BullyResult* out) {
  return elect(num_processes, alive, alive_count, initiator, false, out);
}

datamunge_status datamunge_algorithms_bully_elect_fanout(size_t num_processes, const char* alive, size_t alive_count,
                                                         int initiator, datamunge_algorithms_BullyResult* out) {
  return elect(num_processes, alive, alive_count, initiator, true, out);
}

datamunge_status datamunge_algorithms_bully_elect_trace(size_t num_processes, const char* alive, size_t alive_count,
                                                        int initiator, datamunge_algorithms_BullyTraceOptions options,
                                                        datamunge_algorithms_BullyTrace* out) {
  return run(num_processes, alive, alive_count, initiator, true, false, options, out);
}

datamunge_status datamunge_algorithms_bully_elect_fanout_trace(size_t num_processes, const char* alive, size_t alive_count,
                                                               int initiator, datamunge_algorithms_BullyTraceOptions options,
                                                               datamunge_algorithms_BullyTrace* out) {
  return run(num_processes, alive, alive_count, initiator, true, true, options, out);
}
