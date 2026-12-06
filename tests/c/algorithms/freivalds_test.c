/** @file freivalds_test.c
 *  @brief Deterministic Freivalds projections, observer fields, and aggregate work. */
#include <datamunge/algorithms/freivalds.h>

#include "../check.h"

static datamunge_status observe(void* userdata, const datamunge_algorithms_FreivaldsRound* frame) {
  size_t* calls = userdata;
  ++*calls;
  CHECK(frame->iteration == 0 && frame->state_before == 0 && frame->state_after == 0);
  CHECK(frame->rv.size == 2 && frame->rv.data[0] == 0 && frame->rv.data[1] == 1);
  CHECK(frame->br.data[1] == 1 && frame->abr.data[1] == 1 && frame->cr.data[1] == 2);
  CHECK(frame->difference.size == 2 && frame->difference.data[1] == 1 && frame->failing_row == 1);
  return DATAMUNGE_OK;
}

int main(void) {
  const double a0[] = {1, 0}, a1[] = {0, 1}, bad1[] = {0, 2};
  const datamunge_cvec_f64 a_rows[] = {{a0, 2, 1}, {a1 + 1, 2, -1}};
  const datamunge_cvec_f64 identity_rows[] = {{a0, 2, 1}, {a1, 2, 1}};
  const datamunge_cvec_f64 bad_rows[] = {{a0, 2, 1}, {bad1, 2, 1}};
  const datamunge_algorithms_FreivaldsMatrix a = {identity_rows, 2}, bad = {bad_rows, 2}, strided = {a_rows, 2};
  datamunge_algorithms_FreivaldsResult result = {0};
  CHECK_OK(datamunge_algorithms_freivalds_verify_work(a, a, a, 4, 3, &result));
  CHECK(result.accepted && result.work.counts.rounds_completed == 4 && result.work.counts.random_words == 8);
  CHECK_OK(datamunge_algorithms_freivalds_verify_work(strided, a, a, 4, 3, &result));
  CHECK(!result.accepted);
  const uint8_t bits[] = {0, 1};
  size_t calls = 0, entries = 0;
  CHECK_OK(datamunge_algorithms_freivalds_trace_entries(a, a, bad, 1, &entries));
  CHECK_OK(datamunge_algorithms_freivalds_probe(a, a, bad, datamunge_cvec_u8_of(bits, 2), entries,
                                                 observe, &calls, &result));
  CHECK(calls == 1 && !result.accepted && result.failed_round == 0 && result.failed_row == 1);
  CHECK(!result.work.seeded && result.work.counts.provided_bits == 2);
  CHECK_STATUS(datamunge_algorithms_freivalds_probe(a, a, bad, datamunge_cvec_u8_of(bits, 2), entries - 1,
                                                     observe, &calls, &result), DATAMUNGE_LENGTH_ERROR);
  CHECK(calls == 1);

  datamunge_algorithms_FreivaldsBinaryAudit audit = {0};
  CHECK_OK(datamunge_algorithms_freivalds_binary_audit(a, a, bad, 4, &audit));
  CHECK(audit.vectors == 4 && audit.accepted == 2 && audit.rejected == 2 && audit.work.kernel_calls == 4);

  const int prefixes[] = {2, 0, 1, 2};
  datamunge_algorithms_FreivaldsSeedSweep sweep = {0};
  CHECK_OK(datamunge_algorithms_freivalds_seed_sweep(a, a, bad, prefixes, 4, 8, 3, &sweep));
  CHECK(sweep.seed_count == 8 && sweep.work.kernel_calls == 8 && sweep.rows[1].accepted == 8);
  CHECK(sweep.rows[0].accepted == sweep.rows[3].accepted);
  CHECK(sweep.rows[0].accepted <= sweep.rows[2].accepted);
  datamunge_algorithms_FreivaldsSeedSweep_free(&sweep);
  return check_finish();
}
