/// @file freivalds.cpp
/// @brief C++ row views and owned diagnostics for the C verifier.
#include <datamunge/algorithms/freivalds.h>

#include <array>
#include <datamunge/algorithms/freivalds.hpp>
#include <datamunge/base/bridge.hpp>
#include <random>

namespace datamunge::algorithms {
namespace {

/// @brief Keep borrowed C row descriptors alive without flattening the input matrices.
class Matrices {
 public:
  Matrices(const FreivaldsMatrix& a, const FreivaldsMatrix& b, const FreivaldsMatrix& c)
      : rows_{rows(a), rows(b), rows(c)} {}

  datamunge_algorithms_FreivaldsMatrix view(std::size_t i) const {
    return {rows_[i].data(), rows_[i].size()};
  }

 private:
  static std::vector<datamunge_cvec_f64> rows(const FreivaldsMatrix& matrix) {
    std::vector<datamunge_cvec_f64> result;
    result.reserve(matrix.size());
    for (const auto& row : matrix)
      result.push_back(datamunge_cvec_f64_of(row.data(), row.size()));
    return result;
  }

  std::array<std::vector<datamunge_cvec_f64>, 3> rows_;
};

/// @brief Copy actual native work counts into the public C++ record.
FreivaldsCounts counts(datamunge_algorithms_FreivaldsCounts work) {
  return {
      work.kernel_calls,
      work.rounds_completed,
      work.random_words,
      work.provided_bits,
      work.br_terms,
      work.abr_terms,
      work.cr_terms,
      work.compared_rows};
}

/// @brief Convert a native verdict and its RNG and shape metadata.
FreivaldsResult result(datamunge_algorithms_FreivaldsResult r) {
  const auto& w = r.work;
  return {
      r.compatible,
      r.accepted,
      r.failed_round,
      r.failed_row,
      {counts(w.counts),
       w.rows,
       w.inner,
       w.columns,
       w.requested_rounds,
       w.seeded,
       w.seed,
       w.final_state}};
}

/// @brief Own one contiguous projection view for the duration of a retained trace.
std::vector<double> copy(datamunge_cvec_f64 vector) {
  if (!vector.size)
    return {};
  return {vector.data, vector.data + vector.size};
}

/// @brief Copy the actual projections before native round storage is reused.
datamunge_status record(void* userdata, const datamunge_algorithms_FreivaldsRound* frame) noexcept {
  return base::guard([&] {
    auto& rounds = *static_cast<std::vector<FreivaldsRound>*>(userdata);
    rounds.push_back(
        {frame->iteration,
         frame->state_before,
         frame->state_after,
         copy(frame->rv),
         copy(frame->br),
         copy(frame->abr),
         copy(frame->cr),
         copy(frame->difference),
         frame->accepted,
         frame->failing_row});
  });
}

/// @brief Unpack a row-major example matrix.
FreivaldsMatrix example_rows(const std::array<double, 1600>& values) {
  FreivaldsMatrix matrix;
  matrix.reserve(40);
  for (std::size_t row = 0; row < 40; ++row)
    matrix.emplace_back(values.begin() + row * 40, values.begin() + (row + 1) * 40);
  return matrix;
}

} // namespace

bool freivalds_verify(
    const FreivaldsMatrix& a,
    const FreivaldsMatrix& b,
    const FreivaldsMatrix& c,
    int                    rounds,
    std::uint64_t          seed) {
  return freivalds_verify_work(a, b, c, rounds, seed).accepted;
}

FreivaldsResult freivalds_verify_work(
    const FreivaldsMatrix& a,
    const FreivaldsMatrix& b,
    const FreivaldsMatrix& c,
    int                    rounds,
    std::uint64_t          seed) {
  const Matrices                       matrices(a, b, c);
  datamunge_algorithms_FreivaldsResult native{};
  base::check(datamunge_algorithms_freivalds_verify_work(
      matrices.view(0), matrices.view(1), matrices.view(2), rounds, seed, &native));
  return result(native);
}

std::size_t freivalds_trace_entries(
    const FreivaldsMatrix& a,
    const FreivaldsMatrix& b,
    const FreivaldsMatrix& c,
    int                    rounds) {
  const Matrices matrices(a, b, c);
  std::size_t    entries = 0;
  base::check(datamunge_algorithms_freivalds_trace_entries(
      matrices.view(0), matrices.view(1), matrices.view(2), rounds, &entries));
  return entries;
}

FreivaldsTrace freivalds_trace(
    const FreivaldsMatrix& a,
    const FreivaldsMatrix& b,
    const FreivaldsMatrix& c,
    int                    rounds,
    std::uint64_t          seed,
    std::size_t            max_entries) {
  const Matrices                       matrices(a, b, c);
  FreivaldsTrace                       trace;
  datamunge_algorithms_FreivaldsResult native{};
  base::check(datamunge_algorithms_freivalds_trace(
      matrices.view(0),
      matrices.view(1),
      matrices.view(2),
      rounds,
      seed,
      max_entries,
      record,
      &trace.frames,
      &native));
  static_cast<FreivaldsResult&>(trace) = result(native);
  trace.a                              = a;
  trace.b                              = b;
  trace.c                              = c;
  return trace;
}

FreivaldsTrace freivalds_probe(
    const FreivaldsMatrix&           a,
    const FreivaldsMatrix&           b,
    const FreivaldsMatrix&           c,
    const std::vector<std::uint8_t>& challenge,
    std::size_t                      max_entries) {
  const Matrices                       matrices(a, b, c);
  FreivaldsTrace                       trace;
  datamunge_algorithms_FreivaldsResult native{};
  base::check(datamunge_algorithms_freivalds_probe(
      matrices.view(0),
      matrices.view(1),
      matrices.view(2),
      datamunge_cvec_u8_of(challenge.data(), challenge.size()),
      max_entries,
      record,
      &trace.frames,
      &native));
  static_cast<FreivaldsResult&>(trace) = result(native);
  trace.a                              = a;
  trace.b                              = b;
  trace.c                              = c;
  return trace;
}

std::size_t freivalds_binary_vectors(std::size_t columns) {
  std::size_t vectors = 0;
  base::check(datamunge_algorithms_freivalds_binary_vectors(columns, &vectors));
  return vectors;
}

FreivaldsBinaryAudit freivalds_binary_audit(
    const FreivaldsMatrix& a,
    const FreivaldsMatrix& b,
    const FreivaldsMatrix& c,
    std::size_t            max_vectors) {
  const Matrices                            matrices(a, b, c);
  datamunge_algorithms_FreivaldsBinaryAudit native{};
  base::check(datamunge_algorithms_freivalds_binary_audit(
      matrices.view(0), matrices.view(1), matrices.view(2), max_vectors, &native));
  return {native.compatible, native.vectors, native.accepted, native.rejected, counts(native.work)};
}

FreivaldsSeedSweep freivalds_seed_sweep(
    const FreivaldsMatrix&  a,
    const FreivaldsMatrix&  b,
    const FreivaldsMatrix&  c,
    const std::vector<int>& rounds,
    std::size_t             trials,
    std::uint64_t           first_seed) {
  const Matrices                          matrices(a, b, c);
  datamunge_algorithms_FreivaldsSeedSweep native{};
  base::check(datamunge_algorithms_freivalds_seed_sweep(
      matrices.view(0),
      matrices.view(1),
      matrices.view(2),
      rounds.data(),
      rounds.size(),
      trials,
      first_seed,
      &native));
  const base::
      Handle<datamunge_algorithms_FreivaldsSeedSweep, datamunge_algorithms_FreivaldsSeedSweep_free>
                     owner(&native);
  FreivaldsSeedSweep sweep;
  sweep.compatible = native.compatible;
  sweep.work       = counts(native.work);
  sweep.rows.reserve(native.row_count);
  sweep.seeds.reserve(native.seed_count);
  for (std::size_t i = 0; i < native.row_count; ++i) {
    const auto& row = native.rows[i];
    sweep.rows.push_back({row.rounds, row.trials, row.accepted});
  }
  for (std::size_t i = 0; i < native.seed_count; ++i) {
    const auto& item = native.seeds[i];
    sweep.seeds.push_back(
        {item.seed, item.accepted, item.failed_round, item.failed_row, item.rounds_completed});
  }
  return sweep;
}

FreivaldsExampleMatrices freivalds_example_matrices() {
  std::mt19937                       rng(3);
  std::uniform_int_distribution<int> uniform(-9, 9);
  auto                               draw        = [&] { return uniform(rng); };
  const auto                         native_draw = [](void* context, int* value) noexcept {
    return base::guard([&] { *value = (*static_cast<decltype(draw)*>(context))(); });
  };
  std::array<double, 1600> a{}, b{}, product{};
  base::check(datamunge_algorithms_freivalds_example_matrices(
      native_draw, &draw, a.data(), b.data(), product.data()));
  return {example_rows(a), example_rows(b), example_rows(product)};
}
} // namespace datamunge::algorithms
