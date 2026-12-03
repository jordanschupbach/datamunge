/// @file pcnn.cpp
/// @brief C++ API over the C PCNN (datamunge/algorithms/pcnn.h).
#include <datamunge/algorithms/pcnn.h>
#include <datamunge/algorithms/pcnn.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Row pointers and widths of a nested image (no copy of the samples).
struct Rows {
  std::vector<const double*> data;   ///< Row pointers.
  std::vector<std::size_t>   widths; ///< Row widths.
  /// @brief Views @p image.
  /// @param image The rows.
  explicit Rows(const std::vector<std::vector<double>>& image) {
    data.reserve(image.size());
    widths.reserve(image.size());
    for (const auto& row : image) {
      data.push_back(row.data());
      widths.push_back(row.size());
    }
  }
};
/// @brief Copies C++ parameters into the C struct.
/// @param p The parameters.
/// @return The C copy.
datamunge_algorithms_PCNNParameters cparams(const PCNNParameters& p) {
  return {p.iterations, p.beta, p.threshold_decay, p.threshold_gain, p.initial_threshold};
}
/// @brief Converts and releases a C trace.
/// @param t The C trace (freed here).
/// @return The C++ trace.
PCNNTrace take(datamunge_algorithms_PCNNTrace& t) {
  struct Owner {
    datamunge_algorithms_PCNNTrace* p;
    ~Owner() { datamunge_algorithms_PCNNTrace_free(p); }
  } owner{&t};
  PCNNTrace r;
  const std::size_t rows = t.rows, cols = t.cols, pixels = rows * cols;
  if (pixels == 0)
    return r;
  auto grid = [&](const int* p) {
    std::vector<std::vector<int>> g;
    g.reserve(rows);
    for (std::size_t i = 0; i < rows; ++i)
      g.emplace_back(p + i * cols, p + (i + 1) * cols);
    return g;
  };
  r.result.first_fire = grid(t.first_fire);
  r.result.pulses.reserve(t.iterations);
  for (std::size_t n = 0; n < t.iterations; ++n)
    r.result.pulses.push_back(grid(t.pulses + n * pixels));
  r.result.time_signature.assign(t.time_signature, t.time_signature + t.iterations);
  r.cells.reserve(t.cell_count);
  for (std::size_t k = 0; k < t.cell_count; ++k) {
    const auto& c = t.cells[k];
    r.cells.push_back({c.iteration, c.row, c.column, c.linking, c.activity, c.before, c.decayed, c.pulse, c.after});
  }
  return r;
}
} // namespace
PCNNResult pcnn_run(const std::vector<std::vector<double>>& image, const PCNNParameters& params) {
  const Rows rows(image);
  const auto p = cparams(params);
  datamunge_algorithms_PCNNTrace t{};
  base::check(datamunge_algorithms_pcnn_run(rows.data.data(), rows.widths.data(), image.size(), &p, &t));
  return take(t).result;
}
PCNNTrace pcnn_trace(
    const std::vector<std::vector<double>>& image,
    const PCNNParameters&                   params,
    PCNNOptions                             options) {
  const Rows rows(image);
  const auto p = cparams(params);
  datamunge_algorithms_PCNNTrace t{};
  base::check(datamunge_algorithms_pcnn_trace(rows.data.data(), rows.widths.data(), image.size(), &p,
                                              {options.max_output_entries, options.max_trace_records}, &t));
  return take(t);
}
} // namespace datamunge::algorithms
