/// @file strassen.cpp
/// @brief C++ wrapper over the C seven-product recursion (strassen.h).
#include <cmath>
#include <datamunge/algorithms/strassen.h>
#include <datamunge/algorithms/strassen.hpp>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>
namespace datamunge::algorithms {
namespace {
/// @brief Row-shape and finiteness checks in row order (as the C++ API always reported them),
/// then the row-major copy handed to C.
struct Flat {
  std::vector<double> data;
  std::size_t         rows{}, cols{};
};
/// @brief Validate every finite rectangular row and flatten it.
Flat flatten(const StrassenMatrix& x) {
  Flat f;
  f.rows = x.size();
  f.cols = x.empty() ? 0 : x.front().size();
  for (const auto& row : x) {
    if (row.size() != f.cols)
      throw std::invalid_argument("Strassen ragged matrix");
    for (double v : row)
      if (!std::isfinite(v))
        throw std::invalid_argument("Strassen finite operands required");
  }
  f.data.reserve(f.rows * f.cols);
  for (const auto& row : x) f.data.insert(f.data.end(), row.begin(), row.end());
  return f;
}
/// @brief The C options of @p o.
datamunge_algorithms_StrassenOptions copt(const StrassenOptions& o) {
  return {o.leaf_size, o.max_padded_cells, o.max_scalar_products, o.max_block_additions, o.max_records,
          o.max_history_values};
}
/// @brief Rows of a row-major block.
StrassenMatrix rows(const double* p, std::size_t r, std::size_t c) {
  StrassenMatrix m(r, std::vector<double>(c));
  for (std::size_t i = 0; i < r; ++i)
    for (std::size_t j = 0; j < c; ++j) m[i][j] = p[i * c + j];
  return m;
}
/// @brief Take ownership of a C run.
StrassenRun take(datamunge_algorithms_StrassenRun& c) {
  struct Guard {
    datamunge_algorithms_StrassenRun* p;
    ~Guard() { datamunge_algorithms_StrassenRun_free(p); }
  } guard{&c};
  StrassenRun r;
  r.product            = rows(c.product, c.rows, c.cols);
  r.padded_order       = c.padded_order;
  r.scalar_products    = c.scalar_products;
  r.leaf_accumulations = c.leaf_accumulations;
  r.block_additions    = c.block_additions;
  r.recursive_calls    = c.recursive_calls;
  r.leaf_calls         = c.leaf_calls;
  r.steps.reserve(c.step_count);
  for (std::size_t k = 0; k < c.step_count; ++k) {
    const auto& s = c.steps[k];
    r.steps.push_back({s.path, s.depth, rows(s.result, s.order, s.order), s.scalar_products, s.block_additions});
  }
  return r;
}
/// @brief Validate both operands, then call one C kernel.
template<class Fn>
StrassenRun call(const StrassenMatrix& a, const StrassenMatrix& b, const StrassenOptions& o, Fn fn) {
  const auto fa = flatten(a), fb = flatten(b);
  const auto opts = copt(o);
  datamunge_algorithms_StrassenRun c{};
  base::check(fn(fa.data.data(), fa.rows, fa.cols, fb.data.data(), fb.rows, fb.cols, &opts, &c));
  return take(c);
}
} // namespace
StrassenRun
strassen_run(const StrassenMatrix& a, const StrassenMatrix& b, const StrassenOptions& options) {
  return call(a, b, options, datamunge_algorithms_strassen_run);
}
StrassenRun
strassen_trace(const StrassenMatrix& a, const StrassenMatrix& b, const StrassenOptions& options) {
  return call(a, b, options, datamunge_algorithms_strassen_trace);
}
StrassenMatrix strassen_multiply(const StrassenMatrix& a, const StrassenMatrix& b) {
  const auto fa = flatten(a);
  flatten(b);
  if (b.size() != fa.cols)
    return {};
  return strassen_run(a, b).product;
}
std::vector<StrassenMatrix> strassen_example_matrices() {
  double* data = nullptr;
  base::check(datamunge_algorithms_strassen_example_matrices(&data));
  base::CBuffer<double> owned(data);
  return {rows(data, 100, 100), rows(data + 100 * 100, 100, 100)};
}
StrassenRun strassen_schoolbook_run(
    const StrassenMatrix&  a,
    const StrassenMatrix&  b,
    const StrassenOptions& options) {
  return call(a, b, options, datamunge_algorithms_strassen_schoolbook_run);
}
} // namespace datamunge::algorithms
