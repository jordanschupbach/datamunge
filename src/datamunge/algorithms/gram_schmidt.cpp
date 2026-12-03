/// @file gram_schmidt.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/gram_schmidt.h).
#include <datamunge/algorithms/gram_schmidt.h>
#include <datamunge/algorithms/gram_schmidt.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
struct Rows {
  std::vector<const double*> pointers;
  std::vector<std::size_t>   sizes;
  explicit Rows(const std::vector<std::vector<double>>& v) {
    pointers.reserve(v.size());
    sizes.reserve(v.size());
    for (const auto& row : v) {
      pointers.push_back(row.data());
      sizes.push_back(row.size());
    }
  }
};
datamunge_algorithms_GramSchmidtOptions c_options(const GramSchmidtOptions& o) {
  return {o.tolerance, o.passes, o.max_input_entries, o.max_trace_entries};
}
std::vector<double> slice(const double* p, std::size_t d) { return d ? std::vector<double>(p, p + d) : std::vector<double>(); }
GramSchmidtRun take(const datamunge_algorithms_GramSchmidtRun& c) {
  GramSchmidtRun r;
  const std::size_t d = c.work.dimension;
  r.basis.reserve(c.basis_rows);
  for (std::size_t k = 0; k < c.basis_rows; ++k) r.basis.push_back(slice(c.basis + k * d, d));
  r.input_rows.assign(c.input_rows, c.input_rows + c.basis_rows);
  r.work.rows         = c.work.rows;
  r.work.dimension    = c.work.dimension;
  r.work.projections  = c.work.projections;
  r.work.dot_products = c.work.dot_products;
  r.work.dot_terms    = c.work.dot_terms;
  r.work.update_terms = c.work.update_terms;
  r.work.divisions    = c.work.divisions;
  return r;
}
} // namespace
std::vector<std::vector<double>> gram_schmidt(const std::vector<std::vector<double>>& vectors) {
  GramSchmidtOptions o;
  o.max_input_entries = 0;
  o.max_trace_entries = 0;
  return gram_schmidt_run(vectors, o).basis;
}
GramSchmidtRun gram_schmidt_run(
    const std::vector<std::vector<double>>& vectors,
    GramSchmidtOptions                      options) {
  const Rows rows(vectors);
  datamunge_algorithms_GramSchmidtRun c{};
  base::check(datamunge_algorithms_gram_schmidt_run(rows.pointers.data(), rows.sizes.data(), vectors.size(),
                                                    c_options(options), &c));
  base::Handle<datamunge_algorithms_GramSchmidtRun, datamunge_algorithms_GramSchmidtRun_free> owned(&c);
  return take(c);
}
GramSchmidtTrace gram_schmidt_trace(
    const std::vector<std::vector<double>>& vectors,
    GramSchmidtOptions                      options) {
  const Rows rows(vectors);
  datamunge_algorithms_GramSchmidtTrace c{};
  base::check(datamunge_algorithms_gram_schmidt_trace(rows.pointers.data(), rows.sizes.data(), vectors.size(),
                                                      c_options(options), &c));
  base::Handle<datamunge_algorithms_GramSchmidtTrace, datamunge_algorithms_GramSchmidtTrace_free> owned(&c);
  GramSchmidtTrace t;
  t.run = take(c.run);
  const std::size_t d = c.run.work.dimension;
  t.projections.reserve(c.projection_count);
  for (std::size_t k = 0; k < c.projection_count; ++k) {
    const auto& p = c.projections[k];
    GramSchmidtProjection q;
    q.input_row   = p.input_row;
    q.basis_row   = p.basis_row;
    q.pass        = p.pass;
    q.coefficient = p.coefficient;
    q.before      = slice(c.projection_values + 2 * d * k, d);
    q.after       = slice(c.projection_values + 2 * d * k + d, d);
    t.projections.push_back(std::move(q));
  }
  t.rows.reserve(c.row_count);
  for (std::size_t k = 0; k < c.row_count; ++k) {
    const auto& r = c.rows[k];
    t.rows.push_back({r.input_row, slice(c.row_residuals + d * k, d), r.norm, r.accepted != 0, r.accepted_rows});
  }
  t.captured_entries = c.captured_entries;
  return t;
}
} // namespace datamunge::algorithms
