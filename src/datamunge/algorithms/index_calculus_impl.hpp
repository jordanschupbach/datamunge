#pragma once
/// @file index_calculus_impl.hpp
/// @brief Shared private adapter for borrowed index-calculus tables.
#include <datamunge/algorithms/index_calculus.h>

#include <datamunge/algorithms/index_calculus.hpp>

namespace datamunge::algorithms::index_calculus_detail {
/// @brief Borrowed C view of a C++ table.
inline datamunge_algorithms_IndexCalculusTable table_view(const IndexCalculusTable& t) {
  datamunge_algorithms_IndexCalculusTable c{};
  c.p                  = t.p;
  c.g                  = t.g;
  c.bound              = t.bound;
  c.order_factors      = const_cast<std::uint64_t*>(t.order_factors.data());
  c.order_factor_count = t.order_factors.size();
  c.factor_base        = const_cast<std::uint64_t*>(t.factor_base.data());
  c.factor_base_count  = t.factor_base.size();
  c.logarithms         = const_cast<std::uint64_t*>(t.logarithms.data());
  c.logarithm_count    = t.logarithms.size();
  c.query_state        = t.query_state;
  c.status             = static_cast<int>(t.status);
  c.work               = {
      t.work.relation_attempts,
      t.work.accepted_relations,
      t.work.divisibility_tests,
      t.work.field_pivots,
      t.work.row_eliminations};
  return c;
}
} // namespace datamunge::algorithms::index_calculus_detail
