/// @file best_bin_first.cpp
/// @brief Bucketed Best Bin First search (wrapper over datamunge/geometry/best_bin_first.h).

#include <datamunge/geometry/best_bin_first.hpp>

namespace datamunge::geometry {

/// @brief Helpers for best_bin_first.cpp.
namespace {
/// @brief Borrowed C row views of a point set.
struct Rows {
  std::vector<const double*> rows;  ///< Row pointers.
  std::vector<std::size_t>   sizes; ///< Row lengths.
  /// @brief Build views of @p points.
  explicit Rows(const std::vector<std::vector<double>>& points) {
    rows.reserve(points.size());
    sizes.reserve(points.size());
    for (const auto& p : points) {
      rows.push_back(p.data());
      sizes.push_back(p.size());
    }
  }
};
}  // namespace

BestBinFirstKd::BestBinFirstKd(std::vector<std::vector<double>> points, int leaf_size, BinPriority priority)
    : points_(std::move(points)) {
  const Rows                         r(points_);
  datamunge_geometry_BestBinFirstKd* t = nullptr;
  base::check(datamunge_geometry_BestBinFirstKd_create(r.rows.data(), r.sizes.data(), r.rows.size(), leaf_size,
                                                       static_cast<datamunge_geometry_BinPriority>(priority), &t));
  tree_.reset(t, datamunge_geometry_BestBinFirstKd_free);
  dim_ = datamunge_geometry_BestBinFirstKd_dimension(t);
}

std::size_t BestBinFirstKd::leaf_count() const noexcept {
  return datamunge_geometry_BestBinFirstKd_leaf_count(tree_.get());
}

BestBinFirstResult BestBinFirstKd::knn(const std::vector<double>& query, int k, int max_examined) const {
  datamunge_geometry_BestBinFirstResult c{};
  base::check(datamunge_geometry_BestBinFirstKd_knn(tree_.get(), query.data(), query.size(), k, max_examined, &c));
  struct Guard {
    datamunge_geometry_BestBinFirstResult* p;
    ~Guard() { datamunge_geometry_BestBinFirstResult_free(p); }
  } guard{&c};
  BestBinFirstResult result;
  result.indices.assign(c.indices, c.indices + c.count);
  result.distances.assign(c.distances, c.distances + c.count);
  result.examined = c.examined;
  result.leaves   = c.leaves;
  result.exact    = c.exact;
  return result;
}

std::vector<int> knn_brute_force(const std::vector<std::vector<double>>& points, const std::vector<double>& query, int k) {
  const Rows  r(points);
  int*        out = nullptr;
  std::size_t n   = 0;
  base::check(datamunge_geometry_knn_brute_force(r.rows.data(), r.rows.size(), query.data(), query.size(), k, &out, &n));
  base::CBuffer<int> owned(out);
  return std::vector<int>(out, out + n);
}

std::vector<std::vector<int>> knn_lists(const std::vector<std::vector<double>>& points, int k) {
  const Rows   r(points);
  int*         out    = nullptr;
  std::size_t* counts = nullptr;
  base::check(datamunge_geometry_knn_lists(r.rows.data(), r.sizes.data(), r.rows.size(), k, &out, &counts));
  base::CBuffer<int>         owned(out);
  base::CBuffer<std::size_t> owned_counts(counts);
  std::vector<std::vector<int>> lists(points.size());
  for (std::size_t i = 0; i < points.size(); ++i) {
    const int* row = out + i * static_cast<std::size_t>(k);
    lists[i].assign(row, row + counts[i]);
  }
  return lists;
}

}  // namespace datamunge::geometry
