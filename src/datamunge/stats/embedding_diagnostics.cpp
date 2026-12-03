/// @file embedding_diagnostics.cpp
/// @brief C++ wrappers over the C embedding diagnostics (datamunge/stats/embedding_diagnostics.h).
#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/embedding_diagnostics.h>
#include <datamunge/stats/embedding_diagnostics.hpp>
namespace datamunge::stats {
dstruct::DataFrame embedding_swiss_roll(std::size_t n, std::uint64_t seed) {
  if (!n || n > 2000)
    base::check(datamunge_stats_embedding_swiss_roll(n, seed, nullptr, nullptr, nullptr, nullptr, nullptr));
  std::vector<double> t(n), h(n), x(n), y(n), z(n);
  base::check(datamunge_stats_embedding_swiss_roll(n, seed, x.data(), y.data(), z.data(), t.data(), h.data()));
  dstruct::DataFrame d;
  d.add_column("x", x);
  d.add_column("y", y);
  d.add_column("z", z);
  d.add_column("t", t);
  d.add_column("height", h);
  return d;
}
dstruct::DataFrame embedding_group_distances(
    const linalg::DenseMatrix<double>& y,
    const std::vector<std::string>&    labels) {
  std::vector<datamunge_text> cl;
  cl.reserve(labels.size());
  for (const auto& l : labels)
    cl.push_back(base::text(l));
  const datamunge_cmat_f64 view{
      y.data().data(), y.rows(), y.cols(), static_cast<std::ptrdiff_t>(y.cols()), 1};
  double out[4];
  base::check(datamunge_stats_embedding_group_distances(view, cl.data(), cl.size(), out));
  dstruct::DataFrame d;
  d.add_column("within", std::vector<double>{out[0]});
  d.add_column("between", std::vector<double>{out[1]});
  d.add_column("within_pairs", std::vector<double>{out[2]});
  d.add_column("between_pairs", std::vector<double>{out[3]});
  return d;
}
double embedding_abs_correlation(const std::vector<double>& a, const std::vector<double>& b) {
  double out = 0;
  base::check(datamunge_stats_embedding_abs_correlation(a.data(), a.size(), b.data(), b.size(), &out));
  return out;
}
} // namespace datamunge::stats
