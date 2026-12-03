/// @file hamming_distance.cpp
/// @brief C++ API over the C Hamming diagnostics (datamunge/algorithms/hamming_distance.h).
#include <datamunge/algorithms/hamming_distance.h>
#include <datamunge/algorithms/hamming_distance.hpp>

#include "../plot/detail/builder.hpp"
#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Text views of a word list (valid while @p words lives).
std::vector<datamunge_text> views(const std::vector<std::string>& words) {
  std::vector<datamunge_text> out;
  out.reserve(words.size());
  for (const auto& w : words) out.push_back(base::text(w));
  return out;
}
/// @brief Column copy of @p n doubles.
std::vector<double> column(const double* p, std::size_t n) { return n ? std::vector<double>(p, p + n) : std::vector<double>{}; }
} // namespace

std::size_t hamming_bit_distance(std::uint64_t a, std::uint64_t b) {
  return datamunge_algorithms_hamming_bit_distance(a, b);
}

dstruct::DataFrame hamming_comparison(const std::string& a, const std::string& b) {
  datamunge_algorithms_HammingComparison c{};
  base::check(datamunge_algorithms_hamming_comparison(base::text(a), base::text(b), &c));
  struct Owner {
    datamunge_algorithms_HammingComparison* p;
    ~Owner() { datamunge_algorithms_HammingComparison_free(p); }
  } owner{&c};
  dstruct::DataFrame out;
  out.add_column("position", column(c.position, c.rows));
  out.add_column("a_byte", column(c.a_byte, c.rows));
  out.add_column("b_byte", column(c.b_byte, c.rows));
  out.add_column("mismatch", column(c.mismatch, c.rows));
  out.add_column("cumulative_distance", column(c.cumulative_distance, c.rows));
  return out;
}

graphics::RPlot plot_hamming_comparison(const std::string& a, const std::string& b) {
  auto p = graphics::RPlot::create();
  {
    graphics::detail::Builder builder(p);
    base::check(datamunge_algorithms_plot_hamming_comparison(builder.c(), base::text(a), base::text(b)));
  }
  return p;
}

linalg::DenseMatrix<double> hamming_distance_matrix(const std::vector<std::string>& words) {
  const auto w = views(words);
  double* d = nullptr;
  base::check(datamunge_algorithms_hamming_distance_matrix(w.data(), w.size(), &d));
  base::CBuffer<double> owned(d);
  const std::size_t m = words.size();
  linalg::DenseMatrix<double> out(m, m, 0);
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t j = 0; j < m; ++j) out(i, j) = d[i * m + j];
  return out;
}

dstruct::DataFrame hamming_code_summary(const std::vector<std::string>& words) {
  const auto w = views(words);
  datamunge_algorithms_HammingCodeSummary s{};
  base::check(datamunge_algorithms_hamming_code_summary(w.data(), w.size(), &s));
  dstruct::DataFrame out;
  out.add_column("words", std::vector<double>{s.words});
  out.add_column("width", std::vector<double>{s.width});
  out.add_column("minimum_distance", std::vector<double>{s.minimum_distance});
  out.add_column("detectable_errors", std::vector<double>{s.detectable_errors});
  out.add_column("correctable_errors", std::vector<double>{s.correctable_errors});
  return out;
}

dstruct::DataFrame hamming_nearest(const std::vector<std::string>& words, const std::string& query) {
  const auto w = views(words);
  std::vector<double> distance(words.size()), nearest(words.size());
  base::check(datamunge_algorithms_hamming_nearest(w.data(), w.size(), base::text(query), distance.data(),
                                                   nearest.data()));
  dstruct::DataFrame out;
  out.add_column("codeword", words);
  out.add_column("distance", distance);
  out.add_column("nearest", nearest);
  return out;
}

dstruct::DataFrame hamming_shells(std::size_t n, std::size_t q) {
  datamunge_algorithms_HammingShells s{};
  base::check(datamunge_algorithms_hamming_shells(n, q, &s));
  struct Owner {
    datamunge_algorithms_HammingShells* p;
    ~Owner() { datamunge_algorithms_HammingShells_free(p); }
  } owner{&s};
  dstruct::DataFrame out;
  out.add_column("distance", column(s.distance, s.rows));
  out.add_column("shell_size", column(s.shell_size, s.rows));
  out.add_column("ball_volume", column(s.ball_volume, s.rows));
  out.add_column("probability", column(s.probability, s.rows));
  out.add_column("cumulative_probability", column(s.cumulative_probability, s.rows));
  return out;
}
} // namespace datamunge::algorithms
