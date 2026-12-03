/// @file wang_landau.cpp
/// @brief C++ wrapper over the C Wang-Landau sampler (wang_landau.h).
#include <datamunge/algorithms/wang_landau.h>
#include <datamunge/algorithms/wang_landau.hpp>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>
namespace datamunge::algorithms {
/// @brief Execute the original spin-flip and flatness producer once with explicit resource stopping.
WangLandauWork wang_landau_work(int N, WangLandauOptions o) {
  datamunge_algorithms_WangLandauWork c{};
  base::check(datamunge_algorithms_wang_landau_work(
      N,
      {o.flatness, o.log_f_min, o.seed, o.max_moves, o.check_interval, o.max_move_records,
       o.max_check_records},
      &c));
  struct Free {
    datamunge_algorithms_WangLandauWork* p;
    ~Free() { datamunge_algorithms_WangLandauWork_free(p); }
  } guard{&c};
  WangLandauWork r;
  r.log_density.assign(c.log_density, c.log_density + c.bins);
  r.histogram.assign(c.histogram, c.histogram + c.bins);
  r.move_records.reserve(c.move_record_count);
  for (std::size_t i = 0; i < c.move_record_count; ++i) {
    const auto& m = c.move_records[i];
    r.move_records.push_back({m.before, m.proposed, m.after, m.spin, m.log_ratio, m.uniform, m.log_f,
                              m.random_used != 0, m.accepted != 0});
  }
  r.check_records.reserve(c.check_record_count);
  for (std::size_t i = 0; i < c.check_record_count; ++i) {
    const auto& k = c.check_records[i];
    r.check_records.push_back({k.moves, k.log_f,
                               std::vector<std::size_t>(k.histogram, k.histogram + c.bins),
                               k.minimum, k.mean, k.flat != 0});
  }
  r.moves            = c.moves;
  r.accepted         = c.accepted;
  r.checks           = c.checks;
  r.completed_stages = c.completed_stages;
  r.log_f_remaining  = c.log_f_remaining;
  r.complete         = c.complete != 0;
  return r;
}
/// @brief Require the same bounded producer to finish before returning the legacy vector result.
std::vector<double> wang_landau_dos(int N, double flatness, double log_f_min, std::uint64_t seed) {
  WangLandauOptions o;
  o.flatness  = flatness;
  o.log_f_min = log_f_min;
  o.seed      = seed;
  auto r      = wang_landau_work(N, o);
  if (!r.complete)
    throw std::runtime_error("Wang-Landau move limit");
  return r.log_density;
}
} // namespace datamunge::algorithms
