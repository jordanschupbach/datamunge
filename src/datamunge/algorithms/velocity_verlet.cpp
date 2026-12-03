/// @file velocity_verlet.cpp
/// @brief C++ wrapper over the C velocity-Verlet integrator (velocity_verlet.h).
#include <datamunge/algorithms/velocity_verlet.h>
#include <datamunge/algorithms/velocity_verlet.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
/// @brief Private callback trampoline.
namespace {
/// @brief The borrowed acceleration callback type.
using Accel = std::function<std::vector<double>(const std::vector<double>&)>;
/// @brief Calls the C++ callback from C and checks the result shape.
datamunge_status trampoline(void* user, const double* x, std::size_t dim, double* out) {
  return base::guard([&]() -> datamunge_status {
    auto a = (*static_cast<const Accel*>(user))(std::vector<double>(x, x + dim));
    if (a.size() != dim)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Verlet acceleration shape");
    std::copy(a.begin(), a.end(), out);
    return DATAMUNGE_OK;
  });
}
} // namespace
/// @brief Implement the checked drift/kick producer and capture the same executed operands.
VerletWork velocity_verlet_work(
    const std::function<std::vector<double>(const std::vector<double>&)>& accel,
    std::vector<double>                                                   x,
    std::vector<double>                                                   v,
    double                                                                t0,
    double                                                                t1,
    int                                                                   count,
    std::size_t                                                           max_records) {
  const std::size_t               dim = x.size() == v.size() ? x.size() : 0;
  datamunge_algorithms_VerletWork c{};
  base::check(datamunge_algorithms_velocity_verlet_work(
      accel ? trampoline : nullptr, const_cast<void*>(static_cast<const void*>(&accel)), x.data(),
      v.data(), dim, t0, t1, count, max_records, &c));
  struct Free {
    datamunge_algorithms_VerletWork* p;
    ~Free() { datamunge_algorithms_VerletWork_free(p); }
  } guard{&c};
  VerletWork r;
  r.solution.t.assign(c.t, c.t + c.points);
  r.solution.x.reserve(c.points);
  r.solution.v.reserve(c.points);
  for (std::size_t i = 0; i < c.points; ++i) {
    r.solution.x.emplace_back(c.x + i * dim, c.x + (i + 1) * dim);
    r.solution.v.emplace_back(c.v + i * dim, c.v + (i + 1) * dim);
  }
  r.steps.reserve(c.step_count);
  for (std::size_t i = 0; i < c.step_count; ++i) {
    const auto& s    = c.steps[i];
    auto        copy = [dim](const double* p) { return std::vector<double>(p, p + dim); };
    r.steps.push_back(
        {copy(s.before_x), copy(s.before_v), copy(s.old_acceleration), copy(s.new_acceleration),
         copy(s.after_x), copy(s.after_v)});
  }
  r.acceleration_calls = c.acceleration_calls;
  r.step_size          = c.step_size;
  return r;
}
/// @brief Delegate the legacy trajectory API to the same checked producing kernel.
VerletSolution velocity_verlet(
    const std::function<std::vector<double>(const std::vector<double>&)>& accel,
    std::vector<double>                                                   x,
    std::vector<double>                                                   v,
    double                                                                t0,
    double                                                                t1,
    int                                                                   count) {
  return velocity_verlet_work(accel, std::move(x), std::move(v), t0, t1, count).solution;
}
} // namespace datamunge::algorithms
