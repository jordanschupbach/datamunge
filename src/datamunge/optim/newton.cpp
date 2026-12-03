/// @file newton.cpp
/// @brief Newton: C++ wrapper over the C API in newton.h.
#include <datamunge/optim/newton.hpp>

#include <datamunge/optim/detail/function_bridge.hpp>
#include <datamunge/optim/newton.h>

#include <algorithm>

namespace datamunge::optim {
/// @brief Hessian trampoline that keeps the C++ row-by-row shape check and its message.
namespace {

/// @brief The bridge's table plus the Hessian source and its flattened copy.
struct Context {
  datamunge_optim_HessianFunction inner; ///< The bridge's table (evaluate and gradient).
  HessianFunction* function;             ///< Borrowed objective.
  std::vector<double> x;                 ///< Point handed to hessian().
  std::vector<double> flat;              ///< Last Hessian, n x n row-major.
};

/// @brief Forwards evaluate to the bridge.
datamunge_status evaluate(void* self, const double* x, std::size_t n, double* value) {
  const auto& t = static_cast<Context*>(self)->inner;
  return t.evaluate(t.self, x, n, value);
}

/// @brief Forwards gradient to the bridge.
datamunge_status gradient(void* self, const double* x, std::size_t n, const double** out, std::size_t* size) {
  const auto& t = static_cast<Context*>(self)->inner;
  return t.gradient(t.self, x, n, out, size);
}

/// @brief Requires n rows of exactly n entries (extra rows are ignored) and hands back n x n.
datamunge_status hessian(void* self, const double* x, std::size_t n, const double** out, std::size_t* rows,
                         std::size_t* cols) {
  auto* c = static_cast<Context*>(self);
  return base::guard([&] {
    c->x.assign(x, x + n);
    const auto h = c->function->hessian(c->x);
    for (std::size_t i = 0; i < n; ++i)
      if (i >= h.size() || h[i].size() != n)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Newton: Hessian has wrong dimension");
    c->flat.resize(n * n);
    for (std::size_t i = 0; i < n; ++i) std::copy_n(h[i].data(), n, c->flat.data() + i * n);
    *out = c->flat.data();
    *rows = n;
    *cols = n;
    return DATAMUNGE_OK;
  });
}

} // namespace

Newton::Newton(NewtonOptions o) : options_(o) {}

double Newton::optimize(HessianFunction& f, std::vector<double>& x) const {
  const datamunge_optim_NewtonOptions options{options_.max_iterations, options_.tolerance, options_.damping};
  detail::FunctionBridge bridge(&x);
  Context context{bridge.hessian(f), &f, {}, {}};
  const datamunge_optim_HessianFunction table{&context, evaluate, gradient, hessian};
  double value = 0.0;
  base::check(datamunge_optim_Newton_optimize(&options, &table, x.data(), x.size(), &value));
  return value;
}

} // namespace datamunge::optim
