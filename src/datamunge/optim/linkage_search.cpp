/// @file
/// @brief linkage_search(): C++ wrapper over the C API in linkage_search.h.

#include <datamunge/optim/linkage_search.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/linkage_search.h>

namespace datamunge::optim {
/// @brief Callback trampoline over the borrowed objective.
namespace {

/// @brief The borrowed objective plus a reusable point for its argument.
struct Context {
  const CategoricalObjective* objective; ///< Borrowed objective.
  CategoricalPoint point;                ///< Bits handed to the objective.
};

/// @brief Calls the C++ objective on the C point.
/// @param user The Context.
/// @param point Bit per coordinate.
/// @param dimension Coordinate count.
/// @param loss Receives the loss.
/// @return DATAMUNGE_OK, or DATAMUNGE_RUNTIME_ERROR with the exception held for base::check().
datamunge_status objective_trampoline(void* user, const std::size_t* point, std::size_t dimension, double* loss) {
  auto* c = static_cast<Context*>(user);
  return base::guard([&] {
    c->point.assign(point, point + dimension);
    *loss = (*c->objective)(c->point);
  });
}

} // namespace

DiscreteDistributionResult linkage_search(const CategoricalObjective& objective, std::size_t dimension,
                                           const LinkageSearchOptions& options) {
  const datamunge_optim_LinkageSearchOptions c_options{options.evaluations, options.seed, options.population,
                                                       static_cast<int>(options.method)};
  struct Owner {
    datamunge_optim_DiscreteDistributionResult c{}; ///< The C result.
    ~Owner() { datamunge_optim_DiscreteDistributionResult_free(&c); }
  } owner;
  Context context{&objective, {}};
  base::check(datamunge_optim_linkage_search(objective ? objective_trampoline : nullptr, &context, dimension,
                                             &c_options, &owner.c));
  const auto& c = owner.c;
  return {CategoricalPoint(c.point, c.point + c.dimension), c.value, c.evaluations};
}

} // namespace datamunge::optim
