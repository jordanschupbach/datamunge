/// @file count_exploration.cpp
/// @brief Adapt C++ density ownership and vector views to the native implementation.
#include <datamunge/rl/count_exploration.hpp>

namespace datamunge::rl::foundations {

FactorizedDensity::FactorizedDensity(const std::vector<int>& sizes, double prior) {
  base::check(datamunge_rl_FactorizedDensity_init(&density_, base::cview(sizes), prior));
}

FactorizedDensity::FactorizedDensity(const FactorizedDensity& other) {
  base::check(datamunge_rl_FactorizedDensity_copy(&density_, &other.density_));
}

FactorizedDensity::FactorizedDensity(FactorizedDensity&& other) noexcept
    : density_(
          std::exchange(
              other.density_,
              {nullptr, nullptr, 0, other.density_.total, other.density_.prior})) {}

FactorizedDensity& FactorizedDensity::operator=(const FactorizedDensity& other) {
  if (this != &other) {
    FactorizedDensity copy(other);
    std::swap(density_, copy.density_);
  }
  return *this;
}

FactorizedDensity& FactorizedDensity::operator=(FactorizedDensity&& other) noexcept {
  FactorizedDensity moved(std::move(other));
  std::swap(density_, moved.density_);
  return *this;
}

FactorizedDensity::~FactorizedDensity() {
  datamunge_rl_FactorizedDensity_free(&density_);
}

void FactorizedDensity::throw_feature_error(datamunge_status status) {
  if (status == DATAMUNGE_OUT_OF_RANGE)
    throw std::out_of_range(DATAMUNGE_RL_DENSITY_CATEGORY_ERROR);
  throw std::invalid_argument(DATAMUNGE_RL_DENSITY_SHAPE_ERROR);
}

} // namespace datamunge::rl::foundations
