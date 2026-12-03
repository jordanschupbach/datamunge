/// @file karn.cpp
/// @brief C++ API over the C Karn estimator (datamunge/algorithms/karn.h).
#include <datamunge/algorithms/karn.h>
#include <datamunge/algorithms/karn.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Converts a C++ state.
/// @param s The C++ state.
/// @return The C estimator.
datamunge_algorithms_KarnEstimator to_c(const KarnState& s) {
  return {{s.srtt, s.rttvar, s.rto, s.initialized}};
}
/// @brief Converts a C state.
/// @param s The C state.
/// @return The C++ state.
KarnState from_c(const datamunge_algorithms_KarnState& s) {
  return {s.srtt, s.rttvar, s.rto, s.initialized};
}
/// @brief Converts a C event.
/// @param e The C event.
/// @return The C++ event.
KarnEvent from_c(const datamunge_algorithms_KarnEvent& e) {
  return {static_cast<KarnAction>(e.action), e.sample, from_c(e.before), from_c(e.after)};
}
} // namespace
KarnEstimator::KarnEstimator(double initial) {
  datamunge_algorithms_KarnEstimator c{};
  base::check(datamunge_algorithms_KarnEstimator_init(&c, initial));
  state_ = from_c(c.state);
}
KarnEvent KarnEstimator::ack(double sample, bool retransmitted) {
  auto                           c = to_c(state_);
  datamunge_algorithms_KarnEvent e{};
  base::check(datamunge_algorithms_KarnEstimator_ack(&c, sample, retransmitted, &e));
  state_ = from_c(c.state);
  return from_c(e);
}
KarnEvent KarnEstimator::timeout() {
  auto                           c = to_c(state_);
  datamunge_algorithms_KarnEvent e{};
  base::check(datamunge_algorithms_KarnEstimator_timeout(&c, &e));
  state_ = from_c(c.state);
  return from_c(e);
}
void KarnEstimator::on_ack(double sample, bool retransmitted) {
  (void)ack(sample, retransmitted);
}
void KarnEstimator::on_timeout() {
  (void)timeout();
}
} // namespace datamunge::algorithms
