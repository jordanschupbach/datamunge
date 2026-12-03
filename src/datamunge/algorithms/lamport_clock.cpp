/// @file lamport_clock.cpp
/// @brief C++ API over the C Lamport clock (datamunge/algorithms/lamport_clock.h).
#include <datamunge/algorithms/lamport_clock.h>
#include <datamunge/algorithms/lamport_clock.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
LamportEvent LamportClock::step(LamportEventKind kind, std::int64_t message) {
  datamunge_algorithms_LamportClock c{time_};
  datamunge_algorithms_LamportEvent e{};
  base::check(datamunge_algorithms_LamportClock_step(
      &c, static_cast<datamunge_algorithms_LamportEventKind>(kind), message, &e));
  time_ = c.time;
  return {static_cast<LamportEventKind>(e.kind), e.before, e.message_time, e.after};
}
std::int64_t LamportClock::local_event() {
  return local_step().after;
}
std::int64_t LamportClock::send() {
  return send_step().after;
}
std::int64_t LamportClock::receive(std::int64_t message_time) {
  return receive_step(message_time).after;
}
LamportEvent LamportClock::local_step() {
  return step(LamportEventKind::Local, 0);
}
LamportEvent LamportClock::send_step() {
  return step(LamportEventKind::Send, 0);
}
LamportEvent LamportClock::receive_step(std::int64_t message_time) {
  return step(LamportEventKind::Receive, message_time);
}
} // namespace datamunge::algorithms
