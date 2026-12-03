/// @file cycle_detection.cpp
/// @brief C++ API over the C Brent/Floyd kernels (datamunge/algorithms/cycle_detection.h).
#include <datamunge/algorithms/cycle_detection.h>
#include <datamunge/algorithms/cycle_detection.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Calls a C++ transition for the C kernels.
/// @param user The CycleFunction.
/// @param x Input state.
/// @param out Receives f(x).
/// @return DATAMUNGE_OK, or a runtime error carrying a thrown exception.
datamunge_status transition(void* user,std::uint64_t x,std::uint64_t* out) {
  return base::guard([&] {*out=(*static_cast<const CycleFunction*>(user))(x);});
}
/// @brief Callback data for @p f.
/// @param f The transition.
/// @return Opaque pointer.
void* data(const CycleFunction& f) {return const_cast<CycleFunction*>(&f);}
/// @brief Rejects an empty transition as the original evaluator did.
/// @param f The transition.
/// @throws std::bad_function_call If @p f is empty.
void require(const CycleFunction& f) {
  if(!f) throw std::bad_function_call();
}
/// @brief Converts C work.
/// @param w The C work.
/// @return The C++ work.
CycleWork convert(const datamunge_algorithms_CycleWork& w) {
  CycleWork r;
  r.result={w.result.lambda,w.result.mu};r.entry=w.entry;r.evaluations=w.evaluations;
  r.detection_evaluations=w.detection_evaluations;r.alignment_evaluations=w.alignment_evaluations;
  r.entry_evaluations=w.entry_evaluations;r.period_evaluations=w.period_evaluations;r.comparisons=w.comparisons;
  return r;
}
} // namespace

CycleResult brent_cycle_detection(std::uint64_t x0,const CycleFunction& f) {
  return brent_cycle_work(x0,f).result;
}
CycleResult floyd_cycle_detection(std::uint64_t x0,const CycleFunction& f) {
  return floyd_cycle_work(x0,f).result;
}
CycleWork brent_cycle_work(std::uint64_t x0,const CycleFunction& f,CycleOptions options) {
  require(f);datamunge_algorithms_CycleWork w{};
  base::check(datamunge_algorithms_brent_cycle_work(x0,transition,data(f),options.max_evaluations,&w));
  return convert(w);
}
CycleWork floyd_cycle_work(std::uint64_t x0,const CycleFunction& f,CycleOptions options) {
  require(f);datamunge_algorithms_CycleWork w{};
  base::check(datamunge_algorithms_floyd_cycle_work(x0,transition,data(f),options.max_evaluations,&w));
  return convert(w);
}
BrentCycleTrace brent_cycle_trace(std::uint64_t x0,const CycleFunction& f,CycleOptions options) {
  require(f);datamunge_algorithms_BrentCycleTrace t{};
  base::check(datamunge_algorithms_brent_cycle_trace(x0,transition,data(f),options.max_evaluations,&t));
  struct Owner {datamunge_algorithms_BrentCycleTrace* p;~Owner(){datamunge_algorithms_BrentCycleTrace_free(p);}} owner{&t};
  BrentCycleTrace r;r.work=convert(t.work);r.steps.reserve(t.step_count);
  for(std::size_t i=0;i<t.step_count;++i) {
    const auto& s=t.steps[i];
    r.steps.push_back({static_cast<CyclePhase>(s.phase),s.reference,s.runner,s.reference_index,s.runner_index,
                       s.power,s.offset,s.evaluations,s.checkpoint});
  }
  return r;
}
FloydCycleTrace floyd_cycle_trace(std::uint64_t x0,const CycleFunction& f,CycleOptions options,std::size_t max_records) {
  require(f);datamunge_algorithms_FloydCycleTrace t{};
  base::check(datamunge_algorithms_floyd_cycle_trace(x0,transition,data(f),options.max_evaluations,max_records,&t));
  struct Owner {datamunge_algorithms_FloydCycleTrace* p;~Owner(){datamunge_algorithms_FloydCycleTrace_free(p);}} owner{&t};
  FloydCycleTrace r;r.work=convert(t.work);r.steps.reserve(t.step_count);
  for(std::size_t i=0;i<t.step_count;++i) {
    const auto& s=t.steps[i];
    r.steps.push_back({static_cast<CyclePhase>(s.phase),s.tortoise,s.hare,s.tortoise_index,s.hare_index,
                       s.progress,s.evaluations,s.phase_entry});
  }
  return r;
}
std::uint64_t quadratic_cycle_step(std::uint64_t state,std::uint64_t modulus,std::uint64_t constant) {
  std::uint64_t out=0;
  base::check(datamunge_algorithms_quadratic_cycle_step(state,modulus,constant,&out));
  return out;
}
std::vector<std::uint64_t> iterate_states(std::uint64_t x0,const CycleFunction& f,std::size_t count) {
  std::vector<std::uint64_t> states(count);
  // An empty function reaches the trampoline and throws std::bad_function_call, as before.
  base::check(datamunge_algorithms_iterate_states(x0,transition,data(f),count,states.data()));
  return states;
}
std::vector<std::uint64_t> rho_successors(std::size_t mu,std::size_t lambda) {
  std::uint64_t* next=nullptr;std::size_t count=0;
  base::check(datamunge_algorithms_rho_successors(mu,lambda,&next,&count));
  base::CBuffer<std::uint64_t> owned(next);
  return std::vector<std::uint64_t>(next,next+count);
}
std::uint64_t sum_squared_decimal_digits(std::uint64_t value) noexcept {
  return datamunge_algorithms_sum_squared_decimal_digits(value);
}
bool is_happy_number(std::uint64_t value) {
  bool out=false;
  base::check(datamunge_algorithms_is_happy_number(value,&out));
  return out;
}
} // namespace datamunge::algorithms
