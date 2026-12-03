/// @file random.cpp
/// @brief RandomGenerator samplers and the engine classes of random.hpp, as wrappers over the C
///        engines and samplers of datamunge/random/random.h.
#include <datamunge/base/bridge.hpp>
#include <datamunge/random/random.hpp>

#include <stdexcept>

namespace datamunge::random {
namespace {

/// @brief The SplitMix64 key expansion of a 64-bit seed.
std::array<std::uint32_t, 8> seed_key(std::uint64_t seed) {
  std::array<std::uint32_t, 8> key{};
  datamunge_random_chacha20_seed_key(seed, key.data());
  return key;
}

/// @brief datamunge_random_NextU64 over a RandomGenerator (also user-derived ones).
datamunge_status generator_next(void* engine, std::uint64_t* out) {
  return base::guard([&] { *out = static_cast<RandomGenerator*>(engine)->next_u64(); });
}

} // namespace

RandomSource::RandomSource(RandomGenerator& generator) noexcept
    : generator_(generator), source_(datamunge_random_source(&generator_next, &generator)) {
  source_.has_spare = generator.has_spare_ ? 1 : 0;
  source_.spare = generator.spare_;
}

RandomSource::~RandomSource() {
  generator_.has_spare_ = source_.has_spare != 0;
  generator_.spare_ = source_.spare;
}

double RandomGenerator::uniform01() {
  RandomSource source(*this);
  double value = 0.0;
  base::check(datamunge_random_uniform01(source.get(), &value));
  return value;
}

double RandomGenerator::uniform(double lower, double upper) {
  RandomSource source(*this);
  double value = 0.0;
  base::check(datamunge_random_uniform(source.get(), lower, upper, &value));
  return value;
}

std::uint64_t RandomGenerator::uniform_u64(std::uint64_t lower, std::uint64_t upper) {
  RandomSource source(*this);
  std::uint64_t value = 0;
  base::check(datamunge_random_uniform_u64(source.get(), lower, upper, &value));
  return value;
}

bool RandomGenerator::bernoulli(double probability) {
  RandomSource source(*this);
  int value = 0;
  base::check(datamunge_random_bernoulli(source.get(), probability, &value));
  return value != 0;
}

double RandomGenerator::exponential(double rate) {
  RandomSource source(*this);
  double value = 0.0;
  base::check(datamunge_random_exponential(source.get(), rate, &value));
  return value;
}

double RandomGenerator::normal() {
  double value = 0.0;
  datamunge_status status;
  {
    RandomSource source(*this);
    status = datamunge_random_normal(source.get(), &value);
  }
  base::check(status);
  return value;
}

double RandomGenerator::normal(double mean, double standard_deviation) {
  double value = 0.0;
  datamunge_status status;
  {
    RandomSource source(*this);
    status = datamunge_random_normal_scaled(source.get(), mean, standard_deviation, &value);
  }
  base::check(status);
  return value;
}

SplitMix64::SplitMix64(std::uint64_t seed) { datamunge_random_SplitMix64_seed(&engine_, seed); }

std::uint64_t SplitMix64::next_u64() { return datamunge_random_SplitMix64_next(&engine_); }

Acorn64::Acorn64(std::uint64_t seed, std::size_t order) {
  if (order == 0) base::check(datamunge_random_acorn64_seed(seed, 0, nullptr));
  state_.resize(order + 1);
  base::check(datamunge_random_acorn64_seed(seed, order, state_.data()));
}

Acorn64::Acorn64(std::vector<std::uint64_t> state) : state_(std::move(state)) {
  base::check(datamunge_random_acorn64_check(state_.data(), state_.size()));
}

std::uint64_t Acorn64::next_u64() { return datamunge_random_acorn64_next(state_.data(), state_.size()); }

void Acorn64::discard(std::uint64_t steps) {
  base::check(datamunge_random_acorn64_discard(state_.data(), state_.size(), steps));
}

BlumBlumShub::BlumBlumShub(std::uint64_t seed, std::uint64_t p, std::uint64_t q) {
  base::check(datamunge_random_BlumBlumShub_seed(&engine_, seed, p, q));
}

std::uint64_t BlumBlumShub::next_u64() { return datamunge_random_BlumBlumShub_next(&engine_); }

std::uint64_t BlumBlumShub::next_bit() { return datamunge_random_BlumBlumShub_next_bit(&engine_); }

LaggedFibonacci64::LaggedFibonacci64(std::uint64_t seed, std::size_t short_lag, std::size_t long_lag)
    : short_lag_(short_lag) {
  if (short_lag == 0 || short_lag >= long_lag) {
    base::check(datamunge_random_lagged_fibonacci_seed(seed, short_lag, long_lag, nullptr));
  }
  state_.resize(long_lag);
  base::check(datamunge_random_lagged_fibonacci_seed(seed, short_lag, long_lag, state_.data()));
}

std::uint64_t LaggedFibonacci64::next_u64() {
  return datamunge_random_lagged_fibonacci_step(state_.data(), state_.size(), short_lag_, &index_, nullptr);
}

LaggedFibonacciStep LaggedFibonacci64::next_step() noexcept {
  datamunge_random_LaggedFibonacciStep step{};
  (void)datamunge_random_lagged_fibonacci_step(state_.data(), state_.size(), short_lag_, &index_, &step);
  return {step.write_index, step.short_index, step.long_word, step.short_word, step.value, step.next_index};
}

LinearCongruential64::LinearCongruential64(std::uint64_t seed, std::uint64_t multiplier, std::uint64_t increment) {
  base::check(datamunge_random_LinearCongruential64_seed(&engine_, seed, multiplier, increment));
}

std::uint64_t LinearCongruential64::next_u64() { return next_step().after; }

LCG64Step LinearCongruential64::next_step() noexcept {
  const auto step = datamunge_random_LinearCongruential64_step(&engine_);
  LCG64Step out;
  out.before = step.before;
  out.multiplier = step.multiplier;
  out.increment = step.increment;
  out.product = step.product;
  out.after = step.after;
  out.multiplication_wrapped = step.multiplication_wrapped != 0;
  out.addition_wrapped = step.addition_wrapped != 0;
  return out;
}

MersenneTwister64::MersenneTwister64(std::uint64_t seed) { datamunge_random_mt19937_64_fill(seed, state_.data()); }

std::uint64_t MersenneTwister64::next_u64() { return datamunge_random_mt19937_64_next(state_.data(), &index_); }

Pcg32::Pcg32(std::uint64_t seed, std::uint64_t sequence) { datamunge_random_Pcg32_seed(&engine_, seed, sequence); }

Pcg32Step Pcg32::next_u32_trace() {
  const auto step = datamunge_random_Pcg32_step(&engine_);
  return {step.before, step.after, step.xorshifted, step.rotation, step.output};
}

std::uint64_t Pcg32::next_u64() { return datamunge_random_Pcg32_next(&engine_); }

Xoroshiro128Plus::Xoroshiro128Plus(std::uint64_t seed) { datamunge_random_Xoroshiro128Plus_seed(&engine_, seed); }

Xoroshiro128Plus::Xoroshiro128Plus(const std::array<std::uint64_t, 2>& state) {
  base::check(datamunge_random_Xoroshiro128Plus_set(&engine_, state.data()));
}

std::uint64_t Xoroshiro128Plus::next_u64() { return datamunge_random_Xoroshiro128Plus_next(&engine_); }

void Xoroshiro128Plus::jump() {
  datamunge_random_Xoroshiro128Plus_jump(&engine_, 0);
  reset_normal_cache();
}

void Xoroshiro128Plus::long_jump() {
  datamunge_random_Xoroshiro128Plus_jump(&engine_, 1);
  reset_normal_cache();
}

Xoshiro256StarStar::Xoshiro256StarStar(std::uint64_t seed) {
  datamunge_random_Xoshiro256StarStar_seed(&engine_, seed);
}

Xoshiro256StarStar::Xoshiro256StarStar(const std::array<std::uint64_t, 4>& state) {
  base::check(datamunge_random_Xoshiro256StarStar_set(&engine_, state.data()));
}

std::uint64_t Xoshiro256StarStar::next_u64() { return datamunge_random_Xoshiro256StarStar_next(&engine_); }

void Xoshiro256StarStar::jump() {
  datamunge_random_Xoshiro256StarStar_jump(&engine_, 0);
  reset_normal_cache();
}

void Xoshiro256StarStar::long_jump() {
  datamunge_random_Xoshiro256StarStar_jump(&engine_, 1);
  reset_normal_cache();
}

Sfc64::Sfc64(std::uint64_t seed) { datamunge_random_Sfc64_seed(&engine_, seed); }

Sfc64::Sfc64(const std::array<std::uint64_t, 4>& state) {
  for (std::size_t i = 0; i < 4; ++i) engine_.state[i] = state[i];
}

std::uint64_t Sfc64::next_u64() { return datamunge_random_Sfc64_next(&engine_, nullptr, nullptr); }

Sfc64Step Sfc64::next_trace() {
  Sfc64Step record;
  record.value = datamunge_random_Sfc64_next(&engine_, record.before.data(), record.after.data());
  return record;
}

ChaCha20::ChaCha20(std::uint64_t seed) : ChaCha20(seed_key(seed)) {}

ChaCha20::ChaCha20(const std::array<std::uint32_t, 8>& key, const std::array<std::uint32_t, 3>& nonce,
                   std::uint32_t initial_counter) {
  datamunge_random_ChaCha20_init(&engine_, key.data(), nonce.data(), initial_counter);
}

std::uint64_t ChaCha20::remaining_u64() const noexcept { return datamunge_random_ChaCha20_remaining(&engine_); }

std::uint64_t ChaCha20::next_u64() {
  std::uint64_t word = 0;
  base::check(datamunge_random_ChaCha20_next(&engine_, &word));
  return word;
}

} // namespace datamunge::random
