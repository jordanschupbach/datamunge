/// @file arithmetic_coding.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/arithmetic_coding.h).

#include <datamunge/algorithms/arithmetic_coding.h>
#include <datamunge/algorithms/arithmetic_coding.hpp>
#include <datamunge/base/bridge.hpp>

#include <stdexcept>

namespace datamunge::algorithms {
namespace {

std::vector<bool> to_bits(const std::uint8_t* data, std::size_t size) {
    std::vector<bool> out(size);
    for (std::size_t i = 0; i < size; ++i) out[i] = data[i] != 0;
    return out;
}

std::vector<std::uint8_t> to_bytes(const std::vector<bool>& bits) {
    std::vector<std::uint8_t> out(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i) out[i] = bits[i] ? 1 : 0;
    return out;
}

/// @brief Takes a C bit array.
std::vector<bool> take_bits(std::uint8_t* data, std::size_t size) {
    base::CBuffer<std::uint8_t> owned(data);
    return to_bits(data, size);
}

/// @brief The C++ context function plus the history it has seen (the C history only grows).
struct ContextCall {
    const ArithmeticContextFunction* fn;
    std::vector<int>                 history;
};

datamunge_status context_trampoline(const int* history, std::size_t size, void* user, int* out) {
    return base::guard([&] {
        auto& call = *static_cast<ContextCall*>(user);
        call.history.insert(call.history.end(), history + call.history.size(), history + size);
        *out = (*call.fn)(call.history);
    });
}

/// @brief C callback and user pointer for an optional context function.
datamunge_algorithms_ArithmeticContext callback(const ArithmeticContextFunction& context) {
    return context ? context_trampoline : nullptr;
}

} // namespace

// ---- ArithmeticEncoder -----------------------------------------------------

void ArithmeticEncoder::encode(std::uint64_t cum_low, std::uint64_t cum_high, std::uint64_t total) {
    datamunge_algorithms_ArithmeticEncoder c{low_, high_, pending_};
    const std::size_t old = out_.size();
    out_.resize(old + pending_ + DATAMUNGE_ALGORITHMS_ARITHMETIC_ENCODE_SLACK);
    std::size_t written = 0;
    const auto  status  = datamunge_algorithms_ArithmeticEncoder_encode(&c, cum_low, cum_high, total, out_.data() + old,
                                                                        &written);
    out_.resize(old + written);
    base::check(status);
    low_     = c.low;
    high_    = c.high;
    pending_ = c.pending;
}

std::vector<bool> ArithmeticEncoder::finish() {
    datamunge_algorithms_ArithmeticEncoder c{low_, high_, pending_};
    const std::size_t old = out_.size();
    out_.resize(old + pending_ + 2);
    out_.resize(old + datamunge_algorithms_ArithmeticEncoder_finish(&c, out_.data() + old));
    low_     = c.low;
    high_    = c.high;
    pending_ = c.pending;
    auto bits = to_bits(out_.data(), out_.size());
    out_.clear();
    return bits;
}

// ---- ArithmeticDecoder -----------------------------------------------------

ArithmeticDecoder::ArithmeticDecoder(std::vector<bool> bits) : bits_(to_bytes(bits)) {
    datamunge_algorithms_ArithmeticDecoder c;
    datamunge_algorithms_ArithmeticDecoder_init(&c, bits_.data(), bits_.size());
    pos_   = c.pos;
    low_   = c.low;
    high_  = c.high;
    value_ = c.value;
}

std::uint64_t ArithmeticDecoder::target(std::uint64_t total) const {
    const datamunge_algorithms_ArithmeticDecoder c{pos_, low_, high_, value_};
    return datamunge_algorithms_ArithmeticDecoder_target(&c, total);
}

void ArithmeticDecoder::consume(std::uint64_t cum_low, std::uint64_t cum_high, std::uint64_t total) {
    datamunge_algorithms_ArithmeticDecoder c{pos_, low_, high_, value_};
    base::check(datamunge_algorithms_ArithmeticDecoder_consume(&c, bits_.data(), bits_.size(), cum_low, cum_high,
                                                               total));
    pos_   = c.pos;
    low_   = c.low;
    high_  = c.high;
    value_ = c.value;
}

// ---- AdaptiveFrequencyModel ------------------------------------------------

AdaptiveFrequencyModel::AdaptiveFrequencyModel(std::size_t alphabet_size, std::uint64_t max_total)
    : counts_(alphabet_size, 1), total_(alphabet_size), max_total_(max_total) {
    base::check(datamunge_algorithms_AdaptiveFrequencyModel_check(alphabet_size, max_total));
}

std::uint64_t AdaptiveFrequencyModel::cum_low(int symbol) const {
    const datamunge_algorithms_AdaptiveFrequencyModel c{const_cast<std::uint64_t*>(counts_.data()), counts_.size(),
                                                        total_, max_total_};
    return datamunge_algorithms_AdaptiveFrequencyModel_cum_low(&c, symbol);
}

std::uint64_t AdaptiveFrequencyModel::cum_high(int symbol) const {
    const datamunge_algorithms_AdaptiveFrequencyModel c{const_cast<std::uint64_t*>(counts_.data()), counts_.size(),
                                                        total_, max_total_};
    std::uint64_t out = 0;
    base::check(datamunge_algorithms_AdaptiveFrequencyModel_cum_high(&c, symbol, &out));
    return out;
}

double AdaptiveFrequencyModel::probability(int symbol) const {
    const datamunge_algorithms_AdaptiveFrequencyModel c{const_cast<std::uint64_t*>(counts_.data()), counts_.size(),
                                                        total_, max_total_};
    double out = 0.0;
    base::check(datamunge_algorithms_AdaptiveFrequencyModel_probability(&c, symbol, &out));
    return out;
}

int AdaptiveFrequencyModel::find(std::uint64_t target) const {
    const datamunge_algorithms_AdaptiveFrequencyModel c{const_cast<std::uint64_t*>(counts_.data()), counts_.size(),
                                                        total_, max_total_};
    return datamunge_algorithms_AdaptiveFrequencyModel_find(&c, target);
}

void AdaptiveFrequencyModel::update(int symbol) {
    datamunge_algorithms_AdaptiveFrequencyModel c{counts_.data(), counts_.size(), total_, max_total_};
    base::check(datamunge_algorithms_AdaptiveFrequencyModel_update(&c, symbol));
    total_ = c.total;
}

// ---- Static model ----------------------------------------------------------

std::vector<bool> arithmetic_encode(const std::vector<int>& symbols, const std::vector<std::uint32_t>& freq) {
    std::uint8_t* bits = nullptr;
    std::size_t   n    = 0;
    base::check(datamunge_algorithms_arithmetic_encode(symbols.data(), symbols.size(), freq.data(), freq.size(), &bits,
                                                       &n));
    return take_bits(bits, n);
}

std::vector<int> arithmetic_decode(const std::vector<bool>& bits, const std::vector<std::uint32_t>& freq,
                                   int count) {
    const auto       bytes = to_bytes(bits);
    std::vector<int> out(count > 0 ? static_cast<std::size_t>(count) : 0);
    base::check(datamunge_algorithms_arithmetic_decode(bytes.data(), bytes.size(), freq.data(), freq.size(), count,
                                                       out.data()));
    return out;
}

std::vector<std::size_t> arithmetic_bits_trace(const std::vector<int>& symbols,
                                               const std::vector<std::uint32_t>& freq) {
    std::vector<std::size_t> trace(symbols.size());
    base::check(datamunge_algorithms_arithmetic_bits_trace(symbols.data(), symbols.size(), freq.data(), freq.size(),
                                                           trace.data()));
    return trace;
}

std::vector<std::pair<double, double>> arithmetic_intervals(const std::vector<int>& symbols,
                                                            const std::vector<std::uint32_t>& freq) {
    std::vector<double> low(symbols.size()), high(symbols.size());
    base::check(datamunge_algorithms_arithmetic_intervals(symbols.data(), symbols.size(), freq.data(), freq.size(),
                                                          low.data(), high.data()));
    std::vector<std::pair<double, double>> out;
    out.reserve(symbols.size());
    for (std::size_t i = 0; i < symbols.size(); ++i) out.emplace_back(low[i], high[i]);
    return out;
}

double ideal_code_length(const std::vector<int>& symbols, const std::vector<std::uint32_t>& freq) {
    double out = 0.0;
    base::check(
        datamunge_algorithms_ideal_code_length(symbols.data(), symbols.size(), freq.data(), freq.size(), &out));
    return out;
}

// ---- Adaptive and context models -------------------------------------------

std::vector<bool> arithmetic_encode_adaptive(const std::vector<int>& symbols, std::size_t alphabet_size,
                                             const ArithmeticContextFunction& context, std::size_t num_contexts) {
    ContextCall   call{&context, {}};
    std::uint8_t* bits = nullptr;
    std::size_t   n    = 0;
    base::check(datamunge_algorithms_arithmetic_encode_adaptive(symbols.data(), symbols.size(), alphabet_size,
                                                                callback(context), &call, num_contexts, &bits, &n));
    return take_bits(bits, n);
}

std::vector<int> arithmetic_decode_adaptive(const std::vector<bool>& bits, std::size_t alphabet_size, int count,
                                            const ArithmeticContextFunction& context, std::size_t num_contexts) {
    ContextCall      call{&context, {}};
    const auto       bytes = to_bytes(bits);
    std::vector<int> out(count > 0 ? static_cast<std::size_t>(count) : 0);
    base::check(datamunge_algorithms_arithmetic_decode_adaptive(bytes.data(), bytes.size(), alphabet_size, count,
                                                                callback(context), &call, num_contexts, out.data()));
    return out;
}

// ---- Code-length helpers ---------------------------------------------------

std::vector<std::uint64_t> symbol_counts(const std::vector<int>& symbols, std::size_t alphabet_size) {
    std::vector<std::uint64_t> counts(alphabet_size, 0);
    base::check(datamunge_algorithms_symbol_counts(symbols.data(), symbols.size(), alphabet_size, counts.data()));
    return counts;
}

double shannon_entropy_bits(const std::vector<std::uint64_t>& counts) {
    return datamunge_algorithms_shannon_entropy_bits(counts.data(), counts.size());
}

double adaptive_code_length(const std::vector<std::uint64_t>& counts) {
    double out = 0.0;
    base::check(datamunge_algorithms_adaptive_code_length(counts.data(), counts.size(), &out));
    return out;
}

double adaptive_redundancy_approx(const std::vector<std::uint64_t>& counts) {
    double out = 0.0;
    base::check(datamunge_algorithms_adaptive_redundancy_approx(counts.data(), counts.size(), &out));
    return out;
}

std::vector<std::vector<std::uint64_t>> context_counts(const std::vector<int>& symbols, std::size_t alphabet_size,
                                                       const ArithmeticContextFunction& context,
                                                       std::size_t num_contexts) {
    if (num_contexts == 0) throw std::invalid_argument("context_counts: need at least one context");
    std::vector<std::uint64_t> flat(num_contexts * alphabet_size, 0);
    ContextCall                call{&context, {}};
    base::check(datamunge_algorithms_context_counts(symbols.data(), symbols.size(), alphabet_size, callback(context),
                                                    &call, num_contexts, flat.data()));
    std::vector<std::vector<std::uint64_t>> counts(num_contexts);
    for (std::size_t c = 0; c < num_contexts; ++c)
        counts[c].assign(flat.begin() + static_cast<std::ptrdiff_t>(c * alphabet_size),
                         flat.begin() + static_cast<std::ptrdiff_t>((c + 1) * alphabet_size));
    return counts;
}

}  // namespace datamunge::algorithms
