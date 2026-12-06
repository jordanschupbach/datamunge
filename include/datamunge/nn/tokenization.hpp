// Whitespace, UTF-8 character, learned BPE and vocabulary-driven WordPiece
// (port of tflow's common/data/tokenization.h; PadTokens returns nn tensors).
//
// Whitespace splitting uses ASCII space/tab/newline characters and preserves
// case and punctuation. Character tokens are Unicode scalar values (not bytes
// or grapheme clusters); malformed, overlong and surrogate UTF-8 is rejected.
// No Unicode normalization, accent stripping or language-specific splitting.
//
// BPE learns weighted adjacent-pair frequencies within words, including an
// explicit </w> end marker. Ties break lexicographically. Apply learned merges
// in their ranked order; unseen characters become [UNK]. This clear reference
// implementation targets small corpora, not large tokenizer-training jobs.
// WordPiece uses longest-match-first with ## continuation pieces and replaces
// a whole word by [UNK] if any suffix fails. Its vocabulary is supplied, not
// learned here. IDs are stable vocabulary order, with PAD=0 and UNK=1.
#pragma once

/// @file tokenization.hpp
/// @brief UTF-8, byte-pair and WordPiece tokenization with masked batching.

#include <cstdint>
#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/ops.hpp>
#include <datamunge/nn/tokenization.h>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

/// @brief UTF-8 token boundaries, learned merges and masked integer batches.
namespace datamunge::nn::data::text {

/// @brief Callback helpers for C++ tokenizer results.
namespace detail {

/// @brief Copy a token into the caller's C++ result vector.
inline datamunge_status append_token(void* context, datamunge_text token) {
  return base::guard([&] {
    static_cast<std::vector<std::string>*>(context)->emplace_back(token.data, token.size);
  });
}

} // namespace detail

/// @brief Split valid UTF-8 into Unicode scalar strings.
/// @param text UTF-8 bytes, without normalisation.
/// @return Owned token per scalar; empty input gives no tokens.
/// @throws std::invalid_argument On malformed, overlong, surrogate or out-of-range UTF-8.
///
/// @par Example
/// @code
/// namespace t = dm::nn::data::text;
/// const auto chars = t::Characters("café"); // 4 scalar values
/// @endcode
/// @see Whitespace()
inline std::vector<std::string> Characters(const std::string& text) {
  std::vector<std::string> tokens;
  base::check(datamunge_nn_tokenize_text(base::text(text), false, detail::append_token, &tokens));
  return tokens;
}

/// @brief Split valid UTF-8 at ASCII whitespace while preserving case and punctuation.
/// @param text UTF-8 text; ASCII space, tab, CR, LF, formfeed and vertical tab delimit words.
/// @return Nonempty words in order.
/// @throws std::invalid_argument On invalid UTF-8.
///
/// @par Example
/// @code
/// namespace t = dm::nn::data::text;
/// const auto words = t::Whitespace("a  b"); // {"a","b"}
/// @endcode
/// @see Characters()
inline std::vector<std::string> Whitespace(const std::string& text) {
  std::vector<std::string> words;
  base::check(datamunge_nn_tokenize_text(base::text(text), true, detail::append_token, &words));
  return words;
}

/// @brief Small-corpus frequency-weighted byte-pair encoder over Unicode scalar strings.
///
/// End-of-word markers are explicit. Pair-frequency ties use lexicographic order.
/// Training rescans all word tokens at each merge; encoding applies ranked merges.
/// Unknown scalar characters become [UNK]; there is no Unicode normalisation.
///
/// @par Example
/// @code
/// namespace t = dm::nn::data::text;
/// const auto b = t::Bpe::Train({{"aaa",3},{"ab",1}}, 1);
/// const auto pieces = b.EncodeWord("aa"); // {"aa","</w>"}
/// @endcode
///
/// @par References
/// - Sennrich, Haddow and Birch (2016), https://aclanthology.org/P16-1162/
/// @see WordPiece
class Bpe {
 public:
  /// @brief Two adjacent token strings defining one ranked merge.
  using Pair = std::pair<std::string, std::string>;
  /// @brief Learn ranked non-overlapping adjacent-pair merges.
  /// @param frequencies Nonempty map of nonempty single words to positive integer weights.
  /// @param max_merges Maximum merge count; zero retains the initial alphabet.
  /// @param min_count Minimum weighted count, positive; default 2.
  /// @return Owned learned alphabet and merge list.
  /// @throws std::invalid_argument On invalid corpus, UTF-8, zero counts or count overflow.
  ///
  /// @par Example
  /// @code
  /// namespace t = dm::nn::data::text;
  /// const auto b = t::Bpe::Train({{"aaa",3},{"ab",1}},1);
  /// @endcode
  /// @see EncodeWord()
  static Bpe Train(
      const std::map<std::string, uint64_t>& frequencies,
      size_t                                 max_merges,
      uint64_t                               min_count = 2) {
    std::vector<datamunge_nn_WeightedWord> corpus;
    corpus.reserve(frequencies.size());
    for (const auto& [word, count] : frequencies)
      corpus.push_back({base::text(word), count});
    datamunge_nn_Bpe* raw = nullptr;
    base::check(datamunge_nn_Bpe_train(corpus.data(), corpus.size(), max_merges, min_count, &raw));
    return FromOwned(raw);
  }
  /// @brief Encode one word using learned merge order.
  /// @param word UTF-8 input; caller supplies one word.
  /// @return Token strings including the end marker; empty word gives none.
  /// @throws std::invalid_argument On invalid UTF-8.
  ///
  /// @par Example
  /// @code
  /// namespace t = dm::nn::data::text;
  /// const auto b = t::Bpe::Train({{"aaa",3}},1);
  /// const auto tokens = b.EncodeWord("aa");
  /// @endcode
  /// @see Train()
  std::vector<std::string> EncodeWord(const std::string& word) const {
    std::vector<std::string> tokens;
    base::check(datamunge_nn_Bpe_encode_word(model(), base::text(word), detail::append_token, &tokens));
    return tokens;
  }
  /// @brief Serialize the alphabet and ranked merges to a quoted text format.
  ///
  /// The legacy magic is retained for compatibility with existing example artifacts.
  /// @return Owned TFLOW_BPE_V1 text with deterministic vocabulary order. Counts use the global C++ locale.
  ///
  /// @par Example
  /// @code
  /// namespace t = dm::nn::data::text;
  /// const auto b = t::Bpe::Train({{"aaa",3}},1);
  /// const auto copy = t::Bpe::Load(b.Save());
  /// @endcode
  /// @see Load()
  std::string Save() const {
    char* raw = nullptr;
    size_t size = 0;
    base::check(datamunge_nn_Bpe_save(model(), &raw, &size));
    const base::CBuffer<char> owned(raw);
    const std::locale locale;
    if (locale == std::locale::classic()) return {owned.get(), size};
    return LocalizeCounts(std::string_view(owned.get(), size), locale);
  }
  /// @brief Restore an encoder after checking alphabet and merge dependencies.
  /// @param serialized Complete TFLOW_BPE_V1 text, including quoted strings. Counts use the global C++ locale.
  /// @return Owned equivalent encoder.
  /// @throws std::invalid_argument On malformed magic, counts, UTF-8, alphabet, dependencies or
  /// trailing data.
  ///
  /// @par Example
  /// @code
  /// namespace t = dm::nn::data::text;
  /// const auto b = t::Bpe::Train({{"aaa",3}},1);
  /// const auto copy = t::Bpe::Load(b.Save());
  /// @endcode
  /// @see Save()
  static Bpe Load(const std::string& serialized) {
    datamunge_nn_Bpe* raw = nullptr;
    const std::locale locale;
    const bool classic = locale == std::locale::classic();
    const std::string canonical = classic ? std::string{} : CanonicalText(serialized, locale);
    const auto& input = classic ? serialized : canonical;
    base::check(datamunge_nn_Bpe_load(base::text(input), &raw));
    return FromOwned(raw);
  }
  /// @brief Inspect ranked merges without mutation.
  /// @return Borrowed list valid for the encoder lifetime.
  ///
  /// @par Example
  /// @code
  /// namespace t = dm::nn::data::text;
  /// const auto b = t::Bpe::Train({{"aaa",3}}, 1);
  /// const auto& rules = b.merges();
  /// @endcode
  /// @see Train()
  const std::vector<Pair>& merges() const { return state_.merges; }

 private:
  /// @brief Keep the C model and the borrowed C++ merge list in sync across assignment.
  struct State {
    std::shared_ptr<const datamunge_nn_Bpe> native; ///< Immutable encoder shared by copies.
    std::vector<Pair> merges;                      ///< Ranked strings returned by merges().

    State() = default;                          ///< Empty storage before ownership is taken.
    State(const State&) = default;              ///< Share the encoder and copy its strings.
    State(State&&) noexcept = default;          ///< Move the encoder and its strings.
    State& operator=(State&&) noexcept = default; ///< Replace both members together.

    /// @brief Copy the vector before replacing either existing member.
    State& operator=(const State& other) {
      State copy(other);
      *this = std::move(copy);
      return *this;
    }
  };

  /// @brief Apply the legacy C++ number formatting to the canonical header.
  static std::string LocalizeCounts(std::string_view serialized, const std::locale& locale) {
    const size_t header_end = serialized.find('\n');
    std::istringstream header{std::string(serialized.substr(0, header_end))};
    header.imbue(std::locale::classic());
    std::string magic;
    size_t chars = 0, merges = 0;
    header >> magic >> chars >> merges;
    std::ostringstream output;
    output.imbue(locale);
    output << magic << ' ' << chars << ' ' << merges << serialized.substr(header_end);
    return output.str();
  }

  /// @brief Translate locale-sensitive stream tokens for the C model loader.
  /// Missing or extra tokens are carried through so C validates alphabet and rules in order.
  static std::string CanonicalText(const std::string& serialized, const std::locale& locale) {
    std::istringstream input(serialized);
    input.imbue(locale);
    std::string magic;
    size_t chars = 0, merges = 0;
    if (!(input >> magic >> chars >> merges) || magic != "TFLOW_BPE_V1") return {};
    std::ostringstream canonical;
    canonical.imbue(std::locale::classic());
    canonical << magic << ' ' << chars << ' ' << merges << '\n';
    std::string token;
    for (size_t i = 0; i < chars; ++i) {
      if (!(input >> std::quoted(token))) return canonical.str();
      canonical << std::quoted(token) << '\n';
    }
    for (size_t i = 0; i < merges; ++i) {
      for (int operand = 0; operand < 2; ++operand) {
        if (!(input >> std::quoted(token))) return canonical.str();
        canonical << std::quoted(token) << '\n';
      }
    }
    input >> std::ws;
    if (!input.eof()) canonical << '!';
    return canonical.str();
  }

  /// @brief Borrow the native model, or null for the default encoder.
  const datamunge_nn_Bpe* model() const { return state_.native.get(); }

  /// @brief Take ownership of a C model and cache its borrowed merge views as C++ strings.
  static Bpe FromOwned(datamunge_nn_Bpe* raw) {
    Bpe encoder;
    encoder.state_.native.reset(raw, datamunge_nn_Bpe_free);
    size_t count = 0;
    const auto* pairs = datamunge_nn_Bpe_merges(raw, &count);
    encoder.state_.merges.reserve(count);
    for (size_t i = 0; i < count; ++i)
      encoder.state_.merges.emplace_back(
          std::string(pairs[i].left.data, pairs[i].left.size),
          std::string(pairs[i].right.data, pairs[i].right.size));
    return encoder;
  }

  State state_; ///< Encoder ownership and stable merge list.
};

/// @brief Fixed-vocabulary greedy longest-match WordPiece encoder.
///
/// PAD=0 and UNK=1. Continuation pieces start with ##. Any failed suffix
/// replaces the whole word by UNK. Vocabulary is supplied, not trained.
///
/// @par Example
/// @code
/// namespace t = dm::nn::data::text;
/// const t::WordPiece w({"[PAD]","[UNK]","play","##ing"});
/// const auto ids = w.Encode("playing"); // {2,3}
/// @endcode
///
/// @par References
/// - Devlin et al., BERT tokenizer,
/// https://github.com/google-research/bert/blob/master/tokenization.py
/// @see Bpe
class WordPiece {
 public:
  /// @brief Validate and store a caller-ordered vocabulary.
  /// @param vocabulary Unique nonempty valid UTF-8 pieces with PAD and UNK first.
  /// @param max_chars Maximum Unicode scalar count per word, positive; default 100.
  /// @throws std::invalid_argument On invalid vocabulary, UTF-8 or length.
  ///
  /// @par Example
  /// @code
  /// namespace t = dm::nn::data::text;
  /// const t::WordPiece w({"[PAD]","[UNK]","a","##b"});
  /// @endcode
  /// @see Encode()
  explicit WordPiece(std::vector<std::string> vocabulary, size_t max_chars = 100) {
    std::vector<datamunge_text> pieces;
    pieces.reserve(vocabulary.size());
    for (const auto& piece : vocabulary) pieces.push_back(base::text(piece));
    datamunge_nn_WordPiece* raw = nullptr;
    base::check(datamunge_nn_WordPiece_create(pieces.data(), pieces.size(), max_chars, &raw));
    state_.native.reset(raw, datamunge_nn_WordPiece_free);
    state_.vocabulary = std::move(vocabulary);
  }
  /// @brief Greedily split a single word into vocabulary pieces.
  /// @param word UTF-8 input; no normalisation or lowercasing.
  /// @return Pieces, or one UNK on a failed suffix or exceeded limit; empty word gives none.
  /// @throws std::invalid_argument On invalid UTF-8.
  ///
  /// @par Example
  /// @code
  /// namespace t = dm::nn::data::text;
  /// const t::WordPiece w({"[PAD]","[UNK]","play","##ing"});
  /// const auto pieces = w.EncodeWord("playing");
  /// @endcode
  /// @see Encode()
  std::vector<std::string> EncodeWord(const std::string& word) const {
    std::vector<std::string> tokens;
    PieceCollector collector{vocabulary(), tokens};
    base::check(datamunge_nn_WordPiece_encode(model(), base::text(word), false, append_piece, &collector));
    return tokens;
  }
  /// @brief Split ASCII-whitespace words and concatenate their WordPiece IDs.
  /// @param sentence Valid UTF-8 sentence, preserving case and punctuation.
  /// @return IDs in vocabulary order; no padding or special sentence tokens.
  /// @throws std::invalid_argument On invalid UTF-8.
  ///
  /// @par Example
  /// @code
  /// namespace t = dm::nn::data::text;
  /// const t::WordPiece w({"[PAD]","[UNK]","a"});
  /// const auto ids = w.Encode("a z"); // {2,1}
  /// @endcode
  /// @see PadTokens()
  std::vector<int32_t> Encode(const std::string& sentence) const {
    std::vector<int32_t> ids;
    base::check(datamunge_nn_WordPiece_encode(model(), base::text(sentence), true, append_id, &ids));
    return ids;
  }
  /// @brief Inspect the stable caller-supplied token order.
  /// @return Borrowed pieces; index equals token ID, valid for the object lifetime.
  ///
  /// @par Example
  /// @code
  /// namespace t = dm::nn::data::text;
  /// const t::WordPiece w({"[PAD]","[UNK]","a"});
  /// const auto& pieces = w.vocabulary();
  /// @endcode
  /// @see Encode()
  const std::vector<std::string>& vocabulary() const { return state_.vocabulary; }

 private:
  /// @brief Vocabulary and result for the single-word visitor.
  struct PieceCollector {
    const std::vector<std::string>& vocabulary; ///< Stable pieces by native ID.
    std::vector<std::string>& tokens;           ///< Owned output pieces.
  };

  /// @brief Copy a vocabulary piece selected by the C encoder.
  static datamunge_status append_piece(void* context, int32_t id) {
    return base::guard([&] {
      auto& collector = *static_cast<PieceCollector*>(context);
      collector.tokens.push_back(collector.vocabulary[size_t(id)]);
    });
  }

  /// @brief Append an ID selected by the C encoder.
  static datamunge_status append_id(void* context, int32_t id) {
    return base::guard([&] { static_cast<std::vector<int32_t>*>(context)->push_back(id); });
  }

  /// @brief Keep the C model and the borrowed C++ vocabulary in sync across assignment.
  struct State {
    std::shared_ptr<const datamunge_nn_WordPiece> native; ///< Immutable encoder shared by copies.
    std::vector<std::string> vocabulary;                  ///< Caller-ordered C++ pieces.

    State() = default;                          ///< Empty storage before ownership is taken.
    State(const State&) = default;              ///< Share the encoder and copy its strings.
    State(State&&) noexcept = default;          ///< Move the encoder and its strings.
    State& operator=(State&&) noexcept = default; ///< Replace both members together.

    /// @brief Copy the vector before replacing either existing member.
    State& operator=(const State& other) {
      State copy(other);
      *this = std::move(copy);
      return *this;
    }
  };

  /// @brief Borrow the encoder for an encode call.
  const datamunge_nn_WordPiece* model() const { return state_.native.get(); }

  State state_; ///< Encoder ownership and stable vocabulary.
};

/// Right-truncated, right-padded token IDs: ids int32 [N, max_length]
/// (PAD = 0) and mask float32 [N, max_length] (1 for real tokens).
/// @brief Owned right-padded token IDs and explicit mask.
///
/// ids is Int32 [N,L] and mask Float32 [N,L]. Mask is one for retained
/// tokens, including a caller-supplied zero ID, and zero for padding.
///
/// @par Example
/// @code
/// namespace t = dm::nn::data::text;
/// const auto batch = t::PadTokens({{2,3},{}},3); // [2,3] IDs and mask
/// @endcode
/// @see PadTokens()
struct TokenBatch {
  datamunge::nn::Tensor ids;  ///< Int32 [N,L] retained IDs and zero padding.
  datamunge::nn::Tensor mask; ///< Float32 [N,L], one at retained token positions.
};
/// @brief Right-truncate and right-pad integer token sequences.
///
/// No vocabulary range check is possible here. Discarded suffix IDs are not inspected.
/// @param sequences Nonempty sequence list; individual sequences may be empty.
/// @param max_length Positive retained length and output width.
/// @return Owned Int32 IDs and Float32 mask; padding ID is zero.
/// @throws std::invalid_argument On empty batch, zero width or a negative retained ID.
/// @throws std::length_error If the output dimensions exceed tensor or addressable limits.
///
/// @par Example
/// @code
/// namespace t = dm::nn::data::text;
/// const auto b = t::PadTokens({{2,3},{1}},3);
/// @endcode
/// @see TokenBatch
inline TokenBatch PadTokens(const std::vector<std::vector<int32_t>>& sequences, size_t max_length) {
  if (sequences.empty() || !max_length)
    throw std::invalid_argument("token batching needs sequences and positive max length");
  if (sequences.size() > uintmax_t(std::numeric_limits<int64_t>::max()) / max_length ||
      sequences.size() > std::numeric_limits<size_t>::max() / sizeof(int32_t) / max_length ||
      sequences.size() > std::numeric_limits<size_t>::max() / sizeof(float) / max_length)
    throw std::length_error("tokenizer storage is too large");
  const Shape shape{int64_t(sequences.size()), int64_t(max_length)};
  TokenBatch batch{empty(shape, DType::Int32), empty(shape, DType::Float32)};
  std::vector<datamunge_nn_TokenSequence> rows;
  rows.reserve(sequences.size());
  for (const auto& sequence : sequences) rows.push_back({sequence.data(), sequence.size()});
  base::check(datamunge_nn_pad_tokens(
      rows.data(), rows.size(), max_length, batch.ids.data_ptr<int32_t>(), batch.mask.data_ptr<float>()));
  return batch;
}

} // namespace datamunge::nn::data::text
