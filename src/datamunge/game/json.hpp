#pragma once
/// @file json.hpp
/// @brief Private bounded RFC 8259 scene JSON parser with exact integer tokens.
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <datamunge/base/bridge.hpp>

#include "json.h"
#include "text.hpp"
namespace datamunge::game::detail {
/// @brief Minimal owned JSON value used only during scene import.
struct Json {
  /// @brief JSON grammar alternatives; numbers retain their original exact tokens.
  enum class Kind {
    Null,    ///< JSON null literal.
    Boolean, ///< Exact true/false literal.
    Number,  ///< Exact lexical number token.
    String,  ///< Decoded scalar UTF-8 string.
    Array,   ///< Ordered sequence of values.
    Object   ///< Duplicate-free string-keyed members.
  };
  Kind                        kind{Kind::Null}; ///< Active grammar alternative.
  bool                        boolean{false};   ///< Boolean payload.
  std::string                 text;             ///< String payload or exact numeric token.
  std::vector<Json>           array;            ///< Ordered array payload.
  std::map<std::string, Json> object;           ///< Duplicate-free object payload.

  /// @brief Require a particular JSON alternative before conversion.
  /// @param expected Required alternative.
  void require(Kind expected) const {
    if (kind != expected)
      throw std::invalid_argument("unexpected scene JSON type");
  }
  /// @brief Convert a numeric token to a finite native double.
  /// @return Finite numeric value.
  double number() const {
    require(Kind::Number);
    double result = 0;
    base::check(datamunge_game_detail_json_number(text.data(), text.size(), &result));
    return result;
  }
  /// @brief Convert an exact nonnegative integer token without floating-point rounding.
  /// @return Unsigned 64-bit integer.
  std::uint64_t integer() const {
    require(Kind::Number);
    std::uint64_t result = 0;
    base::check(datamunge_game_detail_json_integer(text.data(), text.size(), &result));
    return result;
  }
  /// @brief Borrow a required object member.
  /// @param key Required key.
  /// @return Reference retained by this value.
  const Json& at(const std::string& key) const {
    require(Kind::Object);
    const auto it = object.find(key);
    if (it == object.end())
      throw std::invalid_argument("missing scene key: " + key);
    return it->second;
  }
  /// @brief Look up an optional object member without conversion.
  /// @param key Optional key.
  /// @return Borrowed member or null.
  const Json* find(const std::string& key) const {
    require(Kind::Object);
    const auto it = object.find(key);
    return it == object.end() ? nullptr : &it->second;
  }
  /// @brief Reject object members outside a schema's allowed set.
  /// @param allowed Accepted exact UTF-8 keys.
  void keys(std::initializer_list<std::string_view> allowed) const {
    require(Kind::Object);
    for (const auto& item : object)
      if (std::find(allowed.begin(), allowed.end(), item.first) == allowed.end())
        throw std::invalid_argument("unknown scene key: " + item.first);
  }
};
/// @brief Bounded recursive-descent reader; at most 64 nested containers and 1M values.
class JsonParser {
  std::string_view source_; ///< Borrowed complete bounded document.

  /// @brief Convert one parsed C value into an owned C++ value.
  /// @param in Parsed C value.
  /// @param out Owned C++ value.
  static void convert(const datamunge_game_detail_Json& in, Json& out) {
    out.kind    = static_cast<Json::Kind>(in.kind);
    out.boolean = in.boolean != 0;
    if (in.text)
      out.text.assign(in.text, in.text_size);
    if (in.kind == DATAMUNGE_GAME_JSON_ARRAY) {
      out.array.resize(in.count);
      for (std::size_t i = 0; i < in.count; ++i)
        convert(in.items[i], out.array[i]);
    } else if (in.kind == DATAMUNGE_GAME_JSON_OBJECT) {
      for (std::size_t i = 0; i < in.count; ++i)
        convert(in.items[i],
                out.object.emplace(std::string(in.keys[i], in.key_sizes[i]), Json{}).first->second);
    }
  }

 public:
  /// @brief Retain a bounded JSON document for a single parse.
  /// @param source Borrowed bytes, at most 16 MiB.
  explicit JsonParser(std::string_view source) : source_(source) {
    base::check(datamunge_game_detail_json_check_size(source.size()));
  }
  /// @brief Parse exactly one value with no trailing non-whitespace bytes.
  /// @return Owned strict JSON syntax tree.
  Json parse() {
    datamunge_game_detail_Json tree{};
    base::check(datamunge_game_detail_json_parse(source_.data(), source_.size(), &tree));
    struct Release {
      datamunge_game_detail_Json* tree; ///< Parsed C tree released on scope exit.
      ~Release() { datamunge_game_detail_Json_free(tree); }
    } release{&tree};
    Json result;
    convert(tree, result);
    return result;
  }
};
/// @brief Encode an exact UTF-8 string with JSON control-character escaping.
/// @param text Valid scalar UTF-8 bytes.
/// @return Quoted JSON string.
inline std::string quote(std::string_view text) {
  char*       out  = nullptr;
  std::size_t size = 0;
  base::check(datamunge_game_detail_json_quote(text.data(), text.size(), &out, &size));
  const std::unique_ptr<char, void (*)(void*)> owned(out, datamunge_free);
  return std::string(out, size);
}
} // namespace datamunge::game::detail
