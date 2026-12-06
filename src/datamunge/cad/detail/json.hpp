/** @file json.hpp
 *  @brief C++ value adapter for the private CAD JSON codec in json.h.
 */
#ifndef DATAMUNGE_CAD_DETAIL_JSON_HPP
#define DATAMUNGE_CAD_DETAIL_JSON_HPP

#include "json.h"

#include <datamunge/base/bridge.hpp>
#include <string>
#include <utility>
#include <vector>

namespace datamunge::cad::detail {
/// @brief CAD JSON value adapter for callers that use mutable C++ containers.
class Json {
public:
    /// @brief Active alternative of a JSON value.
    enum class Type {
        Null = DATAMUNGE_CAD_JSON_NULL,     ///< JSON null.
        Bool = DATAMUNGE_CAD_JSON_BOOL,     ///< Boolean.
        Number = DATAMUNGE_CAD_JSON_NUMBER, ///< Double-precision number.
        String = DATAMUNGE_CAD_JSON_STRING, ///< Decoded string bytes.
        Array = DATAMUNGE_CAD_JSON_ARRAY,   ///< Ordered elements.
        Object = DATAMUNGE_CAD_JSON_OBJECT  ///< Ordered members.
    };

    /** @brief Constructs a null JSON value. */
    Json() : type_(Type::Null) {}
    /** @brief Constructs a null JSON value from a `nullptr`.
     *  @param unnamed nullptr tag selecting this overload (unused). */
    Json(std::nullptr_t) : type_(Type::Null) {}
    // These single-argument constructors are deliberately implicit (not
    // explicit, despite cppcheck's noExplicitConstructor) -- same
    // rationale as nlohmann::json's own converting constructors: Json is
    // used as a value type throughout the codebase precisely so callers
    // can write `obj["key"] = 42;` or `return "some string";` from a
    // Json-returning function without an explicit Json(...) wrapper at
    // every call site. Marking these explicit would be a purely
    // mechanical, ergonomics-destroying change across every caller for
    // no safety benefit -- there's no ambiguity these overloads could be
    // confused with elsewhere in the type's own use.
    /** @brief Constructs a boolean JSON value.
     *  @param b the boolean value to store. */
    // cppcheck-suppress noExplicitConstructor
    Json(bool b) : type_(Type::Bool), bool_(b) {}
    /** @brief Constructs a numeric JSON value from an int.
     *  @param n the integer value, stored internally as a double. */
    // cppcheck-suppress noExplicitConstructor
    Json(int n) : type_(Type::Number), num_(n) {}
    /** @brief Constructs a numeric JSON value from a long long.
     *  @param n the integer value, converted to and stored as a double. */
    // cppcheck-suppress noExplicitConstructor
    Json(long long n) : type_(Type::Number), num_(static_cast<double>(n)) {}
    /** @brief Constructs a numeric JSON value from a double.
     *  @param n the numeric value to store. */
    // cppcheck-suppress noExplicitConstructor
    Json(double n) : type_(Type::Number), num_(n) {}
    /** @brief Constructs a string JSON value from a C string.
     *  @param s the null-terminated string to copy in. */
    // cppcheck-suppress noExplicitConstructor
    Json(const char *s) : type_(Type::String), str_(s) {}
    /** @brief Constructs a string JSON value from a std::string.
     *  @param s the string to move in. */
    // cppcheck-suppress noExplicitConstructor
    Json(std::string s) : type_(Type::String), str_(std::move(s)) {}

    /** @brief Creates a new empty JSON array value.
     *  @return the constructed array-typed Json. */
    static Json Array() {
        Json j;
        j.type_ = Type::Array;
        return j;
    }
    /** @brief Creates a new empty JSON object value.
     *  @return the constructed object-typed Json. */
    static Json Object() {
        Json j;
        j.type_ = Type::Object;
        return j;
    }

    /** @brief Returns this value's JSON type tag.
     *  @return the current Type. */
    Type type() const { return type_; }
    /** @brief Checks whether this value is JSON null.
     *  @return true if the type is Null. */
    bool is_null() const { return type_ == Type::Null; }
    /** @brief Checks whether this value is a JSON boolean.
     *  @return true if the type is Bool. */
    bool is_bool() const { return type_ == Type::Bool; }
    /** @brief Checks whether this value is a JSON number.
     *  @return true if the type is Number. */
    bool is_number() const { return type_ == Type::Number; }
    /** @brief Checks whether this value is a JSON string.
     *  @return true if the type is String. */
    bool is_string() const { return type_ == Type::String; }
    /** @brief Checks whether this value is a JSON array.
     *  @return true if the type is Array. */
    bool is_array() const { return type_ == Type::Array; }
    /** @brief Checks whether this value is a JSON object.
     *  @return true if the type is Object. */
    bool is_object() const { return type_ == Type::Object; }

    /** @brief Reads this value as a bool.
     *  @param fallback value to return if this is not a Bool.
     *  @return the stored boolean, or `fallback` if the type doesn't match. */
    bool as_bool(bool fallback = false) const { return type_ == Type::Bool ? bool_ : fallback; }
    /** @brief Reads this value as a double.
     *  @param fallback value to return if this is not a Number.
     *  @return the stored number, or `fallback` if the type doesn't match. */
    double as_double(double fallback = 0.0) const { return type_ == Type::Number ? num_ : fallback; }
    /** @brief Reads this value as an int, truncating any fractional part.
     *  @param fallback value to return if this is not a Number.
     *  @return the stored number cast to int, or `fallback` if the type doesn't match. */
    int as_int(int fallback = 0) const { return type_ == Type::Number ? static_cast<int>(num_) : fallback; }
    /** @brief Reads this value as a string reference, without a caller-supplied fallback.
     *  @return the stored string, or a shared empty string if this is not a String. */
    const std::string &as_string() const {
        static const std::string kEmpty;
        return type_ == Type::String ? str_ : kEmpty;
    }
    /** @brief Reads this value as a string, with a caller-supplied fallback.
     *  @param fallback value to return if this is not a String.
     *  @return a copy of the stored string, or `fallback` if the type doesn't match. */
    std::string as_string(const std::string &fallback) const { return type_ == Type::String ? str_ : fallback; }

    /** @brief Returns the underlying array elements (read-only).
     *  @return const reference to the element vector; empty if this is not an Array. */
    const std::vector<Json> &items() const { return arr_; }
    /** @brief Returns the underlying array elements (mutable).
     *  @return mutable reference to the element vector. */
    std::vector<Json> &items() { return arr_; }
    /** @brief Returns the number of elements/fields this value holds.
     *  @return the array length, the object field count, or 0 for any other type. */
    size_t size() const { return type_ == Type::Array ? arr_.size() : (type_ == Type::Object ? obj_.size() : 0); }

    /** @brief Appends a value to this array, converting this value to an array first if needed.
     *  @param v the value to append (moved in). */
    void push_back(Json v) {
        if (type_ != Type::Array) {
            type_ = Type::Array;
            arr_.clear();
        }
        arr_.push_back(std::move(v));
    }

    // Object field access. `operator[]` creates the key (object semantics)
    // if absent; `get`/`contains` are read-only lookups.
    /** @brief Accesses (or creates) an object field by key, converting this value to an object first if needed.
     *  @param key the field name to look up or insert.
     *  @return reference to the field's value, newly-inserted (as null) if it was absent. */
    Json &operator[](const std::string &key) {
        if (type_ != Type::Object) {
            type_ = Type::Object;
            obj_.clear();
        }
        // cppcheck-suppress constVariableReference
        // kv can't be const: this loop returns kv.second by non-const
        // Json& (operator[] semantics -- callers mutate the result), which
        // cppcheck's analysis here doesn't trace through to the return.
        for (auto &kv : obj_) {
            if (kv.first == key) return kv.second;
        }
        obj_.emplace_back(key, Json());
        return obj_.back().second;
    }

    /** @brief Checks whether this object has a field with the given key.
     *  @param key the field name to look up.
     *  @return true if this is an Object and `key` is present. */
    bool contains(const std::string &key) const {
        if (type_ != Type::Object) return false;
        for (const auto &kv : obj_) {
            if (kv.first == key) return true;
        }
        return false;
    }

    /** @brief Looks up an object field without creating it if absent.
     *  @param key the field name to look up.
     *  @return the field's value, or a shared null Json if this is not an Object or `key` is absent. */
    const Json &get(const std::string &key) const {
        static const Json kNull;
        if (type_ == Type::Object) {
            for (const auto &kv : obj_) {
                if (kv.first == key) return kv.second;
            }
        }
        return kNull;
    }

    /** @brief Returns the underlying object fields in insertion order (read-only).
     *  @return const reference to the key/value pair vector; empty if this is not an Object. */
    const std::vector<std::pair<std::string, Json>> &fields() const { return obj_; }

    /** @brief Serializes this value to compact JSON text.
     *  @return The serialized JSON document, with no pretty-printing.
     *  @throws std::bad_alloc If serialization runs out of storage. */
    std::string dump() const {
        char *out = nullptr;
        base::check(datamunge_cad_json_dump(this, Inspect, Child, &out));
        return base::take_string(out);
    }

    /** @brief Parses the first JSON value, allowing trailing bytes.
     *  @param text The JSON document text.
     *  @param out Receives the parsed value on success, and is left untouched on failure.
     *  @return True on success, false for malformed input.
     *  @throws std::bad_alloc If parsing runs out of storage.
     *  @throws std::length_error If the size is too large to represent. */
    static bool Parse(const std::string &text, Json *out) {
        Json result;
        const auto status = datamunge_cad_json_read(datamunge_text_n(text.data(), text.size()), &result, Set, Add);
        if (status == DATAMUNGE_INVALID_ARGUMENT) return false;
        base::check(status);
        *out = std::move(result);
        return true;
    }

private:
    Type type_ = Type::Null;                      ///< Active alternative.
    bool bool_ = false;                          ///< Boolean payload.
    double num_ = 0.0;                           ///< Numeric payload.
    std::string str_;                            ///< String payload.
    std::vector<Json> arr_;                      ///< Array items.
    std::vector<std::pair<std::string, Json>> obj_; ///< Object members in document order.

    /** @brief Assigns the next C parser payload to its C++ destination.
     *  @param node Destination C++ node, initially null.
     *  @param value Borrowed payload.
     *  @return The callback status, preserving any C++ exception. */
    static datamunge_status Set(void *node, const datamunge_cad_JsonValue *value) noexcept {
        auto &result = *static_cast<Json *>(node);
        result.type_ = static_cast<Type>(value->kind);
        result.bool_ = value->boolean != 0;
        result.num_ = value->number;
        if (!result.is_string()) return DATAMUNGE_OK;
        return base::guard([&] { result.str_.assign(value->text.data, value->text.size); });
    }

    /** @brief Creates the next empty child for the C parser.
     *  @param node Destination C++ container.
     *  @param key Borrowed object key, or null for arrays.
     *  @param child Receives the destination child.
     *  @return The callback status, preserving any C++ exception. */
    static datamunge_status Add(void *node, const datamunge_text *key, void **child) noexcept {
        auto &result = *static_cast<Json *>(node);
        return base::guard([&] {
            if (key) {
                result.obj_.emplace_back(std::string(key->data, key->size), Json{});
                *child = &result.obj_.back().second;
            } else {
                *child = &result.arr_.emplace_back();
            }
        });
    }

    /** @brief Projects a C++ node to the C writer's borrowed payload.
     *  @param node Borrowed C++ node.
     *  @return The active payload view. */
    static datamunge_cad_JsonValue Inspect(const void *node) noexcept {
        const auto &value = *static_cast<const Json *>(node);
        return {static_cast<datamunge_cad_JsonKind>(value.type_), value.bool_, value.num_,
                datamunge_text_n(value.str_.data(), value.str_.size()), value.size()};
    }

    /** @brief Projects an indexed C++ child to the C writer.
     *  @param node Borrowed C++ array or object.
     *  @param index Valid child index.
     *  @param key Receives the object's key bytes for an object node.
     *  @return The borrowed child. */
    static const void *Child(const void *node, size_t index, datamunge_text *key) noexcept {
        const auto &value = *static_cast<const Json *>(node);
        if (value.is_array()) return &value.arr_[index];
        const auto &entry = value.obj_[index];
        *key = datamunge_text_n(entry.first.data(), entry.first.size());
        return &entry.second;
    }
};

} // namespace datamunge::cad::detail
#endif  // DATAMUNGE_CAD_DETAIL_JSON_HPP
