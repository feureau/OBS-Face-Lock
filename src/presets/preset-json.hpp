#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace face_lock {

struct JsonValue;
using JsonArray = std::vector<JsonValue>;
using JsonObject = std::vector<std::pair<std::string, JsonValue>>;

struct JsonValue {
  enum class Type {
    Null,
    Bool,
    Int,
    Double,
    String,
    Array,
    Object,
  };

  Type type = Type::Null;
  bool bool_val = false;
  int64_t int_val = 0;
  double double_val = 0.0;
  std::string str_val;
  JsonArray arr_val;
  JsonObject obj_val;

  static JsonValue make_null() { return {}; }
  static JsonValue make_bool(bool b) {
    JsonValue v;
    v.type = Type::Bool;
    v.bool_val = b;
    return v;
  }
  static JsonValue make_int(int64_t i) {
    JsonValue v;
    v.type = Type::Int;
    v.int_val = i;
    return v;
  }
  static JsonValue make_double(double d) {
    JsonValue v;
    v.type = Type::Double;
    v.double_val = d;
    return v;
  }
  static JsonValue make_string(std::string s) {
    JsonValue v;
    v.type = Type::String;
    v.str_val = std::move(s);
    return v;
  }
  static JsonValue make_array(JsonArray a = {}) {
    JsonValue v;
    v.type = Type::Array;
    v.arr_val = std::move(a);
    return v;
  }
  static JsonValue make_object(JsonObject o = {}) {
    JsonValue v;
    v.type = Type::Object;
    v.obj_val = std::move(o);
    return v;
  }

  const JsonValue* find(std::string_view key) const {
    if (type != Type::Object) return nullptr;
    for (const auto& [k, val] : obj_val) {
      if (k == key) return &val;
    }
    return nullptr;
  }
};

// Strict RFC 8259 parser: rejects syntax errors, trailing data, non-finite numbers,
// excessive nesting, and duplicate object keys.
bool parse_json_strict(std::string_view input,
                       JsonValue& out,
                       std::string& error_out,
                       int max_depth = 32);

std::string serialize_json_pretty(const JsonValue& value, int indent_spaces = 2);

} // namespace face_lock
