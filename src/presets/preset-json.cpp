#include "presets/preset-json.hpp"

#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <unordered_set>

namespace face_lock {
namespace {

void append_utf8(uint32_t cp, std::string& out) {
  if (cp <= 0x7Fu) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFu) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

class JsonParser {
public:
  JsonParser(std::string_view src, int max_depth)
      : s_(src), max_depth_(max_depth) {}

  bool parse(JsonValue& out, std::string& err) {
    // Strip optional UTF-8 BOM
    if (s_.size() >= 3 &&
        static_cast<unsigned char>(s_[0]) == 0xEF &&
        static_cast<unsigned char>(s_[1]) == 0xBB &&
        static_cast<unsigned char>(s_[2]) == 0xBF) {
      pos_ = 3;
    }
    skip_ws();
    if (!parse_value(out, 0, err)) return false;
    skip_ws();
    if (pos_ != s_.size()) {
      err = "Unexpected trailing content after JSON root value at byte " + std::to_string(pos_);
      return false;
    }
    return true;
  }

private:
  std::string_view s_;
  size_t pos_ = 0;
  int max_depth_ = 32;

  void skip_ws() {
    while (pos_ < s_.size()) {
      const char c = s_[pos_];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  bool parse_hex4(uint32_t& out) {
    if (pos_ + 4 > s_.size()) return false;
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = s_[pos_ + i];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
      else return false;
    }
    pos_ += 4;
    out = v;
    return true;
  }

  bool parse_string(std::string& out, std::string& err) {
    if (pos_ >= s_.size() || s_[pos_] != '"') {
      err = "Expected '\"' at byte " + std::to_string(pos_);
      return false;
    }
    ++pos_;
    out.clear();
    while (pos_ < s_.size()) {
      const unsigned char uc = static_cast<unsigned char>(s_[pos_]);
      if (uc == '"') {
        ++pos_;
        return true;
      }
      if (uc < 0x20u) {
        err = "Unescaped control character in JSON string at byte " + std::to_string(pos_);
        return false;
      }
      if (uc == '\\') {
        ++pos_;
        if (pos_ >= s_.size()) {
          err = "Unterminated escape sequence in JSON string";
          return false;
        }
        const char esc = s_[pos_++];
        switch (esc) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            uint32_t cp = 0;
            if (!parse_hex4(cp)) {
              err = "Invalid \\uXXXX escape at byte " + std::to_string(pos_);
              return false;
            }
            if (cp >= 0xD800u && cp <= 0xDBFFu) {
              if (pos_ + 2 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                pos_ += 2;
                uint32_t low = 0;
                if (!parse_hex4(low) || low < 0xDC00u || low > 0xDFFFu) {
                  err = "Invalid UTF-16 surrogate pair in JSON string";
                  return false;
                }
                cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
              } else {
                err = "Unpaired high surrogate in JSON string";
                return false;
              }
            }
            append_utf8(cp, out);
            break;
          }
          default:
            err = std::string("Invalid JSON escape '\\") + esc + "'";
            return false;
        }
      } else {
        out.push_back(static_cast<char>(uc));
        ++pos_;
      }
    }
    err = "Unterminated JSON string";
    return false;
  }

  bool parse_number(JsonValue& out, std::string& err) {
    const size_t start = pos_;
    if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
    if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
      err = "Invalid JSON number at byte " + std::to_string(start);
      return false;
    }
    if (s_[pos_] == '0') {
      ++pos_;
      if (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        err = "Leading zeros are not allowed in JSON numbers at byte " + std::to_string(start);
        return false;
      }
    } else {
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }

    bool is_float = false;
    if (pos_ < s_.size() && s_[pos_] == '.') {
      is_float = true;
      ++pos_;
      if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        err = "Expected digit after decimal point at byte " + std::to_string(pos_);
        return false;
      }
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }
    if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
      is_float = true;
      ++pos_;
      if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
      if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        err = "Expected exponent digits at byte " + std::to_string(pos_);
        return false;
      }
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }

    const std::string_view num_sv = s_.substr(start, pos_ - start);
    if (!is_float) {
      int64_t iv = 0;
      const auto res = std::from_chars(num_sv.data(), num_sv.data() + num_sv.size(), iv);
      if (res.ec == std::errc{} && res.ptr == num_sv.data() + num_sv.size()) {
        out = JsonValue::make_int(iv);
        return true;
      }
    }

    double dv = 0.0;
    const auto res = std::from_chars(num_sv.data(), num_sv.data() + num_sv.size(), dv);
    if (res.ec != std::errc{} || !std::isfinite(dv)) {
      err = "Non-finite or out-of-range JSON number at byte " + std::to_string(start);
      return false;
    }
    out = JsonValue::make_double(dv);
    return true;
  }

  bool parse_value(JsonValue& out, int depth, std::string& err) {
    if (depth > max_depth_) {
      err = "JSON nesting depth exceeds maximum";
      return false;
    }
    if (pos_ >= s_.size()) {
      err = "Unexpected end of JSON input";
      return false;
    }
    const char c = s_[pos_];
    if (c == '{') {
      ++pos_;
      skip_ws();
      JsonObject obj;
      std::unordered_set<std::string> seen_keys;
      if (pos_ < s_.size() && s_[pos_] == '}') {
        ++pos_;
        out = JsonValue::make_object(std::move(obj));
        return true;
      }
      while (true) {
        skip_ws();
        std::string key;
        if (!parse_string(key, err)) return false;
        if (!seen_keys.insert(key).second) {
          err = "Duplicate JSON object key: '" + key + "'";
          return false;
        }
        skip_ws();
        if (pos_ >= s_.size() || s_[pos_] != ':') {
          err = "Expected ':' after JSON object key '" + key + "'";
          return false;
        }
        ++pos_;
        skip_ws();
        JsonValue val;
        if (!parse_value(val, depth + 1, err)) return false;
        obj.emplace_back(std::move(key), std::move(val));
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ',') {
          ++pos_;
          continue;
        }
        if (pos_ < s_.size() && s_[pos_] == '}') {
          ++pos_;
          out = JsonValue::make_object(std::move(obj));
          return true;
        }
        err = "Expected ',' or '}' in JSON object at byte " + std::to_string(pos_);
        return false;
      }
    }
    if (c == '[') {
      ++pos_;
      skip_ws();
      JsonArray arr;
      if (pos_ < s_.size() && s_[pos_] == ']') {
        ++pos_;
        out = JsonValue::make_array(std::move(arr));
        return true;
      }
      while (true) {
        skip_ws();
        JsonValue val;
        if (!parse_value(val, depth + 1, err)) return false;
        arr.push_back(std::move(val));
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ',') {
          ++pos_;
          continue;
        }
        if (pos_ < s_.size() && s_[pos_] == ']') {
          ++pos_;
          out = JsonValue::make_array(std::move(arr));
          return true;
        }
        err = "Expected ',' or ']' in JSON array at byte " + std::to_string(pos_);
        return false;
      }
    }
    if (c == '"') {
      std::string str;
      if (!parse_string(str, err)) return false;
      out = JsonValue::make_string(std::move(str));
      return true;
    }
    if (c == 't' && s_.substr(pos_, 4) == "true") {
      pos_ += 4;
      out = JsonValue::make_bool(true);
      return true;
    }
    if (c == 'f' && s_.substr(pos_, 5) == "false") {
      pos_ += 5;
      out = JsonValue::make_bool(false);
      return true;
    }
    if (c == 'n' && s_.substr(pos_, 4) == "null") {
      pos_ += 4;
      out = JsonValue::make_null();
      return true;
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
      return parse_number(out, err);
    }
    err = std::string("Unexpected token '") + c + "' at byte " + std::to_string(pos_);
    return false;
  }
};

void escape_json_string(std::string_view s, std::string& out) {
  out.push_back('"');
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20u) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  out.push_back('"');
}

void write_json_pretty(const JsonValue& v, std::string& out, int indent_spaces, int level) {
  switch (v.type) {
    case JsonValue::Type::Null:
      out += "null";
      break;
    case JsonValue::Type::Bool:
      out += (v.bool_val ? "true" : "false");
      break;
    case JsonValue::Type::Int:
      out += std::to_string(v.int_val);
      break;
    case JsonValue::Type::Double: {
      if (!std::isfinite(v.double_val)) {
        out += "0";
      } else {
        char buf[64];
        const auto res = std::to_chars(buf, buf + sizeof(buf), v.double_val);
        if (res.ec == std::errc{}) {
          out.append(buf, res.ptr);
        } else {
          out += "0";
        }
      }
      break;
    }
    case JsonValue::Type::String:
      escape_json_string(v.str_val, out);
      break;
    case JsonValue::Type::Array: {
      if (v.arr_val.empty()) {
        out += "[]";
        break;
      }
      out += "[\n";
      for (size_t i = 0; i < v.arr_val.size(); ++i) {
        out.append(static_cast<size_t>((level + 1) * indent_spaces), ' ');
        write_json_pretty(v.arr_val[i], out, indent_spaces, level + 1);
        if (i + 1 < v.arr_val.size()) out.push_back(',');
        out.push_back('\n');
      }
      out.append(static_cast<size_t>(level * indent_spaces), ' ');
      out.push_back(']');
      break;
    }
    case JsonValue::Type::Object: {
      if (v.obj_val.empty()) {
        out += "{}";
        break;
      }
      out += "{\n";
      for (size_t i = 0; i < v.obj_val.size(); ++i) {
        out.append(static_cast<size_t>((level + 1) * indent_spaces), ' ');
        escape_json_string(v.obj_val[i].first, out);
        out += ": ";
        write_json_pretty(v.obj_val[i].second, out, indent_spaces, level + 1);
        if (i + 1 < v.obj_val.size()) out.push_back(',');
        out.push_back('\n');
      }
      out.append(static_cast<size_t>(level * indent_spaces), ' ');
      out.push_back('}');
      break;
    }
  }
}

} // namespace

bool parse_json_strict(std::string_view input,
                       JsonValue& out,
                       std::string& error_out,
                       int max_depth) {
  if (input.empty()) {
    error_out = "Preset JSON input is empty";
    return false;
  }
  JsonParser parser(input, max_depth);
  return parser.parse(out, error_out);
}

std::string serialize_json_pretty(const JsonValue& value, int indent_spaces) {
  std::string out;
  out.reserve(4096);
  write_json_pretty(value, out, indent_spaces, 0);
  out.push_back('\n');
  return out;
}

} // namespace face_lock
