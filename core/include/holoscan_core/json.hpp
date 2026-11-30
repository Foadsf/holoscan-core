// holoscan-core: a minimal JSON reader (device/session attachments, rig profiles) and a tiny writer helper.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace holoscan_core {

class Json {
public:
    enum Type { Null, Bool, Number, String, Array, Object };
    Json() = default;
    static Json parse(const std::string& text, std::string* error = nullptr);

    Type type() const { return type_; }
    bool is_null() const { return type_ == Null; }
    bool is_number() const { return type_ == Number; }
    bool is_string() const { return type_ == String; }
    bool is_array() const { return type_ == Array; }
    bool is_object() const { return type_ == Object; }

    double num(double fallback = 0.0) const;   // numbers, and numeric strings
    bool boolean(bool fallback = false) const;
    const std::string& str() const { return s_; }
    size_t size() const { return type_ == Array ? arr_.size() : type_ == Object ? obj_.size() : 0; }
    const Json& operator[](size_t i) const;
    const Json& operator[](const std::string& key) const;  // Null when absent
    bool has(const std::string& key) const { return type_ == Object && obj_.count(key) != 0; }
    const std::map<std::string, Json>& items() const { return obj_; }
    std::vector<double> numbers() const;  // array of numbers
    // A copy of this object (an empty object when this is not one) with key set to value.
    Json with(const std::string& key, const Json& value) const;

private:
    Type type_ = Null;
    double n_ = 0;
    bool b_ = false;
    std::string s_;
    std::vector<Json> arr_;
    std::map<std::string, Json> obj_;
    friend struct JsonParser;
};

// Escapes a string for JSON output (with the quotes).
std::string json_quote(const std::string& s);
// Formats a double for JSON ("null" for non-finite values).
std::string json_num(double v);

}  // namespace holoscan_core
