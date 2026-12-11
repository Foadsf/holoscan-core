// holoscan-core: minimal JSON reader/writer helpers (see json.hpp).
// SPDX-License-Identifier: Apache-2.0
#include "holoscan_core/json.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace holoscan_core {

namespace {
const Json& null_json() {
    static const Json j;
    return j;
}
}  // namespace

struct JsonParser {
    const std::string& t;
    size_t i = 0;
    std::string err;
    explicit JsonParser(const std::string& s) : t(s) {}

    void ws() {
        while (i < t.size() && (t[i] == ' ' || t[i] == '\n' || t[i] == '\r' || t[i] == '\t')) ++i;
    }
    bool fail(const char* m) {
        if (err.empty()) err = std::string(m) + " at " + std::to_string(i);
        return false;
    }
    static void utf8(std::string* o, unsigned cp) {
        if (cp < 0x80) {
            o->push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            o->push_back(static_cast<char>(0xC0 | (cp >> 6)));
            o->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            o->push_back(static_cast<char>(0xE0 | (cp >> 12)));
            o->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            o->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            o->push_back(static_cast<char>(0xF0 | (cp >> 18)));
            o->push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            o->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            o->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }
    bool hex4(unsigned* v) {
        if (i + 4 > t.size()) return fail("short \\u escape");
        *v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = t[i++];
            *v <<= 4;
            if (c >= '0' && c <= '9') *v |= static_cast<unsigned>(c - '0');
            else if (c >= 'a' && c <= 'f') *v |= static_cast<unsigned>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') *v |= static_cast<unsigned>(c - 'A' + 10);
            else return fail("bad \\u escape");
        }
        return true;
    }
    bool string(std::string* o) {
        if (t[i] != '"') return fail("expected string");
        ++i;
        while (i < t.size()) {
            const char c = t[i++];
            if (c == '"') return true;
            if (c != '\\') { o->push_back(c); continue; }
            if (i >= t.size()) break;
            const char e = t[i++];
            switch (e) {
                case '"': o->push_back('"'); break;
                case '\\': o->push_back('\\'); break;
                case '/': o->push_back('/'); break;
                case 'b': o->push_back('\b'); break;
                case 'f': o->push_back('\f'); break;
                case 'n': o->push_back('\n'); break;
                case 'r': o->push_back('\r'); break;
                case 't': o->push_back('\t'); break;
                case 'u': {
                    unsigned cp;
                    if (!hex4(&cp)) return false;
                    // CO-18: unpaired surrogates must not emit invalid UTF-8.
                    if (cp >= 0xD800 && cp < 0xDC00) {
                        if (!(i + 1 < t.size() && t[i] == '\\' && t[i + 1] == 'u')) return fail("unpaired high surrogate");
                        i += 2;
                        unsigned lo;
                        if (!hex4(&lo)) return false;
                        if (lo < 0xDC00 || lo >= 0xE000) return fail("unpaired high surrogate");
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    } else if (cp >= 0xDC00 && cp < 0xE000) {
                        return fail("unpaired low surrogate");
                    }
                    utf8(o, cp);
                    break;
                }
                default: return fail("bad escape");
            }
        }
        return fail("unterminated string");
    }
    bool value(Json* v, int depth) {
        if (depth > 200) return fail("nesting too deep");
        ws();
        if (i >= t.size()) return fail("unexpected end");
        const char c = t[i];
        if (c == '{') {
            v->type_ = Json::Object;
            ++i;
            ws();
            if (i < t.size() && t[i] == '}') { ++i; return true; }
            for (;;) {
                ws();
                std::string k;
                if (i >= t.size() || !string(&k)) return fail("expected key");
                ws();
                if (i >= t.size() || t[i] != ':') return fail("expected ':'");
                ++i;
                Json child;
                if (!value(&child, depth + 1)) return false;
                v->obj_[k] = std::move(child);
                ws();
                if (i < t.size() && t[i] == ',') { ++i; continue; }
                if (i < t.size() && t[i] == '}') { ++i; return true; }
                return fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            v->type_ = Json::Array;
            ++i;
            ws();
            if (i < t.size() && t[i] == ']') { ++i; return true; }
            for (;;) {
                Json child;
                if (!value(&child, depth + 1)) return false;
                v->arr_.push_back(std::move(child));
                ws();
                if (i < t.size() && t[i] == ',') { ++i; continue; }
                if (i < t.size() && t[i] == ']') { ++i; return true; }
                return fail("expected ',' or ']'");
            }
        }
        if (c == '"') {
            v->type_ = Json::String;
            return string(&v->s_);
        }
        if (t.compare(i, 4, "true") == 0) { v->type_ = Json::Bool; v->b_ = true; i += 4; return true; }
        if (t.compare(i, 5, "false") == 0) { v->type_ = Json::Bool; v->b_ = false; i += 5; return true; }
        if (t.compare(i, 4, "null") == 0) { i += 4; return true; }
        if (t.compare(i, 3, "NaN") == 0) { v->type_ = Json::Number; v->n_ = std::nan(""); i += 3; return true; }
        if (t.compare(i, 8, "Infinity") == 0) { v->type_ = Json::Number; v->n_ = HUGE_VAL; i += 8; return true; }
        if (t.compare(i, 9, "-Infinity") == 0) { v->type_ = Json::Number; v->n_ = -HUGE_VAL; i += 9; return true; }
        const char* s = t.c_str() + i;
        char* e = nullptr;
        const double d = std::strtod(s, &e);
        if (e == s) return fail("unexpected character");
        v->type_ = Json::Number;
        v->n_ = d;
        i += static_cast<size_t>(e - s);
        return true;
    }
};

Json Json::parse(const std::string& text, std::string* error) {
    JsonParser p(text);
    Json v;
    if (!p.value(&v, 0)) {
        if (error) *error = p.err;
        return Json();
    }
    // CO-18: trailing non-whitespace after the top-level value is an error, not
    // silently ignored junk (a truncated/concatenated profile parsed as valid).
    p.ws();
    if (p.i != text.size()) {
        if (error) *error = "trailing garbage at " + std::to_string(p.i);
        return Json();
    }
    if (error) error->clear();
    return v;
}

double Json::num(double fallback) const {
    if (type_ == Number) return n_;
    if (type_ == Bool) return b_ ? 1.0 : 0.0;
    if (type_ == String && !s_.empty()) {
        char* e = nullptr;
        const double d = std::strtod(s_.c_str(), &e);
        if (e && *e == '\0') return d;
    }
    return fallback;
}

bool Json::boolean(bool fallback) const {
    if (type_ == Bool) return b_;
    if (type_ == Number) return n_ != 0.0;
    return fallback;
}

const Json& Json::operator[](size_t i) const {
    return (type_ == Array && i < arr_.size()) ? arr_[i] : null_json();
}

const Json& Json::operator[](const std::string& key) const {
    if (type_ != Object) return null_json();
    auto it = obj_.find(key);
    return it == obj_.end() ? null_json() : it->second;
}

Json Json::with(const std::string& key, const Json& value) const {
    Json out = type_ == Object ? *this : Json();
    out.type_ = Object;
    out.obj_[key] = value;
    return out;
}

std::vector<double> Json::numbers() const {
    std::vector<double> v;
    if (type_ == Array)
        for (const auto& a : arr_) v.push_back(a.num(std::nan("")));
    return v;
}

std::string json_quote(const std::string& s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) {
                    char b[8];
                    std::snprintf(b, sizeof b, "\\u%04x", c);
                    o += b;
                } else {
                    o.push_back(static_cast<char>(c));
                }
        }
    }
    return o + "\"";
}

std::string json_num(double v) {
    if (!std::isfinite(v)) return "null";
    char b[40];
    std::snprintf(b, sizeof b, "%.17g", v);
    return b;
}

}  // namespace holoscan_core
