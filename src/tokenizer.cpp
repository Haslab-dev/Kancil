#include "tokenizer.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>

namespace {

// UTF-8 helpers
inline uint32_t decode_utf8(const char* s, size_t len, size_t& pos) {
    unsigned char c = static_cast<unsigned char>(s[pos]);
    if (c < 0x80) {
        pos += 1;
        return c;
    } else if ((c & 0xE0) == 0xC0 && pos + 1 < len) {
        uint32_t cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(s[pos + 1]) & 0x3F);
        pos += 2;
        return cp;
    } else if ((c & 0xF0) == 0xE0 && pos + 2 < len) {
        uint32_t cp = ((c & 0x0F) << 12)
                    | ((static_cast<unsigned char>(s[pos + 1]) & 0x3F) << 6)
                    | (static_cast<unsigned char>(s[pos + 2]) & 0x3F);
        pos += 3;
        return cp;
    } else if ((c & 0xF8) == 0xF0 && pos + 3 < len) {
        uint32_t cp = ((c & 0x07) << 18)
                    | ((static_cast<unsigned char>(s[pos + 1]) & 0x3F) << 12)
                    | ((static_cast<unsigned char>(s[pos + 2]) & 0x3F) << 6)
                    | (static_cast<unsigned char>(s[pos + 3]) & 0x3F);
        pos += 4;
        return cp;
    }
    pos += 1;
    return c;
}

inline void encode_utf8(uint32_t cp, std::string& out) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

inline bool is_unicode_ws(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' || cp == 0xA0;
}

inline bool is_unicode_number(uint32_t cp) {
    return (cp >= '0' && cp <= '9');
}

inline bool is_unicode_letter_or_mark(uint32_t cp) {
    if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return true;
    if (cp < 0x80) return false;
    // Combining marks + Latin extended + Greek/Cyrillic/CJK/Hangul/Kana/Arabic etc.
    if (cp >= 0x00C0 && cp <= 0x02AF && cp != 0x00D7 && cp != 0x00F7) return true;
    if (cp >= 0x0300 && cp <= 0x036F) return true; // Combining Diacritical Marks
    if (cp >= 0x0370 && cp <= 0x1FFF) return true;
    if (cp >= 0x2E80 && cp <= 0x9FFF) return true; // CJK
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true; // Hangul
    if (cp >= 0xF900 && cp <= 0xFAFF) return true;
    if (cp >= 0x20000 && cp <= 0x2FFFF) return true;
    return false;
}

// Fast minimal JSON string/int scanner tailored for HuggingFace tokenizer.json
struct JsonCursor {
    const char* p;
    const char* end;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    bool consume(char c) {
        skip_ws();
        if (p < end && *p == c) {
            ++p;
            return true;
        }
        return false;
    }

    std::string parse_string() {
        skip_ws();
        if (p >= end || *p != '"') return "";
        ++p;
        std::string out;
        while (p < end) {
            char c = *p++;
            if (c == '"') return out;
            if (c == '\\' && p < end) {
                char e = *p++;
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (p + 4 <= end) {
                            uint32_t cp = 0;
                            for (int i = 0; i < 4; ++i) {
                                char h = p[i];
                                cp <<= 4;
                                if (h >= '0' && h <= '9') cp |= (h - '0');
                                else if (h >= 'a' && h <= 'f') cp |= (h - 'a' + 10);
                                else if (h >= 'A' && h <= 'F') cp |= (h - 'A' + 10);
                            }
                            p += 4;
                            // Handle UTF-16 surrogate pair
                            if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= end && p[0] == '\\' && p[1] == 'u') {
                                uint32_t lo = 0;
                                for (int i = 0; i < 4; ++i) {
                                    char h = p[2 + i];
                                    lo <<= 4;
                                    if (h >= '0' && h <= '9') lo |= (h - '0');
                                    else if (h >= 'a' && h <= 'f') lo |= (h - 'a' + 10);
                                    else if (h >= 'A' && h <= 'F') lo |= (h - 'A' + 10);
                                }
                                p += 6;
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            }
                            encode_utf8(cp, out);
                        }
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return out;
    }

    int64_t parse_int() {
        skip_ws();
        bool neg = false;
        if (p < end && *p == '-') { neg = true; ++p; }
        int64_t v = 0;
        while (p < end && *p >= '0' && *p <= '9') {
            v = v * 10 + (*p - '0');
            ++p;
        }
        return neg ? -v : v;
    }

    void skip_value() {
        skip_ws();
        if (p >= end) return;
        char c = *p;
        if (c == '"') {
            parse_string();
        } else if (c == '{') {
            ++p;
            skip_ws();
            if (p < end && *p == '}') { ++p; return; }
            while (p < end) {
                parse_string();
                consume(':');
                skip_value();
                if (!consume(',')) { consume('}'); break; }
            }
        } else if (c == '[') {
            ++p;
            skip_ws();
            if (p < end && *p == ']') { ++p; return; }
            while (p < end) {
                skip_value();
                if (!consume(',')) { consume(']'); break; }
            }
        } else {
            while (p < end && *p != ',' && *p != '}' && *p != ']' &&
                   *p != ' ' && *p != '\n' && *p != '\r' && *p != '\t') {
                ++p;
            }
        }
    }
};

} // namespace

void BPETokenizer::init_byte_tables() {
    bool is_direct[256] = {false};
    for (int b = 33; b <= 126; ++b) is_direct[b] = true;
    for (int b = 161; b <= 172; ++b) is_direct[b] = true;
    for (int b = 174; b <= 255; ++b) is_direct[b] = true;

    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = is_direct[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + extra++);
        std::string s;
        encode_utf8(cp, s);
        byte_to_utf8_[b] = s;
        cp_to_byte_[cp] = static_cast<uint8_t>(b);
    }
}

bool BPETokenizer::load(const std::string& tokenizer_json_path) {
    init_byte_tables();

    std::ifstream ifs(tokenizer_json_path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        fprintf(stderr, "Failed to open tokenizer: %s\n", tokenizer_json_path.c_str());
        return false;
    }
    size_t fsize = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    std::string buf(fsize, '\0');
    ifs.read(&buf[0], fsize);

    JsonCursor cur{buf.data(), buf.data() + buf.size()};
    if (!cur.consume('{')) return false;

    int32_t max_id = 0;
    std::vector<std::pair<std::string, std::string>> raw_merges;

    while (cur.p < cur.end) {
        std::string key = cur.parse_string();
        cur.consume(':');

        if (key == "added_tokens") {
            if (cur.consume('[')) {
                cur.skip_ws();
                if (!cur.consume(']')) {
                    while (cur.p < cur.end) {
                        if (cur.consume('{')) {
                            int32_t id = -1;
                            std::string content;
                            while (cur.p < cur.end) {
                                std::string ak = cur.parse_string();
                                cur.consume(':');
                                if (ak == "id") id = static_cast<int32_t>(cur.parse_int());
                                else if (ak == "content") content = cur.parse_string();
                                else cur.skip_value();
                                if (!cur.consume(',')) { cur.consume('}'); break; }
                            }
                            if (id >= 0 && !content.empty()) {
                                special_tokens_.push_back({content, id});
                                if (id > max_id) max_id = id;
                                if (content == "<|endoftext|>") eos_id_ = id;
                                else if (content == "<|im_start|>") im_start_id_ = id;
                                else if (content == "<|im_end|>") im_end_id_ = id;
                            }
                        } else {
                            cur.skip_value();
                        }
                        if (!cur.consume(',')) { cur.consume(']'); break; }
                    }
                }
            }
        } else if (key == "model") {
            if (cur.consume('{')) {
                while (cur.p < cur.end) {
                    std::string mk = cur.parse_string();
                    cur.consume(':');
                    if (mk == "vocab") {
                        vocab_.reserve(250000);
                        if (cur.consume('{')) {
                            cur.skip_ws();
                            if (!cur.consume('}')) {
                                while (cur.p < cur.end) {
                                    std::string tok = cur.parse_string();
                                    cur.consume(':');
                                    int32_t id = static_cast<int32_t>(cur.parse_int());
                                    vocab_[tok] = id;
                                    if (id > max_id) max_id = id;
                                    if (!cur.consume(',')) { cur.consume('}'); break; }
                                }
                            }
                        }
                    } else if (mk == "merges") {
                        raw_merges.reserve(250000);
                        if (cur.consume('[')) {
                            cur.skip_ws();
                            if (!cur.consume(']')) {
                                while (cur.p < cur.end) {
                                    cur.skip_ws();
                                    if (cur.p < cur.end && *cur.p == '"') {
                                        std::string m = cur.parse_string();
                                        size_t sp = m.find(' ');
                                        if (sp != std::string::npos) {
                                            raw_merges.emplace_back(m.substr(0, sp), m.substr(sp + 1));
                                        }
                                    } else if (cur.consume('[')) {
                                        std::string a = cur.parse_string();
                                        cur.consume(',');
                                        std::string b = cur.parse_string();
                                        cur.consume(']');
                                        raw_merges.emplace_back(std::move(a), std::move(b));
                                    } else {
                                        cur.skip_value();
                                    }
                                    if (!cur.consume(',')) { cur.consume(']'); break; }
                                }
                            }
                        }
                    } else {
                        cur.skip_value();
                    }
                    if (!cur.consume(',')) { cur.consume('}'); break; }
                }
            }
        } else {
            cur.skip_value();
        }

        if (!cur.consume(',')) { cur.consume('}'); break; }
    }

    // Sort special tokens longest-first for greedy matching
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const SpecialTok& a, const SpecialTok& b) {
                  return a.content.size() > b.content.size();
              });

    id_to_piece_.resize(static_cast<size_t>(max_id + 1));
    id_to_bytes_.resize(static_cast<size_t>(max_id + 1));

    for (const auto& kv : vocab_) {
        id_to_piece_[kv.second] = kv.first;
    }
    for (const auto& st : special_tokens_) {
        vocab_[st.content] = st.id;
        id_to_piece_[st.id] = st.content;
        id_to_bytes_[st.id] = st.content;
    }

    // Decode ByteLevel piece -> raw UTF-8 bytes
    for (size_t id = 0; id < id_to_piece_.size(); ++id) {
        if (!id_to_bytes_[id].empty()) continue; // already filled (special token)
        const std::string& p = id_to_piece_[id];
        std::string raw;
        raw.reserve(p.size());
        size_t pos = 0;
        while (pos < p.size()) {
            uint32_t cp = decode_utf8(p.data(), p.size(), pos);
            auto it = cp_to_byte_.find(cp);
            if (it != cp_to_byte_.end()) {
                raw.push_back(static_cast<char>(it->second));
            }
        }
        id_to_bytes_[id] = std::move(raw);
    }

    // Build merge lookup table: (left_id, right_id) -> (rank, merged_id)
    merges_.reserve(raw_merges.size());
    for (size_t rank = 0; rank < raw_merges.size(); ++rank) {
        auto it_a = vocab_.find(raw_merges[rank].first);
        auto it_b = vocab_.find(raw_merges[rank].second);
        auto it_m = vocab_.find(raw_merges[rank].first + raw_merges[rank].second);
        if (it_a != vocab_.end() && it_b != vocab_.end() && it_m != vocab_.end()) {
            uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(it_a->second)) << 32)
                         | static_cast<uint32_t>(it_b->second);
            merges_[key] = {static_cast<int32_t>(rank), it_m->second};
        }
    }

    return !vocab_.empty();
}

std::vector<std::string> BPETokenizer::pretokenize(const std::string& text) const {
    // Implements GPT-4 / Qwen3.5 regex pattern:
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    std::vector<std::string> chunks;
    const size_t n = text.size();
    size_t i = 0;

    while (i < n) {
        // 1. Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (text[i] == '\'' && i + 1 < n) {
            char c1 = static_cast<char>(std::tolower(static_cast<unsigned char>(text[i + 1])));
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                chunks.push_back(text.substr(i, 2));
                i += 2;
                continue;
            }
            if (i + 2 < n) {
                char c2 = static_cast<char>(std::tolower(static_cast<unsigned char>(text[i + 2])));
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    chunks.push_back(text.substr(i, 3));
                    i += 3;
                    continue;
                }
            }
        }

        size_t p = i;
        uint32_t cp0 = decode_utf8(text.data(), n, p);

        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (is_unicode_letter_or_mark(cp0)) {
            while (p < n) {
                size_t next_p = p;
                uint32_t cp = decode_utf8(text.data(), n, next_p);
                if (!is_unicode_letter_or_mark(cp)) break;
                p = next_p;
            }
            chunks.push_back(text.substr(i, p - i));
            i = p;
            continue;
        }
        if (cp0 != '\r' && cp0 != '\n' && !is_unicode_number(cp0) && p < n) {
            size_t p_peek = p;
            uint32_t cp1 = decode_utf8(text.data(), n, p_peek);
            if (is_unicode_letter_or_mark(cp1)) {
                p = p_peek;
                while (p < n) {
                    size_t next_p = p;
                    uint32_t cp = decode_utf8(text.data(), n, next_p);
                    if (!is_unicode_letter_or_mark(cp)) break;
                    p = next_p;
                }
                chunks.push_back(text.substr(i, p - i));
                i = p;
                continue;
            }
        }

        // 3. \p{N} (single digit)
        if (is_unicode_number(cp0)) {
            chunks.push_back(text.substr(i, p - i));
            i = p;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        {
            size_t q = i;
            if (text[q] == ' ' && q + 1 < n) q += 1;
            size_t q_peek = q;
            if (q < n) {
                uint32_t cq = decode_utf8(text.data(), n, q_peek);
                if (!is_unicode_ws(cq) && !is_unicode_letter_or_mark(cq) && !is_unicode_number(cq)) {
                    q = q_peek;
                    while (q < n) {
                        size_t next_q = q;
                        uint32_t c = decode_utf8(text.data(), n, next_q);
                        if (is_unicode_ws(c) || is_unicode_letter_or_mark(c) || is_unicode_number(c)) break;
                        q = next_q;
                    }
                    while (q < n && (text[q] == '\r' || text[q] == '\n')) ++q;
                    chunks.push_back(text.substr(i, q - i));
                    i = q;
                    continue;
                }
            }
        }

        // 5/6/7. Whitespace rules: \s*[\r\n]+ | \s+(?!\S) | \s+
        if (is_unicode_ws(cp0)) {
            size_t ws_end = p;
            size_t last_nl = (cp0 == '\r' || cp0 == '\n') ? p : std::string::npos;
            while (ws_end < n) {
                size_t next_p = ws_end;
                uint32_t c = decode_utf8(text.data(), n, next_p);
                if (!is_unicode_ws(c)) break;
                ws_end = next_p;
                if (c == '\r' || c == '\n') last_nl = ws_end;
            }
            if (last_nl != std::string::npos) {
                chunks.push_back(text.substr(i, last_nl - i));
                i = last_nl;
                continue;
            }
            // \s+(?!\S) leaves the last space before a non-space if >1 whitespace chars
            if (ws_end < n && (ws_end - i) > 1) {
                chunks.push_back(text.substr(i, ws_end - i - 1));
                i = ws_end - 1;
                continue;
            }
            chunks.push_back(text.substr(i, ws_end - i));
            i = ws_end;
            continue;
        }

        // Fallback single codepoint
        chunks.push_back(text.substr(i, p - i));
        i = p;
    }
    return chunks;
}

void BPETokenizer::bpe_encode_piece(const std::string& raw_bytes, std::vector<int32_t>& out) const {
    if (raw_bytes.empty()) return;

    std::vector<int32_t> ids;
    ids.reserve(raw_bytes.size());
    for (unsigned char b : raw_bytes) {
        auto it = vocab_.find(byte_to_utf8_[b]);
        if (it != vocab_.end()) ids.push_back(it->second);
    }

    while (ids.size() >= 2) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        int32_t best_merged = -1;
        size_t best_pos = 0;

        for (size_t i = 0; i + 1 < ids.size(); ++i) {
            uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(ids[i])) << 32)
                         | static_cast<uint32_t>(ids[i + 1]);
            auto it = merges_.find(key);
            if (it != merges_.end() && it->second.rank < best_rank) {
                best_rank = it->second.rank;
                best_merged = it->second.merged_id;
                best_pos = i;
            }
        }

        if (best_merged < 0) break;

        ids[best_pos] = best_merged;
        ids.erase(ids.begin() + static_cast<long>(best_pos + 1));
    }

    out.insert(out.end(), ids.begin(), ids.end());
}

std::vector<int32_t> BPETokenizer::encode(const std::string& text, bool parse_special) const {
    std::vector<int32_t> out;
    size_t pos = 0;
    const size_t n = text.size();

    while (pos < n) {
        size_t next_special = n;
        const SpecialTok* found = nullptr;

        if (parse_special) {
            for (const auto& st : special_tokens_) {
                size_t p = text.find(st.content, pos);
                if (p != std::string::npos && p < next_special) {
                    next_special = p;
                    found = &st;
                    if (p == pos) break;
                }
            }
        }

        if (next_special > pos) {
            auto chunks = pretokenize(text.substr(pos, next_special - pos));
            for (const auto& c : chunks) {
                bpe_encode_piece(c, out);
            }
        }

        if (found) {
            out.push_back(found->id);
            pos = next_special + found->content.size();
        } else {
            break;
        }
    }

    return out;
}

std::string BPETokenizer::decode_token(int32_t token_id) const {
    if (token_id < 0 || static_cast<size_t>(token_id) >= id_to_bytes_.size()) return "";
    return id_to_bytes_[token_id];
}

std::string BPETokenizer::decode(const std::vector<int32_t>& tokens) const {
    std::string out;
    for (int32_t t : tokens) out += decode_token(t);
    return out;
}

std::string BPETokenizer::format_chat(const std::string& user_prompt, bool enable_thinking) const {
    std::string s = "<|im_start|>user\n" + user_prompt + "<|im_end|>\n<|im_start|>assistant\n";
    if (enable_thinking) {
        s += "<think>\n";
    } else {
        s += "<think>\n\n</think>\n\n";
    }
    return s;
}
