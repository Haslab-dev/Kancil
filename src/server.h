#pragma once

#include "config.h"
#include "tokenizer.h"

#include <arpa/inet.h>
#include <cctype>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace kancil_http {

struct ChatMessage {
    std::string role;
    std::string content;
};

struct ChatRequest {
    std::vector<ChatMessage> messages;
    std::string model = "qwen3.5-4b";
    bool stream = false;
    double temperature = 0.0;
    double top_p = 0.9;
    int max_tokens = DEFAULT_MAX_TOKENS;
    uint32_t seed = 42;
    bool enable_thinking = false;
    int thinking_budget = 0; // 0 = off, >0 = max tokens inside <think>
};

// Escape a UTF-8 string for JSON emission.
inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

// Minimal recursive-descent JSON reader tailored for OpenAI /v1/chat/completions payloads.
class JsonCursor {
public:
    explicit JsonCursor(const std::string& src) : s_(src), p_(0) {}

    void skip_ws() {
        while (p_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[p_]))) ++p_;
    }

    bool consume(char ch) {
        skip_ws();
        if (p_ < s_.size() && s_[p_] == ch) {
            ++p_;
            return true;
        }
        return false;
    }

    char peek() {
        skip_ws();
        return (p_ < s_.size()) ? s_[p_] : '\0';
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (p_ >= s_.size() || s_[p_] != '"') return false;
        ++p_;
        out.clear();
        while (p_ < s_.size()) {
            char c = s_[p_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= s_.size()) return false;
                char e = s_[p_++];
                switch (e) {
                    case '"': case '\\': case '/': out.push_back(e); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (p_ + 4 > s_.size()) return false;
                        uint32_t cp = static_cast<uint32_t>(std::strtoul(s_.substr(p_, 4).c_str(), nullptr, 16));
                        p_ += 4;
                        if (cp < 0x80) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_bool(bool& out) {
        skip_ws();
        if (s_.compare(p_, 4, "true") == 0) { p_ += 4; out = true; return true; }
        if (s_.compare(p_, 5, "false") == 0) { p_ += 5; out = false; return true; }
        return false;
    }

    bool parse_number(double& out) {
        skip_ws();
        if (p_ >= s_.size()) return false;
        const char* start = s_.c_str() + p_;
        char* end = nullptr;
        double val = std::strtod(start, &end);
        if (end == start) return false;
        p_ = static_cast<size_t>(end - s_.c_str());
        out = val;
        return true;
    }

    bool skip_value() {
        char c = peek();
        if (c == '"') { std::string tmp; return parse_string(tmp); }
        if (c == '{') {
            ++p_;
            if (consume('}')) return true;
            while (true) {
                std::string k;
                if (!parse_string(k) || !consume(':') || !skip_value()) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '[') {
            ++p_;
            if (consume(']')) return true;
            while (true) {
                if (!skip_value()) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        if (s_.compare(p_, 4, "true") == 0) { p_ += 4; return true; }
        if (s_.compare(p_, 5, "false") == 0) { p_ += 5; return true; }
        if (s_.compare(p_, 4, "null") == 0) { p_ += 4; return true; }
        double num = 0.0;
        return parse_number(num);
    }

private:
    const std::string& s_;
    size_t p_;
};

inline bool parse_content_field(JsonCursor& cur, std::string& out) {
    char c = cur.peek();
    if (c == '"') return cur.parse_string(out);
    if (c == '[') {
        cur.consume('[');
        out.clear();
        if (cur.consume(']')) return true;
        while (true) {
            if (!cur.consume('{')) return false;
            std::string part_type, part_text;
            if (!cur.consume('}')) {
                while (true) {
                    std::string k;
                    if (!cur.parse_string(k) || !cur.consume(':')) return false;
                    if (k == "type") { cur.parse_string(part_type); }
                    else if (k == "text") { cur.parse_string(part_text); }
                    else { if (!cur.skip_value()) return false; }
                    if (cur.consume('}')) break;
                    if (!cur.consume(',')) return false;
                }
            }
            if (part_type.empty() || part_type == "text") out += part_text;
            if (cur.consume(']')) return true;
            if (!cur.consume(',')) return false;
        }
    }
    return cur.skip_value();
}

inline bool parse_chat_request(const std::string& body, ChatRequest& req) {
    JsonCursor cur(body);
    if (!cur.consume('{')) return false;
    if (cur.consume('}')) return true;

    bool has_explicit_thinking = false;
    bool has_reasoning_effort = false;
    std::string reasoning_effort;

    while (true) {
        std::string key;
        if (!cur.parse_string(key) || !cur.consume(':')) return false;

        if (key == "messages") {
            if (!cur.consume('[')) return false;
            if (!cur.consume(']')) {
                while (true) {
                    if (!cur.consume('{')) return false;
                    ChatMessage msg;
                    if (!cur.consume('}')) {
                        while (true) {
                            std::string mk;
                            if (!cur.parse_string(mk) || !cur.consume(':')) return false;
                            if (mk == "role") { if (!cur.parse_string(msg.role)) return false; }
                            else if (mk == "content") { if (!parse_content_field(cur, msg.content)) return false; }
                            else { if (!cur.skip_value()) return false; }
                            if (cur.consume('}')) break;
                            if (!cur.consume(',')) return false;
                        }
                    }
                    if (!msg.role.empty()) req.messages.push_back(std::move(msg));
                    if (cur.consume(']')) break;
                    if (!cur.consume(',')) return false;
                }
            }
        } else if (key == "model") {
            if (!cur.parse_string(req.model)) return false;
        } else if (key == "stream") {
            if (!cur.parse_bool(req.stream)) return false;
        } else if (key == "temperature") {
            if (!cur.parse_number(req.temperature)) return false;
        } else if (key == "top_p") {
            if (!cur.parse_number(req.top_p)) return false;
        } else if (key == "max_tokens" || key == "max_completion_tokens") {
            double v = 0.0;
            if (!cur.parse_number(v)) return false;
            if (v > 0) req.max_tokens = static_cast<int>(v);
        } else if (key == "seed") {
            double v = 0.0;
            if (!cur.parse_number(v)) return false;
            req.seed = static_cast<uint32_t>(v);
        } else if (key == "enable_thinking") {
            if (!cur.parse_bool(req.enable_thinking)) return false;
            has_explicit_thinking = true;
        } else if (key == "reasoning_effort") {
            if (!cur.parse_string(reasoning_effort)) return false;
            has_reasoning_effort = true;
        } else if (key == "chat_template_kwargs") {
            if (!cur.consume('{')) return false;
            if (!cur.consume('}')) {
                while (true) {
                    std::string ck;
                    if (!cur.parse_string(ck) || !cur.consume(':')) return false;
                    if (ck == "enable_thinking") {
                        if (!cur.parse_bool(req.enable_thinking)) return false;
                        has_explicit_thinking = true;
                    } else {
                        if (!cur.skip_value()) return false;
                    }
                    if (cur.consume('}')) break;
                    if (!cur.consume(',')) return false;
                }
            }
        } else {
            if (!cur.skip_value()) return false;
        }

        if (cur.consume('}')) break;
        if (!cur.consume(',')) return false;
    }

    if (has_reasoning_effort) {
        if (reasoning_effort == "none" || reasoning_effort == "off") {
            req.enable_thinking = false;
            req.thinking_budget = 0;
        } else {
            req.enable_thinking = true;
            if (reasoning_effort == "low") req.thinking_budget = 512;
            else if (reasoning_effort == "medium") req.thinking_budget = 2048;
            else req.thinking_budget = req.max_tokens;
        }
    } else if (has_explicit_thinking && req.enable_thinking) {
        req.thinking_budget = req.max_tokens;
    }

    return !req.messages.empty();
}

// Format multi-turn OpenAI messages[] into Qwen3.5 ChatML prompt.
inline std::string format_messages_qwen(const std::vector<ChatMessage>& msgs, bool enable_thinking) {
    std::string out;
    for (const auto& m : msgs) {
        out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
    }
    out += "<|im_start|>assistant\n";
    out += enable_thinking ? "<think>\n" : "<think>\n\n</think>\n\n";
    return out;
}

inline bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, data + sent, len - sent, 0);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

inline bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

inline void send_http_json(int fd, int status_code, const char* status_text, const std::string& json_body) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n\r\n",
        status_code, status_text, json_body.size());
    if (n > 0 && send_all(fd, hdr, static_cast<size_t>(n))) {
        send_str(fd, json_body);
    }
}

inline bool read_http_request(int fd, std::string& method, std::string& path, std::string& body) {
    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t hdr_end = std::string::npos;

    while ((hdr_end = raw.find("\r\n\r\n")) == std::string::npos) {
        ssize_t n = recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        raw.append(buf, static_cast<size_t>(n));
        if (raw.size() > 1024 * 1024) return false;
    }

    size_t line_end = raw.find("\r\n");
    std::string req_line = raw.substr(0, line_end);
    size_t sp1 = req_line.find(' ');
    size_t sp2 = (sp1 != std::string::npos) ? req_line.find(' ', sp1 + 1) : std::string::npos;
    if (sp1 == std::string::npos || sp2 == std::string::npos) return false;

    method = req_line.substr(0, sp1);
    path = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = path.find('?');
    if (qpos != std::string::npos) path.resize(qpos);

    size_t content_length = 0;
    bool is_chunked = false;
    bool expect_100 = false;
    std::string hdrs = raw.substr(0, hdr_end);
    for (size_t i = 0; i < hdrs.size(); ++i) {
        if (hdrs[i] >= 'A' && hdrs[i] <= 'Z') hdrs[i] = static_cast<char>(hdrs[i] - 'A' + 'a');
    }
    size_t cl_pos = hdrs.find("content-length:");
    if (cl_pos != std::string::npos) {
        content_length = static_cast<size_t>(std::strtoull(hdrs.c_str() + cl_pos + 15, nullptr, 10));
    }
    if (hdrs.find("transfer-encoding:") != std::string::npos && hdrs.find("chunked") != std::string::npos) {
        is_chunked = true;
    }
    if (hdrs.find("expect:") != std::string::npos && hdrs.find("100-continue") != std::string::npos) {
        expect_100 = true;
    }

    if (expect_100) {
        if (!send_str(fd, "HTTP/1.1 100 Continue\r\n\r\n")) return false;
    }

    size_t body_start = hdr_end + 4;
    if (is_chunked) {
        std::string chunk_buf = raw.substr(body_start);
        body.clear();
        while (true) {
            size_t crlf = std::string::npos;
            while ((crlf = chunk_buf.find("\r\n")) == std::string::npos) {
                ssize_t n = recv(fd, buf, sizeof(buf), 0);
                if (n <= 0) return false;
                chunk_buf.append(buf, static_cast<size_t>(n));
            }
            size_t chunk_sz = static_cast<size_t>(std::strtoull(chunk_buf.substr(0, crlf).c_str(), nullptr, 16));
            chunk_buf.erase(0, crlf + 2);
            if (chunk_sz == 0) break;
            while (chunk_buf.size() < chunk_sz + 2) {
                ssize_t n = recv(fd, buf, sizeof(buf), 0);
                if (n <= 0) return false;
                chunk_buf.append(buf, static_cast<size_t>(n));
            }
            body.append(chunk_buf, 0, chunk_sz);
            chunk_buf.erase(0, chunk_sz + 2);
        }
        return true;
    }

    body = raw.substr(body_start);
    while (body.size() < content_length) {
        ssize_t n = recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        body.append(buf, static_cast<size_t>(n));
    }
    if (body.size() > content_length) body.resize(content_length);
    return true;
}

// Run blocking single-worker OpenAI-compatible HTTP server loop.
template <typename EngineT>
inline int run_openai_server(EngineT& engine, const BPETokenizer& tokenizer,
                             const std::string& host, int port) {
    signal(SIGPIPE, SIG_IGN);

    int server_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (server_fd < 0) {
        perror("socket");
        return 1;
    }

    int opt = 1;
    setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) <= 0) {
        fprintf(stderr, "Invalid bind host: %s\n", host.c_str());
        close(server_fd);
        return 1;
    }

    if (bind(server_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        perror("bind");
        close(server_fd);
        return 1;
    }
    if (listen(server_fd, 16) < 0) {
        perror("listen");
        close(server_fd);
        return 1;
    }

    fprintf(stderr, "Kancil OpenAI-compatible server listening on http://%s:%d (MAX_CTX_LEN=%d)\n",
            host.c_str(), port, MAX_CTX_LEN);

    uint64_t req_seq = 0;
    while (true) {
        int client_fd = accept(server_fd, nullptr, nullptr);
        if (client_fd < 0) continue;

        std::string method, path, body;
        if (!read_http_request(client_fd, method, path, body)) {
            close(client_fd);
            continue;
        }

        if (method == "OPTIONS") {
            send_http_json(client_fd, 204, "No Content", "");
            close(client_fd);
            continue;
        }

        if (method == "GET" && path == "/health") {
            char jbuf[256];
            snprintf(jbuf, sizeof(jbuf), "{\"status\":\"ok\",\"model\":\"qwen3.5-4b\",\"max_context\":%d}", MAX_CTX_LEN);
            send_http_json(client_fd, 200, "OK", jbuf);
            close(client_fd);
            continue;
        }

        if (method == "GET" && path == "/v1/models") {
            send_http_json(client_fd, 200, "OK",
                "{\"object\":\"list\",\"data\":[{\"id\":\"qwen3.5-4b\",\"object\":\"model\",\"owned_by\":\"kancil\"}]}");
            close(client_fd);
            continue;
        }

        if (method != "POST" || path != "/v1/chat/completions") {
            send_http_json(client_fd, 404, "Not Found",
                "{\"error\":{\"message\":\"Not found\",\"type\":\"invalid_request_error\"}}");
            close(client_fd);
            continue;
        }

        ChatRequest req;
        if (!parse_chat_request(body, req)) {
            send_http_json(client_fd, 400, "Bad Request",
                "{\"error\":{\"message\":\"Invalid JSON or empty messages\",\"type\":\"invalid_request_error\"}}");
            close(client_fd);
            continue;
        }

        std::string prompt = format_messages_qwen(req.messages, req.enable_thinking);
        std::vector<int32_t> prompt_ids = tokenizer.encode(prompt);
        fprintf(stderr, "[http] POST /v1/chat/completions | msgs=%zu | prompt_toks=%zu | stream=%d | think=%d (budget=%d)\n",
                req.messages.size(), prompt_ids.size(), (int)req.stream, (int)req.enable_thinking, req.thinking_budget);
        if (static_cast<int>(prompt_ids.size()) >= MAX_CTX_LEN - 1) {
            send_http_json(client_fd, 400, "Bad Request",
                "{\"error\":{\"message\":\"Prompt exceeds MAX_CTX_LEN\",\"type\":\"context_length_exceeded\"}}");
            close(client_fd);
            continue;
        }

        char req_id[64];
        snprintf(req_id, sizeof(req_id), "chatcmpl-kancil-%llu", ++req_seq);
        long long created = static_cast<long long>(std::time(nullptr));

        if (req.stream) {
            std::string sse_hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Connection: close\r\n\r\n";
            if (!send_str(client_fd, sse_hdr)) {
                close(client_fd);
                continue;
            }
            char role_chunk[256];
            snprintf(role_chunk, sizeof(role_chunk),
                "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,"
                "\"model\":\"qwen3.5-4b\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n",
                req_id, created);
            send_str(client_fd, role_chunk);
        }

        engine.reset_state();
        int32_t tok = engine.prefill(prompt_ids, static_cast<float>(req.temperature),
                                     static_cast<float>(req.top_p), req.seed);

        bool in_thinking = req.enable_thinking;
        bool client_alive = true;
        int gen_count = 0;
        int think_count = 0;
        std::string utf8_buf;
        std::string think_acc;
        std::string reasoning_out;
        std::string content_out;
        std::string finish_reason = "length";

        auto emit_sse_delta = [&](const char* field_name, const std::string& text) {
            if (!req.stream || text.empty() || !client_alive) return;
            std::string chunk = "data: {\"id\":\"" + std::string(req_id) +
                "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                ",\"model\":\"qwen3.5-4b\",\"choices\":[{\"index\":0,\"delta\":{\"" +
                std::string(field_name) + "\":\"" + json_escape(text) + "\"},\"finish_reason\":null}]}\n\n";
            if (!send_str(client_fd, chunk)) client_alive = false;
        };

        auto flush_text = [&](const std::string& piece, bool as_reasoning) {
            if (as_reasoning) {
                if (req.stream) emit_sse_delta("reasoning_content", piece);
                else reasoning_out += piece;
            } else {
                if (req.stream) emit_sse_delta("content", piece);
                else content_out += piece;
            }
        };

        for (int step = 0; step < req.max_tokens && client_alive; ++step) {
            if (tok == tokenizer.eos_token_id() || tok == tokenizer.im_end_id()) {
                finish_reason = "stop";
                break;
            }

            utf8_buf += tokenizer.decode_token(tok);
            size_t valid_len = utf8_buf.size();
            while (valid_len > 0) {
                unsigned char c = static_cast<unsigned char>(utf8_buf[valid_len - 1]);
                if ((c & 0x80) == 0) break;
                size_t start = valid_len - 1;
                while (start > 0 && (static_cast<unsigned char>(utf8_buf[start]) & 0xC0) == 0x80) --start;
                unsigned char lead = static_cast<unsigned char>(utf8_buf[start]);
                size_t expected = ((lead & 0xE0) == 0xC0) ? 2 : ((lead & 0xF0) == 0xE0) ? 3 : ((lead & 0xF8) == 0xF0) ? 4 : 1;
                if (valid_len - start < expected) valid_len = start;
                break;
            }

            if (valid_len > 0) {
                std::string ready = utf8_buf.substr(0, valid_len);
                utf8_buf.erase(0, valid_len);

                if (in_thinking) {
                    think_acc += ready;
                    size_t end_tag = think_acc.find("</think>");
                    if (end_tag != std::string::npos) {
                        if (end_tag > 0) flush_text(think_acc.substr(0, end_tag), true);
                        std::string after = think_acc.substr(end_tag + 8);
                        // Trim leading newlines immediately after </think>
                        size_t first_non_nl = after.find_first_not_of("\r\n");
                        if (first_non_nl != std::string::npos) flush_text(after.substr(first_non_nl), false);
                        think_acc.clear();
                        in_thinking = false;
                    } else if (think_acc.size() > 8) {
                        // Emit prefix safely while keeping last 8 bytes in case "</think>" spans tokens
                        size_t emit_len = think_acc.size() - 8;
                        flush_text(think_acc.substr(0, emit_len), true);
                        think_acc.erase(0, emit_len);
                    }
                } else {
                    flush_text(ready, false);
                }
            }

            gen_count++;
            if (in_thinking) think_count++;
            if (engine.cur_pos >= MAX_CTX_LEN - 1) {
                finish_reason = "length";
                break;
            }

            // If thinking budget is reached before </think>, force transition to final answer
            if (in_thinking && req.thinking_budget > 0 && think_count >= req.thinking_budget) {
                if (!think_acc.empty()) {
                    flush_text(think_acc, true);
                    think_acc.clear();
                }
                in_thinking = false;
                std::vector<int32_t> close_ids = tokenizer.encode("\n</think>\n\n");
                if (engine.cur_pos + close_ids.size() < MAX_CTX_LEN - 1) {
                    tok = engine.prefill(close_ids, static_cast<float>(req.temperature),
                                         static_cast<float>(req.top_p), req.seed + static_cast<uint32_t>(step) + 1);
                    continue;
                }
            }

            tok = engine.decode_step(tok, static_cast<float>(req.temperature),
                                     static_cast<float>(req.top_p), req.seed + static_cast<uint32_t>(step) + 1);
        }

        if (!think_acc.empty()) flush_text(think_acc, in_thinking);
        if (!utf8_buf.empty()) flush_text(utf8_buf, in_thinking);

        if (req.stream && client_alive) {
            char done_chunk[512];
            snprintf(done_chunk, sizeof(done_chunk),
                "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,"
                "\"model\":\"qwen3.5-4b\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
                "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu}}\n\n"
                "data: [DONE]\n\n",
                req_id, created, finish_reason.c_str(),
                prompt_ids.size(), gen_count, prompt_ids.size() + static_cast<size_t>(gen_count));
            send_str(client_fd, done_chunk);
        } else if (!req.stream) {
            std::string msg_json = "{\"role\":\"assistant\",\"content\":\"" + json_escape(content_out) + "\"";
            if (!reasoning_out.empty()) {
                msg_json += ",\"reasoning_content\":\"" + json_escape(reasoning_out) + "\"";
            }
            msg_json += "}";

            char resp_tail[256];
            snprintf(resp_tail, sizeof(resp_tail),
                "\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu}}",
                finish_reason.c_str(), prompt_ids.size(), gen_count, prompt_ids.size() + static_cast<size_t>(gen_count));

            std::string resp = "{\"id\":\"" + std::string(req_id) +
                "\",\"object\":\"chat.completion\",\"created\":" + std::to_string(created) +
                ",\"model\":\"qwen3.5-4b\",\"choices\":[{\"index\":0,\"message\":" + msg_json + "," +
                std::string(resp_tail);
            send_http_json(client_fd, 200, "OK", resp);
        }

        close(client_fd);
    }

    close(server_fd);
    return 0;
}

} // namespace kancil_http
