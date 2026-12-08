#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

class BPETokenizer {
public:
    bool load(const std::string& tokenizer_json_path);
    std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const;
    std::string decode_token(int32_t token_id) const;
    std::string decode(const std::vector<int32_t>& tokens) const;

    std::string format_chat(const std::string& user_prompt, bool enable_thinking = false) const;

    int32_t eos_token_id() const { return eos_id_; }
    int32_t im_start_id() const { return im_start_id_; }
    int32_t im_end_id() const { return im_end_id_; }
    size_t vocab_size() const { return id_to_piece_.size(); }

private:
    int32_t eos_id_ = 248044;
    int32_t im_start_id_ = 248045;
    int32_t im_end_id_ = 248046;

    // Maps GPT-2 byte-level piece <-> token ID
    std::unordered_map<std::string, int32_t> vocab_;
    std::vector<std::string> id_to_piece_;
    std::vector<std::string> id_to_bytes_;

    // Special / added tokens (e.g. <|im_start|>, <|endoftext|>)
    struct SpecialTok {
        std::string content;
        int32_t id;
    };
    std::vector<SpecialTok> special_tokens_;

    // (uint64_t(left_id) << 32) | right_id -> {rank, merged_id}
    struct MergeEntry {
        int32_t rank;
        int32_t merged_id;
    };
    std::unordered_map<uint64_t, MergeEntry> merges_;

    // ByteLevel lookup tables
    std::string byte_to_utf8_[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte_;

    void init_byte_tables();
    std::vector<std::string> pretokenize(const std::string& text) const;
    void bpe_encode_piece(const std::string& raw_bytes, std::vector<int32_t>& out) const;
};
