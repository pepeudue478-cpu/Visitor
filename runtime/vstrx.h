#pragma once

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <vector>

using vstrx_json = nlohmann::json;

struct vstrx_result {
    bool active = false;
    bool mutated = false;
    std::string message;
    std::string mutation_id;
};

struct vstrx_interest {
    uint64_t count = 0;
    uint64_t last_turn = 0;
};

struct vstrx_adaptation_state {
    std::string id;
    std::string domain;
    std::string tensor;
    std::vector<int64_t> rows;
    std::vector<std::string> terms;
    std::vector<uint8_t> backup;
    uint64_t operation_turn = 0;
    bool active = true;
};

struct vstrx_runtime {
    std::filesystem::path model_path;
    vstrx_json program;
    std::vector<std::string> tokenizer_tokens;
    uint64_t turns_since_mutation = UINT64_MAX;
    uint64_t plastic_turn = 0;
    uint64_t last_mutation_turn = 0;
    uint64_t interest_record_offset = 0;
    size_t interest_record_capacity = 0;
    uint64_t structure_generations = 0;
    uint64_t structure_last_turn = 0;
    uint64_t structure_growth_per_layer = 0;
    double structure_output_fraction = 0;
    uint64_t structure_consolidations = 0;
    uint64_t structure_wiring_turn = 0;
    uint64_t structure_calibrated_turn = 0;
    bool structural_reload_required = false;
    std::vector<std::string> structure_trigger_terms;
    vstrx_json structure_neutral_baseline = vstrx_json::array();
    std::map<std::string, vstrx_interest> interests;
    std::map<std::string, uint64_t> adaptations;
    std::vector<vstrx_adaptation_state> adaptation_records;
    uint64_t memory_block_start = 0;
    uint64_t memory_slots_total = 0;
    uint64_t memory_slots_used = 0;
    std::vector<std::string> memory_fact_keys;
    std::vector<std::string> memory_fact_values;
    std::vector<uint64_t> memory_fact_slots;
    std::vector<double> memory_fact_strength;
    std::vector<std::string> memory_fact_texts;
    uint64_t memory_verify_cursor = 0;
    std::vector<std::vector<float>> memory_fact_key_vectors;
    std::vector<std::vector<float>> memory_fact_topic_vectors;
    std::vector<float> memory_user_key_cached;

    bool load(const std::string & path, std::string & error);
    bool pregrow_memory(uint64_t block, std::string & error);
    vstrx_result post_turn(const std::string & user_text,
                           const std::function<vstrx_json(const vstrx_json &)> & probe_model,
                           const std::function<bool()> & stop_model,
                           const std::function<bool()> & restart_model,
                           bool generation_repetitive,
                           std::string & error);
};

uint64_t verify_memory_at_load(vstrx_runtime & runtime,
                               const std::function<vstrx_json(const vstrx_json &)> & probe_model,
                               uint64_t max_facts,
                               std::string & error);
