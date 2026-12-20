#include "vstrx.h"

#include <dlfcn.h>

#include "llama.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <set>
#include <string>
#include <vector>

namespace {

// ABI used by llama.cpp releases such as b8861. The public functions are stable,
// but the by-value parameter structs are not; keep the old layouts byte-exact.
struct llama_model_params_v0 {
    ggml_backend_dev_t * devices;
    const struct llama_model_tensor_buft_override * tensor_buft_overrides;
    int32_t n_gpu_layers;
    enum llama_split_mode split_mode;
    int32_t main_gpu;
    const float * tensor_split;
    llama_progress_callback progress_callback;
    void * progress_callback_user_data;
    const struct llama_model_kv_override * kv_overrides;
    bool vocab_only;
    bool use_mmap;
    bool use_direct_io;
    bool use_mlock;
    bool check_tensors;
    bool use_extra_bufts;
    bool no_host;
    bool no_alloc;
};

struct llama_context_params_v0 {
    uint32_t n_ctx;
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    int32_t n_threads;
    int32_t n_threads_batch;
    enum llama_rope_scaling_type rope_scaling_type;
    enum llama_pooling_type pooling_type;
    enum llama_attention_type attention_type;
    enum llama_flash_attn_type flash_attn_type;
    float rope_freq_base;
    float rope_freq_scale;
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;
    uint32_t yarn_orig_ctx;
    float defrag_thold;
    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;
    enum ggml_type type_k;
    enum ggml_type type_v;
    ggml_abort_callback abort_callback;
    void * abort_callback_data;
    bool embeddings;
    bool offload_kqv;
    bool no_perf;
    bool op_offload;
    bool swa_full;
    bool kv_unified;
    struct llama_sampler_seq_config * samplers;
    size_t n_samplers;
};

static_assert(sizeof(llama_model_params_v0) == 72);
static_assert(sizeof(llama_context_params_v0) == 136);

enum class shim_abi { v0, v1 };

shim_abi detect_abi() {
    static const shim_abi abi = dlsym(RTLD_NEXT, "llama_batch_ext_init") ? shim_abi::v1 : shim_abi::v0;
    return abi;
}

using load_fn = llama_model * (*)(const char *, llama_model_params);
using load_fn_v0 = llama_model * (*)(const char *, llama_model_params_v0);
using model_free_fn = void (*)(llama_model *);
using tokenize_fn = int32_t (*)(const llama_vocab *, const char *, int32_t, llama_token *, int32_t, bool, bool);
using apply_fn = void (*)(llama_sampler *, llama_token_data_array *);
using context_params_fn = llama_context_params (*)();
using context_params_fn_v0 = llama_context_params_v0 (*)();
using init_fn = llama_context * (*)(const llama_model *, llama_context_params);
using init_fn_v0 = llama_context * (*)(const llama_model *, llama_context_params_v0);
using free_ctx_fn = void (*)(llama_context *);
using batch_init_fn = llama_batch (*)(int32_t, int32_t, int32_t);
using batch_free_fn = void (*)(llama_batch);
using decode_fn = int32_t (*)(llama_context *, llama_batch);
using sampler_chain_params_fn = llama_sampler_chain_params (*)();
using sampler_chain_init_fn = llama_sampler * (*)(llama_sampler_chain_params);
using sampler_greedy_fn = llama_sampler * (*)();
using sampler_chain_add_fn = void (*)(llama_sampler *, llama_sampler *);
using sampler_free_fn = void (*)(llama_sampler *);
using sampler_sample_fn = llama_token (*)(llama_sampler *, llama_context *, int32_t);
using sampler_accept_fn = void (*)(llama_sampler *, llama_token);
using sampler_name_fn = const char *(*)(const llama_sampler *);
using set_sampler_fn = bool (*)(llama_context *, llama_seq_id, llama_sampler *);
using model_vocab_fn = const llama_vocab * (*)(const llama_model *);
using vocab_eog_fn = bool (*)(const llama_vocab *, llama_token);
using token_piece_fn = int32_t (*)(const llama_vocab *, llama_token, char *, int32_t, int32_t, bool);
using meta_fn = int32_t (*)(const llama_model *, const char *, char *, size_t);
using model_default_params_fn = llama_model_params (*)();
using model_default_params_fn_v0 = llama_model_params_v0 (*)();

template<typename T>
T real_sym(const char * name) {
    return reinterpret_cast<T>(dlsym(RTLD_NEXT, name));
}

#define REAL_SYM(name, type) \
    static type fn = nullptr; \
    if (!fn) fn = real_sym<type>(name); \
    return fn

load_fn real_load() { REAL_SYM("llama_model_load_from_file", load_fn); }
load_fn_v0 real_load_v0() { REAL_SYM("llama_model_load_from_file", load_fn_v0); }
model_free_fn real_model_free() { REAL_SYM("llama_model_free", model_free_fn); }
tokenize_fn real_tokenize() { REAL_SYM("llama_tokenize", tokenize_fn); }
apply_fn real_apply() { REAL_SYM("llama_sampler_apply", apply_fn); }
context_params_fn real_context_params() { REAL_SYM("llama_context_default_params", context_params_fn); }
context_params_fn_v0 real_context_params_v0() { REAL_SYM("llama_context_default_params", context_params_fn_v0); }
init_fn real_init() { REAL_SYM("llama_init_from_model", init_fn); }
init_fn_v0 real_init_v0() { REAL_SYM("llama_init_from_model", init_fn_v0); }
free_ctx_fn real_free_ctx() { REAL_SYM("llama_free", free_ctx_fn); }
batch_init_fn real_batch_init() { REAL_SYM("llama_batch_init", batch_init_fn); }
batch_free_fn real_batch_free() { REAL_SYM("llama_batch_free", batch_free_fn); }
decode_fn real_decode() { REAL_SYM("llama_decode", decode_fn); }
sampler_chain_params_fn real_sampler_chain_params() { REAL_SYM("llama_sampler_chain_default_params", sampler_chain_params_fn); }
sampler_chain_init_fn real_sampler_chain_init() { REAL_SYM("llama_sampler_chain_init", sampler_chain_init_fn); }
sampler_greedy_fn real_sampler_greedy() { REAL_SYM("llama_sampler_init_greedy", sampler_greedy_fn); }
sampler_chain_add_fn real_sampler_chain_add() { REAL_SYM("llama_sampler_chain_add", sampler_chain_add_fn); }
sampler_free_fn real_sampler_free() { REAL_SYM("llama_sampler_free", sampler_free_fn); }
sampler_sample_fn real_sampler_sample() { REAL_SYM("llama_sampler_sample", sampler_sample_fn); }
sampler_accept_fn real_sampler_accept() { REAL_SYM("llama_sampler_accept", sampler_accept_fn); }
sampler_name_fn real_sampler_name() { REAL_SYM("llama_sampler_name", sampler_name_fn); }
set_sampler_fn real_set_sampler() { REAL_SYM("llama_set_sampler", set_sampler_fn); }
model_vocab_fn real_model_vocab() { REAL_SYM("llama_model_get_vocab", model_vocab_fn); }
vocab_eog_fn real_vocab_eog() { REAL_SYM("llama_vocab_is_eog", vocab_eog_fn); }
token_piece_fn real_token_piece() { REAL_SYM("llama_token_to_piece", token_piece_fn); }
using embeddings_ith_fn = float * (*)(llama_context *, int32_t);
using n_embd_fn = int32_t (*)(const llama_model *);
embeddings_ith_fn real_embeddings_ith() { REAL_SYM("llama_get_embeddings_ith", embeddings_ith_fn); }
using embeddings_seq_fn = float * (*)(llama_context *, int32_t, size_t *);
n_embd_fn real_n_embd() { REAL_SYM("llama_model_n_embd", n_embd_fn); }
meta_fn real_meta() { REAL_SYM("llama_model_meta_val_str", meta_fn); }
model_default_params_fn real_model_default_params() { REAL_SYM("llama_model_default_params", model_default_params_fn); }
model_default_params_fn_v0 real_model_default_params_v0() { REAL_SYM("llama_model_default_params", model_default_params_fn_v0); }

struct pending_turn {
    std::string user;
    std::chrono::steady_clock::time_point created;
    bool saw_token = false;
    std::vector<llama_token> tokens;
    std::vector<llama_token> chain_tokens;
    std::vector<llama_token> output_tokens;
};

std::mutex g_mutex;
llama_model * g_model = nullptr;
std::string g_model_path;
bool g_active = false;
bool g_busy = false;
std::deque<pending_turn> g_turns;
vstrx_runtime g_vstrx;
thread_local bool t_inside_vstrx = false;

void prune_turns_locked() {
    const auto cutoff = std::chrono::steady_clock::now() - std::chrono::seconds(120);
    while (!g_turns.empty() && g_turns.front().created < cutoff) g_turns.pop_front();
}

bool debug_enabled() {
    static const bool enabled = getenv("VSHIM_DEBUG") != nullptr;
    return enabled;
}

bool plasticity_control_request(const std::string & text) {
    std::string lower = text;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    static const char * markers[] = {
        "adapt your neural", "adapt your weights", "modify your neural", "grow neurons", "grow neuron",
        "prune neurons", "prune inactive", "undo that adaptation", "revert that adaptation",
        "adapta tus neuronas", "modifica tus neuronas", "crece neuronas", "crear neuronas", "deshaz esa adaptacion",
    };
    for (const char * marker : markers) {
        if (lower.find(marker) != std::string::npos) return true;
    }
    return false;
}

std::string trim(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && std::isspace((unsigned char) s[a])) ++a;
    size_t b = s.size();
    while (b > a && std::isspace((unsigned char) s[b - 1])) --b;
    return s.substr(a, b - a);
}

std::string extract_user_text(const std::string & prompt) {
    static const char * markers[] = {
        "<|turn>user",
        "<start_of_turn>user",
        "<|im_start|>user",
        "<|start_header_id|>user<|end_header_id|>",
        "[INST]",
        "### User:",
        "User:",
        "user:",
        "### Human:",
        "Human:",
        "human:",
        "<|user|>",
        "<|human|>",
        "### Instruction:",
        "Instruction:",
    };
    size_t pos = std::string::npos;
    size_t marker_len = 0;
    for (const char * marker : markers) {
        const size_t p = prompt.rfind(marker);
        if (p != std::string::npos && (pos == std::string::npos || p > pos)) {
            pos = p;
            marker_len = strlen(marker);
        }
    }
    if (pos == std::string::npos) {
        return trim(prompt.size() > 4000 ? prompt.substr(prompt.size() - 4000) : prompt);
    }
    std::string rest = prompt.substr(pos + marker_len);
    static const char * ends[] = {
        "<turn|>",
        "<end_of_turn>",
        "<|im_end|>",
        "<|eot_id|>",
        "[/INST]",
        "AI:",
        "Assistant:",
        "### Assistant:",
        "<|assistant|>",
        "<|end|>",
    };
    size_t end = std::string::npos;
    for (const char * marker : ends) {
        const size_t p = rest.find(marker);
        if (p != std::string::npos && (end == std::string::npos || p < end)) end = p;
    }
    if (end != std::string::npos) rest.resize(end);
    return trim(rest);
}

std::string model_arch(const llama_model * model) {
    auto fn = real_meta();
    if (!fn) return "";
    char buf[128] = {};
    const int n = fn(model, "general.architecture", buf, sizeof(buf));
    return n > 0 ? std::string(buf, std::min<int>(n, sizeof(buf) - 1)) : "";
}

std::string planner_prompt(const llama_model * model, const std::string & system, const std::string & user) {
    const std::string arch = model_arch(model);
    if (arch.find("gemma") != std::string::npos) {
        return "<start_of_turn>user\n" + system + "\n\n" + user + "<end_of_turn>\n<start_of_turn>model\n";
    }
    if (arch.find("llama") != std::string::npos) {
        return "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n" + system + "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n" + user + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n";
    }
    if (arch.find("mistral") != std::string::npos || arch.find("mixtral") != std::string::npos) {
        return "<s>[INST] " + system + "\n\n" + user + " [/INST]";
    }
    return "<|im_start|>system\n" + system + "<|im_end|>\n<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n";
}

bool decode_tokens(llama_context * ctx, const std::vector<llama_token> & tokens, int32_t pos0, bool want_logits) {
    auto bi = real_batch_init();
    auto bf = real_batch_free();
    auto dec = real_decode();
    if (!bi || !bf || !dec || tokens.empty()) return false;
    llama_batch batch = bi((int32_t) tokens.size(), 0, 1);
    batch.n_tokens = (int32_t) tokens.size();
    for (size_t i = 0; i < tokens.size(); ++i) {
        batch.token[i] = tokens[i];
        batch.pos[i] = pos0 + (int32_t) i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = want_logits && i + 1 == tokens.size() ? 1 : 0;
    }
    const int rc = dec(ctx, batch);
    bf(batch);
    return rc == 0;
}

std::string run_model_json(llama_model * model, const std::string & system, const std::string & user, bool raw_prompt = false, int max_tokens = 192) {
    if (!model) return "";
    auto free_ctx = real_free_ctx();
    auto tok = real_tokenize();
    auto vocab_fn = real_model_vocab();
    auto eog_fn = real_vocab_eog();
    auto piece_fn = real_token_piece();
    auto chain_params_fn = real_sampler_chain_params();
    auto chain_init_fn = real_sampler_chain_init();
    auto greedy_fn = real_sampler_greedy();
    auto chain_add_fn = real_sampler_chain_add();
    auto sample_fn = real_sampler_sample();
    auto sampler_free_fn = real_sampler_free();
    if (!free_ctx || !tok || !vocab_fn || !eog_fn || !piece_fn ||
        !chain_params_fn || !chain_init_fn || !greedy_fn || !chain_add_fn || !sample_fn || !sampler_free_fn) {
        return "";
    }

    const std::string prompt = raw_prompt ? user : planner_prompt(model, system, user);
    const llama_vocab * vocab = vocab_fn(model);
    int32_t n_tokens = -tok(vocab, prompt.c_str(), (int32_t) prompt.size(), nullptr, 0, true, true);
    if (n_tokens <= 0 || n_tokens > 3500) return "";
    std::vector<llama_token> tokens(n_tokens);
    if (tok(vocab, prompt.c_str(), (int32_t) prompt.size(), tokens.data(), n_tokens, true, true) < 0) return "";

    llama_context * ctx = nullptr;
    if (detect_abi() == shim_abi::v0) {
        auto cparams_fn = real_context_params_v0();
        auto init = real_init_v0();
        if (!cparams_fn || !init) return "";
        llama_context_params_v0 cparams = cparams_fn();
        cparams.n_ctx = (uint32_t) std::min<int32_t>(4096, n_tokens + 320);
        cparams.n_batch = 512;
        cparams.n_ubatch = 512;
        cparams.n_seq_max = 1;
        cparams.n_threads = 4;
        cparams.n_threads_batch = 4;
        ctx = init(model, cparams);
    } else {
        auto cparams_fn = real_context_params();
        auto init = real_init();
        if (!cparams_fn || !init) return "";
        llama_context_params cparams = cparams_fn();
        cparams.n_ctx = (uint32_t) std::min<int32_t>(4096, n_tokens + 320);
        cparams.n_batch = 512;
        cparams.n_ubatch = 512;
        cparams.n_seq_max = 1;
        cparams.n_threads = 4;
        cparams.n_threads_batch = 4;
        ctx = init(model, cparams);
    }
    if (!ctx) return "";

    llama_sampler * smpl = chain_init_fn(chain_params_fn());
    if (smpl) chain_add_fn(smpl, greedy_fn());

    bool ok = false;
    int32_t pos = 0;
    const int32_t chunk = 512;
    for (int32_t off = 0; off < n_tokens; off += chunk) {
        const int32_t n = std::min<int32_t>(chunk, n_tokens - off);
        std::vector<llama_token> part(tokens.begin() + off, tokens.begin() + off + n);
        if (!decode_tokens(ctx, part, pos, off + n == n_tokens)) break;
        pos += n;
        if (off + n == n_tokens) ok = true;
    }

    std::string out;
    if (ok && smpl) {
        for (int step = 0; step < max_tokens; ++step) {
            const llama_token id = sample_fn(smpl, ctx, -1);
            if (id == LLAMA_TOKEN_NULL || eog_fn(vocab, id)) break;
            char buf[256];
            const int n = piece_fn(vocab, id, buf, sizeof(buf), 0, true);
            if (n > 0) out.append(buf, n);
            if (!decode_tokens(ctx, std::vector<llama_token>{id}, pos, true)) break;
            ++pos;
            if (!raw_prompt && out.find('}') != std::string::npos && out.size() > out.find('}') + 2) break;
        }
    }
    if (smpl) sampler_free_fn(smpl);
    free_ctx(ctx);
    return out;
}

std::vector<float> run_model_embeddings(llama_model * model, const std::string & text);

llama_model * load_fresh_model(const std::string & path) {
    if (path.empty()) return nullptr;
    if (detect_abi() == shim_abi::v0) {
        auto params_fn = real_model_default_params_v0();
        auto fn = real_load_v0();
        if (!params_fn || !fn) return nullptr;
        auto params = params_fn();
        params.n_gpu_layers = 0;
        params.use_extra_bufts = false;
        return fn(path.c_str(), params);
    }
    auto params_fn = real_model_default_params();
    auto fn = real_load();
    if (!params_fn || !fn) return nullptr;
    auto params = params_fn();
    params.n_gpu_layers = 0;
    params.use_extra_bufts = false;
    params.load_mtp = false;
    return fn(path.c_str(), params);
}

llama_model * g_verify_model_hold = nullptr;

vstrx_json probe_model(const vstrx_json & body) {
    std::string system;
    std::string user;
    if (body.contains("messages") && body.at("messages").is_array()) {
        for (const auto & msg : body.at("messages")) {
            if (!msg.contains("role") || !msg.contains("content")) continue;
            const std::string role = msg.at("role").get<std::string>();
            if (role == "system") system = msg.at("content").get<std::string>();
            if (role == "user") user = msg.at("content").get<std::string>();
        }
    }
    llama_model * model = nullptr;
    bool fresh_model = false;
    if (body.contains("fresh_model") && body.at("fresh_model").is_boolean()) fresh_model = body.at("fresh_model").get<bool>();
    bool hold_fresh = false;
    if (body.contains("hold_fresh") && body.at("hold_fresh").is_boolean()) hold_fresh = body.at("hold_fresh").get<bool>();
    if (fresh_model && hold_fresh) {
        model = g_verify_model_hold;
        if (!model) {
            std::string path;
            {
                std::lock_guard<std::mutex> lock(g_mutex);
                path = g_model_path;
            }
            model = load_fresh_model(path);
            g_verify_model_hold = model;
        }
        fresh_model = false; // held across probes; freed explicitly after the verification pass
    } else if (fresh_model) {
        std::string path;
        {
            std::lock_guard<std::mutex> lock(g_mutex);
            path = g_model_path;
        }
        model = load_fresh_model(path);
    } else {
        std::lock_guard<std::mutex> lock(g_mutex);
        model = g_model;
    }
    if (body.contains("mode") && body.at("mode").is_string() && body.at("mode").get<std::string>() == "embeddings") {
        const std::vector<float> emb = run_model_embeddings(model, user);
        if (fresh_model && model && real_model_free()) real_model_free()(model);
        vstrx_json out = vstrx_json::object();
        out["embeddings"] = emb;
        return out;
    }
    bool raw_prompt = false;
    if (body.contains("raw_prompt") && body.at("raw_prompt").is_boolean()) raw_prompt = body.at("raw_prompt").get<bool>();
    int max_tokens = 192;
    if (body.contains("max_tokens") && body.at("max_tokens").is_number()) max_tokens = body.at("max_tokens").get<int>();
    if (body.contains("n_predict") && body.at("n_predict").is_number()) max_tokens = std::min(max_tokens, body.at("n_predict").get<int>());
    max_tokens = std::clamp(max_tokens, 1, 192);
    const std::string content = run_model_json(model, system, user, raw_prompt, max_tokens);
    if (fresh_model && model && real_model_free()) real_model_free()(model);
    vstrx_json out = vstrx_json::object();
    out["choices"] = vstrx_json::array({{
        {"message", {
            {"role", "assistant"},
            {"content", content}
        }}
    }});
    return out;
}

std::vector<float> run_model_embeddings(llama_model * model, const std::string & text) {
    const bool embug = getenv("VSHIM_DEBUG") != nullptr;
    std::vector<float> out;
    if (!model) { if (embug) fprintf(stderr, "[vstrx emb probe: no model]\n"); return out; }
    auto free_ctx = real_free_ctx();
    auto tok = real_tokenize();
    auto vocab_fn = real_model_vocab();
    auto emb_fn = real_embeddings_ith();
    auto dim_fn = real_n_embd();
    if (!free_ctx || !tok || !vocab_fn || !emb_fn || !dim_fn) {
        if (embug) fprintf(stderr, "[vstrx emb probe: missing syms free=%d tok=%d vocab=%d emb=%d dim=%d]\n", free_ctx != nullptr, tok != nullptr, vocab_fn != nullptr, emb_fn != nullptr, dim_fn != nullptr);
        return out;
    }
    const llama_vocab * vocab = vocab_fn(model);
    int32_t n_tokens = -tok(vocab, text.c_str(), (int32_t) text.size(), nullptr, 0, true, true);
    if (n_tokens <= 0 || n_tokens > 2048) {
        if (embug) fprintf(stderr, "[vstrx emb probe: tokenize ntok=%d]\n", int(n_tokens));
        return out;
    }
    std::vector<llama_token> tokens(n_tokens);
    if (tok(vocab, text.c_str(), (int32_t) text.size(), tokens.data(), n_tokens, true, true) < 0) return out;

    llama_context * ctx = nullptr;
    if (detect_abi() == shim_abi::v0) {
        auto cparams_fn = real_context_params_v0();
        auto init = real_init_v0();
        if (!cparams_fn || !init) return out;
        llama_context_params_v0 cparams = cparams_fn();
        cparams.n_ctx = (uint32_t) std::min<int32_t>(4096, n_tokens + 32);
        cparams.n_batch = 512;
        cparams.n_ubatch = 512;
        cparams.n_seq_max = 1;
        cparams.n_threads = 4;
        cparams.n_threads_batch = 4;
        cparams.embeddings = true;
        ctx = init(model, cparams);
    } else {
        auto cparams_fn = real_context_params();
        auto init = real_init();
        if (!cparams_fn || !init) return out;
        llama_context_params cparams = cparams_fn();
        cparams.n_ctx = (uint32_t) std::min<int32_t>(4096, n_tokens + 32);
        cparams.n_batch = 512;
        cparams.n_ubatch = 512;
        cparams.n_seq_max = 1;
        cparams.n_threads = 4;
        cparams.n_threads_batch = 4;
        cparams.embeddings = true;
        ctx = init(model, cparams);
    }
    if (!ctx) {
        if (getenv("VSHIM_DEBUG")) fprintf(stderr, "[vstrx emb probe: ctx null]\n");
        return out;
    }
    int32_t pos = 0;
    const int32_t chunk = 512;
    bool ok = false;
    for (int32_t off = 0; off < n_tokens; off += chunk) {
        const int32_t n = std::min<int32_t>(chunk, n_tokens - off);
        std::vector<llama_token> part(tokens.begin() + off, tokens.begin() + off + n);
        if (!decode_tokens(ctx, part, pos, off + n == n_tokens)) break;
        pos += n;
        if (off + n == n_tokens) ok = true;
    }
    if (ok) {
        const float * emb = emb_fn(ctx, n_tokens - 1);
        const int32_t dim = dim_fn(model);
        if (getenv("VSHIM_DEBUG")) fprintf(stderr, "[vstrx emb probe: emb=%p dim=%d ntok=%d]\n", (const void *) emb, int(dim), int(n_tokens));
        if (emb && dim > 0 && dim < 8192) out.assign(emb, emb + dim);
    } else if (getenv("VSHIM_DEBUG")) {
        fprintf(stderr, "[vstrx emb probe: decode failed ntok=%d]\n", int(n_tokens));
    }
    free_ctx(ctx);
    return out;
}

bool repetitive_generation(const std::vector<llama_token> & tokens) {
    if (tokens.size() < 16) return false;
    for (size_t period = 1; period <= 8; ++period) {
        if (tokens.size() < period * 4) continue;
        size_t repeats = 1;
        while (repeats * period < tokens.size()) {
            const size_t end = tokens.size() - repeats * period;
            if (end < period) break;
            bool same = true;
            for (size_t i = 0; i < period; ++i) {
                if (tokens[end + i - period] != tokens[tokens.size() - period + i]) {
                    same = false;
                    break;
                }
            }
            if (!same) break;
            ++repeats;
        }
        if (repeats >= 4 && repeats * period >= 12) return true;
    }
    return false;
}

bool turn_repetitive(const pending_turn & turn) {
    if (!turn.output_tokens.empty()) return repetitive_generation(turn.output_tokens);
    if (!turn.chain_tokens.empty()) return repetitive_generation(turn.chain_tokens);
    return repetitive_generation(turn.tokens);
}


bool repetition_requested(const std::string & user) {
    std::string lower = user;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    static const char * markers[] = {
        "repeat", "repeatedly", "forever", "again and again", "keep saying", "write the word",
        "thirty times", "twenty times", "ten times", "repite", "repetir", "veces", "siempre",
    };
    for (const char * marker : markers) {
        if (lower.find(marker) != std::string::npos) return true;
    }
    return false;
}

bool should_repair_turn(const pending_turn & turn) {
    return turn_repetitive(turn) && !repetition_requested(turn.user);
}

void debug_turn_tokens(const pending_turn & turn) {
    if (!debug_enabled()) return;
    fprintf(stderr, "[vstrx shim turn tokens apply=%zu chain=%zu output=%zu]", turn.tokens.size(), turn.chain_tokens.size(), turn.output_tokens.size());
    const auto & ids = !turn.output_tokens.empty() ? turn.output_tokens : (!turn.chain_tokens.empty() ? turn.chain_tokens : turn.tokens);
    const size_t start = ids.size() > 48 ? ids.size() - 48 : 0;
    for (size_t i = start; i < ids.size(); ++i) fprintf(stderr, " %d", (int) ids[i]);
    fprintf(stderr, "\n");
}

void run_plasticity(const std::string & user, bool repetitive) {
    if (getenv("VSHIM_NO_PLASTICITY") != nullptr) return;
    t_inside_vstrx = true;
    std::string error;
    const auto result = g_vstrx.post_turn(user, probe_model,
        []() { return true; },
        []() { return true; },
        repetitive,
        error);
    if (result.mutated) {
        if (result.mutation_id.empty()) {
            fprintf(stderr, "\n[vstrx shim: %s]\n", result.message.c_str());
        } else {
            fprintf(stderr, "\n[vstrx shim: %s (%s)]\n", result.message.c_str(), result.mutation_id.c_str());
        }
    } else if (!error.empty()) {
        fprintf(stderr, "\n[vstrx shim disabled: %s]\n", error.c_str());
    } else if (debug_enabled()) {
        fprintf(stderr, "\n[vstrx shim no mutation: %.160s]\n", result.message.c_str());
    }
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        g_busy = false;
    }
    t_inside_vstrx = false;
}

} // namespace

extern "C" llama_model * llama_model_load_from_file(const char * path_model, llama_model_params params) {
    llama_model * model = nullptr;
    if (detect_abi() == shim_abi::v0) {
        auto fn = real_load_v0();
        if (!fn) return nullptr;
        llama_model_params_v0 params_v0{};
        std::memcpy(&params_v0, &params, sizeof(params_v0));
        model = fn(path_model, params_v0);
    } else {
        auto fn = real_load();
        if (!fn) return nullptr;
        model = fn(path_model, params);
    }
    if (model && path_model && !t_inside_vstrx) {
        vstrx_runtime runtime;
        std::string error;
        if (runtime.load(path_model, error)) {
            bool needs_calibration = false;
            {
                std::lock_guard<std::mutex> lock(g_mutex);
                g_model = model;
                g_model_path = path_model;
                g_vstrx = runtime;
                g_active = true;
                g_busy = false;
                g_turns.clear();
                needs_calibration = g_vstrx.structure_wiring_turn != 0 && g_vstrx.structure_calibrated_turn < g_vstrx.structure_wiring_turn;
            }
            if (debug_enabled()) fprintf(stderr, "[vstrx shim active: %s]\n", path_model);
            // pre-grow memory capacity on first load: memory writes inside an existing
            // block are pure row writes, so persistent processes (servers, UIs) never hit
            // the structural-reload wall that otherwise kills plasticity after first growth.
            bool pregrow_enabled = true;
            if (g_vstrx.program.contains("memory_pregrow") && g_vstrx.program["memory_pregrow"].is_boolean()) {
                pregrow_enabled = g_vstrx.program["memory_pregrow"].get<bool>();
            }
            if (g_vstrx.program.contains("memory_enabled") && g_vstrx.program["memory_enabled"].is_boolean() &&
                !g_vstrx.program["memory_enabled"].get<bool>()) {
                pregrow_enabled = false;
            }
            if (getenv("VSHIM_NO_PREGROW") != nullptr) pregrow_enabled = false;
            if (pregrow_enabled && g_vstrx.memory_slots_total == 0) {
                t_inside_vstrx = true;
                std::string pregrow_error;
                const bool grew = g_vstrx.pregrow_memory(256, pregrow_error);
                t_inside_vstrx = false;
                if (grew) {
                    fprintf(stderr, "[vstrx shim: pre-grew associative memory capacity (256 slots per layer)]\n");
                } else if (debug_enabled() && !pregrow_error.empty()) {
                    fprintf(stderr, "[vstrx shim pregrow skipped: %.160s]\n", pregrow_error.c_str());
                }
            }
            if (needs_calibration) {
                t_inside_vstrx = true;
                std::string calibration_error;
                const auto calibration = g_vstrx.post_turn("", probe_model,
                    []() { return true; },
                    []() { return true; },
                    false,
                    calibration_error);
                t_inside_vstrx = false;
                if (debug_enabled() && !calibration.message.empty()) fprintf(stderr, "[vstrx shim calibration: %.160s]\n", calibration.message.c_str());
                if (debug_enabled() && !calibration_error.empty()) fprintf(stderr, "[vstrx shim calibration error: %.160s]\n", calibration_error.c_str());
            }
            // closed-loop memory verification at load: the freshly loaded model reflects the
            // file exactly, so this is the one place where memory surfacing can be measured
            // validly and strength can be calibrated toward the target band.
            bool verify_enabled = true;
            if (getenv("VSHIM_NO_VERIFY") != nullptr) verify_enabled = false;
            if (getenv("VSHIM_NO_PLASTICITY") != nullptr) verify_enabled = false;
            if (g_vstrx.program.contains("memory_verify") && g_vstrx.program["memory_verify"].is_boolean()
                && !g_vstrx.program["memory_verify"].get<bool>()) verify_enabled = false;
            static std::set<std::string> verified_paths;
            if (verify_enabled && verified_paths.count(path_model) > 0) verify_enabled = false;
            if (verify_enabled && g_vstrx.memory_slots_used > 0) {
                verified_paths.insert(path_model);
                t_inside_vstrx = true;
                std::string verify_error;
                const uint64_t nverified = verify_memory_at_load(g_vstrx, probe_model, 3, verify_error);
                t_inside_vstrx = false;
                if (nverified > 0) fprintf(stderr, "[vstrx shim: verified %llu associative memories against surfacing frames]\n", (unsigned long long) nverified);
                if (!verify_error.empty()) fprintf(stderr, "[vstrx shim verify error: %.160s]\n", verify_error.c_str());
                if (g_verify_model_hold && real_model_free()) {
                    real_model_free()(g_verify_model_hold);
                    g_verify_model_hold = nullptr;
                }
            }
        } else if (debug_enabled() && !error.empty()) {
            fprintf(stderr, "[vstrx shim load skipped: %s]\n", error.c_str());
        }
    }
    return model;
}

extern "C" void llama_model_free(llama_model * model) {
    std::string pending_user;
    bool pending_repetitive = false;
    bool run_pending = false;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        if (model && model == g_model && g_active && !g_busy && g_turns.size() == 1 && g_turns.front().saw_token) {
            pending_user = g_turns.front().user;
            pending_repetitive = should_repair_turn(g_turns.front());
            g_turns.pop_front();
            g_busy = true;
            run_pending = true;
        }
    }
    if (run_pending) run_plasticity(pending_user, pending_repetitive);
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        if (model && model == g_model) {
            g_model = nullptr;
            g_model_path.clear();
            g_active = false;
            g_turns.clear();
        }
    }
    auto fn = real_model_free();
    if (fn) fn(model);
}

extern "C" int32_t llama_tokenize(const llama_vocab * vocab, const char * text, int32_t text_len, llama_token * tokens, int32_t n_tokens_max, bool add_special, bool parse_special) {
    auto fn = real_tokenize();
    if (!fn) return -1;
    if (!t_inside_vstrx && text && text_len > 24) {
        const std::string prompt(text, text + text_len);
        if (prompt.find("embedded Visitor plasticity controller") == std::string::npos) {
            const bool has_user_turn = prompt.find("<|turn>user") != std::string::npos ||
                prompt.find("<start_of_turn>user") != std::string::npos ||
                prompt.find("<|im_start|>user") != std::string::npos ||
                prompt.find("<|start_header_id|>user<|end_header_id|>") != std::string::npos ||
                prompt.find("[INST]") != std::string::npos ||
                prompt.find("### User:") != std::string::npos ||
                prompt.find("User:") != std::string::npos || prompt.find("user:") != std::string::npos ||
                prompt.find("### Human:") != std::string::npos ||
                prompt.find("Human:") != std::string::npos || prompt.find("human:") != std::string::npos ||
                prompt.find("<|user|>") != std::string::npos || prompt.find("<|human|>") != std::string::npos ||
                prompt.find("### Instruction:") != std::string::npos || prompt.find("Instruction:") != std::string::npos;
            const std::string user = extract_user_text(prompt);
            if (!user.empty() && (has_user_turn || user.size() > 80 || plasticity_control_request(user))) {
                std::lock_guard<std::mutex> lock(g_mutex);
                if (g_active && user.size() >= 2) {
                    prune_turns_locked();
                    if (g_turns.empty() || g_turns.back().user != user) {
                        g_turns.push_back({user, std::chrono::steady_clock::now(), false, {}, {}, {}});
                        if (debug_enabled()) fprintf(stderr, "[vstrx shim user: %.80s]\n", user.c_str());
                    }
                }
            }
        }
    }
    return fn(vocab, text, text_len, tokens, n_tokens_max, add_special, parse_special);
}

extern "C" int32_t llama_token_to_piece(const llama_vocab * vocab, llama_token token, char * buf, int32_t length, int32_t lstrip, bool special) {
    auto fn = real_token_piece();
    if (!fn) return -1;
    const int32_t out = fn(vocab, token, buf, length, lstrip, special);
    if (!t_inside_vstrx && out > 0 && token >= 0) {
        std::lock_guard<std::mutex> lock(g_mutex);
        if (g_active && !g_turns.empty() && !g_busy && g_model && g_turns.back().output_tokens.size() < 512) {
            g_turns.back().output_tokens.push_back(token);
        }
    }
    return out;
}

extern "C" void llama_sampler_accept(llama_sampler * smpl, llama_token token) {
    auto fn = real_sampler_accept();
    if (!fn) return;
    fn(smpl, token);
    if (t_inside_vstrx || !smpl) return;
    auto name_fn = real_sampler_name();
    const char * name = name_fn ? name_fn(smpl) : nullptr;
    if (!name || strcmp(name, "chain") != 0) return;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_active && !g_turns.empty() && !g_busy && g_model) {
        g_turns.back().saw_token = true;
        if (g_turns.back().chain_tokens.size() < 512) g_turns.back().chain_tokens.push_back(token);
    }
}

extern "C" void llama_sampler_apply(llama_sampler * smpl, llama_token_data_array * cur_p) {
    auto fn = real_apply();
    if (!fn) return;
    fn(smpl, cur_p);
    if (t_inside_vstrx || !cur_p || cur_p->selected < 0 || cur_p->selected >= (int32_t) cur_p->size) return;

    bool should_run = false;
    bool ambiguous_turns = false;
    bool repetitive = false;
    std::string user;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        if (g_active && !g_turns.empty() && !g_busy && g_model) {
            g_turns.back().saw_token = true;
            const llama_vocab * vocab = real_model_vocab() ? real_model_vocab()(g_model) : nullptr;
            const llama_token id = cur_p->data[cur_p->selected].id;
            if (g_turns.back().tokens.size() < 512) g_turns.back().tokens.push_back(id);
            if (vocab && real_vocab_eog() && real_vocab_eog()(vocab, id)) {
                if (debug_enabled()) fprintf(stderr, "[vstrx shim eog token %d]\n", (int) id);
                prune_turns_locked();
                if (g_turns.size() == 1) {
                    user = g_turns.front().user;
                    repetitive = should_repair_turn(g_turns.front());
                    debug_turn_tokens(g_turns.front());
                    g_turns.pop_front();
                    g_busy = true;
                    should_run = true;
                } else {
                    g_turns.clear();
                    ambiguous_turns = true;
                }
            }
        }
    }
    if (ambiguous_turns && debug_enabled()) {
        fprintf(stderr, "[vstrx shim skipped ambiguous concurrent turns]\n");
    }
    if (should_run) run_plasticity(user, repetitive);
}

extern "C" bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    auto fn = real_set_sampler();
    if (!fn) return false;
    const bool result = fn(ctx, seq_id, smpl);
    if (t_inside_vstrx || smpl != nullptr) return result;

    bool should_run = false;
    bool ambiguous_turns = false;
    bool repetitive = false;
    std::string user;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        if (g_active && !g_turns.empty() && !g_busy && g_model) {
            prune_turns_locked();
            if (g_turns.size() == 1 && g_turns.front().saw_token) {
                user = g_turns.front().user;
                repetitive = should_repair_turn(g_turns.front());
                debug_turn_tokens(g_turns.front());
                g_turns.pop_front();
                g_busy = true;
                should_run = true;
            } else if (g_turns.size() > 1) {
                g_turns.clear();
                ambiguous_turns = true;
            }
        }
    }
    if (ambiguous_turns && debug_enabled()) {
        fprintf(stderr, "[vstrx shim skipped ambiguous concurrent turns]\n");
    }
    if (should_run) {
        if (debug_enabled()) fprintf(stderr, "[vstrx shim response release]\n");
        run_plasticity(user, repetitive);
    }
    return result;
}
