#pragma once
// Cleanroom multi-GPU peer tier for hy4flash_gguf (--hy4-peer-device N).
// Holds complete MoE layers + optional Tensor-Parallel dense weights (LM head, attn_gate, attn_output)
// permanently in a peer GPU VRAM and executes both single-token decode (CUDA-graph-safe lock-free
// mapped portable mailboxes + whole-token peer CUDA graphs) and batched prefill (resident INT8 TC
// MMQ + peer DenseGemm overlapped with primary GPU).

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::hy4_flash {

struct MatCtx;

/// Lock-free mapped portable mailbox visible to both GPU 0 and the peer GPU / worker thread.
struct alignas(64) PeerDecodeMailbox {
    volatile uint32_t request = 0;
    volatile uint32_t ready = 0;
    volatile uint32_t error = 0;
    uint32_t pad = 0;
    int32_t ids[32] = {};
    float rw[32] = {};
};

/// Lightweight 64-byte lock-free mailbox for dense TP (LM head / attn_gate / attn_output).
struct alignas(64) PeerSignalMailbox {
    volatile uint32_t request = 0;
    volatile uint32_t ready = 0;
    volatile uint32_t error = 0;
    uint32_t pad = 0;
};

/// Per-layer descriptor passed into LatentMoeWeights when a MoE block resides on the peer GPU.
struct PeerLayerHandle {
    PeerDecodeMailbox* mailbox_dev0 = nullptr;  ///< mapped portable mailbox (GPU 0 device ptr)
    float* host_in_dev0 = nullptr;              ///< mapped portable [expert_dim] (GPU 0 writes)
    float* host_out_dev0 = nullptr;             ///< mapped portable [expert_dim] (GPU 0 reads)
    int block = -1;
    void* ctx = nullptr;
    /// Asynchronous prefill kick: D2H routed_in/ids/rw from stream0, launch MMQ on peer GPU, return immediately.
    bool (*prefill_begin)(void* ctx, int block, const float* routed_in_d0, const int32_t* ids_d0,
                          const float* rw_d0, int n_tok, void* stream0) = nullptr;
    /// Synchronize peer prefill result and H2D latent back into latent_d0 on stream0.
    bool (*prefill_end)(void* ctx, float* latent_d0, int n_tok, void* stream0) = nullptr;
};

struct PeerLayerSpec {
    int block = -1;
    int gate_type = 0, up_type = 0, down_type = 0;
    uint64_t gate_off = 0, up_off = 0, down_off = 0;
    std::size_t gate_per = 0, up_per = 0, down_per = 0;
};

struct PeerDenseBlockSpec {
    int block = -1;
    int attn_width = 0;
    int gate_type = 0;
    uint64_t gate_off = 0;
    std::size_t gate_bytes = 0;
    int wo_type = 0;
    uint64_t wo_off = 0;
    std::size_t wo_bytes = 0;
};

struct PeerLmHeadSpec {
    int n_embd = 0;
    int vocab = 0;
    int type = 0;
    uint64_t off = 0;
    std::size_t bytes = 0;
};

struct PeerShexpSpec {
    int block = -1;
    int gate_type = 0, up_type = 0, down_type = 0;
    uint64_t gate_off = 0, up_off = 0, down_off = 0;
    std::size_t gate_bytes = 0, up_bytes = 0, down_bytes = 0;
};

struct PeerShexpHandle {
    int block = -1;
    void* ctx = nullptr;
    void (*kick)(void* ctx, int block, const void* cur_q8_d0, void* stream0) = nullptr;
    void (*receive_post_rms)(void* ctx, int block, float* out_d0, const float* post_norm_d0,
                             const float* residual_d0, const float* hc_post_d0, float* hc_out_d0,
                             float rms_eps, void* stream0) = nullptr;
    void (*receive_add_rms)(void* ctx, int block, float* out_d0, float* shexp_copy_d0,
                            const float* post_norm_d0, float rms_eps, void* stream0) = nullptr;
};

/// Thread-safe virtual-offset reader (supports multi-shard GGUF transparently).
using PeerReadFn = std::function<bool(uint64_t offset, void* dst, std::size_t bytes)>;

class PeerExpertTier {
public:
    PeerExpertTier();
    ~PeerExpertTier();
    PeerExpertTier(const PeerExpertTier&) = delete;
    PeerExpertTier& operator=(const PeerExpertTier&) = delete;

    /// Upload optional dense TP weights (LM head + attn_gate/attn_output) and as many full MoE layers
    /// as fit into the peer GPU VRAM (heaviest MoE layers first).
    bool init(int peer_dev, int primary_dev, const PeerReadFn& reader,
              const std::vector<PeerLayerSpec>& candidates,
              const PeerLmHeadSpec* lm_spec,
              const std::vector<PeerDenseBlockSpec>* attn_specs,
              int n_blocks, int n_embd, int n_expert, int top_k, int expert_dim, int expert_ff,
              float swiglu_clamp, std::string& err,
              const std::vector<PeerShexpSpec>* shexp_specs = nullptr);

    bool active() const noexcept;
    bool has_block(int block) const noexcept;
    bool has_lm_head_tp() const noexcept;
    bool has_attn_tp() const noexcept;
    int layer_count() const noexcept;
    std::size_t vram_bytes() const noexcept;
    const PeerLayerHandle* handle(int block) const noexcept;
    bool has_shexp(int block) const noexcept;
    bool has_shexp_tp() const noexcept;
    const PeerShexpHandle* shexp_handle(int block) const noexcept;

    /// 2-GPU 50/50 split BF16 LM head: single-token CUDA-graph-capturable decode.
    void lm_head_decode(const float* reduced_d0, float* logits_d0, void* stream0) const;
    /// 2-GPU 50/50 split BF16 LM head: synchronous prefill / multi-row path.
    bool lm_head_prefill(const float* reduced_d0, float* logits_d0, int logits_rows, void* stream0) const;

    /// Wave 8C-2: Shadow attn_gate + 50/50 split attn_output (decode & prefill).
    void attn_gate_decode_kick(int block, const void* cur_q8_d0, void* stream0) const;
    void attn_wo_decode_fused(int block, const float* kqv_d0, const float* pan_d0,
                              const float* residual_d0, const float* post_d0, float rms_eps,
                              float* attn_out_d0, void* q8_wo0_d0, float* next_d0, void* stream0) const;
    bool attn_gate_prefill_begin(int block, const float* reduced_d0, const void* cur_q8_d0,
                                 int n_tok, void* stream0) const;
    bool attn_wo_prefill(int block, float* kqv_d0, const float* pan_d0, int n_tok, float rms_eps,
                         float* attn_out_d0, void* o_sc_d0, MatCtx* mc, void* stream0) const;

    void report_stats() const;
    void shutdown();

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace strata::hy4_flash
