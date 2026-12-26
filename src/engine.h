// PoI v2 inference engine: device model + per-lane forward (text encoder eager, UNet in a CUDA graph).
// Fork-M leaf mode (EngineConfig::leafGraph): the same forward additionally hashes every VIR node output into the
// consensus leaf digests (leaves.h), so one batch yields x0 AND the leaves of each sample.
#pragma once
#include "poisd.h"
#include "gemm.h"
#include "kernels.h"
#include "leaves.h"
#include <memory>
#include <string>
#include <vector>
#include <map>

namespace meow {
struct Lin { int N = 0, K = 0, Np = 0, Kp = 0; int8_t* w = nullptr; i64 *wsum = nullptr, *m = nullptr, *s = nullptr, *b = nullptr; int4* cst = nullptr; bool conv3 = false; };   // cst[n] = {m, s, b, wsum} packed
struct Norm { i64 *g = nullptr, *beta = nullptr; int32_t *g32 = nullptr, *beta32 = nullptr; i64 den = 0; int C = 0; };   // g/beta are Q16 int32 values

/** Weights of one GPU, shared by all lanes on it. */
class DevModel {
public:
    void load(int device, const Poisd& model);
    const Lin& lin(const std::string& n) const;
    /** Row-concatenation of linears sharing K (N = ΣN_i), e.g. to_q|to_k|to_v, ff a|g; built once at load. */
    void mergeLins(const std::string& name, const std::vector<std::string>& parts, bool interleave = false);   // interleave: rows of the parts alternate (a0,g0,a1,g1,…)
    const Norm& norm(const std::string& n) const;
    bool hasLin(const std::string& n) const { return lins_.count(n) != 0; }
    int32_t *lutSigmoid32 = nullptr, *lutPhi32 = nullptr;
    i64 *lutSigmoid = nullptr, *lutPhi = nullptr, *lutExp = nullptr, *lutGauss = nullptr, *tePos = nullptr, *tokM = nullptr, *tokS = nullptr;
    int8_t* tokW = nullptr;
    i64 cSig = 0, cCin = 0;
    size_t bytes = 0;
    int device = 0;
private:
    std::map<std::string, Lin> lins_; std::map<std::string, Norm> norms_;
    std::vector<void*> allocs_;
    void* dalloc(size_t n);
};

struct Tensor { int32_t* d = nullptr; int B = 0, T = 0, C = 0; uint32_t* rowmax = nullptr; GnStat* gnst = nullptr; size_t n() const { return size_t(B) * T * C; } };   // gnst: producer-accumulated GroupNorm sum/min/max [B*32]   // rowmax: per-row max|x| when the producer provided it

struct Arena {
    uint8_t* base = nullptr; size_t cap = 0, off = 0, peak = 0;
    void* alloc(size_t n);
    size_t mark() const { return off; }
    void release(size_t m) { off = m; }
    void reset() { off = 0; }
};

struct QuantIn { int8_t* hi = nullptr; int8_t* lo = nullptr; int32_t* e = nullptr; int B = 0, T = 0, K = 0, Kp = 0, Mp = 0; int rows() const { return B * T; } };
struct HeadQ {    // head-quantised attention operand (k_quant_heads layout): [G, Tp, 64] hi/lo, per-(g,t) e, hs, ls, tsum
    int8_t *hi = nullptr, *lo = nullptr; int32_t* e = nullptr; i64 *hs = nullptr, *ls = nullptr, *tsum = nullptr; int B = 0, T = 0, Tp = 0, heads = 0;
};
struct AttnKV {   // quantised key/value operands of one attention call
    int8_t *khi = nullptr, *klo = nullptr, *vthi = nullptr, *vtlo = nullptr;
    int32_t *ek = nullptr, *ev = nullptr; i64 *ksum = nullptr, *vsum = nullptr;
    int Tk = 0, Tkp = 0;
};

struct EngineConfig { int batch = 4; bool fusedAttention = true; int customGemmMaxK = -1; /* gemm_hl for Kp <= this (0 = always cuBLASLt); -1 = by architecture, see the constructor */ bool fusedLoader = true; /* quantise A inside the GEMM (int32 + rowmax, implicit im2col) */ bool gnFuse = false; /* producer-side GroupNorm stats (measured slower: smem atomics in the epilogue) */ size_t arenaBytes = 0; size_t scoreBytes = 256u << 20; int gemmWorkspace = 32 << 20; bool graph = true;
    const VirGraph* leafGraph = nullptr;   /* Fork-M: hash every VIR node output into leaf digests (the graph gives node order, dims and leaf ranges) */ };

class Engine {
public:
    Engine(const DevModel& dm, const EngineConfig& cfg);
    ~Engine();
    /** Text encoder + cross-attention KV for a prompt (eager, cached until the next call). Leaf mode: also the prompt-constant leaves. */
    void setPrompt(const std::vector<int>& tokens);
    /** seeds: batch x 32 bytes -> x0: batch x 32768 bytes (+ leaves: batch x leafBytes() in leaf mode). First call runs eagerly and captures the graph. */
    void run(const uint8_t* seeds, uint8_t* x0, uint8_t* leaves = nullptr);
    /** Pipelined form: submit() enqueues a batch (up to 2 in flight, each with its own I/O buffers and graph), collect() waits for the oldest. */
    void submit(const uint8_t* seeds);
    void collect(uint8_t* x0, uint8_t* leaves = nullptr);
    int inFlight() const { return inflight_; }
    int batch() const { return cfg_.batch; }
    bool leafMode() const { return lg_ != nullptr; }
    size_t leafCount() const { return lg_ ? lg_->leafCount() : 0; }
    size_t leafBytes() const { return leafCount() * 32; }      // per sample
    size_t arenaPeak() const { return arena_.peak + scratch_[0].peak + scratch_[1].peak; }
    cudaStream_t stream() const { return st_; }
    double lastMs = 0;
    /** Compare the fused attention against the cuBLASLt path on random data; returns mismatching elements. */
    long testAttention(int B, int Tq, int Tk, int heads, bool causal, int scaleBits);
private:
    const DevModel& dm_; EngineConfig cfg_; cudaStream_t st_ = nullptr; Gemm gemm_;
    Arena arena_; std::vector<void*> persist_;
    cudaGraphExec_t gexec_ = nullptr; bool captured_ = false;
    uint8_t *dSeeds_ = nullptr, *dOut_ = nullptr, *hSeeds_ = nullptr, *hOut_ = nullptr;
    // pipelining: slot 1 has its own I/O buffers, graph and event; slot 0 reuses the members above
    cudaGraphExec_t gexecS_[2] = {nullptr, nullptr}; uint8_t *dSeedsS_[2] = {nullptr, nullptr}, *dOutS_[2] = {nullptr, nullptr}, *hSeedsS_[2] = {nullptr, nullptr}, *hOutS_[2] = {nullptr, nullptr};
    cudaEvent_t evDone_[2] = {nullptr, nullptr}; int inflight_ = 0; int subSlot_ = 0, colSlot_ = 0;
    int32_t *dNoise_ = nullptr, *dX_ = nullptr, *dEps_ = nullptr, *dIds_ = nullptr;
    cudaEvent_t ev0_ = nullptr, ev1_ = nullptr;
    std::map<std::string, AttnKV> crossKV_;      // per transformer block prefix (replicated for batch)
    std::vector<int> promptTokens_; bool havePrompt_ = false;
    // ---- Fork-M leaf mode
    const VirGraph* lg_ = nullptr; size_t cur_ = 0; bool teHash_ = false; int curSlot_ = 0;
    uint8_t* promptSubs_ = nullptr; uint8_t* dPromptLeaves_ = nullptr;
    uint8_t* subsS_[2] = {nullptr, nullptr}; uint8_t* leavesS_[2] = {nullptr, nullptr}; uint8_t* hLeavesS_[2] = {nullptr, nullptr};
    LeafMeta* dMeta_ = nullptr; uint32_t promptLeaves_ = 0; size_t subsStride_ = 0, leavesStride_ = 0;
    // prompt-constant cross-attention K/V leaf cache (32 UNet nodes -> 44 leaves, computed once in setPrompt)
    bool crossCached_ = false;
    std::vector<uint32_t> crossNodeIds_;
    uint32_t nCrossLeaves_ = 0;
    LeafMeta* dCrossMeta_ = nullptr; uint32_t* dCrossLeafIdx_ = nullptr;
    uint8_t* dCrossSubs_ = nullptr; uint8_t* dCrossLeaves_ = nullptr;
    std::map<std::string, std::pair<int32_t*, int32_t*>> crossInt_;   // fallback only if crossCached_ is false
    std::vector<LeafJob> pending_;                                    // node outputs recorded but not yet hashed (batched into one launch)
    cudaStream_t hst_ = nullptr; cudaEvent_t evFork_ = nullptr, evJoin_ = nullptr; bool pendingJoin_ = false;   // hashing runs on hst_, overlapping the compute on st_
    // ping-pong scratch arenas for overlap between UNet blocks and leaf hashing (when arena is large enough)
    Arena scratch_[2]; bool usePingPong_ = false, inScratch_ = false, scAccum_ = false;
    cudaEvent_t evJoinS_[2] = {nullptr, nullptr}; bool pendJoinS_[2] = {false, false};
    int scSlot_ = 0, curScSlot_ = 0;
    void enterScratch(size_t estBytes = 0);
    void exitScratch(bool forceFlush = false);
    /** Launch the pending sub-digest jobs on the hash stream (forked from st_ at this point). */
    void flushLeaves();
    /** st_ waits for every launched hash job. Required before a hashed buffer is overwritten or its arena region released. */
    void joinLeaves();
    void syncLeaves() { flushLeaves(); joinLeaves(); }
    /** Record node output `d` (sample b at d + b*sampleStride; VIR logical [R, Cc] with element (r,c) at d[r*ldr + c*ldc]) as VIR node cur_ (checked: op, dims). */
    void hashNode(uint16_t op, std::vector<uint32_t> dims, const int32_t* d, size_t sampleStride, size_t ldr, size_t ldc, int B);
    void hashTC(uint16_t op, int T, int C, const int32_t* d, int B, int ldRow, size_t sampleStride) { hashNode(op, {uint32_t(T), uint32_t(C)}, d, sampleStride, size_t(ldRow), 1, B); }   // VIR [T,C] stored row-major (ldRow >= C)
    void hashTCPairLut(uint16_t op1, uint16_t op2, int T, int C, const int32_t* d, const int32_t* lut, int B, int ldRow, size_t sampleStride);   // raw + LUT activation in one twin-warp launch
    void hashCHW(uint16_t op, int C, int H, int W, const int32_t* d, int B, size_t sampleStride) { hashNode(op, {uint32_t(C), uint32_t(H), uint32_t(W)}, d, sampleStride, 1, size_t(C), B); }   // VIR [C,H,W] stored as [H*W, C]
    int32_t* side(size_t n) { return lg_ ? (int32_t*)arena_.alloc(n * 4) : nullptr; }   // side-output buffer (leaf mode only)
    void ensureLeafBuffers(int slot);
    // ----
    void* palloc(size_t n);
    Tensor talloc(int B, int T, int C);
    // ops (all on st_)
    Tensor lin(const Tensor& x, const Lin& L, int32_t* out = nullptr, const int32_t* residual = nullptr, int32_t* pre = nullptr);
    QuantIn qalloc(int B, int T, int K);                      // operand buffers for a [B*T, K] row-quantised input
    Tensor linQ(const QuantIn& q, const Lin& L, int32_t* out = nullptr, const int32_t* residual = nullptr, int32_t* pre = nullptr);   // pre: pre-residual value (leaf mode)
    QuantIn layernormQ(const Tensor& x, const Norm& nm, int32_t** pre = nullptr);
    QuantIn groupnormQ(const Tensor& x, const Norm& nm, int32_t** pre = nullptr);
    Tensor groupnormSilu(const Tensor& x, const Norm& nm, u32*& pm, int32_t** pre = nullptr);   // GN + SiLU + pixel max (for conv3); pre = GN output before SiLU
    void linQ3(const QuantIn& q, const Lin& L, int Cs, Tensor& y0, Tensor& y1, Tensor& y2);   // merged GEMM, split epilogue
    /** merged q|k|v GEMM whose epilogue writes q and k head-quantised (TqRows = real query/key tokens per sample) and v as int32 */
    void linQ3H(const QuantIn& q, const Lin& L, int C, int heads, int Treal, HeadQ& qh, HeadQ& kh, Tensor& v, int32_t** qInt = nullptr, int32_t** kInt = nullptr);
    HeadQ headAlloc(int B, int heads, int T, int Tp);
    AttnKV quantKVH(const HeadQ& k, const Tensor& v, int heads);
    Tensor attentionH(const HeadQ& q, const AttnKV& kv, int heads, bool causal, int Tq, int C);
    QuantIn linQGegluQ(const QuantIn& q, const Lin& L, int F, const Lin* Li = nullptr);          // merged [a|g] GEMM + GEGLU + quant (Li = interleaved weights for the custom GEMM)
    bool useHl(const Lin& L) const;
    Tensor gegluX(const QuantIn& q, const Lin& Li, int F, int32_t** a = nullptr, int32_t** g = nullptr, int32_t** ge = nullptr);   // interleaved a|g GEMM with GEGLU epilogue -> int32 [rows, F] + rowmax
    /** GEMM on an int32 input quantised on load (needs x.rowmax); falls back to lin() when unavailable. */
    Tensor linX(const Tensor& x, const Lin& L, int32_t* out = nullptr, const int32_t* residual = nullptr, int epi = 0, bool wantRowmax = false, GnStat* gnOut = nullptr, int32_t** pre = nullptr);
    uint32_t* rowmaxAlloc(int rows);
    GnStat* gnAlloc(int B);                                   // zero-initialised stats for a producer to accumulate into
    bool gnFusable(int T, int C) const { return cfg_.gnFuse && cfg_.fusedLoader && C % 32 == 0 && (size_t(T) * C) % 1024 == 0 && T % 64 == 0; }
    Tensor conv3(const Tensor& x, int H, int W, const Lin& L, int stride, int32_t* out = nullptr, const int32_t* residual = nullptr, const u32* pmIn = nullptr, GnStat* gnOut = nullptr, int32_t** pre = nullptr);   // gnOut: pre-allocated (gnAlloc) stats the epilogue accumulates; y.gnst set when done
    Tensor groupnorm(const Tensor& x, const Norm& nm);
    Tensor layernorm(const Tensor& x, const Norm& nm);
    void silu(Tensor& x);
    AttnKV quantKV(const Tensor& k, const Tensor& v, int heads);
    Tensor attention(const Tensor& q, const AttnKV& kv, int heads, bool causal, int Tq);
    Tensor resnet(const Tensor& x, int H, int W, const std::string& p);
    Tensor transformer(const Tensor& x, int H, int W, const std::string& p, int heads);
    void unet(const Tensor& x, Tensor& eps);
    Tensor textEncoder(const std::vector<int>& ids);
    void forward();
    void forwardIO(int slot, uint8_t* hSeeds, uint8_t* dSeeds, uint8_t* dOut, uint8_t* hOut);
    void ensureSlot(int slot);
};
}  // namespace meow
