// Fork-M / zkml-lite v4 leaf commitments for the fast engine (Vela mainnet from height 15,000).
//
// The consensus rule (Vela Core doc/fork-m.md §9): every node output of the VIR model is int32 little-endian, row-major, in
// node order; it is split into 4 KiB sub-chunks and 256 KiB leaves:
//   sub_ij  = SHA256(be32(i) || be32(j) || <= 4096 bytes of output i)          (j = global sub index within the node)
//   leaf_ik = SHA256("VELA/leaf/v1" || be32(i) || be32(k) || sub_{i,64k} .. sub_{i,64k+63})   (last leaf: fewer subs)
//   R       = TaggedHash("POI/leaves")(leaf_0 || leaf_1 || ...)
//   hashPoI = TaggedHash("POI/out5")(seed || x0 || R)
// The miner's fused v2 engine computes the same values byte-exactly; this module hashes its tensors directly on the GPU
// (one thread per sub-chunk, with an optional transposed read for [C,H,W] node outputs that the engine stores as [H*W, C]).
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>
#include <cuda_runtime.h>

namespace meow {

/** VIR opset-1 operator codes (doc/vir-format.md §4.3). */
enum VirOp : uint16_t { VIR_GEMM = 1, VIR_CONV2D = 2, VIR_GROUPNORM = 3, VIR_LAYERNORM = 4, VIR_LUT_ACT = 5, VIR_ATTENTION = 6, VIR_UPSAMPLE = 7,
                        VIR_DOWNSAMPLE = 8, VIR_ADD = 9, VIR_CONCAT = 10, VIR_RESHAPE = 11, VIR_SCALE = 12, VIR_MUL = 13, VIR_EMBED = 14 };
const char* virOpName(uint16_t op);

struct VirNode {
    uint16_t op = 0;
    std::vector<uint32_t> inputs;        // tensor ids
    uint32_t output = 0;                 // tensor id
    std::vector<uint32_t> dims;          // output dims (VIR row-major)
    size_t count = 0;                    // output int32 count
    uint32_t leaf0 = 0, leaves = 0;      // first leaf index, leaf count
};

/** Per-leaf metadata for the final digest kernel. */
struct LeafMeta { uint32_t node, leaf, subs, pad; };

/**
 * The graph of a .vir model (header + graph + tensor table only; the weights are never read). Gives every node's op,
 * output dims and leaf range, which is all the fast engine needs to place its digests. The model hash
 * (TaggedHash("POI/model")(u8 opset || file)) is computed over the whole file when requested (3-5 s for 1.2 GB).
 */
class VirGraph {
public:
    bool load(const std::string& path, std::string& err, bool computeHash = true);
    size_t nodes() const { return nodes_.size(); }
    const VirNode& node(size_t i) const { return nodes_[i]; }
    size_t leafCount() const { return leafCount_; }
    /** Index of the first node fed by the latent (graph) input = first UNet node; nodes before it depend only on the prompt. */
    size_t unetStart() const { return unetStart_; }
    uint32_t latentTensor() const { return latentTensor_; }
    bool hasHash() const { return hasHash_; }
    const std::array<uint8_t, 32>& hashRaw() const { return hashRaw_; }   // internal order (what the seed uses)
    std::string hashHex() const;                                           // display order (uint256::GetHex), as the pool announces it
    const std::vector<LeafMeta>& leafMeta() const { return meta_; }
    /** TaggedHash("POI/seed")(header80 || model_hash) */
    std::array<uint8_t, 32> seed(const uint8_t* header80) const;
    const std::string& path() const { return path_; }
private:
    std::vector<VirNode> nodes_;
    std::vector<LeafMeta> meta_;
    size_t leafCount_ = 0, unetStart_ = 0;
    uint32_t latentTensor_ = 0;
    bool hasHash_ = false;
    std::array<uint8_t, 32> hashRaw_{};
    std::string path_;
};

/** Leaf count of a tensor with `values` int32 elements (at least 1). */
inline size_t leafCountOf(size_t values) { size_t n = (values + 65535) / 65536; return n ? n : 1; }

/**
 * Sub-chunk digests of one node output for B samples.
 *   src: int32 tensor of sample 0; sample b at src + b*sampleStride (sampleStride 0 = same tensor for every sample).
 *   The VIR output is logically [R, Cc] row-major (count = R*Cc); element (r, c) lives at src[r*ldr + c*ldc].
 *   [T,C] tensors stored as [T,C]: R=T, Cc=C, ldr=C, ldc=1.  [C,H,W] outputs stored as [H*W, C]: R=C, Cc=H*W, ldr=1, ldc=C.
 *   subs: digest buffer of sample 0, sample b at subs + b*subsStride; the node's subs land at index (leaf0*64 + j)*32.
 */
void k_leaf_subs(cudaStream_t st, const int32_t* src, size_t sampleStride, int B, size_t R, size_t Cc, size_t ldr, size_t ldc,
                 uint32_t node, uint32_t leaf0, uint32_t leaves, uint8_t* subs, size_t subsStride);
/** Batched form: several node outputs in one launch (fills the GPU: a single node has too few sub-chunks to hide the SHA latency).
 *  Optional `lut != nullptr`: hashes BOTH raw `src` into (node, leaf0) AND `sat32(rshr(src * lut16i(src, lut), 16))` into (node2, leaf0_2)
 *  from a single DRAM read (shared in smem between twin warps). */
struct LeafJob {
    const int32_t* src;
    const int32_t* lut;
    uint32_t sampleStride;
    uint32_t R, Cc;
    uint32_t ldr, ldc;
    uint32_t node, leaf0, totalSubs, subBase;
    uint32_t node2, leaf0_2;
};
constexpr int LEAF_JOBS_MAX = 48;
struct LeafJobs { LeafJob j[LEAF_JOBS_MAX]; int n = 0; unsigned threadsPerSample = 0; };
/** totalSubs of a node output with `count` values and `leaves` leaves. */
inline unsigned leafTotalSubs(size_t count, unsigned leaves) { size_t lastVals = count - size_t(leaves - 1) * 65536; unsigned lastSubs = lastVals == 0 ? 1u : unsigned((lastVals * 4 + 4095) / 4096); return (leaves - 1) * 64 + lastSubs; }
void k_leaf_subs_multi(cudaStream_t st, const LeafJobs& jobs, int B, uint8_t* subs, size_t subsStride);
/**
 * Leaf digests of all nLeaves leaves for B samples. Leaves below `promptLeaves` take their subs from promptSubs (one copy,
 * prompt-constant nodes); the others from subs + b*subsStride. Output leaves + b*leavesStride, 32 bytes per leaf.
 */
void k_leaf_digests(cudaStream_t st, int B, size_t nLeaves, const LeafMeta* meta, const uint8_t* subs, size_t subsStride,
                    const uint8_t* promptSubs, uint32_t promptLeaves, uint8_t* leaves, size_t leavesStride);
/** Fast UNet leaf digests: copies precomputed promptLeaves (0..promptLeaves-1), hashes remaining UNet leaves, and scatters precomputed cross-attention K/V leaves. */
void k_leaf_digests_cached(cudaStream_t st, int B, size_t nLeaves, const LeafMeta* meta, const uint8_t* subs, size_t subsStride,
                           const uint8_t* promptLeavesBuf, uint32_t promptLeaves,
                           const uint8_t* crossLeavesBuf, const uint32_t* crossLeafIdx, uint32_t nCrossLeaves,
                           uint8_t* leaves, size_t leavesStride);

/** Host: R = TaggedHash("POI/leaves")(leaves); hashPoI = TaggedHash("POI/out5")(seed || x0 || R). */
std::array<uint8_t, 32> leavesCommitment(const uint8_t* leaves, size_t nLeaves);
std::array<uint8_t, 32> poiOut5(const std::array<uint8_t, 32>& seed, const uint8_t* x0, size_t x0Len, const std::array<uint8_t, 32>& r);

/** Self-test of the GPU hashing against the host implementation on synthetic tensors (both layouts); throws on mismatch. */
void leafHashSelfTest(int device);
}  // namespace meow
