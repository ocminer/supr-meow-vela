// Fork-M leaf commitments on the GPU + the .vir graph reader (see leaves.h).
#include "leaves.h"
#include "common.h"
#include "intops.cuh"
#include "sha256.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace meow {
// ---------------------------------------------------------------- .vir graph reader
namespace {
uint16_t rd16(const uint8_t* p) { return uint16_t(p[0] | (p[1] << 8)); }
uint32_t rd32(const uint8_t* p) { return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24); }
uint64_t rd64(const uint8_t* p) { return uint64_t(rd32(p)) | (uint64_t(rd32(p + 4)) << 32); }
std::vector<uint8_t> readAt(std::ifstream& in, uint64_t off, size_t n) {
    std::vector<uint8_t> v(n);
    in.seekg(std::streamoff(off));
    if (n) in.read(reinterpret_cast<char*>(v.data()), std::streamsize(n));
    if (!in) throw std::runtime_error("short read");
    return v;
}
}  // namespace

const char* virOpName(uint16_t op) {
    static const char* N[] = {"?", "GEMM", "CONV2D", "GROUPNORM", "LAYERNORM", "LUT_ACT", "ATTENTION", "UPSAMPLE", "DOWNSAMPLE", "ADD", "CONCAT", "RESHAPE", "SCALE", "MUL", "EMBED"};
    return op < 15 ? N[op] : "op>14";
}

bool VirGraph::load(const std::string& path, std::string& err, bool computeHash) {
    try {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("cannot open " + path);
        auto hdr = readAt(in, 0, 256);
        if (std::memcmp(hdr.data(), "VIR1", 4) != 0) throw std::runtime_error("not a VIR1 file");
        const uint8_t opset = hdr[4];
        if (opset != 1) throw std::runtime_error("unsupported opset " + std::to_string(opset) + " (the fast engine knows opset 1 / sd-turbo)");
        const uint64_t fileSize = rd64(&hdr[16]), graphOff = rd64(&hdr[24]), tensorsOff = rd64(&hdr[40]), noiseOff = rd64(&hdr[56]);
        const uint32_t graphSize = rd32(&hdr[32]), nNodesHdr = rd32(&hdr[136]), nTensorsHdr = rd32(&hdr[140]);
        // tensor table: dims of every tensor
        auto th = readAt(in, tensorsOff, 32);
        const uint32_t count = rd32(&th[4]); const uint64_t tableSize = rd64(&th[8]);
        if (count != nTensorsHdr) throw std::runtime_error("tensor count mismatch");
        auto table = readAt(in, tensorsOff + 32, size_t(tableSize));
        std::vector<std::vector<uint32_t>> dims(count);
        size_t p = 0;
        for (uint32_t i = 0; i < count; ++i) {
            if (p + 24 > table.size()) throw std::runtime_error("tensor table truncated");
            const uint8_t rank = table[p + 5];
            if (rank > 4 || p + 24 + 4 * rank > table.size()) throw std::runtime_error("bad tensor record");
            for (int d = 0; d < rank; ++d) dims[i].push_back(rd32(&table[p + 8 + 4 * d]));
            p += 24 + 4 * rank;
        }
        // graph
        auto g = readAt(in, graphOff, graphSize);
        if (g.size() < 20 || g[0] != 1) throw std::runtime_error("bad graph section");
        const uint32_t nNodes = rd32(&g[8]), nIn = rd32(&g[12]), nOut = rd32(&g[16]);
        if (nNodes != nNodesHdr) throw std::runtime_error("node count mismatch");
        p = 20 + 4 * size_t(nIn) + 4 * size_t(nOut);
        nodes_.clear(); meta_.clear(); leafCount_ = 0;
        for (uint32_t i = 0; i < nNodes; ++i) {
            if (p + 8 > g.size()) throw std::runtime_error("graph truncated");
            VirNode n; n.op = rd16(&g[p]); const uint16_t na = rd16(&g[p + 2]), ni = rd16(&g[p + 4]), no = rd16(&g[p + 6]); p += 8;
            if (no != 1) throw std::runtime_error("node with " + std::to_string(no) + " outputs");
            for (int k = 0; k < ni; ++k) { n.inputs.push_back(rd32(&g[p])); p += 4; }
            n.output = rd32(&g[p]); p += 4;
            for (int k = 0; k < na; ++k) { const uint8_t cnt = g[p + 3]; p += 4 + 4 * size_t(cnt); }
            if (n.output >= count) throw std::runtime_error("output tensor id out of range");
            n.dims = dims[n.output]; n.count = 1; for (uint32_t d : n.dims) n.count *= d;
            n.leaf0 = uint32_t(leafCount_); n.leaves = uint32_t(leafCountOf(n.count));
            for (uint32_t k = 0; k < n.leaves; ++k) {
                size_t vals = n.count - size_t(k) * 65536; if (vals > 65536) vals = 65536;
                const size_t bytes = vals * 4; const uint32_t subs = bytes == 0 ? 1u : uint32_t((bytes + 4095) / 4096);
                meta_.push_back({i, k, subs, 0});
            }
            leafCount_ += n.leaves;
            nodes_.push_back(std::move(n));
        }
        if (p != g.size()) throw std::runtime_error("graph section not consumed exactly");
        // noise spec: latent input tensor -> first UNet node
        auto ns = readAt(in, noiseOff, 64);
        latentTensor_ = rd32(&ns[16]);
        unetStart_ = nodes_.size();
        for (size_t i = 0; i < nodes_.size(); ++i) { bool hit = false; for (uint32_t t : nodes_[i].inputs) hit = hit || t == latentTensor_; if (hit) { unetStart_ = i; break; } }
        if (unetStart_ == nodes_.size()) throw std::runtime_error("no node consumes the latent input");
        path_ = path; hasHash_ = false;
        if (computeHash) {
            in.seekg(0);
            TaggedHasher h("POI/model"); h.update(&opset, 1);
            std::vector<char> buf(size_t(8) << 20); uint64_t done = 0;
            while (in) { in.read(buf.data(), std::streamsize(buf.size())); std::streamsize got = in.gcount(); if (got <= 0) break; h.update(buf.data(), size_t(got)); done += uint64_t(got); }
            if (done != fileSize) throw std::runtime_error("file size " + std::to_string(done) + " != header file_size " + std::to_string(fileSize));
            hashRaw_ = h.digest(); hasHash_ = true;
        }
        return true;
    } catch (const std::exception& e) { err = std::string("VIR graph: ") + e.what(); nodes_.clear(); return false; }
}
std::string VirGraph::hashHex() const { std::array<uint8_t, 32> r; for (int i = 0; i < 32; ++i) r[i] = hashRaw_[31 - i]; return hex(r.data(), 32); }
std::array<uint8_t, 32> VirGraph::seed(const uint8_t* header80) const { TaggedHasher h("POI/seed"); h.update(header80, 80); h.update(hashRaw_.data(), 32); return h.digest(); }

// ---------------------------------------------------------------- host hashes
std::array<uint8_t, 32> leavesCommitment(const uint8_t* leaves, size_t nLeaves) { TaggedHasher h("POI/leaves"); h.update(leaves, nLeaves * 32); return h.digest(); }
std::array<uint8_t, 32> poiOut5(const std::array<uint8_t, 32>& seed, const uint8_t* x0, size_t x0Len, const std::array<uint8_t, 32>& r) {
    TaggedHasher h("POI/out5"); h.update(seed.data(), 32); h.update(x0, x0Len); h.update(r.data(), 32); return h.digest();
}

// ---------------------------------------------------------------- device SHA-256 (word oriented: every message here is a multiple of 4 bytes)
namespace {
__constant__ uint32_t K256[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u};

__device__ __forceinline__ uint32_t rotr(uint32_t x, int n) { return __funnelshift_r(x, x, n); }
__device__ __forceinline__ uint32_t bswap(uint32_t v) { return __byte_perm(v, 0, 0x0123); }
__device__ __forceinline__ uint32_t lop3_ch(uint32_t e, uint32_t f, uint32_t g) {
    uint32_t r; asm("lop3.b32 %0, %1, %2, %3, 0xca;" : "=r"(r) : "r"(e), "r"(f), "r"(g)); return r;
}
__device__ __forceinline__ uint32_t lop3_maj(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r; asm("lop3.b32 %0, %1, %2, %3, 0xe8;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r;
}
__device__ __forceinline__ uint32_t lop3_xor3(uint32_t x, uint32_t y, uint32_t z) {
    uint32_t r; asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(r) : "r"(x), "r"(y), "r"(z)); return r;
}
/** Offload integer addition from the ALU (SHF/LOP3/IADD3) pipe to the FMA/IMAD pipe via runtime one == 1.
 *  Measured +1.7..+2.5% on Blackwell (sm_120), level on Ada, -1..-2% on Ampere (sm_80/sm_86), so default ON for sm_100+ only. */
__device__ __forceinline__ uint32_t imad_add(uint32_t a, uint32_t b, uint32_t one) {
#if defined(MEOW_SHA_IMAD)
#if MEOW_SHA_IMAD
    uint32_t r; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(one), "r"(b)); return r;
#else
    (void)one; return a + b;
#endif
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t r; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(one), "r"(b)); return r;
#else
    (void)one; return a + b;
#endif
}

struct Sha { uint32_t h[8]; };
__device__ __forceinline__ void sha_init(Sha& s) {
    s.h[0] = 0x6a09e667u; s.h[1] = 0xbb67ae85u; s.h[2] = 0x3c6ef372u; s.h[3] = 0xa54ff53au; s.h[4] = 0x510e527fu; s.h[5] = 0x9b05688cu; s.h[6] = 0x1f83d9abu; s.h[7] = 0x5be0cd19u;
}
/** Compress one 64-byte block given as 16 big-endian words (w is clobbered). `one` must be runtime 1 (e.g. B > 0). */
__device__ __forceinline__ void sha_block(Sha& s, uint32_t* w, uint32_t one) {
    uint32_t a = s.h[0], b = s.h[1], c = s.h[2], d = s.h[3], e = s.h[4], f = s.h[5], g = s.h[6], h = s.h[7];
    #pragma unroll
    for (int i = 0; i < 64; ++i) {
        uint32_t wi;
        if (i < 16) wi = w[i];
        else {
            const uint32_t w15 = w[(i - 15) & 15], w2 = w[(i - 2) & 15];
            const uint32_t s0 = lop3_xor3(rotr(w15, 7), rotr(w15, 18), w15 >> 3);
            const uint32_t s1 = lop3_xor3(rotr(w2, 17), rotr(w2, 19), w2 >> 10);
            wi = imad_add(imad_add(w[i & 15], s0, one), imad_add(w[(i - 7) & 15], s1, one), one);
            w[i & 15] = wi;
        }
        const uint32_t S1 = lop3_xor3(rotr(e, 6), rotr(e, 11), rotr(e, 25));
        const uint32_t ch = lop3_ch(e, f, g);
        const uint32_t t1 = imad_add(imad_add(imad_add(h, S1, one), ch, one), imad_add(K256[i], wi, one), one);
        const uint32_t S0 = lop3_xor3(rotr(a, 2), rotr(a, 13), rotr(a, 22));
        const uint32_t t2 = imad_add(S0, lop3_maj(a, b, c), one);
        h = g; g = f; f = e; e = imad_add(d, t1, one); d = c; c = b; b = a; a = imad_add(t1, t2, one);
    }
    s.h[0] = imad_add(s.h[0], a, one); s.h[1] = imad_add(s.h[1], b, one);
    s.h[2] = imad_add(s.h[2], c, one); s.h[3] = imad_add(s.h[3], d, one);
    s.h[4] = imad_add(s.h[4], e, one); s.h[5] = imad_add(s.h[5], f, one);
    s.h[6] = imad_add(s.h[6], g, one); s.h[7] = imad_add(s.h[7], h, one);
}
__device__ __forceinline__ void sha_out(const Sha& s, uint8_t* out) {
    uint32_t* o = reinterpret_cast<uint32_t*>(out);
    #pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = bswap(s.h[i]);     // big-endian digest bytes
}
/** Padding words for a message of `words` 32-bit words: position i >= words yields 0x80000000, zeros, then the 64-bit bit length. */
__device__ __forceinline__ uint32_t pad_word(uint32_t i, uint32_t words, uint32_t total) {
    if (i == words) return 0x80000000u;
    if (i == total - 1) return words * 32u;           // low word of the bit length (messages here are < 512 MB)
    return 0u;                                         // includes the high length word at total - 2
}
__device__ __forceinline__ uint32_t padded_words(uint32_t words) { return ((words + 3u + 15u) / 16u) * 16u; }   // + 0x80 word + 2 length words, rounded to blocks

/** One thread = one sub-chunk: SHA256(be32 node || be32 subIndex || <=1024 int32 LE values read through (ldr, ldc)). */
__global__ void leaf_subs_k(const int32_t* __restrict__ src, size_t sampleStride, int B, size_t R, size_t Cc, size_t ldr, size_t ldc,
                            uint32_t node, uint32_t leaf0, uint32_t totalSubs, uint8_t* __restrict__ subs, size_t subsStride) {
    const size_t t = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t perSample = totalSubs;
    if (t >= perSample * size_t(B)) return;
    const int b = int(t / perSample); const uint32_t s = uint32_t(t - size_t(b) * perSample);
    const uint32_t leaf = s >> 6, chunk = s & 63;
    const size_t count = R * Cc, first = size_t(leaf) * 65536 + size_t(chunk) * 1024;
    const uint32_t valid = uint32_t(count > first ? (count - first < 1024 ? count - first : 1024) : 0);
    const uint32_t words = 2u + valid, total = padded_words(words);
    const int32_t* x = src + size_t(b) * sampleStride;
    size_t r = first / Cc, c = first - r * Cc; size_t off = r * ldr + c * ldc;
    Sha sha; sha_init(sha);
    uint32_t w[16];
    for (uint32_t i0 = 0; i0 < total; i0 += 16) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const uint32_t i = i0 + uint32_t(k);
            uint32_t v;
            if (i == 0) v = node;
            else if (i == 1) v = s;                    // leaf * 64 + chunk: global sub index within the node
            else if (i < words) {
                v = bswap(uint32_t(x[off]));
                if (++c == Cc) { c = 0; off += ldr - (Cc - 1) * ldc; } else off += ldc;
            } else v = pad_word(i, words, total);
            w[k] = v;
        }
        sha_block(sha, w, uint32_t(B > 0));
    }
    sha_out(sha, subs + size_t(b) * subsStride + (size_t(leaf0) * 64 + s) * 32);
}

/** Fast path 1: contiguous row-major [T,C] full-1024-int32 chunks, 16-byte aligned.
 *  Cooperative 16-byte int4 loads into bank-conflict-free swizzled stage[warp][16][32]; carry0/carry1 shift avoids unaligned loads. */
__global__ void __launch_bounds__(128, 8) leaf_subs_tc_full_k(const LeafJobs jobs, int B, uint8_t* __restrict__ subs, size_t subsStride) {
    __shared__ uint32_t stage[4][16][32];
    const size_t t = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t perSample = jobs.threadsPerSample;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const bool inRange = t < perSample * size_t(B);
    const int b = inRange ? int(t / perSample) : 0;
    uint32_t s = inRange ? uint32_t(t - size_t(b) * perSample) : 0;
    int k = 0;
    while (k + 1 < jobs.n && s >= jobs.j[k + 1].subBase) ++k;
    const LeafJob J = jobs.j[k];
    s -= J.subBase;
    const bool active = inRange && s < J.totalSubs;
    const uint32_t warpSub0 = s & ~31u;
    const int32_t* x = J.src + size_t(b) * size_t(J.sampleStride);
    const int r8 = lane >> 2, e4 = lane & 3;
    const int e4x4 = e4 << 2, e4x8 = e4 << 3;
    Sha sha; sha_init(sha);
    uint32_t w[16];
    uint32_t carry0 = J.node, carry1 = s;
    for (uint32_t m = 0; m <= 64u; ++m) {
        w[0] = carry0;
        w[1] = carry1;
        if (m < 64u) {
            const size_t moff = size_t(m) * 16u + size_t(e4x4);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int cc = r8 + 8 * q;
                const uint32_t cs = warpSub0 + uint32_t(cc);
                uint32_t v0 = 0, v1 = 0, v2 = 0, v3 = 0;
                if (inRange && cs < J.totalSubs) {
                    const int4 ld = *reinterpret_cast<const int4*>(x + size_t(cs) * 1024u + moff);
                    v0 = bswap(uint32_t(ld.x)); v1 = bswap(uint32_t(ld.y));
                    v2 = bswap(uint32_t(ld.z)); v3 = bswap(uint32_t(ld.w));
                }
                const int scol = cc ^ e4x8;
                stage[warp][e4x4 + 0][scol] = v0;
                stage[warp][e4x4 + 1][scol] = v1;
                stage[warp][e4x4 + 2][scol] = v2;
                stage[warp][e4x4 + 3][scol] = v3;
            }
            __syncwarp();
            #pragma unroll
            for (int kk = 0; kk < 14; ++kk) w[kk + 2] = stage[warp][kk][lane ^ ((kk >> 2) << 3)];
            carry0 = stage[warp][14][lane ^ 24];
            carry1 = stage[warp][15][lane ^ 24];
            __syncwarp();
        } else {
            w[2] = 0x80000000u;
            #pragma unroll
            for (int kk = 3; kk < 15; ++kk) w[kk] = 0u;
            w[15] = 1026u * 32u;
        }
        if (active) sha_block(sha, w, uint32_t(B > 0));
    }
    if (active) sha_out(sha, subs + size_t(b) * subsStride + (size_t(J.leaf0) * 64u + s) * 32u);
}

/** Fast path 1B: twin-warp shared-smem TC-full raw + LUT activation hashing (e.g. gegluX Yg + Yge = gelu(Yg)).
 *  Eliminates both DRAM writes and DRAM reads of the activation tensor: warps (2*p, 2*p+1) share one 4 KB smem tile
 *  (synced per pair via bar.sync 64), cooperatively load 2 int4s/thread from `src`, then warp 2*p hashes raw values
 *  into (node, leaf0) while warp 2*p+1 applies fast 32-bit __ldg LUT activation into (node2, leaf0_2). */
__device__ __forceinline__ uint32_t lut_act_u32_fast(int32_t v, const int32_t* __restrict__ L) {
    int lv;
    if (v < -(16 << 16)) lv = 0;
    else if (v >= (16 << 16)) lv = 65536;
    else {
        const uint32_t z = uint32_t(v + (16 << 16));
        const uint32_t i = z >> 10;
        const int f = int(z & 1023u);
        const int a = __ldg(L + i);
        const int b = __ldg(L + i + 1);
        lv = a + (((b - a) * f) >> 10);
    }
    return uint32_t(int32_t(sat32((i64(v) * i64(lv) + 32768LL) >> 16)));
}
__global__ void __launch_bounds__(128, 8) leaf_subs_tc_pair_k(const LeafJobs jobs, int B, uint8_t* __restrict__ subs, size_t subsStride) {
    __shared__ int32_t stage[2][16][32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int pair = warp >> 1, isLut = warp & 1;
    const size_t t = (size_t(blockIdx.x) * 2u + size_t(pair)) * 32u + size_t(lane);
    const size_t perSample = jobs.threadsPerSample;
    const bool inRange = t < perSample * size_t(B);
    const int b = inRange ? int(t / perSample) : 0;
    uint32_t s = inRange ? uint32_t(t - size_t(b) * perSample) : 0;
    int k = 0;
    while (k + 1 < jobs.n && s >= jobs.j[k + 1].subBase) ++k;
    const LeafJob J = jobs.j[k];
    s -= J.subBase;
    const bool active = inRange && s < J.totalSubs;
    const uint32_t warpSub0 = s & ~31u;
    const int32_t* x = J.src + size_t(b) * size_t(J.sampleStride);
    const int32_t* lut = J.lut;
    const int r8 = lane >> 2, e4 = lane & 3;
    const int e4x4 = e4 << 2, e4x8 = e4 << 3;
    Sha sha; sha_init(sha);
    uint32_t w[16];
    uint32_t carry0 = isLut ? J.node2 : J.node, carry1 = s;
    const uint32_t dstLeaf0 = isLut ? J.leaf0_2 : J.leaf0;
    for (uint32_t m = 0; m <= 64u; ++m) {
        w[0] = carry0;
        w[1] = carry1;
        if (m < 64u) {
            const size_t moff = size_t(m) * 16u + size_t(e4x4);
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int cc = r8 + 8 * (isLut * 2 + q);
                const uint32_t cs = warpSub0 + uint32_t(cc);
                int4 ld = make_int4(0, 0, 0, 0);
                if (inRange && cs < J.totalSubs) {
                    ld = *reinterpret_cast<const int4*>(x + size_t(cs) * 1024u + moff);
                }
                const int scol = cc ^ e4x8;
                stage[pair][e4x4 + 0][scol] = ld.x;
                stage[pair][e4x4 + 1][scol] = ld.y;
                stage[pair][e4x4 + 2][scol] = ld.z;
                stage[pair][e4x4 + 3][scol] = ld.w;
            }
            __syncthreads();
            if (!isLut) {
                #pragma unroll
                for (int kk = 0; kk < 14; ++kk) w[kk + 2] = bswap(uint32_t(stage[pair][kk][lane ^ ((kk >> 2) << 3)]));
                carry0 = bswap(uint32_t(stage[pair][14][lane ^ 24]));
                carry1 = bswap(uint32_t(stage[pair][15][lane ^ 24]));
            } else {
                #pragma unroll
                for (int kk = 0; kk < 14; ++kk) w[kk + 2] = bswap(lut_act_u32_fast(stage[pair][kk][lane ^ ((kk >> 2) << 3)], lut));
                carry0 = bswap(lut_act_u32_fast(stage[pair][14][lane ^ 24], lut));
                carry1 = bswap(lut_act_u32_fast(stage[pair][15][lane ^ 24], lut));
            }
            __syncthreads();
        } else {
            w[2] = 0x80000000u;
            #pragma unroll
            for (int kk = 3; kk < 15; ++kk) w[kk] = 0u;
            w[15] = 1026u * 32u;
        }
        if (active) sha_block(sha, w, uint32_t(B > 0));
    }
    if (active) sha_out(sha, subs + size_t(b) * subsStride + (size_t(dstLeaf0) * 64u + s) * 32u);
}

/** Fast path 2: [C,H,W] stored as [H*W, C] (ldr=1, ldc=R), R%32==0, Cc>=1024, Cc%1024==0.
 *  Each warp covers 32 consecutive channels at the same 1024-pixel chunk -> 100% coalesced 128B loads, zero smem, zero __syncwarp. */
__global__ void __launch_bounds__(128, 8) leaf_subs_chw_large_k(const LeafJobs jobs, int B, uint8_t* __restrict__ subs, size_t subsStride) {
    const size_t t = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t perSample = jobs.threadsPerSample;
    if (t >= perSample * size_t(B)) return;
    const int lane = threadIdx.x & 31;
    const int b = int(t / perSample);
    uint32_t s = uint32_t(t - size_t(b) * perSample);
    int k = 0;
    while (k + 1 < jobs.n && s >= jobs.j[k + 1].subBase) ++k;
    const LeafJob J = jobs.j[k];
    s -= J.subBase;
    if (s >= J.totalSubs) return;
    const uint32_t chunksPerCh = J.Cc >> 10;
    const uint32_t wg = s >> 5;
    const uint32_t ch = ((wg / chunksPerCh) << 5) + uint32_t(lane);
    const uint32_t ck = wg % chunksPerCh;
    const uint32_t real_s = ch * chunksPerCh + ck;
    const size_t R = J.R;
    const int32_t* xp = J.src + size_t(b) * size_t(J.sampleStride) + size_t(ck << 10) * R + ch;
    Sha sha; sha_init(sha);
    uint32_t w[16];
    uint32_t carry0 = J.node, carry1 = real_s;
    for (uint32_t m = 0; m <= 64u; ++m) {
        w[0] = carry0;
        w[1] = carry1;
        if (m < 64u) {
            #pragma unroll
            for (int kk = 0; kk < 14; ++kk) { w[kk + 2] = bswap(uint32_t(__ldg(xp))); xp += R; }
            carry0 = bswap(uint32_t(__ldg(xp))); xp += R;
            carry1 = bswap(uint32_t(__ldg(xp))); xp += R;
        } else {
            w[2] = 0x80000000u;
            #pragma unroll
            for (int kk = 3; kk < 15; ++kk) w[kk] = 0u;
            w[15] = 1026u * 32u;
        }
        sha_block(sha, w, uint32_t(B > 0));
    }
    sha_out(sha, subs + size_t(b) * subsStride + (size_t(J.leaf0) * 64u + real_s) * 32u);
}

/** Fast path 3: [C,H,W] stored as [H*W, C] (ldr=1, ldc=R), Cc < 1024, 1024%Cc==0, Cc%16==0, R%(1024/Cc)==0 (16x16 and 8x8).
 *  Zero wrap-around branches inside any 16-word SHA block. */
__global__ void __launch_bounds__(128, 8) leaf_subs_chw_small_k(const LeafJobs jobs, int B, uint8_t* __restrict__ subs, size_t subsStride) {
    const size_t t = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t perSample = jobs.threadsPerSample;
    if (t >= perSample * size_t(B)) return;
    const int b = int(t / perSample);
    uint32_t s = uint32_t(t - size_t(b) * perSample);
    int k = 0;
    while (k + 1 < jobs.n && s >= jobs.j[k + 1].subBase) ++k;
    const LeafJob J = jobs.j[k];
    s -= J.subBase;
    if (s >= J.totalSubs) return;
    const uint32_t chPerSub = 1024u / J.Cc;
    const size_t R = J.R;
    const int32_t* xbase = J.src + size_t(b) * size_t(J.sampleStride);
    uint32_t ch = s * chPerSub, px = 0;
    const int32_t* xp = xbase + ch;
    Sha sha; sha_init(sha);
    uint32_t w[16];
    uint32_t carry0 = J.node, carry1 = s;
    for (uint32_t m = 0; m <= 64u; ++m) {
        w[0] = carry0;
        w[1] = carry1;
        if (m < 64u) {
            #pragma unroll
            for (int kk = 0; kk < 14; ++kk) { w[kk + 2] = bswap(uint32_t(__ldg(xp))); xp += R; }
            carry0 = bswap(uint32_t(__ldg(xp))); xp += R;
            carry1 = bswap(uint32_t(__ldg(xp))); xp += R;
            px += 16u;
            if (px == J.Cc) { px = 0; ++ch; xp = xbase + ch; }
        } else {
            w[2] = 0x80000000u;
            #pragma unroll
            for (int kk = 3; kk < 15; ++kk) w[kk] = 0u;
            w[15] = 1026u * 32u;
        }
        sha_block(sha, w, uint32_t(B > 0));
    }
    sha_out(sha, subs + size_t(b) * subsStride + (size_t(J.leaf0) * 64u + s) * 32u);
}

/** Generic fallback for partial/arbitrary-stride jobs (e.g. text encoder [77,C], cross K/V [77,C], conv_out [4,64,64]). */
__global__ void __launch_bounds__(128) leaf_subs_multi_k(const LeafJobs jobs, int B, uint8_t* __restrict__ subs, size_t subsStride) {
    const size_t t = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t perSample = jobs.threadsPerSample;
    if (t >= perSample * size_t(B)) return;
    const int b = int(t / perSample);
    uint32_t s = uint32_t(t - size_t(b) * perSample);
    int k = 0;
    while (k + 1 < jobs.n && s >= jobs.j[k + 1].subBase) ++k;
    const LeafJob J = jobs.j[k];
    s -= J.subBase;
    if (s >= J.totalSubs) return;
    const uint32_t leaf = s >> 6, chunk = s & 63;
    const size_t R = J.R, Cc = J.Cc, count = R * Cc, first = size_t(leaf) * 65536 + size_t(chunk) * 1024;
    const uint32_t valid = uint32_t(count > first ? (count - first < 1024 ? count - first : 1024) : 0);
    const uint32_t words = 2u + valid, total = padded_words(words);
    const int32_t* x = J.src + size_t(b) * size_t(J.sampleStride);
    size_t r = first / Cc, c = first - r * Cc; size_t off = r * size_t(J.ldr) + c * size_t(J.ldc);
    const size_t ldr = J.ldr, ldc = J.ldc;
    Sha sha; sha_init(sha);
    uint32_t w[16];
    for (uint32_t i0 = 0; i0 < total; i0 += 16) {
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const uint32_t i = i0 + uint32_t(kk);
            uint32_t v;
            if (i == 0) v = J.node;
            else if (i == 1) v = s;
            else if (i < words) {
                v = bswap(uint32_t(x[off]));
                if (++c == Cc) { c = 0; off += ldr - (Cc - 1) * ldc; } else off += ldc;
            } else v = pad_word(i, words, total);
            w[kk] = v;
        }
        sha_block(sha, w, uint32_t(B > 0));
    }
    sha_out(sha, subs + size_t(b) * subsStride + (size_t(J.leaf0) * 64 + s) * 32);
}

/** One thread = one leaf: SHA256("VELA/leaf/v1" || be32 node || be32 k || subs). */
__global__ void leaf_digests_k(int B, size_t nLeaves, const LeafMeta* __restrict__ meta, const uint8_t* __restrict__ subs, size_t subsStride,
                               const uint8_t* __restrict__ promptSubs, uint32_t promptLeaves, uint8_t* __restrict__ leaves, size_t leavesStride) {
    const size_t t = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= nLeaves * size_t(B)) return;
    const int b = int(t / nLeaves); const size_t L = t - size_t(b) * nLeaves;
    const LeafMeta m = meta[L];
    const uint32_t* sd = reinterpret_cast<const uint32_t*>((L < promptLeaves ? promptSubs : subs + size_t(b) * subsStride) + L * 64 * 32);
    const uint32_t words = 5u + 8u * m.subs, total = padded_words(words);
    Sha sha; sha_init(sha);
    uint32_t w[16];
    for (uint32_t i0 = 0; i0 < total; i0 += 16) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const uint32_t i = i0 + uint32_t(k);
            uint32_t v;
            if (i == 0) v = 0x56454c41u;              // "VELA"
            else if (i == 1) v = 0x2f6c6561u;         // "/lea"
            else if (i == 2) v = 0x662f7631u;         // "f/v1"
            else if (i == 3) v = m.node;
            else if (i == 4) v = m.leaf;
            else if (i < words) v = bswap(sd[i - 5]);
            else v = pad_word(i, words, total);
            w[k] = v;
        }
        sha_block(sha, w, uint32_t(B > 0));
    }
    sha_out(sha, leaves + size_t(b) * leavesStride + L * 32);
}

/** Fast UNet leaf digests: copies precomputed promptLeaves (0..promptLeaves-1) via uint4, hashes L >= promptLeaves. */
__global__ void leaf_digests_cached_k(int B, size_t nLeaves, const LeafMeta* __restrict__ meta, const uint8_t* __restrict__ subs, size_t subsStride,
                                      const uint8_t* __restrict__ promptLeavesBuf, uint32_t promptLeaves, uint8_t* __restrict__ leaves, size_t leavesStride) {
    const size_t t = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= nLeaves * size_t(B)) return;
    const int b = int(t / nLeaves); const size_t L = t - size_t(b) * nLeaves;
    uint8_t* dst = leaves + size_t(b) * leavesStride + L * 32;
    if (L < promptLeaves) {
        const uint4* s4 = reinterpret_cast<const uint4*>(promptLeavesBuf + L * 32);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        d4[0] = s4[0]; d4[1] = s4[1];
        return;
    }
    const LeafMeta m = meta[L];
    const uint32_t* sd = reinterpret_cast<const uint32_t*>(subs + size_t(b) * subsStride + L * 64 * 32);
    const uint32_t words = 5u + 8u * m.subs, total = padded_words(words);
    Sha sha; sha_init(sha);
    uint32_t w[16];
    for (uint32_t i0 = 0; i0 < total; i0 += 16) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const uint32_t i = i0 + uint32_t(k);
            uint32_t v;
            if (i == 0) v = 0x56454c41u;
            else if (i == 1) v = 0x2f6c6561u;
            else if (i == 2) v = 0x662f7631u;
            else if (i == 3) v = m.node;
            else if (i == 4) v = m.leaf;
            else if (i < words) v = bswap(sd[i - 5]);
            else v = pad_word(i, words, total);
            w[k] = v;
        }
        sha_block(sha, w, uint32_t(B > 0));
    }
    sha_out(sha, dst);
}

/** Scatter precomputed prompt-constant cross-attention K/V leaves into every sample's leaf array. */
__global__ void scatter_leaves_k(int B, const uint8_t* __restrict__ src, const uint32_t* __restrict__ idx, uint32_t nCross, uint8_t* __restrict__ leaves, size_t leavesStride) {
    const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nCross * uint32_t(B)) return;
    const uint32_t b = t / nCross, i = t - b * nCross;
    const uint32_t L = idx[i];
    const uint4* s4 = reinterpret_cast<const uint4*>(src + size_t(i) * 32);
    uint4* d4 = reinterpret_cast<uint4*>(leaves + size_t(b) * leavesStride + size_t(L) * 32);
    d4[0] = s4[0]; d4[1] = s4[1];
}
}  // namespace

void k_leaf_subs(cudaStream_t st, const int32_t* src, size_t sampleStride, int B, size_t R, size_t Cc, size_t ldr, size_t ldc,
                 uint32_t node, uint32_t leaf0, uint32_t leaves, uint8_t* subs, size_t subsStride) {
    const size_t count = R * Cc;
    const size_t lastVals = count - size_t(leaves - 1) * 65536;
    const uint32_t lastSubs = lastVals == 0 ? 1u : uint32_t((lastVals * 4 + 4095) / 4096);
    const uint32_t totalSubs = (leaves - 1) * 64 + lastSubs;
    const size_t threads = size_t(totalSubs) * B;
    leaf_subs_k<<<unsigned((threads + 127) / 128), 128, 0, st>>>(src, sampleStride, B, R, Cc, ldr, ldc, node, leaf0, totalSubs, subs, subsStride);
}
void k_leaf_subs_multi(cudaStream_t st, const LeafJobs& jobs, int B, uint8_t* subs, size_t subsStride) {
    if (jobs.n <= 0) return;
    LeafJobs tcFull, tcPair, chwLarge, chwSmall, generic;
    auto push = [](LeafJobs& dst, LeafJob j) {
        j.subBase = dst.threadsPerSample;
        dst.j[dst.n++] = j;
        dst.threadsPerSample += (j.totalSubs + 31u) & ~31u;
    };
    for (int i = 0; i < jobs.n; ++i) {
        const LeafJob& j = jobs.j[i];
        const size_t count = size_t(j.R) * size_t(j.Cc);
        const bool isTcFull = (j.ldc == 1u && j.ldr == j.Cc && (count & 1023u) == 0u &&
                               (reinterpret_cast<uintptr_t>(j.src) & 15u) == 0u && (j.sampleStride & 3u) == 0u);
        if (j.lut != nullptr) {
            if (!isTcFull) throw std::runtime_error("k_leaf_subs_multi: lut pair requires TC-full 16B-aligned job");
            push(tcPair, j);
            continue;
        }
        const bool isChwLarge = (!isTcFull && j.ldr == 1u && j.ldc == j.R && (j.R & 31u) == 0u &&
                                 j.Cc >= 1024u && (j.Cc & 1023u) == 0u);
        const bool isChwSmall = (!isTcFull && !isChwLarge && j.ldr == 1u && j.ldc == j.R &&
                                 j.Cc >= 16u && j.Cc < 1024u && (j.Cc & 15u) == 0u && (1024u % j.Cc) == 0u &&
                                 (j.R % (1024u / j.Cc)) == 0u);
        if (isTcFull) push(tcFull, j);
        else if (isChwLarge) push(chwLarge, j);
        else if (isChwSmall) push(chwSmall, j);
        else push(generic, j);
    }
    if (tcFull.n > 0) {
        const size_t th = size_t(tcFull.threadsPerSample) * B;
        leaf_subs_tc_full_k<<<unsigned((th + 127) / 128), 128, 0, st>>>(tcFull, B, subs, subsStride);
    }
    if (tcPair.n > 0) {
        const size_t th = size_t(tcPair.threadsPerSample) * B * 2u;   // 2 twin warps per 32 subs
        leaf_subs_tc_pair_k<<<unsigned((th + 127) / 128), 128, 0, st>>>(tcPair, B, subs, subsStride);
    }
    if (chwLarge.n > 0) {
        const size_t th = size_t(chwLarge.threadsPerSample) * B;
        leaf_subs_chw_large_k<<<unsigned((th + 127) / 128), 128, 0, st>>>(chwLarge, B, subs, subsStride);
    }
    if (chwSmall.n > 0) {
        const size_t th = size_t(chwSmall.threadsPerSample) * B;
        leaf_subs_chw_small_k<<<unsigned((th + 127) / 128), 128, 0, st>>>(chwSmall, B, subs, subsStride);
    }
    if (generic.n > 0) {
        const size_t th = size_t(generic.threadsPerSample) * B;
        leaf_subs_multi_k<<<unsigned((th + 127) / 128), 128, 0, st>>>(generic, B, subs, subsStride);
    }
}
void k_leaf_digests(cudaStream_t st, int B, size_t nLeaves, const LeafMeta* meta, const uint8_t* subs, size_t subsStride,
                    const uint8_t* promptSubs, uint32_t promptLeaves, uint8_t* leaves, size_t leavesStride) {
    const size_t threads = nLeaves * B;
    leaf_digests_k<<<unsigned((threads + 127) / 128), 128, 0, st>>>(B, nLeaves, meta, subs, subsStride, promptSubs, promptLeaves, leaves, leavesStride);
}
void k_leaf_digests_cached(cudaStream_t st, int B, size_t nLeaves, const LeafMeta* meta, const uint8_t* subs, size_t subsStride,
                           const uint8_t* promptLeavesBuf, uint32_t promptLeaves,
                           const uint8_t* crossLeavesBuf, const uint32_t* crossLeafIdx, uint32_t nCrossLeaves,
                           uint8_t* leaves, size_t leavesStride) {
    const size_t threads = nLeaves * B;
    leaf_digests_cached_k<<<unsigned((threads + 127) / 128), 128, 0, st>>>(B, nLeaves, meta, subs, subsStride, promptLeavesBuf, promptLeaves, leaves, leavesStride);
    if (nCrossLeaves > 0) {
        const size_t cth = size_t(nCrossLeaves) * B;
        scatter_leaves_k<<<unsigned((cth + 127) / 128), 128, 0, st>>>(B, crossLeavesBuf, crossLeafIdx, nCrossLeaves, leaves, leavesStride);
    }
}

// ---------------------------------------------------------------- self-test against a host implementation
namespace {
void be32(uint8_t* p, uint32_t v) { p[0] = uint8_t(v >> 24); p[1] = uint8_t(v >> 16); p[2] = uint8_t(v >> 8); p[3] = uint8_t(v); }
std::vector<uint8_t> hostLeaves(uint32_t node, const std::vector<int32_t>& vals) {
    const size_t n = leafCountOf(vals.size());
    std::vector<uint8_t> out(n * 32);
    for (size_t k = 0; k < n; ++k) {
        const size_t a = k * 65536, b = std::min(vals.size(), a + 65536), cnt = b - a;
        const size_t nsub = std::max<size_t>(1, (cnt * 4 + 4095) / 4096);
        Sha256 lh; const char tag[] = "VELA/leaf/v1"; lh.update(tag, 12); uint8_t h8[8]; be32(h8, node); be32(h8 + 4, uint32_t(k)); lh.update(h8, 8);
        for (size_t s = 0; s < nsub; ++s) {
            const size_t o = s * 1024, m = std::min<size_t>(1024, cnt - std::min(cnt, o));
            std::vector<uint8_t> raw(m * 4);
            for (size_t i = 0; i < m; ++i) { uint32_t u = uint32_t(vals[a + o + i]); raw[4 * i] = uint8_t(u); raw[4 * i + 1] = uint8_t(u >> 8); raw[4 * i + 2] = uint8_t(u >> 16); raw[4 * i + 3] = uint8_t(u >> 24); }
            Sha256 sh; uint8_t s8[8]; be32(s8, node); be32(s8 + 4, uint32_t(k * 64 + s)); sh.update(s8, 8); sh.update(raw.data(), raw.size());
            auto d = sh.digest(); lh.update(d.data(), 32);
        }
        auto d = lh.digest(); std::memcpy(&out[k * 32], d.data(), 32);
    }
    return out;
}
}  // namespace

void leafHashSelfTest(int device) {
    CUDA_CHECK(cudaSetDevice(device));
    struct Case { size_t R, Cc; bool transposed; };
    const Case cases[] = {{77, 1024, false}, {1, 1023, false}, {1, 1025, false}, {1, 65537, false}, {5, 4928, false},
                          {64, 1280, false}, {256, 1280, false}, {320, 4096, true}, {640, 1024, true}, {1280, 256, true},
                          {1280, 64, true}, {4, 4096, true}, {2560, 256, true}};
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    for (const Case& cs : cases) {
        const size_t count = cs.R * cs.Cc;
        std::vector<int32_t> logical(count), mem(count);
        for (auto& v : logical) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; v = int32_t(rng); }
        // memory layout: identity, or VIR [R=C, Cc=P] stored as [P, C]
        for (size_t r = 0; r < cs.R; ++r) for (size_t c = 0; c < cs.Cc; ++c) mem[cs.transposed ? c * cs.R + r : r * cs.Cc + c] = logical[r * cs.Cc + c];
        const uint32_t node = 298 + uint32_t(cs.R % 7);
        const auto ref = hostLeaves(node, logical);
        const size_t leaves = leafCountOf(count);
        std::vector<LeafMeta> meta;
        for (size_t k = 0; k < leaves; ++k) { size_t vals = std::min<size_t>(65536, count - k * 65536); meta.push_back({node, uint32_t(k), vals ? uint32_t((vals * 4 + 4095) / 4096) : 1u, 0}); }
        int32_t* dsrc = nullptr; uint8_t *dsubs = nullptr, *dleaves = nullptr; LeafMeta* dmeta = nullptr;
        const int B = 2;
        CUDA_CHECK(cudaMalloc(&dsrc, count * 4 * B)); CUDA_CHECK(cudaMalloc(&dsubs, leaves * 2048 * B)); CUDA_CHECK(cudaMalloc(&dleaves, leaves * 32 * B)); CUDA_CHECK(cudaMalloc(&dmeta, meta.size() * sizeof(LeafMeta)));
        for (int b = 0; b < B; ++b) CUDA_CHECK(cudaMemcpy(dsrc + b * count, mem.data(), count * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dmeta, meta.data(), meta.size() * sizeof(LeafMeta), cudaMemcpyHostToDevice));
        // Test both k_leaf_subs AND k_leaf_subs_multi (which exercises TC_FULL, CHW_LARGE, CHW_SMALL, and generic paths)
        for (int mode = 0; mode < 2; ++mode) {
            CUDA_CHECK(cudaMemset(dsubs, 0, leaves * 2048 * B));
            CUDA_CHECK(cudaMemset(dleaves, 0, leaves * 32 * B));
            if (mode == 0) {
                k_leaf_subs(nullptr, dsrc, count, B, cs.R, cs.Cc, cs.transposed ? 1 : cs.Cc, cs.transposed ? cs.R : 1, node, 0, uint32_t(leaves), dsubs, leaves * 2048);
            } else {
                LeafJobs lj;
                LeafJob j{}; j.src = dsrc; j.lut = nullptr; j.sampleStride = uint32_t(count); j.R = uint32_t(cs.R); j.Cc = uint32_t(cs.Cc);
                j.ldr = uint32_t(cs.transposed ? 1 : cs.Cc); j.ldc = uint32_t(cs.transposed ? cs.R : 1);
                j.node = node; j.leaf0 = 0; j.totalSubs = leafTotalSubs(count, uint32_t(leaves)); j.subBase = 0;
                lj.j[0] = j; lj.n = 1; lj.threadsPerSample = (j.totalSubs + 31u) & ~31u;
                k_leaf_subs_multi(nullptr, lj, B, dsubs, leaves * 2048);
            }
            k_leaf_digests(nullptr, B, leaves, dmeta, dsubs, leaves * 2048, nullptr, 0, dleaves, leaves * 32);
            CUDA_CHECK(cudaDeviceSynchronize()); CUDA_CHECK(cudaGetLastError());
            std::vector<uint8_t> got(leaves * 32 * B);
            CUDA_CHECK(cudaMemcpy(got.data(), dleaves, got.size(), cudaMemcpyDeviceToHost));
            for (int b = 0; b < B; ++b) if (std::memcmp(&got[b * leaves * 32], ref.data(), leaves * 32) != 0) {
                cudaFree(dsrc); cudaFree(dsubs); cudaFree(dleaves); cudaFree(dmeta);
                throw std::runtime_error("leaf hash self-test FAILED (mode " + std::to_string(mode) + "): R=" + std::to_string(cs.R) + " Cc=" + std::to_string(cs.Cc) + (cs.transposed ? " transposed" : "") + " sample " + std::to_string(b));
            }
        }
        cudaFree(dsrc); cudaFree(dsubs); cudaFree(dleaves); cudaFree(dmeta);
    }
    // Also verify twin-warp TC-pair raw + LUT activation hashing (including extrema and LUT boundary values)
    {
        const size_t R = 64, Cc = 1280, count = R * Cc, leaves = leafCountOf(count);
        const int B = 2;
        std::vector<int32_t> lut(2049), raw(count), act(count);
        for (int i = 0; i <= 2048; ++i) lut[i] = i * 32;
        for (size_t i = 0; i < count; ++i) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; raw[i] = int32_t(rng); }
        raw[0] = -2147483647 - 1; raw[1] = 2147483647; raw[2] = -(16 << 16) - 1; raw[3] = -(16 << 16); raw[4] = (16 << 16) - 1; raw[5] = (16 << 16); raw[6] = 0;
        for (size_t i = 0; i < count; ++i) {
            int64_t z = int64_t(raw[i]) + (16LL << 16);
            int lv = z < 0 ? 0 : (z >= (32LL << 16) ? 65536 : (lut[size_t(z >> 10)] + int(((int64_t(lut[size_t(z >> 10) + 1] - lut[size_t(z >> 10)]) * (z & 1023))) >> 10)));
            act[i] = int32_t(sat32((int64_t(raw[i]) * lv + 32768LL) >> 16));
        }
        const uint32_t n1 = 310, n2 = 311;
        const auto ref1 = hostLeaves(n1, raw), ref2 = hostLeaves(n2, act);
        std::vector<LeafMeta> meta;
        for (size_t k = 0; k < leaves; ++k) { size_t vals = std::min<size_t>(65536, count - k * 65536); meta.push_back({n1, uint32_t(k), uint32_t((vals * 4 + 4095) / 4096), 0}); }
        for (size_t k = 0; k < leaves; ++k) { size_t vals = std::min<size_t>(65536, count - k * 65536); meta.push_back({n2, uint32_t(k), uint32_t((vals * 4 + 4095) / 4096), 0}); }
        int32_t *dsrc = nullptr, *dlut = nullptr; uint8_t *dsubs = nullptr, *dleaves = nullptr; LeafMeta* dmeta = nullptr;
        CUDA_CHECK(cudaMalloc(&dsrc, count * 4 * B)); CUDA_CHECK(cudaMalloc(&dlut, lut.size() * 4));
        CUDA_CHECK(cudaMalloc(&dsubs, 2 * leaves * 2048 * B)); CUDA_CHECK(cudaMalloc(&dleaves, 2 * leaves * 32 * B));
        CUDA_CHECK(cudaMalloc(&dmeta, meta.size() * sizeof(LeafMeta)));
        for (int b = 0; b < B; ++b) CUDA_CHECK(cudaMemcpy(dsrc + b * count, raw.data(), count * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dlut, lut.data(), lut.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dmeta, meta.data(), meta.size() * sizeof(LeafMeta), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(dsubs, 0, 2 * leaves * 2048 * B));
        LeafJobs lj; LeafJob j{}; j.src = dsrc; j.lut = dlut; j.sampleStride = uint32_t(count); j.R = uint32_t(R); j.Cc = uint32_t(Cc);
        j.ldr = uint32_t(Cc); j.ldc = 1u; j.node = n1; j.leaf0 = 0; j.totalSubs = leafTotalSubs(count, uint32_t(leaves)); j.subBase = 0;
        j.node2 = n2; j.leaf0_2 = uint32_t(leaves);
        lj.j[0] = j; lj.n = 1; lj.threadsPerSample = (j.totalSubs + 31u) & ~31u;
        k_leaf_subs_multi(nullptr, lj, B, dsubs, 2 * leaves * 2048);
        k_leaf_digests(nullptr, B, 2 * leaves, dmeta, dsubs, 2 * leaves * 2048, nullptr, 0, dleaves, 2 * leaves * 32);
        CUDA_CHECK(cudaDeviceSynchronize()); CUDA_CHECK(cudaGetLastError());
        std::vector<uint8_t> got(2 * leaves * 32 * B);
        CUDA_CHECK(cudaMemcpy(got.data(), dleaves, got.size(), cudaMemcpyDeviceToHost));
        for (int b = 0; b < B; ++b) {
            const uint8_t* g = &got[b * 2 * leaves * 32];
            if (std::memcmp(g, ref1.data(), leaves * 32) != 0 || std::memcmp(g + leaves * 32, ref2.data(), leaves * 32) != 0) {
                cudaFree(dsrc); cudaFree(dlut); cudaFree(dsubs); cudaFree(dleaves); cudaFree(dmeta);
                throw std::runtime_error("leaf hash self-test FAILED (tc_pair_k) sample " + std::to_string(b));
            }
        }
        cudaFree(dsrc); cudaFree(dlut); cudaFree(dsubs); cudaFree(dleaves); cudaFree(dmeta);
    }
}
}  // namespace meow
