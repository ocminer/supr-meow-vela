#include "engine.h"
#include "gemm_hl.h"
#include "common.h"
#include <cstring>
#include <algorithm>
#include <stdexcept>

namespace meow {
// ------------------------------------------------------------------ DevModel
void* DevModel::dalloc(size_t n) { void* p = nullptr; CUDA_CHECK(cudaMalloc(&p, n)); allocs_.push_back(p); bytes += n; return p; }

void DevModel::load(int dev, const Poisd& model) {
    device = dev;
    CUDA_CHECK(cudaSetDevice(dev));
    auto up64 = [&](const std::vector<i64>& v) { i64* p = (i64*)dalloc(v.size() * 8); CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * 8, cudaMemcpyHostToDevice)); return p; };
    auto is3x3 = [](const std::string& n) {
        auto ends = [&](const char* s) { size_t l = std::strlen(s); return n.size() >= l && n.compare(n.size() - l, l, s) == 0; };
        return ends(".conv1") || ends(".conv2") || ends("conv_in") || ends("conv_out") || ends("downsamplers.0.conv") || ends("upsamplers.0.conv");
    };
    std::vector<int8_t> hbuf;
    for (const auto& kv : model.entries()) {
        const std::string& name = kv.first; const PoisdTensor& t = kv.second;
        if (t.dtype != 0 || name.size() < 2 || name.compare(name.size() - 2, 2, ".w") != 0 || t.dims.size() != 2) continue;
        std::string base = name.substr(0, name.size() - 2);
        if (base == "te.tok") continue;
        if (!model.has(base + ".m")) continue;
        Lin L; L.N = int(t.dims[0]); L.K = int(t.dims[1]); L.Np = int(align_up(L.N, 64)); L.Kp = int(align_up(L.K, 16)); L.conv3 = is3x3(base);
        const int8_t* w = model.i8(name);
        hbuf.assign(size_t(L.Np) * L.Kp, 0);
        std::vector<i64> wsum(L.Np, 0), m(L.Np, 1), s(L.Np, 0), b(L.Np, 0);
        auto mv = model.i32v(base + ".m"), sv = model.i32v(base + ".s"), bv = model.i32v(base + ".b");
        int C = L.conv3 ? L.K / 9 : 0;
        if (L.conv3 && C * 9 != L.K) throw std::runtime_error("conv weight K not multiple of 9: " + name);
        for (int n = 0; n < L.N; ++n) {
            const int8_t* row = w + size_t(n) * L.K; int8_t* dst = hbuf.data() + size_t(n) * L.Kp; i64 sum = 0;
            for (int k = 0; k < L.K; ++k) {
                int kk = L.conv3 ? ((k % 9) * C + k / 9) : k;     // tap-major permutation for im2col
                dst[kk] = row[k]; sum += row[k];
            }
            wsum[n] = sum; m[n] = mv[n]; s[n] = sv[n]; b[n] = bv[n];
        }
        L.w = (int8_t*)dalloc(hbuf.size()); CUDA_CHECK(cudaMemcpy(L.w, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice));
        L.wsum = up64(wsum); L.m = up64(m); L.s = up64(s); L.b = up64(b);
        { std::vector<int32_t> c(size_t(L.Np) * 4); for (int n = 0; n < L.Np; ++n) { c[4 * n] = int32_t(m[n]); c[4 * n + 1] = int32_t(s[n]); c[4 * n + 2] = int32_t(b[n]); c[4 * n + 3] = int32_t(wsum[n]); }
          L.cst = (int4*)dalloc(c.size() * 4); CUDA_CHECK(cudaMemcpy(L.cst, c.data(), c.size() * 4, cudaMemcpyHostToDevice)); }
        lins_[base] = L;
    }
    for (const auto& kv : model.entries()) {
        const std::string& name = kv.first;
        if (name.size() < 2 || name.compare(name.size() - 2, 2, ".g") != 0) continue;
        std::string base = name.substr(0, name.size() - 2);
        if (!model.has(base + ".beta") || !model.has(base + ".eps")) continue;
        Norm nm; auto g = model.i32v(name); auto bt = model.i32v(base + ".beta"); nm.C = int(g.size()); nm.g = up64(g); nm.beta = up64(bt); nm.den = model.i32s(base + ".eps");
        { std::vector<int32_t> h(g.begin(), g.end()); nm.g32 = (int32_t*)dalloc(h.size() * 4); CUDA_CHECK(cudaMemcpy(nm.g32, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
          std::vector<int32_t> hb(bt.begin(), bt.end()); nm.beta32 = (int32_t*)dalloc(hb.size() * 4); CUDA_CHECK(cudaMemcpy(nm.beta32, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice)); }
        norms_[base] = nm;
    }
    lutSigmoid = up64(model.i32v("lut.sigmoid")); lutPhi = up64(model.i32v("lut.phi"));
    { auto up32 = [&](const std::vector<i64>& v) { std::vector<int32_t> h(v.begin(), v.end()); int32_t* p = (int32_t*)dalloc(h.size() * 4); CUDA_CHECK(cudaMemcpy(p, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); return p; };
      lutSigmoid32 = up32(model.i32v("lut.sigmoid")); lutPhi32 = up32(model.i32v("lut.phi")); } lutExp = up64(model.i32v("lut.exp")); lutGauss = up64(model.i32v("lut.gauss"));
    tePos = up64(model.i32v("te.pos")); tokM = up64(model.i32v("te.tok.m")); tokS = up64(model.i32v("te.tok.s"));
    const PoisdTensor& tw = model.get("te.tok.w"); tokW = (int8_t*)dalloc(tw.bytes()); CUDA_CHECK(cudaMemcpy(tokW, model.i8("te.tok.w"), tw.bytes(), cudaMemcpyHostToDevice));
    cSig = model.i32s("c.sig"); cCin = model.i32s("c.cin");
    // merged projections: one GEMM instead of three / two
    std::vector<std::string> blocks;
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 2; ++j) blocks.push_back("unet.down_blocks." + std::to_string(i) + ".attentions." + std::to_string(j));
    blocks.push_back("unet.mid_block.attentions.0");
    for (int i = 1; i < 4; ++i) for (int j = 0; j < 3; ++j) blocks.push_back("unet.up_blocks." + std::to_string(i) + ".attentions." + std::to_string(j));
    for (auto& bl : blocks) { std::string b = bl + ".transformer_blocks.0"; mergeLins(b + ".attn1.to_qkv", {b + ".attn1.to_q", b + ".attn1.to_k", b + ".attn1.to_v"}); mergeLins(b + ".ff.net.0.proj.ag", {b + ".ff.net.0.proj.a", b + ".ff.net.0.proj.g"}); mergeLins(b + ".ff.net.0.proj.agi", {b + ".ff.net.0.proj.a", b + ".ff.net.0.proj.g"}, true); }
    for (int l = 0; l < 23; ++l) { std::string p = "te.layers." + std::to_string(l); mergeLins(p + ".self_attn.qkv", {p + ".self_attn.q_proj", p + ".self_attn.k_proj", p + ".self_attn.v_proj"}); }
}
void DevModel::mergeLins(const std::string& name, const std::vector<std::string>& parts, bool interleave) {
    std::vector<const Lin*> ls; int N = 0, K = -1;
    for (auto& pn : parts) { auto it = lins_.find(pn); if (it == lins_.end()) return; ls.push_back(&it->second); N += it->second.N; if (K < 0) K = it->second.K; else if (K != it->second.K) throw std::runtime_error("mergeLins: K mismatch"); }
    Lin L; L.N = N; L.K = K; L.Np = int(align_up(N, 64)); L.Kp = ls[0]->Kp; L.conv3 = false;
    L.w = (int8_t*)dalloc(size_t(L.Np) * L.Kp); CUDA_CHECK(cudaMemset(L.w, 0, size_t(L.Np) * L.Kp));
    L.wsum = (i64*)dalloc(size_t(L.Np) * 8); L.m = (i64*)dalloc(size_t(L.Np) * 8); L.s = (i64*)dalloc(size_t(L.Np) * 8); L.b = (i64*)dalloc(size_t(L.Np) * 8);
    std::vector<i64> ones(L.Np, 1), zeros(L.Np, 0);
    CUDA_CHECK(cudaMemcpy(L.m, ones.data(), size_t(L.Np) * 8, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(L.s, zeros.data(), size_t(L.Np) * 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(L.b, zeros.data(), size_t(L.Np) * 8, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(L.wsum, zeros.data(), size_t(L.Np) * 8, cudaMemcpyHostToDevice));
    int off = 0;
    if (interleave) {
        const int P = int(ls.size()); const int Ni = ls[0]->N;
        for (int i = 0; i < P; ++i) {
            const Lin* p = ls[i]; if (p->N != Ni) throw std::runtime_error("mergeLins interleave: N mismatch");
            CUDA_CHECK(cudaMemcpy2D(L.w + size_t(i) * L.Kp, size_t(P) * L.Kp, p->w, L.Kp, L.Kp, Ni, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy2D(L.wsum + i, size_t(P) * 8, p->wsum, 8, 8, Ni, cudaMemcpyDeviceToDevice)); CUDA_CHECK(cudaMemcpy2D(L.m + i, size_t(P) * 8, p->m, 8, 8, Ni, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy2D(L.s + i, size_t(P) * 8, p->s, 8, 8, Ni, cudaMemcpyDeviceToDevice)); CUDA_CHECK(cudaMemcpy2D(L.b + i, size_t(P) * 8, p->b, 8, 8, Ni, cudaMemcpyDeviceToDevice));
        }
    } else for (const Lin* p : ls) {
        CUDA_CHECK(cudaMemcpy(L.w + size_t(off) * L.Kp, p->w, size_t(p->N) * L.Kp, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(L.wsum + off, p->wsum, size_t(p->N) * 8, cudaMemcpyDeviceToDevice)); CUDA_CHECK(cudaMemcpy(L.m + off, p->m, size_t(p->N) * 8, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(L.s + off, p->s, size_t(p->N) * 8, cudaMemcpyDeviceToDevice)); CUDA_CHECK(cudaMemcpy(L.b + off, p->b, size_t(p->N) * 8, cudaMemcpyDeviceToDevice));
        off += p->N;
    }
    { std::vector<i64> hm(L.Np), hs(L.Np), hb(L.Np), hw(L.Np); std::vector<int32_t> c(size_t(L.Np) * 4);
      CUDA_CHECK(cudaMemcpy(hm.data(), L.m, size_t(L.Np) * 8, cudaMemcpyDeviceToHost)); CUDA_CHECK(cudaMemcpy(hs.data(), L.s, size_t(L.Np) * 8, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hb.data(), L.b, size_t(L.Np) * 8, cudaMemcpyDeviceToHost)); CUDA_CHECK(cudaMemcpy(hw.data(), L.wsum, size_t(L.Np) * 8, cudaMemcpyDeviceToHost));
      for (int n = 0; n < L.Np; ++n) { c[4 * n] = int32_t(hm[n]); c[4 * n + 1] = int32_t(hs[n]); c[4 * n + 2] = int32_t(hb[n]); c[4 * n + 3] = int32_t(hw[n]); }
      L.cst = (int4*)dalloc(c.size() * 4); CUDA_CHECK(cudaMemcpy(L.cst, c.data(), c.size() * 4, cudaMemcpyHostToDevice)); }
    lins_[name] = L;
}
const Lin& DevModel::lin(const std::string& n) const { auto it = lins_.find(n); if (it == lins_.end()) throw std::runtime_error("no linear " + n); return it->second; }
const Norm& DevModel::norm(const std::string& n) const { auto it = norms_.find(n); if (it == norms_.end()) throw std::runtime_error("no norm " + n); return it->second; }

// ------------------------------------------------------------------ Arena / Engine
void* Arena::alloc(size_t n) {
    n = align_up(n, 256);
    if (off + n > cap) throw std::runtime_error("arena exhausted (" + std::to_string((off + n) >> 20) + " MiB needed, " + std::to_string(cap >> 20) + " MiB reserved) — lower --batch or raise --mem");
    void* p = base + off; off += n; peak = std::max(peak, off); return p;
}
void* Engine::palloc(size_t n) { void* p = nullptr; CUDA_CHECK(cudaMalloc(&p, n)); persist_.push_back(p); return p; }
Tensor Engine::talloc(int B, int T, int C) { Tensor t; t.B = B; t.T = T; t.C = C; t.d = (int32_t*)arena_.alloc(t.n() * 4); return t; }

Engine::Engine(const DevModel& dm, const EngineConfig& cfg) : dm_(dm), cfg_(cfg) {
    CUDA_CHECK(cudaSetDevice(dm.device));
    if (cfg_.customGemmMaxK < 0) {   // measured on whole attempts: Ada and consumer Blackwell gain up to 1 % from the custom GEMM on the deep convolutions, the A100 loses 2 %
        cudaDeviceProp prop{}; CUDA_CHECK(cudaGetDeviceProperties(&prop, dm.device));
        cfg_.customGemmMaxK = ((prop.major == 8 && prop.minor >= 9) || prop.major == 12) ? 3072 : 1536;
    }
    CUDA_CHECK(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking));
    gemm_.init(cfg.gemmWorkspace);
    size_t freeB = 0, totB = 0; CUDA_CHECK(cudaMemGetInfo(&freeB, &totB));
    arena_.cap = cfg.arenaBytes ? cfg.arenaBytes : (freeB > (1536u << 20) ? freeB - (1024u << 20) : freeB / 2);
    arena_.base = (uint8_t*)palloc(arena_.cap);
    int B = cfg.batch;
    dSeeds_ = (uint8_t*)palloc(32 * B); dOut_ = (uint8_t*)palloc(32768 * B);
    dNoise_ = (int32_t*)palloc(size_t(B) * 16384 * 4); dX_ = (int32_t*)palloc(size_t(B) * 16384 * 4); dEps_ = (int32_t*)palloc(size_t(B) * 16384 * 4);
    dIds_ = (int32_t*)palloc(96 * 4);
    CUDA_CHECK(cudaHostAlloc((void**)&hSeeds_, 32 * B, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc((void**)&hOut_, 32768 * B, cudaHostAllocDefault));
    CUDA_CHECK(cudaEventCreate(&ev0_));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev1_, cudaEventBlockingSync));
    // Fork-M leaf mode: per-leaf metadata, the prompt-constant sub-digest buffer (text encoder nodes), slot buffers on demand
    lg_ = cfg.leafGraph;
    if (lg_) {
        if (lg_->nodes() == 0 || lg_->unetStart() == 0) throw std::runtime_error("leaf mode: empty VIR graph");
        const auto& meta = lg_->leafMeta();
        dMeta_ = (LeafMeta*)palloc(meta.size() * sizeof(LeafMeta));
        CUDA_CHECK(cudaMemcpy(dMeta_, meta.data(), meta.size() * sizeof(LeafMeta), cudaMemcpyHostToDevice));
        promptLeaves_ = lg_->node(lg_->unetStart()).leaf0;
        subsStride_ = lg_->leafCount() * 64 * 32; leavesStride_ = lg_->leafCount() * 32;
        promptSubs_ = (uint8_t*)palloc(size_t(promptLeaves_) * 64 * 32);
        dPromptLeaves_ = (uint8_t*)palloc(size_t(promptLeaves_) * 32);
        CUDA_CHECK(cudaStreamCreateWithFlags(&hst_, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&evFork_, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&evJoin_, cudaEventDisableTiming));
        // Identify the 32 prompt-constant cross-attention K/V nodes in UNet ([77, C] VIR_GEMM) for once-per-prompt leaf caching
        crossNodeIds_.clear();
        std::vector<LeafMeta> cmeta; std::vector<uint32_t> cidx;
        for (size_t i = lg_->unetStart(); i < lg_->nodes(); ++i) {
            const VirNode& nd = lg_->node(i);
            if (nd.op == VIR_GEMM && nd.dims.size() == 2 && nd.dims[0] == 77) {
                crossNodeIds_.push_back(uint32_t(i));
                for (uint32_t k = 0; k < nd.leaves; ++k) {
                    cmeta.push_back(meta[nd.leaf0 + k]);
                    cidx.push_back(nd.leaf0 + k);
                }
            }
        }
        if (crossNodeIds_.size() == 32 && !cmeta.empty()) {
            crossCached_ = true;
            nCrossLeaves_ = uint32_t(cmeta.size());
            dCrossMeta_ = (LeafMeta*)palloc(cmeta.size() * sizeof(LeafMeta));
            dCrossLeafIdx_ = (uint32_t*)palloc(cidx.size() * sizeof(uint32_t));
            dCrossSubs_ = (uint8_t*)palloc(size_t(nCrossLeaves_) * 64 * 32);
            dCrossLeaves_ = (uint8_t*)palloc(size_t(nCrossLeaves_) * 32);
            CUDA_CHECK(cudaMemcpy(dCrossMeta_, cmeta.data(), cmeta.size() * sizeof(LeafMeta), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dCrossLeafIdx_, cidx.data(), cidx.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        }
        // Ping-pong scratch arenas for zero-stall overlap between UNet blocks and leaf hashing (when VRAM allows)
        const size_t scCap = size_t(B) * (200u << 20);
        if (arena_.cap >= scCap * 2 + size_t(B) * (232u << 20)) {
            arena_.cap -= 2 * scCap;
            scratch_[0].base = arena_.base + arena_.cap; scratch_[0].cap = scCap;
            scratch_[1].base = scratch_[0].base + scCap; scratch_[1].cap = scCap;
            CUDA_CHECK(cudaEventCreateWithFlags(&evJoinS_[0], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&evJoinS_[1], cudaEventDisableTiming));
            usePingPong_ = true;
        }
    }
}
void Engine::ensureLeafBuffers(int slot) {
    if (!lg_ || subsS_[slot]) return;
    const int B = cfg_.batch;
    subsS_[slot] = (uint8_t*)palloc(size_t(B) * subsStride_);
    leavesS_[slot] = (uint8_t*)palloc(size_t(B) * leavesStride_);
    CUDA_CHECK(cudaHostAlloc((void**)&hLeavesS_[slot], size_t(B) * leavesStride_, cudaHostAllocDefault));
}
void Engine::hashNode(uint16_t op, std::vector<uint32_t> dims, const int32_t* d, size_t sampleStride, size_t ldr, size_t ldc, int B) {
    if (!lg_) return;
    if (cur_ >= lg_->nodes()) throw std::runtime_error("leaf plan: more engine outputs than VIR nodes (at " + std::string(virOpName(op)) + ")");
    const VirNode& n = lg_->node(cur_);
    if (n.op != op || n.dims != dims) {
        auto ds = [](const std::vector<uint32_t>& v) { std::string s = "["; for (size_t i = 0; i < v.size(); ++i) { if (i) s += ","; s += std::to_string(v[i]); } return s + "]"; };
        throw std::runtime_error("leaf plan mismatch at VIR node " + std::to_string(cur_) + ": graph has " + virOpName(n.op) + ds(n.dims) + ", engine produced " + virOpName(op) + ds(dims));
    }
    if (!d) throw std::runtime_error("leaf plan: no buffer for VIR node " + std::to_string(cur_));
    size_t Cc = 1; for (size_t i = 1; i < dims.size(); ++i) Cc *= dims[i];
    LeafJob j{}; j.src = d; j.lut = nullptr; j.sampleStride = teHash_ ? 0u : uint32_t(sampleStride); j.R = dims[0]; j.Cc = uint32_t(Cc); j.ldr = uint32_t(ldr); j.ldc = uint32_t(ldc);
    j.node = uint32_t(cur_); j.leaf0 = n.leaf0; j.totalSubs = leafTotalSubs(n.count, n.leaves); j.subBase = 0;
    (void)B;
    pending_.push_back(j);
    if (int(pending_.size()) >= LEAF_JOBS_MAX) flushLeaves();
    ++cur_;
}
void Engine::hashTCPairLut(uint16_t op1, uint16_t op2, int T, int C, const int32_t* d, const int32_t* lut, int B, int ldRow, size_t sampleStride) {
    if (!lg_) return;
    const std::vector<uint32_t> dims = {uint32_t(T), uint32_t(C)};
    if (cur_ + 1 >= lg_->nodes()) throw std::runtime_error("leaf plan: more engine outputs than VIR nodes (at pair)");
    const VirNode& n1 = lg_->node(cur_);
    const VirNode& n2 = lg_->node(cur_ + 1);
    if (n1.op != op1 || n1.dims != dims || n2.op != op2 || n2.dims != dims)
        throw std::runtime_error("leaf plan mismatch at VIR pair node " + std::to_string(cur_));
    if (!d || !lut) throw std::runtime_error("leaf plan: null buffer/lut for VIR pair node " + std::to_string(cur_));
    LeafJob j{}; j.src = d; j.lut = lut; j.sampleStride = teHash_ ? 0u : uint32_t(sampleStride);
    j.R = uint32_t(T); j.Cc = uint32_t(C); j.ldr = uint32_t(ldRow); j.ldc = 1u;
    j.node = uint32_t(cur_); j.leaf0 = n1.leaf0; j.totalSubs = leafTotalSubs(n1.count, n1.leaves); j.subBase = 0;
    j.node2 = uint32_t(cur_ + 1); j.leaf0_2 = n2.leaf0;
    (void)B;
    pending_.push_back(j);
    if (int(pending_.size()) >= LEAF_JOBS_MAX) flushLeaves();
    cur_ += 2;
}
void Engine::flushLeaves() {
    if (pending_.empty()) return;
    LeafJobs jobs; unsigned base = 0;
    for (size_t i = 0; i < pending_.size(); ++i) { jobs.j[i] = pending_[i]; jobs.j[i].subBase = base; base += (pending_[i].totalSubs + 31u) & ~31u; }   // 32-aligned: a warp never straddles jobs
    jobs.n = int(pending_.size()); jobs.threadsPerSample = base;
    CUDA_CHECK(cudaEventRecord(evFork_, st_));
    CUDA_CHECK(cudaStreamWaitEvent(hst_, evFork_, 0));
    k_leaf_subs_multi(hst_, jobs, teHash_ ? 1 : cfg_.batch, teHash_ ? promptSubs_ : subsS_[curSlot_], teHash_ ? 0 : subsStride_);
    if (inScratch_) {
        CUDA_CHECK(cudaEventRecord(evJoinS_[curScSlot_], hst_));
        pendJoinS_[curScSlot_] = true;
    } else if (scAccum_) {
        CUDA_CHECK(cudaEventRecord(evJoinS_[scSlot_], hst_));
        pendJoinS_[scSlot_] = true;
        scSlot_ ^= 1;
        scAccum_ = false;
    } else {
        CUDA_CHECK(cudaEventRecord(evJoin_, hst_));
        pendingJoin_ = true;
    }
    pending_.clear();
}
void Engine::joinLeaves() {
    if (pendingJoin_) {
        CUDA_CHECK(cudaStreamWaitEvent(st_, evJoin_, 0));
        pendingJoin_ = false;
    }
    if (!inScratch_) {
        for (int i = 0; i < 2; ++i) {
            if (pendJoinS_[i]) {
                CUDA_CHECK(cudaStreamWaitEvent(st_, evJoinS_[i], 0));
                pendJoinS_[i] = false;
            }
        }
        scAccum_ = false;
    }
}
void Engine::enterScratch(size_t estBytes) {
    if (!usePingPong_) return;
    if (scAccum_ && (estBytes == 0 || scratch_[scSlot_].off + estBytes > scratch_[scSlot_].cap || int(pending_.size()) + 18 >= LEAF_JOBS_MAX)) {
        if (!pending_.empty()) {
            flushLeaves();
        } else {
            scSlot_ ^= 1;
            scAccum_ = false;
        }
    }
    const int s = scSlot_;
    if (!scAccum_) {
        if (pendJoinS_[s]) {
            CUDA_CHECK(cudaStreamWaitEvent(st_, evJoinS_[s], 0));
            pendJoinS_[s] = false;
        }
        scratch_[s].reset();
        scAccum_ = true;
    }
    std::swap(arena_, scratch_[s]);
    inScratch_ = true;
    curScSlot_ = s;
}
void Engine::exitScratch(bool forceFlush) {
    if (!usePingPong_) return;
    const size_t used = arena_.off;
    const size_t cap = arena_.cap;
    const bool doFlush = forceFlush || used >= (cap >> 1) || int(pending_.size()) >= 30;
    if (doFlush) {
        flushLeaves();
        std::swap(arena_, scratch_[curScSlot_]);
        inScratch_ = false;
        scSlot_ ^= 1;
        scAccum_ = false;
    } else {
        std::swap(arena_, scratch_[curScSlot_]);
        inScratch_ = false;
    }
}
Engine::~Engine() {
    cudaStreamSynchronize(st_);
    if (gexec_) cudaGraphExecDestroy(gexec_);
    for (int i = 0; i < 2; ++i) { if (gexecS_[i]) cudaGraphExecDestroy(gexecS_[i]); if (evDone_[i]) cudaEventDestroy(evDone_[i]); }
    if (hSeedsS_[1]) cudaFreeHost(hSeedsS_[1]); if (hOutS_[1]) cudaFreeHost(hOutS_[1]);
    for (int i = 0; i < 2; ++i) if (hLeavesS_[i]) cudaFreeHost(hLeavesS_[i]);
    if (hst_) { cudaStreamSynchronize(hst_); cudaStreamDestroy(hst_); }
    if (evFork_) cudaEventDestroy(evFork_); if (evJoin_) cudaEventDestroy(evJoin_);
    for (int i = 0; i < 2; ++i) if (evJoinS_[i]) cudaEventDestroy(evJoinS_[i]);
    for (void* p : persist_) cudaFree(p);
    if (hSeeds_) cudaFreeHost(hSeeds_); if (hOut_) cudaFreeHost(hOut_);
    if (ev0_) cudaEventDestroy(ev0_); if (ev1_) cudaEventDestroy(ev1_);
    if (st_) cudaStreamDestroy(st_);
}

// ------------------------------------------------------------------ ops
QuantIn Engine::qalloc(int B, int T, int K) {
    QuantIn q; q.B = B; q.T = T; q.K = K; q.Kp = int(align_up(K, 16)); q.Mp = int(align_up(B * T, 64));
    q.hi = (int8_t*)arena_.alloc(size_t(2) * q.Mp * q.Kp); q.lo = q.hi + size_t(q.Mp) * q.Kp;      // stacked [hi; lo] -> one GEMM
    q.e = (int32_t*)arena_.alloc(size_t(q.Mp) * 4);
    return q;
}
Tensor Engine::linQ(const QuantIn& q, const Lin& L, int32_t* out, const int32_t* residual, int32_t* pre) {
    if (q.K != L.K || q.Kp != L.Kp) throw std::runtime_error("linQ: K mismatch " + std::to_string(q.K) + " vs " + std::to_string(L.K));
    int rows = q.rows(), Mp = q.Mp;
    Tensor y; y.B = q.B; y.T = q.T; y.C = L.N; y.d = out ? out : (int32_t*)arena_.alloc(y.n() * 4);
    if (useHl(L)) {
        if (!pre) { k_gemm_hl(st_, q.hi, q.lo, L.Kp, Mp, rows, L.w, L.Kp, L.Np, L.N, L.Kp, L.cst, q.e, y.d, L.N, residual); return y; }
        ASrc A; A.src = SRC_I8; A.hi = q.hi; A.lo = q.lo; A.ld8 = L.Kp; A.e = q.e;
        AEpi E; E.epi = EPI_PLAIN; E.Y = y.d; E.ldy = L.N; E.residual = residual; E.Y0 = pre;
        k_gemm_hl2(st_, A, Mp, rows, L.w, L.Kp, L.Np, L.N, L.Kp, L.cst, E);
        return y;
    }
    size_t mk = arena_.mark();
    int32_t* Chi = (int32_t*)arena_.alloc(size_t(2) * Mp * L.Np * 4); int32_t* Clo = Chi + size_t(Mp) * L.Np;
    gemm_.run(st_, q.hi, L.Kp, 0, L.w, L.Kp, 0, Chi, L.Np, 0, 2 * Mp, L.Np, L.Kp);
    k_epilogue(st_, Chi, Clo, rows, L.N, L.Np, L.cst, q.e, y.d, L.N, residual, nullptr, 0, pre);
    arena_.release(mk);
    return y;
}
GnStat* Engine::gnAlloc(int B) { GnStat* g = (GnStat*)arena_.alloc(sizeof(GnStat) * B * 32); k_gn_init(st_, g, B * 32); return g; }
uint32_t* Engine::rowmaxAlloc(int rows) { uint32_t* p = (uint32_t*)arena_.alloc(size_t(rows) * 4); cudaMemsetAsync(p, 0, size_t(rows) * 4, st_); return p; }
Tensor Engine::linX(const Tensor& x, const Lin& L, int32_t* out, const int32_t* residual, int epi, bool wantRowmax, GnStat* gnOut, int32_t** pre) {
    const size_t sideN = size_t(x.B) * x.T * L.N;
    if (!(cfg_.fusedLoader && x.rowmax && useHl(L) && L.K % 16 == 0)) {
        if (epi == EPI_GELU) {
            if (pre && lg_) {    // leaf mode: the GEMM value (VIR GEMM node) and the activation (LUT_ACT node) are separate buffers
                Tensor p = lin(x, L, nullptr, nullptr); *pre = p.d;
                Tensor y; y.B = x.B; y.T = x.T; y.C = L.N; y.d = out ? out : (int32_t*)arena_.alloc(y.n() * 4);
                k_act2(st_, y.d, p.d, y.n(), dm_.lutPhi32); return y;
            }
            Tensor y = lin(x, L, out, residual); k_act(st_, y.d, y.n(), dm_.lutPhi32); return y;
        }
        if (pre) { *pre = side(sideN); return lin(x, L, out, residual, *pre); }
        return lin(x, L, out, residual);
    }
    int rows = x.B * x.T, Mp = int(align_up(rows, 64));
    Tensor y; y.B = x.B; y.T = x.T; y.C = L.N; y.d = out ? out : (int32_t*)arena_.alloc(y.n() * 4);
    if (wantRowmax) y.rowmax = rowmaxAlloc(rows);
    if (gnOut && epi == EPI_PLAIN && gnFusable(x.T, L.N)) y.gnst = gnOut;
    ASrc A; A.src = SRC_X32; A.x = x.d; A.ldx = x.C; A.rowmax = x.rowmax; A.K = L.K;
    AEpi E; E.epi = epi; E.Y = y.d; E.ldy = L.N; E.residual = residual; E.Lphi = dm_.lutPhi32; E.rowmax = y.rowmax; E.gnstat = y.gnst; E.gnT = x.T;
    if (pre) { *pre = side(sideN); E.Y0 = *pre; }
    k_gemm_hl2(st_, A, Mp, rows, L.w, L.Kp, L.Np, L.N, L.Kp, L.cst, E);
    return y;
}
bool Engine::useHl(const Lin& L) const { return cfg_.customGemmMaxK > 0 && L.Kp <= cfg_.customGemmMaxK && gemm_hl_supported(64, L.Np, L.Kp); }
Tensor Engine::lin(const Tensor& x, const Lin& L, int32_t* out, const int32_t* residual, int32_t* pre) {
    if (x.C != L.K) throw std::runtime_error("lin: K mismatch " + std::to_string(x.C) + " vs " + std::to_string(L.K));
    size_t mk = arena_.mark();
    Tensor y; y.B = x.B; y.T = x.T; y.C = L.N; y.d = out ? out : (int32_t*)arena_.alloc(y.n() * 4);
    size_t mk2 = arena_.mark();
    QuantIn q = qalloc(x.B, x.T, x.C);
    k_quant_rows(st_, x.d, q.rows(), L.K, L.K, q.hi, q.lo, q.e, L.Kp);
    linQ(q, L, y.d, residual, pre);
    arena_.release(mk2); (void)mk;
    return y;
}
void Engine::linQ3(const QuantIn& q, const Lin& L, int Cs, Tensor& y0, Tensor& y1, Tensor& y2) {
    if (q.K != L.K || L.N != 3 * Cs) throw std::runtime_error("linQ3: shape mismatch");
    int rows = q.rows(), Mp = q.Mp;
    y0 = talloc(q.B, q.T, Cs); y1 = talloc(q.B, q.T, Cs); y2 = talloc(q.B, q.T, Cs);
    if (useHl(L) && Cs % 8 == 0) { k_gemm_hl(st_, q.hi, q.lo, L.Kp, Mp, rows, L.w, L.Kp, L.Np, L.N, L.Kp, L.cst, q.e, y0.d, Cs, nullptr, EPI_SPLIT3, Cs, y1.d, y2.d); return; }
    size_t mk = arena_.mark();
    int32_t* Chi = (int32_t*)arena_.alloc(size_t(2) * Mp * L.Np * 4); int32_t* Clo = Chi + size_t(Mp) * L.Np;
    gemm_.run(st_, q.hi, L.Kp, 0, L.w, L.Kp, 0, Chi, L.Np, 0, 2 * Mp, L.Np, L.Kp);
    k_epilogue_split(st_, Chi, Clo, rows, L.N, L.Np, L.cst, q.e, Cs, y0.d, y1.d, y2.d);
    arena_.release(mk);
}
QuantIn Engine::linQGegluQ(const QuantIn& q, const Lin& L, int F, const Lin* Li) {
    if (q.K != L.K || L.N != 2 * F) throw std::runtime_error("linQGegluQ: shape mismatch");
    int rows = q.rows(), Mp = q.Mp;
    QuantIn out = qalloc(q.B, q.T, F);
    size_t mk = arena_.mark();
    if (Li && useHl(*Li)) {                       // interleaved a|g weights: GEGLU in the GEMM epilogue, then row quantisation
        int32_t* v = (int32_t*)arena_.alloc(size_t(Mp) * F * 4);
        k_gemm_hl(st_, q.hi, q.lo, Li->Kp, Mp, rows, Li->w, Li->Kp, Li->Np, Li->N, Li->Kp, Li->cst, q.e, v, F, nullptr, EPI_GEGLU, 0, nullptr, nullptr, dm_.lutPhi32);
        k_quant_rows(st_, v, rows, F, F, out.hi, out.lo, out.e, out.Kp);
        arena_.release(mk);
        return out;
    }
    int32_t* Chi = (int32_t*)arena_.alloc(size_t(2) * Mp * L.Np * 4); int32_t* Clo = Chi + size_t(Mp) * L.Np;
    gemm_.run(st_, q.hi, L.Kp, 0, L.w, L.Kp, 0, Chi, L.Np, 0, 2 * Mp, L.Np, L.Kp);
    k_epilogue_geglu_q(st_, Chi, Clo, rows, F, L.Np, L.cst, q.e, dm_.lutPhi32, out.hi, out.lo, out.e, out.Kp);
    arena_.release(mk);
    return out;
}
Tensor Engine::gegluX(const QuantIn& q, const Lin& Li, int F, int32_t** a, int32_t** g, int32_t** ge) {
    int rows = q.rows(), Mp = q.Mp;
    Tensor v; v.B = q.B; v.T = q.T; v.C = F; v.d = (int32_t*)arena_.alloc(size_t(Mp) * F * 4); v.rowmax = rowmaxAlloc(rows);
    ASrc A; A.src = SRC_I8; A.hi = q.hi; A.lo = q.lo; A.ld8 = Li.Kp; A.e = q.e;
    AEpi E; E.epi = EPI_GEGLU; E.Y = v.d; E.ldy = F; E.Lphi = dm_.lutPhi32; E.rowmax = v.rowmax;
    if (a && lg_) {
        *a = side(size_t(Mp) * F); *g = side(size_t(Mp) * F); E.Ya = *a; E.Yg = *g;
        if (ge) { *ge = side(size_t(Mp) * F); E.Yge = *ge; }
    }
    k_gemm_hl2(st_, A, Mp, rows, Li.w, Li.Kp, Li.Np, Li.N, Li.Kp, Li.cst, E);
    return v;
}
QuantIn Engine::layernormQ(const Tensor& x, const Norm& nm, int32_t** pre) {
    if (nm.C != x.C) throw std::runtime_error("layernormQ: C mismatch");
    QuantIn q = qalloc(x.B, x.T, x.C);
    int32_t* y0 = pre ? (*pre = side(x.n())) : nullptr;
    k_lnorm_q(st_, x.d, q.rows(), x.C, nm.g32, nm.beta32, nm.den, q.hi, q.lo, q.e, q.Kp, y0);
    return q;
}
QuantIn Engine::groupnormQ(const Tensor& x, const Norm& nm, int32_t** pre) {
    if (nm.C != x.C) throw std::runtime_error("groupnormQ: C mismatch");
    QuantIn q = qalloc(x.B, x.T, x.C);
    int32_t* y0 = pre ? (*pre = side(x.n())) : nullptr;
    size_t mk = arena_.mark();
    GnStat* gs = x.gnst;
    if (gs) k_gn_fin1(st_, gs, x.B * 32, i64(x.T) * (x.C / 32)); else { gs = (GnStat*)arena_.alloc(sizeof(GnStat) * x.B * 32); k_gn_stats1(st_, x.d, x.B, x.T, x.C, 32, gs); }
    k_gn_stats2(st_, x.d, x.B, x.T, x.C, 32, nm.den, gs);
    k_gn_apply_row(st_, x.d, x.B, x.T, x.C, 32, gs, nm.g32, nm.beta32, nullptr, nullptr, nullptr, q.hi, q.lo, q.e, q.Kp, y0);
    arena_.release(mk);
    return q;
}
Tensor Engine::groupnormSilu(const Tensor& x, const Norm& nm, u32*& pm, int32_t** pre) {
    if (nm.C != x.C) throw std::runtime_error("groupnormSilu: C mismatch");
    Tensor y = talloc(x.B, x.T, x.C);
    pm = (u32*)arena_.alloc(size_t(x.B) * x.T * 4);
    int32_t* y0 = pre ? (*pre = side(x.n())) : nullptr;
    size_t mk = arena_.mark();
    GnStat* gs = x.gnst;
    if (gs) k_gn_fin1(st_, gs, x.B * 32, i64(x.T) * (x.C / 32)); else { gs = (GnStat*)arena_.alloc(sizeof(GnStat) * x.B * 32); k_gn_stats1(st_, x.d, x.B, x.T, x.C, 32, gs); }
    k_gn_stats2(st_, x.d, x.B, x.T, x.C, 32, nm.den, gs);
    k_gn_apply_row(st_, x.d, x.B, x.T, x.C, 32, gs, nm.g32, nm.beta32, dm_.lutSigmoid32, y.d, pm, nullptr, nullptr, nullptr, 0, y0);
    arena_.release(mk);
    return y;
}
Tensor Engine::conv3(const Tensor& x, int H, int W, const Lin& L, int stride, int32_t* out, const int32_t* residual, const u32* pmIn, GnStat* gnOut, int32_t** pre) {
    if (!L.conv3 || x.C * 9 != L.K) throw std::runtime_error("conv3: shape mismatch");
    int Ho = (H - 1) / stride + 1, Wo = (W - 1) / stride + 1; int rows = x.B * Ho * Wo, Mp = int(align_up(rows, 64));
    Tensor y; y.B = x.B; y.T = Ho * Wo; y.C = L.N; y.d = out ? out : (int32_t*)arena_.alloc(y.n() * 4);
    if (gnOut && gnFusable(y.T, L.N)) y.gnst = gnOut;
    int32_t* y0 = pre ? (*pre = side(size_t(Mp) * L.N)) : nullptr;
    size_t mk = arena_.mark();
    u32* pm = const_cast<u32*>(pmIn);
    if (!pm) { pm = (u32*)arena_.alloc(size_t(x.B) * H * W * 4); k_pixmax(st_, x.d, x.B * H * W, x.C, pm); }
    int32_t* e = (int32_t*)arena_.alloc(size_t(Mp) * 4);
    if (cfg_.fusedLoader && useHl(L) && x.C % 16 == 0) {           // implicit im2col inside the GEMM (no int8 planes)
        k_conv_e(st_, pm, x.B, H, W, stride, e);
        ASrc A; A.src = SRC_CONV32; A.img = x.d; A.H = H; A.W = W; A.C = x.C; A.stride = stride; A.Ho = Ho; A.Wo = Wo; A.K = L.K; A.e = e;
        AEpi E; E.epi = EPI_PLAIN; E.Y = y.d; E.ldy = L.N; E.residual = residual; E.gnstat = y.gnst; E.gnT = y.T; E.Y0 = y0;
        k_gemm_hl2(st_, A, Mp, rows, L.w, L.Kp, L.Np, L.N, L.Kp, L.cst, E);
        arena_.release(mk);
        return y;
    }
    int8_t* hi = (int8_t*)arena_.alloc(size_t(2) * Mp * L.Kp); int8_t* lo = hi + size_t(Mp) * L.Kp;
    k_im2col3(st_, x.d, pm, x.B, H, W, x.C, stride, hi, lo, e, L.Kp);
    if (useHl(L)) { ASrc A; A.src = SRC_I8; A.hi = hi; A.lo = lo; A.ld8 = L.Kp; A.e = e; AEpi E; E.epi = EPI_PLAIN; E.Y = y.d; E.ldy = L.N; E.residual = residual; E.gnstat = y.gnst; E.gnT = y.T; E.Y0 = y0;
                   k_gemm_hl2(st_, A, Mp, rows, L.w, L.Kp, L.Np, L.N, L.Kp, L.cst, E); arena_.release(mk); return y; }
    int32_t* Chi = (int32_t*)arena_.alloc(size_t(2) * Mp * L.Np * 4); int32_t* Clo = Chi + size_t(Mp) * L.Np;
    gemm_.run(st_, hi, L.Kp, 0, L.w, L.Kp, 0, Chi, L.Np, 0, 2 * Mp, L.Np, L.Kp);
    k_epilogue(st_, Chi, Clo, rows, L.N, L.Np, L.cst, e, y.d, L.N, residual, y.gnst, y.T, y0);
    arena_.release(mk);
    return y;
}
Tensor Engine::groupnorm(const Tensor& x, const Norm& nm) {
    if (nm.C != x.C) throw std::runtime_error("groupnorm: C mismatch");
    Tensor y = talloc(x.B, x.T, x.C);
    size_t mk = arena_.mark();
    GnStat* gs = (GnStat*)arena_.alloc(sizeof(GnStat) * x.B * 32);
    k_gn_stats1(st_, x.d, x.B, x.T, x.C, 32, gs);
    k_gn_stats2(st_, x.d, x.B, x.T, x.C, 32, nm.den, gs);
    k_gn_apply(st_, x.d, x.B, x.T, x.C, 32, gs, nm.g, nm.beta, y.d);
    arena_.release(mk);
    return y;
}
Tensor Engine::layernorm(const Tensor& x, const Norm& nm) {
    if (nm.C != x.C) throw std::runtime_error("layernorm: C mismatch");
    Tensor y = talloc(x.B, x.T, x.C);
    k_lnorm(st_, x.d, x.B * x.T, x.C, nm.g, nm.beta, nm.den, y.d);
    return y;
}
void Engine::silu(Tensor& x) { k_act(st_, x.d, x.n(), dm_.lutSigmoid32); }

AttnKV Engine::quantKV(const Tensor& k, const Tensor& v, int heads) {
    AttnKV kv; kv.Tk = k.T; kv.Tkp = int(align_up(k.T, 64)); int G = k.B * heads;
    kv.khi = (int8_t*)arena_.alloc(size_t(G) * kv.Tkp * 64); kv.klo = (int8_t*)arena_.alloc(size_t(G) * kv.Tkp * 64);
    kv.ek = (int32_t*)arena_.alloc(size_t(G) * kv.Tkp * 4); kv.ksum = (i64*)arena_.alloc(size_t(G) * kv.Tkp * 8);
    i64* hs = (i64*)arena_.alloc(size_t(G) * kv.Tkp * 8); i64* ls = (i64*)arena_.alloc(size_t(G) * kv.Tkp * 8);
    kv.vthi = (int8_t*)arena_.alloc(size_t(G) * 64 * kv.Tkp); kv.vtlo = (int8_t*)arena_.alloc(size_t(G) * 64 * kv.Tkp);
    kv.ev = (int32_t*)arena_.alloc(size_t(G) * 64 * 4); kv.vsum = (i64*)arena_.alloc(size_t(G) * 64 * 8);
    k_quant_heads(st_, k.d, k.B, k.T, k.C, heads, kv.Tkp, kv.khi, kv.klo, kv.ek, hs, ls, kv.ksum);
    u32* scratch = (u32*)arena_.alloc(size_t(G) * 64 * 4);
    k_quant_v(st_, v.d, v.B, v.T, v.C, heads, kv.Tkp, kv.vthi, kv.vtlo, kv.ev, kv.vsum, scratch);
    return kv;
}
HeadQ Engine::headAlloc(int B, int heads, int T, int Tp) {
    HeadQ h; h.B = B; h.T = T; h.Tp = Tp; h.heads = heads; const size_t G = size_t(B) * heads;
    h.hi = (int8_t*)arena_.alloc(G * Tp * 64); h.lo = (int8_t*)arena_.alloc(G * Tp * 64);
    h.e = (int32_t*)arena_.alloc(G * Tp * 4); h.hs = (i64*)arena_.alloc(G * Tp * 8); h.ls = (i64*)arena_.alloc(G * Tp * 8); h.tsum = (i64*)arena_.alloc(G * Tp * 8);
    return h;
}
void Engine::linQ3H(const QuantIn& q, const Lin& L, int C, int heads, int Treal, HeadQ& qh, HeadQ& kh, Tensor& v, int32_t** qInt, int32_t** kInt) {
    if (q.K != L.K || L.N != 3 * C || C != heads * 64) throw std::runtime_error("linQ3H: shape mismatch");
    const int rows = q.rows(), Mp = q.Mp;
    const int TpQ = int(align_up(Treal, 128)), TpK = int(align_up(Treal, 64));
    qh = headAlloc(q.B, heads, Treal, TpQ); kh = headAlloc(q.B, heads, Treal, TpK);
    v = talloc(q.B, q.T, C);
    ASrc A; A.src = SRC_I8; A.hi = q.hi; A.lo = q.lo; A.ld8 = L.Kp; A.e = q.e;
    AEpi E; E.epi = EPI_QKV; E.Y2 = v.d; E.heads = heads; E.T = q.T; E.TpQ = TpQ; E.TpK = TpK; E.C = C;
    if (qInt && lg_) { *qInt = side(size_t(rows) * C); E.Yq = *qInt; }
    if (kInt && lg_) { *kInt = side(size_t(rows) * C); E.Yk = *kInt; }
    E.qhi = qh.hi; E.qlo = qh.lo; E.qe = qh.e; E.qhs = qh.hs; E.qls = qh.ls; E.qts = qh.tsum; E.khi = kh.hi; E.klo = kh.lo; E.ke = kh.e; E.khs = kh.hs; E.kls = kh.ls; E.kts = kh.tsum;
    k_gemm_hl2(st_, A, Mp, rows, L.w, L.Kp, L.Np, L.N, L.Kp, L.cst, E);
    const int G = q.B * heads;
    k_quant_heads_pad(st_, G, q.T, TpQ, qh.hi, qh.lo, qh.e, qh.hs, qh.ls, qh.tsum);     // rows the GEMM did not write
    k_quant_heads_pad(st_, G, q.T, TpK, kh.hi, kh.lo, kh.e, kh.hs, kh.ls, kh.tsum);
}
AttnKV Engine::quantKVH(const HeadQ& k, const Tensor& v, int heads) {
    AttnKV kv; kv.Tk = k.T; kv.Tkp = k.Tp; const int G = v.B * heads;
    kv.khi = k.hi; kv.klo = k.lo; kv.ek = k.e; kv.ksum = k.tsum;
    kv.vthi = (int8_t*)arena_.alloc(size_t(G) * 64 * kv.Tkp); kv.vtlo = (int8_t*)arena_.alloc(size_t(G) * 64 * kv.Tkp);
    kv.ev = (int32_t*)arena_.alloc(size_t(G) * 64 * 4); kv.vsum = (i64*)arena_.alloc(size_t(G) * 64 * 8);
    u32* scratch = (u32*)arena_.alloc(size_t(G) * 64 * 4);
    k_quant_v(st_, v.d, v.B, k.T, v.C, heads, kv.Tkp, kv.vthi, kv.vtlo, kv.ev, kv.vsum, scratch);
    return kv;
}
Tensor Engine::attentionH(const HeadQ& q, const AttnKV& kv, int heads, bool causal, int Tq, int C) {
    const int B = q.B, G = B * heads, Tqp = q.Tp;
    Tensor out = talloc(B, Tq, C);
    if (cfg_.fusedLoader) out.rowmax = rowmaxAlloc(B * Tq);
    size_t mk = arena_.mark();
    int32_t* gmx = (int32_t*)arena_.alloc(size_t(G) * Tqp * 4); i64* gr = (i64*)arena_.alloc(size_t(G) * Tqp * 8);
    k_fused_attention(st_, q.hi, q.lo, q.e, q.hs, q.ls, kv.khi, kv.klo, kv.ek, kv.ksum, kv.vthi, kv.vtlo, kv.ev, kv.vsum, B, heads, Tq, Tqp, kv.Tk, kv.Tkp, causal, dm_.lutExp, C, gmx, gr, out.d, out.rowmax);
    arena_.release(mk);
    return out;
}
Tensor Engine::attention(const Tensor& q, const AttnKV& kv, int heads, bool causal, int Tq) {
    int B = q.B, C = q.C, G = B * heads, Tqp = int(align_up(q.T, 32));
    if (C != heads * 64) throw std::runtime_error("attention: C != heads*64");
    if (cfg_.fusedAttention) Tqp = int(align_up(q.T, 128));   // works for 64- and 128-query attention blocks
    Tensor out = talloc(B, q.T, C);
    if (cfg_.fusedAttention && cfg_.fusedLoader) out.rowmax = rowmaxAlloc(B * q.T);
    size_t mk = arena_.mark();
    int8_t* qhi = (int8_t*)arena_.alloc(size_t(G) * Tqp * 64); int8_t* qlo = (int8_t*)arena_.alloc(size_t(G) * Tqp * 64);
    int32_t* eq = (int32_t*)arena_.alloc(size_t(G) * Tqp * 4); i64* qhs = (i64*)arena_.alloc(size_t(G) * Tqp * 8); i64* qls = (i64*)arena_.alloc(size_t(G) * Tqp * 8); i64* qts = (i64*)arena_.alloc(size_t(G) * Tqp * 8);
    k_quant_heads(st_, q.d, B, Tq, C, heads, Tqp, qhi, qlo, eq, qhs, qls, qts);
    if (cfg_.fusedAttention) {
        int32_t* gmx = (int32_t*)arena_.alloc(size_t(G) * Tqp * 4); i64* gr = (i64*)arena_.alloc(size_t(G) * Tqp * 8);
        k_fused_attention(st_, qhi, qlo, eq, qhs, qls, kv.khi, kv.klo, kv.ek, kv.ksum, kv.vthi, kv.vtlo, kv.ev, kv.vsum, B, heads, Tq, Tqp, kv.Tk, kv.Tkp, causal, dm_.lutExp, C, gmx, gr, out.d, out.rowmax);
        arena_.release(mk);
        return out;
    }
    // query chunk: keep the 4 int32 score partials inside the budget
    size_t perRow = size_t(G) * kv.Tkp * 16;
    int Qc = int(std::min<size_t>(Tqp, std::max<size_t>(32, cfg_.scoreBytes / perRow) / 32 * 32));
    int32_t* S[4]; for (auto& p : S) p = (int32_t*)arena_.alloc(size_t(G) * Qc * kv.Tkp * 4);
    int8_t* phi = (int8_t*)arena_.alloc(size_t(G) * Qc * kv.Tkp); int8_t* plo = (int8_t*)arena_.alloc(size_t(G) * Qc * kv.Tkp);
    i64* phs = (i64*)arena_.alloc(size_t(G) * Qc * 8); i64* pls = (i64*)arena_.alloc(size_t(G) * Qc * 8);
    int32_t* O[4]; for (auto& p : O) p = (int32_t*)arena_.alloc(size_t(G) * Qc * 64 * 4);
    for (int q0 = 0; q0 < Tq; q0 += Qc) {
        long long sQ = (long long)Tqp * 64, sK = (long long)kv.Tkp * 64, sS = (long long)Qc * kv.Tkp;
        const int8_t* qa[2] = {qhi + size_t(q0) * 64, qlo + size_t(q0) * 64}; const int8_t* kb[2] = {kv.khi, kv.klo};
        // S[0]=hh S[1]=hl S[2]=lh S[3]=ll  (first index = query operand)
        for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j)
            gemm_.run(st_, qa[i], 64, sQ, kb[j], 64, sK, S[i * 2 + j], kv.Tkp, sS, Qc, kv.Tkp, 64, G);
        k_softmax(st_, S[0], S[1], S[2], S[3], qhs, qls, eq, kv.ksum, kv.ek, G, Tqp, q0, Qc, kv.Tk, kv.Tkp, causal, dm_.lutExp, phi, plo, phs, pls);
        const int8_t* pa[2] = {phi, plo}; const int8_t* vb[2] = {kv.vthi, kv.vtlo};
        for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j)
            gemm_.run(st_, pa[i], kv.Tkp, sS, vb[j], kv.Tkp, (long long)64 * kv.Tkp, O[i * 2 + j], 64, (long long)Qc * 64, Qc, 64, kv.Tkp, G);
        k_attn_out(st_, O[0], O[1], O[2], O[3], phs, pls, kv.vsum, kv.ev, B, heads, Tq, q0, Qc, C, out.d);
    }
    arena_.release(mk);
    return out;
}
Tensor Engine::resnet(const Tensor& x, int H, int W, const std::string& p) {
    const Lin& c1 = dm_.lin(p + ".conv1"); const Lin& c2 = dm_.lin(p + ".conv2");
    Tensor out = talloc(x.B, x.T, c2.N);
    GnStat* gOut = gnFusable(out.T, out.C) ? gnAlloc(out.B) : nullptr;       // lives with `out`
    size_t mk = 0;
    const bool batchSmall = (x.T <= 256);
    if (usePingPong_) enterScratch(batchSmall ? (scratch_[0].cap >> 1) : 0); else mk = arena_.mark();
    const size_t xs_ = size_t(x.T) * x.C;
    u32* pm1 = nullptr; u32* pm2 = nullptr; int32_t* pre = nullptr;
    Tensor h = groupnormSilu(x, dm_.norm(p + ".norm1"), pm1, &pre);
    hashCHW(VIR_GROUPNORM, x.C, H, W, pre, x.B, xs_); hashCHW(VIR_LUT_ACT, x.C, H, W, h.d, x.B, xs_);
    GnStat* g1 = gnFusable(h.T, c1.N) ? gnAlloc(h.B) : nullptr;
    h = conv3(h, H, W, c1, 1, nullptr, nullptr, pm1, g1);
    hashCHW(VIR_CONV2D, c1.N, H, W, h.d, h.B, size_t(h.T) * h.C);
    Tensor h2 = groupnormSilu(h, dm_.norm(p + ".norm2"), pm2, &pre);
    hashCHW(VIR_GROUPNORM, h.C, H, W, pre, h.B, size_t(h.T) * h.C); hashCHW(VIR_LUT_ACT, h.C, H, W, h2.d, h.B, size_t(h.T) * h.C);
    Tensor o; int32_t* cpre = nullptr;
    if (dm_.hasLin(p + ".conv_shortcut")) {
        Tensor xs = lin(x, dm_.lin(p + ".conv_shortcut"));
        o = conv3(h2, H, W, c2, 1, out.d, xs.d, pm2, gOut, &cpre);
        hashCHW(VIR_CONV2D, c2.N, H, W, cpre, out.B, size_t(out.T) * out.C);        // conv2 before the residual add
        hashCHW(VIR_CONV2D, xs.C, H, W, xs.d, xs.B, size_t(xs.T) * xs.C);           // 1x1 shortcut
    } else {
        o = conv3(h2, H, W, c2, 1, out.d, x.d, pm2, gOut, &cpre);
        hashCHW(VIR_CONV2D, c2.N, H, W, cpre, out.B, size_t(out.T) * out.C);
    }
    hashCHW(VIR_ADD, out.C, H, W, out.d, out.B, size_t(out.T) * out.C);
    out.gnst = o.gnst;
    if (usePingPong_) exitScratch(!batchSmall); else { syncLeaves(); arena_.release(mk); }
    return out;
}
Tensor Engine::transformer(const Tensor& x, int H, int W, const std::string& p, int heads) {
    Tensor out = talloc(x.B, x.T, x.C);
    GnStat* gOut = gnFusable(out.T, out.C) ? gnAlloc(out.B) : nullptr;
    size_t mk = 0;
    const bool batchSmall = (x.T <= 256);
    if (usePingPong_) enterScratch(batchSmall ? (scratch_[0].cap >> 1) : 0); else mk = arena_.mark();
    std::string b = p + ".transformer_blocks.0";
    Tensor h = talloc(x.B, x.T, dm_.lin(p + ".proj_in").N);
    const int B = x.B, T = x.T, C = h.C; const size_t hs_ = size_t(T) * C, xs_ = size_t(x.T) * x.C;
    {
        size_t m2 = arena_.mark();
        int32_t* gn = nullptr;
        QuantIn xq = groupnormQ(x, dm_.norm(p + ".norm"), &gn);
        hashCHW(VIR_GROUPNORM, x.C, H, W, gn, B, xs_);                 // [C,H,W] GroupNorm output
        hashTC(VIR_RESHAPE, T, x.C, gn, B, x.C, xs_);                   // the same values as [H*W, C] tokens
        linQ(xq, dm_.lin(p + ".proj_in"), h.d);
        hashTC(VIR_GEMM, T, C, h.d, B, C, hs_);
        if (!lg_) arena_.release(m2);
    }
    {
        size_t m2 = arena_.mark();
        int32_t* ln = nullptr;
        QuantIn n = layernormQ(h, dm_.norm(b + ".norm1"), &ln);
        hashTC(VIR_LAYERNORM, T, C, ln, B, C, hs_);
        Tensor a;
        if (cfg_.fusedAttention && useHl(dm_.lin(b + ".attn1.to_qkv"))) {
            HeadQ qh, kh; Tensor v; int32_t *qi = nullptr, *ki = nullptr;
            linQ3H(n, dm_.lin(b + ".attn1.to_qkv"), h.C, heads, h.T, qh, kh, v, &qi, &ki);
            hashTC(VIR_GEMM, T, C, qi, B, C, hs_); hashTC(VIR_GEMM, T, C, ki, B, C, hs_); hashTC(VIR_GEMM, T, C, v.d, B, C, hs_);
            AttnKV kv = quantKVH(kh, v, heads);
            a = attentionH(qh, kv, heads, false, h.T, h.C);
        } else {
            Tensor q, k, v; linQ3(n, dm_.lin(b + ".attn1.to_qkv"), h.C, q, k, v);
            hashTC(VIR_GEMM, T, C, q.d, B, C, hs_); hashTC(VIR_GEMM, T, C, k.d, B, C, hs_); hashTC(VIR_GEMM, T, C, v.d, B, C, hs_);
            AttnKV kv = quantKV(k, v, heads);
            a = attention(q, kv, heads, false, q.T);
        }
        hashTC(VIR_ATTENTION, T, C, a.d, B, C, hs_);
        int32_t* pre = nullptr;
        Tensor hn = linX(a, dm_.lin(b + ".attn1.to_out.0"), lg_ ? nullptr : h.d, h.d, EPI_PLAIN, false, nullptr, &pre);   // leaf mode: out of place (h.d is being hashed)
        h.d = hn.d;
        hashTC(VIR_GEMM, T, C, pre, B, C, hs_); hashTC(VIR_ADD, T, C, h.d, B, C, hs_);
        if (!lg_) arena_.release(m2);
    }
    {
        size_t m2 = arena_.mark();
        int32_t* ln = nullptr;
        QuantIn n = layernormQ(h, dm_.norm(b + ".norm2"), &ln);
        hashTC(VIR_LAYERNORM, T, C, ln, B, C, hs_);
        Tensor q = linQ(n, dm_.lin(b + ".attn2.to_q"));
        hashTC(VIR_GEMM, T, C, q.d, B, C, hs_);
        if (lg_) {   // prompt-constant cross-attention keys/values
            if (crossCached_) {
                for (int kv_i = 0; kv_i < 2; ++kv_i) {
                    if (cur_ >= lg_->nodes()) throw std::runtime_error("leaf plan: cross K/V node out of range");
                    const VirNode& nd = lg_->node(cur_);
                    if (nd.op != VIR_GEMM || nd.dims != std::vector<uint32_t>{77u, uint32_t(C)})
                        throw std::runtime_error("leaf plan mismatch at cached cross K/V node " + std::to_string(cur_));
                    ++cur_;
                }
            } else {
                auto ci = crossInt_.find(b); if (ci == crossInt_.end()) throw std::runtime_error("no cross K/V int32 for " + b);
                hashTC(VIR_GEMM, 77, C, ci->second.first, B, C, 0); hashTC(VIR_GEMM, 77, C, ci->second.second, B, C, 0);
            }
        }
        auto it = crossKV_.find(b); if (it == crossKV_.end()) throw std::runtime_error("no cross KV for " + b);
        Tensor a = attention(q, it->second, heads, false, q.T);
        hashTC(VIR_ATTENTION, T, C, a.d, B, C, hs_);
        int32_t* pre = nullptr;
        Tensor hn = linX(a, dm_.lin(b + ".attn2.to_out.0"), lg_ ? nullptr : h.d, h.d, EPI_PLAIN, false, nullptr, &pre);
        h.d = hn.d;
        hashTC(VIR_GEMM, T, C, pre, B, C, hs_); hashTC(VIR_ADD, T, C, h.d, B, C, hs_);
        if (!lg_) arena_.release(m2);
    }
    {
        size_t m2 = arena_.mark();
        int32_t* ln = nullptr;
        QuantIn n = layernormQ(h, dm_.norm(b + ".norm3"), &ln);
        hashTC(VIR_LAYERNORM, T, C, ln, B, C, hs_);
        const int F = dm_.lin(b + ".ff.net.0.proj.a").N; const Lin& Li = dm_.lin(b + ".ff.net.0.proj.agi");
        if (cfg_.fusedLoader && useHl(Li)) {
            int32_t *fa = nullptr, *fg = nullptr;
            const size_t fs_ = size_t(T) * F;
            const bool pairLut = ((fs_ & 1023u) == 0u && (fs_ & 3u) == 0u);
            int32_t* fge = nullptr;
            Tensor v = gegluX(n, Li, F, &fa, &fg, pairLut ? nullptr : &fge);
            hashTC(VIR_GEMM, T, F, fa, B, F, fs_);
            if (pairLut) hashTCPairLut(VIR_GEMM, VIR_LUT_ACT, T, F, fg, dm_.lutPhi32, B, F, fs_);
            else { hashTC(VIR_GEMM, T, F, fg, B, F, fs_); hashTC(VIR_LUT_ACT, T, F, fge, B, F, fs_); }
            hashTC(VIR_MUL, T, F, v.d, B, F, fs_);
            int32_t* pre = nullptr;
            Tensor hh = linX(v, dm_.lin(b + ".ff.net.2"), lg_ ? nullptr : h.d, h.d, EPI_PLAIN, true, nullptr, &pre); h.d = hh.d; h.rowmax = hh.rowmax;
            hashTC(VIR_GEMM, T, C, pre, B, C, hs_); hashTC(VIR_ADD, T, C, h.d, B, C, hs_);
        } else {
            if (lg_) throw std::runtime_error("leaf mode needs the custom GEMM for the GEGLU projection (raise --gemm-maxk)");
            QuantIn aq = linQGegluQ(n, dm_.lin(b + ".ff.net.0.proj.ag"), F, &Li); linQ(aq, dm_.lin(b + ".ff.net.2"), h.d, h.d);
        }
        if (!lg_) arena_.release(m2);
    }
    {
        int32_t* pre = nullptr;
        Tensor o = linX(h, dm_.lin(p + ".proj_out"), out.d, x.d, EPI_PLAIN, false, gOut, &pre); out.gnst = o.gnst;
        hashTC(VIR_GEMM, T, x.C, pre, B, x.C, xs_);                    // proj_out as tokens
        hashCHW(VIR_RESHAPE, x.C, H, W, pre, B, xs_);                   // back to [C,H,W]
        hashCHW(VIR_ADD, x.C, H, W, out.d, B, xs_);                     // + residual
    }
    if (usePingPong_) exitScratch(!batchSmall); else { syncLeaves(); arena_.release(mk); }
    return out;
}
void Engine::unet(const Tensor& x, Tensor& eps) {
    static const int HEADS[4] = {5, 10, 20, 20};
    int H = 64, W = 64; const int B = x.B;
    Tensor h = conv3(x, H, W, dm_.lin("unet.conv_in"), 1, nullptr, nullptr, nullptr, gnFusable(x.T, dm_.lin("unet.conv_in").N) ? gnAlloc(x.B) : nullptr);
    hashCHW(VIR_CONV2D, h.C, H, W, h.d, B, size_t(h.T) * h.C);
    std::vector<Tensor> skips; skips.push_back(h);
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 2; ++j) {
            h = resnet(h, H, W, "unet.down_blocks." + std::to_string(i) + ".resnets." + std::to_string(j));
            if (i < 3) h = transformer(h, H, W, "unet.down_blocks." + std::to_string(i) + ".attentions." + std::to_string(j), HEADS[i]);
            skips.push_back(h);
        }
        if (i < 3) { const Lin& Ld = dm_.lin("unet.down_blocks." + std::to_string(i) + ".downsamplers.0.conv"); const int To = (H / 2) * (W / 2);
                     h = conv3(h, H, W, Ld, 2, nullptr, nullptr, nullptr, gnFusable(To, Ld.N) ? gnAlloc(h.B) : nullptr); H /= 2; W /= 2; skips.push_back(h);
                     hashCHW(VIR_CONV2D, h.C, H, W, h.d, B, size_t(h.T) * h.C); }
    }
    h = resnet(h, H, W, "unet.mid_block.resnets.0");
    h = transformer(h, H, W, "unet.mid_block.attentions.0", 20);
    h = resnet(h, H, W, "unet.mid_block.resnets.1");
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 3; ++j) {
            Tensor s = skips.back(); skips.pop_back();
            Tensor c = talloc(h.B, h.T, h.C + s.C);
            c.gnst = (cfg_.gnFuse && cfg_.fusedLoader && c.C % 32 == 0 && (size_t(c.T) * c.C) % 256 == 0) ? gnAlloc(c.B) : nullptr;
            k_concat(st_, h.d, h.C, s.d, s.C, h.B * h.T, c.d, c.gnst, c.T);
            hashCHW(VIR_CONCAT, c.C, H, W, c.d, B, size_t(c.T) * c.C);
            h = resnet(c, H, W, "unet.up_blocks." + std::to_string(i) + ".resnets." + std::to_string(j));
            if (i > 0) h = transformer(h, H, W, "unet.up_blocks." + std::to_string(i) + ".attentions." + std::to_string(j), HEADS[3 - i]);
        }
        if (i < 3) {
            Tensor u = talloc(h.B, h.T * 4, h.C);
            k_upsample2(st_, h.d, h.B, H, W, h.C, u.d); H *= 2; W *= 2;
            hashCHW(VIR_UPSAMPLE, u.C, H, W, u.d, B, size_t(u.T) * u.C);
            { const Lin& Lu = dm_.lin("unet.up_blocks." + std::to_string(i) + ".upsamplers.0.conv"); h = conv3(u, H, W, Lu, 1, nullptr, nullptr, nullptr, gnFusable(u.T, Lu.N) ? gnAlloc(u.B) : nullptr); }
            hashCHW(VIR_CONV2D, h.C, H, W, h.d, B, size_t(h.T) * h.C);
        }
    }
    u32* pmo = nullptr; int32_t* pre = nullptr;
    Tensor n = groupnormSilu(h, dm_.norm("unet.conv_norm_out"), pmo, &pre);
    hashCHW(VIR_GROUPNORM, h.C, H, W, pre, B, size_t(h.T) * h.C); hashCHW(VIR_LUT_ACT, h.C, H, W, n.d, B, size_t(h.T) * h.C);
    conv3(n, H, W, dm_.lin("unet.conv_out"), 1, eps.d, nullptr, pmo);
    hashCHW(VIR_CONV2D, eps.C, H, W, eps.d, B, size_t(eps.T) * eps.C);
    syncLeaves();
}
Tensor Engine::textEncoder(const std::vector<int>& ids) {
    const int T = 77, Tp = 96, D = 1024;
    if (ids.size() != size_t(T)) throw std::runtime_error("text: need 77 ids");
    std::vector<int32_t> h(ids.begin(), ids.end());
    CUDA_CHECK(cudaMemcpyAsync(dIds_, h.data(), T * 4, cudaMemcpyHostToDevice, st_));
    Tensor x = talloc(1, Tp, D);
    k_text_embed(st_, dIds_, T, Tp, dm_.tokW, dm_.tokM, dm_.tokS, dm_.tePos, D, x.d);
    hashTC(VIR_EMBED, T, D, x.d, 1, D, 0);                      // rows 0..76 of the [96, D] buffer
    for (int l = 0; l < 23; ++l) {
        std::string p = "te.layers." + std::to_string(l);
        size_t mk = arena_.mark();
        int32_t* ln = nullptr;
        QuantIn n = layernormQ(x, dm_.norm(p + ".layer_norm1"), &ln);
        hashTC(VIR_LAYERNORM, T, D, ln, 1, D, 0);
        Tensor a;
        if (cfg_.fusedAttention && useHl(dm_.lin(p + ".self_attn.qkv"))) {
            HeadQ qh, kh; Tensor v; int32_t *qi = nullptr, *ki = nullptr;
            linQ3H(n, dm_.lin(p + ".self_attn.qkv"), D, 16, T, qh, kh, v, &qi, &ki);   // Treal = 77 (rows 77..95 of x are padding)
            hashTC(VIR_GEMM, T, D, qi, 1, D, 0); hashTC(VIR_GEMM, T, D, ki, 1, D, 0); hashTC(VIR_GEMM, T, D, v.d, 1, D, 0);
            AttnKV kv = quantKVH(kh, v, 16);
            a = attentionH(qh, kv, 16, true, T, D);
        } else {
            Tensor q, k, v; linQ3(n, dm_.lin(p + ".self_attn.qkv"), D, q, k, v);
            hashTC(VIR_GEMM, T, D, q.d, 1, D, 0); hashTC(VIR_GEMM, T, D, k.d, 1, D, 0); hashTC(VIR_GEMM, T, D, v.d, 1, D, 0);
            k.T = T; v.T = T;                    // only the 77 real rows are keys/values
            AttnKV kv = quantKV(k, v, 16);
            a = attention(q, kv, 16, true, T);
        }
        hashTC(VIR_ATTENTION, T, D, a.d, 1, D, 0);
        syncLeaves();
        int32_t* pre = nullptr;
        linX(a, dm_.lin(p + ".self_attn.out_proj"), x.d, x.d, EPI_PLAIN, false, nullptr, &pre);
        hashTC(VIR_GEMM, T, D, pre, 1, D, 0); hashTC(VIR_ADD, T, D, x.d, 1, D, 0);
        syncLeaves();
        arena_.release(mk); mk = arena_.mark();
        int32_t* ln2 = nullptr;
        QuantIn n2 = layernormQ(x, dm_.norm(p + ".layer_norm2"), &ln2);
        hashTC(VIR_LAYERNORM, T, D, ln2, 1, D, 0);
        Tensor f;
        if (cfg_.fusedLoader && useHl(dm_.lin(p + ".mlp.fc1"))) {
            const Lin& L1 = dm_.lin(p + ".mlp.fc1"); f.B = 1; f.T = Tp; f.C = L1.N; f.d = (int32_t*)arena_.alloc(f.n() * 4); f.rowmax = rowmaxAlloc(Tp);
            int32_t* pre1 = side(f.n());
            ASrc A; A.src = SRC_I8; A.hi = n2.hi; A.lo = n2.lo; A.ld8 = L1.Kp; A.e = n2.e;
            AEpi E; E.epi = EPI_GELU; E.Y = f.d; E.ldy = L1.N; E.Lphi = dm_.lutPhi32; E.rowmax = f.rowmax; E.Y0 = pre1;
            k_gemm_hl2(st_, A, n2.Mp, Tp, L1.w, L1.Kp, L1.Np, L1.N, L1.Kp, L1.cst, E);
            hashTC(VIR_GEMM, T, L1.N, pre1, 1, L1.N, 0); hashTC(VIR_LUT_ACT, T, L1.N, f.d, 1, L1.N, 0);
            syncLeaves();
            int32_t* pre2 = nullptr;
            linX(f, dm_.lin(p + ".mlp.fc2"), x.d, x.d, EPI_PLAIN, false, nullptr, &pre2);
            hashTC(VIR_GEMM, T, D, pre2, 1, D, 0); hashTC(VIR_ADD, T, D, x.d, 1, D, 0);
        } else {
            f = linQ(n2, dm_.lin(p + ".mlp.fc1"));
            hashTC(VIR_GEMM, T, f.C, f.d, 1, f.C, 0);
            if (lg_) { Tensor f2 = talloc(f.B, f.T, f.C); k_act2(st_, f2.d, f.d, f.n(), dm_.lutPhi32); f = f2; } else k_act(st_, f.d, f.n(), dm_.lutPhi32);
            hashTC(VIR_LUT_ACT, T, f.C, f.d, 1, f.C, 0);
            syncLeaves();
            int32_t* pre2 = side(size_t(Tp) * D);
            lin(f, dm_.lin(p + ".mlp.fc2"), x.d, x.d, pre2);
            hashTC(VIR_GEMM, T, D, pre2, 1, D, 0); hashTC(VIR_ADD, T, D, x.d, 1, D, 0);
        }
        syncLeaves();
        arena_.release(mk);
    }
    Tensor y = layernorm(x, dm_.norm("te.final_layer_norm"));
    hashTC(VIR_LAYERNORM, T, D, y.d, 1, D, 0);
    syncLeaves();
    return y;
}
void Engine::setPrompt(const std::vector<int>& tokens) {
    if (havePrompt_ && tokens == promptTokens_) return;
    CUDA_CHECK(cudaSetDevice(dm_.device));
    std::vector<int> ids; ids.push_back(49406); for (int t : tokens) ids.push_back(t); ids.push_back(49407);
    if (ids.size() > 77) throw std::runtime_error("prompt too long");
    while (ids.size() < 77) ids.push_back(0);
    arena_.reset();
    if (lg_) { teHash_ = true; cur_ = 0; }
    Tensor ctx = textEncoder(ids);           // [1, 96, 1024]
    if (lg_) {
        syncLeaves(); teHash_ = false;
        if (cur_ != lg_->unetStart()) throw std::runtime_error("leaf plan: text encoder produced " + std::to_string(cur_) + " nodes, graph has " + std::to_string(lg_->unetStart()));
        k_leaf_digests(st_, 1, promptLeaves_, dMeta_, promptSubs_, 0, promptSubs_, promptLeaves_, dPromptLeaves_, 0);
    }
    ctx.T = 77;
    // cross-attention KV per transformer block, replicated for the batch
    static const int HEADS[4] = {5, 10, 20, 20};
    std::vector<std::pair<std::string, int>> blocks;
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 2; ++j) blocks.push_back({"unet.down_blocks." + std::to_string(i) + ".attentions." + std::to_string(j), HEADS[i]});
    blocks.push_back({"unet.mid_block.attentions.0", 20});
    for (int i = 1; i < 4; ++i) for (int j = 0; j < 3; ++j) blocks.push_back({"unet.up_blocks." + std::to_string(i) + ".attentions." + std::to_string(j), HEADS[3 - i]});
    int B = cfg_.batch;
    uint32_t crossLocalLeaf = 0;
    for (size_t bi = 0; bi < blocks.size(); ++bi) {
        const auto& bl = blocks[bi];
        std::string b = bl.first + ".transformer_blocks.0"; int heads = bl.second;
        size_t mk = arena_.mark();
        Tensor k = lin(ctx, dm_.lin(b + ".attn2.to_k")), v = lin(ctx, dm_.lin(b + ".attn2.to_v"));
        if (lg_) {
            if (crossCached_) {
                const uint32_t nK = crossNodeIds_[2 * bi], nV = crossNodeIds_[2 * bi + 1];
                const VirNode& ndK = lg_->node(nK); const VirNode& ndV = lg_->node(nV);
                if (ndK.dims != std::vector<uint32_t>{77u, uint32_t(k.C)} || ndV.dims != std::vector<uint32_t>{77u, uint32_t(v.C)})
                    throw std::runtime_error("cross K/V cache shape mismatch at block " + b);
                k_leaf_subs(st_, k.d, 0, 1, 77, size_t(k.C), size_t(k.C), 1, nK, crossLocalLeaf, ndK.leaves, dCrossSubs_, 0);
                crossLocalLeaf += ndK.leaves;
                k_leaf_subs(st_, v.d, 0, 1, 77, size_t(v.C), size_t(v.C), 1, nV, crossLocalLeaf, ndV.leaves, dCrossSubs_, 0);
                crossLocalLeaf += ndV.leaves;
            } else {
                auto& ci = crossInt_[b];
                if (!ci.first) { ci.first = (int32_t*)palloc(k.n() * 4); ci.second = (int32_t*)palloc(v.n() * 4); }
                CUDA_CHECK(cudaMemcpyAsync(ci.first, k.d, k.n() * 4, cudaMemcpyDeviceToDevice, st_));
                CUDA_CHECK(cudaMemcpyAsync(ci.second, v.d, v.n() * 4, cudaMemcpyDeviceToDevice, st_));
            }
        }
        AttnKV one = quantKV(k, v, heads);          // G = heads
        AttnKV& kv = crossKV_[b];
        int G1 = heads, Tkp = one.Tkp;
        if (!kv.khi) {
            kv.Tk = one.Tk; kv.Tkp = Tkp;
            kv.khi = (int8_t*)palloc(size_t(B) * G1 * Tkp * 64); kv.klo = (int8_t*)palloc(size_t(B) * G1 * Tkp * 64);
            kv.ek = (int32_t*)palloc(size_t(B) * G1 * Tkp * 4); kv.ksum = (i64*)palloc(size_t(B) * G1 * Tkp * 8);
            kv.vthi = (int8_t*)palloc(size_t(B) * G1 * 64 * Tkp); kv.vtlo = (int8_t*)palloc(size_t(B) * G1 * 64 * Tkp);
            kv.ev = (int32_t*)palloc(size_t(B) * G1 * 64 * 4); kv.vsum = (i64*)palloc(size_t(B) * G1 * 64 * 8);
        }
        for (int bb = 0; bb < B; ++bb) {
            size_t o = size_t(bb) * G1;
            CUDA_CHECK(cudaMemcpyAsync(kv.khi + o * Tkp * 64, one.khi, size_t(G1) * Tkp * 64, cudaMemcpyDeviceToDevice, st_));
            CUDA_CHECK(cudaMemcpyAsync(kv.klo + o * Tkp * 64, one.klo, size_t(G1) * Tkp * 64, cudaMemcpyDeviceToDevice, st_));
            CUDA_CHECK(cudaMemcpyAsync(kv.ek + o * Tkp, one.ek, size_t(G1) * Tkp * 4, cudaMemcpyDeviceToDevice, st_));
            CUDA_CHECK(cudaMemcpyAsync(kv.ksum + o * Tkp, one.ksum, size_t(G1) * Tkp * 8, cudaMemcpyDeviceToDevice, st_));
            CUDA_CHECK(cudaMemcpyAsync(kv.vthi + o * 64 * Tkp, one.vthi, size_t(G1) * 64 * Tkp, cudaMemcpyDeviceToDevice, st_));
            CUDA_CHECK(cudaMemcpyAsync(kv.vtlo + o * 64 * Tkp, one.vtlo, size_t(G1) * 64 * Tkp, cudaMemcpyDeviceToDevice, st_));
            CUDA_CHECK(cudaMemcpyAsync(kv.ev + o * 64, one.ev, size_t(G1) * 64 * 4, cudaMemcpyDeviceToDevice, st_));
            CUDA_CHECK(cudaMemcpyAsync(kv.vsum + o * 64, one.vsum, size_t(G1) * 64 * 8, cudaMemcpyDeviceToDevice, st_));
        }
        arena_.release(mk);
    }
    if (lg_ && crossCached_) {
        k_leaf_digests(st_, 1, nCrossLeaves_, dCrossMeta_, dCrossSubs_, 0, nullptr, 0, dCrossLeaves_, 0);
    }
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaGetLastError());
    promptTokens_ = tokens; havePrompt_ = true;
}
long Engine::testAttention(int B, int Tq, int Tk, int heads, bool causal, int scaleBits) {
    CUDA_CHECK(cudaSetDevice(dm_.device));
    int C = heads * 64;
    auto randTensor = [&](int T, uint32_t seed) {
        Tensor t = talloc(B, T, C); std::vector<int32_t> h(t.n()); uint64_t x = 0x9E3779B97F4A7C15ull ^ seed;
        for (auto& v : h) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; if (scaleBits == 0) { v = 0; continue; } int bits = 1 + int((x >> 40) % scaleBits); v = int32_t(int64_t(x & ((1ull << bits) - 1)) - (1ll << (bits - 1))); }
        CUDA_CHECK(cudaMemcpyAsync(t.d, h.data(), t.n() * 4, cudaMemcpyHostToDevice, st_)); return t;
    };
    arena_.reset();
    Tensor q = randTensor(Tq, 1), k = randTensor(Tk, 2), v = randTensor(Tk, 3);
    AttnKV kv = quantKV(k, v, heads);
    bool saved = cfg_.fusedAttention;
    cfg_.fusedAttention = false; Tensor ref = attention(q, kv, heads, causal, Tq);
    cfg_.fusedAttention = true; Tensor got = attention(q, kv, heads, causal, Tq);
    cfg_.fusedAttention = saved;
    std::vector<int32_t> hr(ref.n()), hg(got.n());
    CUDA_CHECK(cudaMemcpyAsync(hr.data(), ref.d, ref.n() * 4, cudaMemcpyDeviceToHost, st_)); CUDA_CHECK(cudaMemcpyAsync(hg.data(), got.d, got.n() * 4, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_)); CUDA_CHECK(cudaGetLastError());
    long bad = 0; long firstBad = -1;
    for (size_t i = 0; i < hr.size(); ++i) if (hr[i] != hg[i]) { if (firstBad < 0) firstBad = long(i); ++bad; }
    if (bad) { size_t i = size_t(firstBad); std::printf("  first mismatch at [b=%zu t=%zu c=%zu]: ref %d got %d\n", i / (size_t(Tq) * C), (i / C) % Tq, i % C, hr[i], hg[i]); }
    return bad;
}
void Engine::forward() { forwardIO(0, hSeeds_, dSeeds_, dOut_, hOut_); }
void Engine::forwardIO(int slot, uint8_t* hSeeds, uint8_t* dSeeds, uint8_t* dOut, uint8_t* hOut) {
    int B = cfg_.batch;
    CUDA_CHECK(cudaMemcpyAsync(dSeeds, hSeeds, 32 * B, cudaMemcpyHostToDevice, st_));
    arena_.reset();
    if (usePingPong_) { scratch_[0].reset(); scratch_[1].reset(); pendJoinS_[0] = pendJoinS_[1] = false; scSlot_ = 0; inScratch_ = false; scAccum_ = false; }
    if (lg_) { if (!havePrompt_) throw std::runtime_error("leaf mode: no prompt"); ensureLeafBuffers(slot); cur_ = lg_->unetStart(); curSlot_ = slot; }
    k_noise(st_, dSeeds, B, dm_.lutGauss, dm_.cCin, dNoise_, dX_);
    Tensor x; x.d = dX_; x.B = B; x.T = 4096; x.C = 4;
    Tensor eps; eps.d = dEps_; eps.B = B; eps.T = 4096; eps.C = 4;
    unet(x, eps);
    k_finalize(st_, dNoise_, dEps_, B, dm_.cSig, dOut);
    CUDA_CHECK(cudaMemcpyAsync(hOut, dOut, 32768 * B, cudaMemcpyDeviceToHost, st_));
    if (lg_) {
        if (cur_ != lg_->nodes()) throw std::runtime_error("leaf plan: engine produced " + std::to_string(cur_) + " nodes, graph has " + std::to_string(lg_->nodes()));
        syncLeaves();
        k_leaf_digests_cached(st_, B, lg_->leafCount(), dMeta_, subsS_[slot], subsStride_, dPromptLeaves_, promptLeaves_,
                              crossCached_ ? dCrossLeaves_ : nullptr, crossCached_ ? dCrossLeafIdx_ : nullptr, crossCached_ ? nCrossLeaves_ : 0u,
                              leavesS_[slot], leavesStride_);
        CUDA_CHECK(cudaMemcpyAsync(hLeavesS_[slot], leavesS_[slot], size_t(B) * leavesStride_, cudaMemcpyDeviceToHost, st_));
    }
}
void Engine::ensureSlot(int slot) {
    if (evDone_[slot]) return;
    const int B = cfg_.batch;
    if (slot == 0) { dSeedsS_[0] = dSeeds_; dOutS_[0] = dOut_; hSeedsS_[0] = hSeeds_; hOutS_[0] = hOut_; }
    else {
        dSeedsS_[1] = (uint8_t*)palloc(32 * B); dOutS_[1] = (uint8_t*)palloc(32768 * B);
        CUDA_CHECK(cudaHostAlloc((void**)&hSeedsS_[1], 32 * B, cudaHostAllocDefault)); CUDA_CHECK(cudaHostAlloc((void**)&hOutS_[1], 32768 * B, cudaHostAllocDefault));
    }
    // Two batches stay queued per lane. Sleep while the GPU owns this slot:
    // spinning here consumes a CPU core per lane without adding GPU work.
    CUDA_CHECK(cudaEventCreateWithFlags(&evDone_[slot], cudaEventDisableTiming | cudaEventBlockingSync));
    if (!cfg_.graph) return;
    // warm-up (plans/autotune) once, then capture a graph bound to this slot's buffers
    forwardIO(slot, hSeedsS_[slot], dSeedsS_[slot], dOutS_[slot], hOutS_[slot]);
    CUDA_CHECK(cudaStreamSynchronize(st_)); CUDA_CHECK(cudaGetLastError());
    cudaGraph_t g;
    CUDA_CHECK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
    forwardIO(slot, hSeedsS_[slot], dSeedsS_[slot], dOutS_[slot], hOutS_[slot]);
    CUDA_CHECK(cudaStreamEndCapture(st_, &g));
    CUDA_CHECK(cudaGraphInstantiate(&gexecS_[slot], g, 0));
    cudaGraphDestroy(g);
}
void Engine::submit(const uint8_t* seeds) {
    if (!havePrompt_) throw std::runtime_error("submit: no prompt set");
    if (inflight_ >= 2) throw std::runtime_error("submit: two batches already in flight");
    CUDA_CHECK(cudaSetDevice(dm_.device));
    const int slot = subSlot_; ensureSlot(slot);
    std::memcpy(hSeedsS_[slot], seeds, 32 * cfg_.batch);
    if (cfg_.graph) CUDA_CHECK(cudaGraphLaunch(gexecS_[slot], st_)); else forwardIO(slot, hSeedsS_[slot], dSeedsS_[slot], dOutS_[slot], hOutS_[slot]);
    CUDA_CHECK(cudaEventRecord(evDone_[slot], st_));
    subSlot_ ^= 1; ++inflight_;
}
void Engine::collect(uint8_t* x0, uint8_t* leaves) {
    if (inflight_ == 0) throw std::runtime_error("collect: nothing in flight");
    const int slot = colSlot_;
    CUDA_CHECK(cudaEventSynchronize(evDone_[slot]));
    CUDA_CHECK(cudaGetLastError());
    std::memcpy(x0, hOutS_[slot], 32768 * cfg_.batch);
    if (leaves && lg_) std::memcpy(leaves, hLeavesS_[slot], size_t(cfg_.batch) * leavesStride_);
    colSlot_ ^= 1; --inflight_;
}
void Engine::run(const uint8_t* seeds, uint8_t* x0, uint8_t* leaves) {
    if (!havePrompt_) throw std::runtime_error("run: no prompt set");
    CUDA_CHECK(cudaSetDevice(dm_.device));
    int B = cfg_.batch;
    std::memcpy(hSeeds_, seeds, 32 * B);
    CUDA_CHECK(cudaEventRecord(ev0_, st_));
    if (!cfg_.graph) {
        forward();
    } else if (!captured_) {
        forward();                                   // eager warm-up: builds GEMM plans, measures arena
        CUDA_CHECK(cudaStreamSynchronize(st_)); CUDA_CHECK(cudaGetLastError());
        cudaGraph_t g;
        CUDA_CHECK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
        forward();
        CUDA_CHECK(cudaStreamEndCapture(st_, &g));
        CUDA_CHECK(cudaGraphInstantiate(&gexec_, g, 0));
        cudaGraphDestroy(g);
        captured_ = true;
        CUDA_CHECK(cudaGraphLaunch(gexec_, st_));
    } else {
        CUDA_CHECK(cudaGraphLaunch(gexec_, st_));
    }
    CUDA_CHECK(cudaEventRecord(ev1_, st_));
    CUDA_CHECK(cudaEventSynchronize(ev1_));
    CUDA_CHECK(cudaGetLastError());
    float ms = 0; cudaEventElapsedTime(&ms, ev0_, ev1_); lastMs = ms;
    std::memcpy(x0, hOut_, 32768 * B);
    if (leaves && lg_) std::memcpy(leaves, hLeavesS_[0], size_t(B) * leavesStride_);
}
}  // namespace meow
