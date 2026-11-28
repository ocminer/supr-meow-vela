// Fork-M / zkml-lite v4 engine (Vela mainnet from height 15,000): thin C++ wrapper around libvelapoi, the C API of
// the node's own PoI engine (Vela Core tree, src/zkml_lite/velapoi.h). Every attempt is the consensus VIR inference
// with all 9,415 leaf digests, R = TaggedHash("POI/leaves"), hashPoI = TaggedHash("POI/out5")(seed || x0 || R).
// Built without MEOW_HAVE_VELAPOI the class reports "not available" and the miner only mines v2 jobs.
#pragma once
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#ifdef MEOW_HAVE_VELAPOI
#include <zkml_lite/velapoi.h>
#endif

namespace meow {

struct VirAttempt {
    std::vector<uint8_t> x0;             // output_size bytes (32768)
    std::array<uint8_t, 32> r{};         // leaves commitment, raw digest bytes
    std::array<uint8_t, 32> hashpoi{};   // raw bytes as they go into the 112-byte header
    std::vector<uint8_t> leaves;         // leaf_count * 32 (only when requested)
};
struct VirProof : VirAttempt {
    std::vector<uint8_t> proof;          // ZML1 bytes
    bool verified = false;               // self-check with the consensus verifier
    std::string mode;                    // "legacy" | "bounded"
};

class VirModel {
public:
    VirModel() = default;
    ~VirModel() { close(); }
    VirModel(const VirModel&) = delete;
    VirModel& operator=(const VirModel&) = delete;

    static bool available() {
#ifdef MEOW_HAVE_VELAPOI
        return true;
#else
        return false;
#endif
    }
    static bool cuda() {
#ifdef MEOW_HAVE_VELAPOI
        return velapoi_has_cuda() != 0;
#else
        return false;
#endif
    }

    bool load(const std::string& path, std::string& err) {
#ifdef MEOW_HAVE_VELAPOI
        close();
        char e[512] = {0};
        m_ = velapoi_open(path.c_str(), 0, e, sizeof(e));
        if (!m_) { err = e[0] ? e : "velapoi_open failed"; return false; }
        hashHex_ = velapoi_model_hash_hex(m_);
        velapoi_model_hash(m_, hashRaw_.data());
        x0Size_ = velapoi_output_size(m_);
        leafCount_ = velapoi_leaf_count(m_);
        return true;
#else
        (void)path; err = "this build has no Fork-M engine (compiled without libvelapoi)"; return false;
#endif
    }
    void close() {
#ifdef MEOW_HAVE_VELAPOI
        if (m_) { velapoi_close(m_); m_ = nullptr; }
#endif
    }
    bool loaded() const { return m_ != nullptr; }
    const std::string& hashHex() const { return hashHex_; }
    const std::array<uint8_t, 32>& hashRaw() const { return hashRaw_; }
    size_t x0Size() const { return x0Size_; }
    size_t leafCount() const { return leafCount_; }

    std::array<uint8_t, 32> seed(const uint8_t* header80) const {
        std::array<uint8_t, 32> s{};
#ifdef MEOW_HAVE_VELAPOI
        if (m_) velapoi_seed(m_, header80, s.data());
#else
        (void)header80;
#endif
        return s;
    }

    /** One attempt on CUDA device `device` (< 0 = CPU). */
    bool attempt(int device, const std::array<uint8_t, 32>& seed, const std::vector<int>& tokens, VirAttempt& out, bool wantLeaves, std::string& err) const {
#ifdef MEOW_HAVE_VELAPOI
        if (!m_) { err = "Fork-M model not loaded"; return false; }
        std::vector<unsigned short> tok(tokens.begin(), tokens.end());
        out.x0.assign(x0Size_, 0);
        if (wantLeaves) out.leaves.assign(leafCount_ * 32, 0); else out.leaves.clear();
        char e[512] = {0};
        int rc = velapoi_attempt(m_, device, seed.data(), tok.data(), tok.size(), out.x0.data(), out.r.data(), out.hashpoi.data(),
                                 wantLeaves ? out.leaves.data() : nullptr, e, sizeof(e));
        if (rc) { err = e[0] ? e : ("velapoi_attempt rc " + std::to_string(rc)); return false; }
        return true;
#else
        (void)device; (void)seed; (void)tokens; (void)out; (void)wantLeaves; err = "no Fork-M engine"; return false;
#endif
    }

    /** Attempt + q-query ZML1 proof (q = 2 on mainnet). */
    bool prove(int device, const std::array<uint8_t, 32>& seed, const std::vector<int>& tokens, unsigned queries, bool bounded, VirProof& out, std::string& err) const {
#ifdef MEOW_HAVE_VELAPOI
        if (!m_) { err = "Fork-M model not loaded"; return false; }
        std::vector<unsigned short> tok(tokens.begin(), tokens.end());
        out.x0.assign(x0Size_, 0); out.leaves.assign(leafCount_ * 32, 0); out.proof.clear(); out.verified = false; out.mode = bounded ? "bounded" : "legacy";
        unsigned char* proof = nullptr; size_t len = 0; int verified = 0; char e[512] = {0};
        int rc = velapoi_prove(m_, device, seed.data(), tok.data(), tok.size(), queries, bounded ? 1 : 0, out.x0.data(), out.r.data(), out.hashpoi.data(),
                               out.leaves.data(), &proof, &len, &verified, e, sizeof(e));
        if (rc) { err = e[0] ? e : ("velapoi_prove rc " + std::to_string(rc)); if (proof) velapoi_free(proof); return false; }
        out.proof.assign(proof, proof + len); velapoi_free(proof);
        out.verified = verified != 0;
        if (!out.verified) err = e[0] ? e : "self-verify failed";
        return true;
#else
        (void)device; (void)seed; (void)tokens; (void)queries; (void)bounded; (void)out; err = "no Fork-M engine"; return false;
#endif
    }

private:
#ifdef MEOW_HAVE_VELAPOI
    velapoi_model* m_ = nullptr;
#else
    void* m_ = nullptr;
#endif
    std::string hashHex_;
    std::array<uint8_t, 32> hashRaw_{};
    size_t x0Size_ = 0, leafCount_ = 0;
};

} // namespace meow
