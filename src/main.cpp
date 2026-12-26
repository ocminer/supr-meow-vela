// supr-meow-vela — Vela (PoI v2 / sd-turbo-int) GPU miner and verify-server.
#include "virpoi.h"
#include "leaves.h"
#include "common.h"
#include "poisd.h"
#include "sha256.h"
#include "engine.h"
#include "stratum.h"
#include "httpd.h"
#include "device.h"
#include "miner_stats.h"
#include <cuda_profiler_api.h>
#include <nlohmann/json.hpp>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstring>
#include <ctime>
#include <exception>
#include <mutex>
#include <random>
#include <thread>
#include <iostream>
#include <sstream>
#include <iomanip>

using namespace meow;
using json = nlohmann::json;
static const char* VERSION_STR = "0.3.1";
static std::atomic<bool> g_stop{false};
static std::atomic<bool> g_minerFailed{false};
static std::mutex g_logmu;
static void logln(const std::string& s) {
    std::lock_guard<std::mutex> l(g_logmu);
    auto t = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now()); char buf[32]; std::strftime(buf, sizeof(buf), "%H:%M:%S", std::localtime(&t));
    std::cout << "[" << buf << "] " << s << std::endl;
}
struct Opts {
    std::string model = "sd-turbo-int.poisd", url, wallet, password = "x", host = "0.0.0.0";
    std::vector<int> devices; int batch = 4; int lanes = 2; bool tls = false; bool graph = true;
    bool fusedAttn = true; bool testAttn = false; int gemmMaxK = -1; bool fusedLoader = true; bool gnFuse = false; bool check = false, bench = false, verifyServer = false; int benchIters = 20; bool nodeCheck = false; int port = 9010; size_t memMB = 0; size_t scoreMB = 256;
    std::string seedHex, headerHex, tokensStr, x0Out, statsFile; double suggestDiff = 0; int threads = 4;
    // Fork-M / zkml-lite v4 (Vela mainnet from height 15,000): VIR model for the node-engine lane (libvelapoi)
    std::string vir = "sd-turbo-int.vir"; int virLanes = 1; bool noVir = false;
    bool fastForkm = true; int leafCheck = 0; bool benchLeaves = false;   // fast leaf-exact engine (stage 2); --leaf-check N compares it with libvelapoi
};
static meow::VirModel g_vir;   // Fork-M node engine via libvelapoi (proofs; fallback and cross-check for the fast engine)
static meow::VirGraph g_graph; // Fork-M VIR graph: node order / dims / leaf ranges for the fast leaf-exact engine
static std::atomic<bool> g_fastOk{false};   // fast engine validated on this machine (structural match + self-test [+ libvelapoi cross-check])
static void usage() {
    std::cout << "supr-meow-vela " << VERSION_STR << " — Vela PoI v2 GPU miner\n"
        "  -o, --url HOST:PORT      stratum endpoint (e.g. vela.suprnova.cc:7601)\n"
        "  -u, --user WALLET[.rig]  vela1… address with optional worker name\n"
        "  -p, --pass X             password (ignored by the pool)\n"
        "      --tls                TLS (port 7604)\n"
        "      --model FILE         sd-turbo-int.poisd (default ./sd-turbo-int.poisd)\n"
        "      --node-check         start-up check against libvelapoi instead of the built-in reference values\n"
        "      --vir FILE           Fork-M model sd-turbo-int.vir (default ./sd-turbo-int.vir; required from height 15,000)\n"
        "      --vir-lanes N        Fork-M attempts in flight per GPU (default 1)\n"
        "      --no-vir             do not load the Fork-M model (v2 jobs only)\n"
        "      --no-fast-forkm      Fork-M jobs on the node engine (libvelapoi) instead of the fast leaf-exact engine\n"
        "      --leaf-check N       compare the fast engine with libvelapoi on N random seeds (x0, every leaf, R, hashPoI)\n"
        "      --bench-leaves       --bench with the Fork-M leaf hashing enabled\n"
        "      --devices 0,1        CUDA devices (default all)\n"
        "      --batch N            inferences per lane step (default 4)\n"
        "      --lanes N            lanes (streams) per GPU (default 2)\n"
        "      --mem MB             arena per lane (default: auto)\n"
        "      --score-mb MB        attention score budget per lane (default 256)\n"
        "      --suggest-diff D     send mining.suggest_difficulty after connect\n"
        "      --stats-file FILE    atomic JSON mining stats (updated every 10s)\n"
        "      --no-graph           run eagerly (debug)\n"
        "      --check              verify the spec test vector on every selected GPU\n"
        "      --bench [N]          throughput benchmark\n"
        "      --seed HEX | --header HEX80  --tokens 320,736,3240 [--x0-out FILE]   single inference, print sha256(x0)/hashpoi\n"
        "      --verify-server --port 9010 --host 0.0.0.0   pool verifier (HTTP /verify, /health)\n";
}
static std::vector<int> parseInts(const std::string& s) { std::vector<int> v; std::stringstream ss(s); std::string t; while (std::getline(ss, t, ',')) if (!t.empty()) v.push_back(std::stoi(t)); return v; }
static Opts parse(int argc, char** argv) {
    Opts o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i]; auto next = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error("missing value for " + a); return argv[++i]; };
        if (a == "-o" || a == "--url") o.url = next(); else if (a == "-u" || a == "--user") o.wallet = next(); else if (a == "-p" || a == "--pass") o.password = next();
        else if (a == "--tls") o.tls = true; else if (a == "--model") o.model = next(); else if (a == "--devices") o.devices = parseInts(next());
        else if (a == "--vir") o.vir = next(); else if (a == "--vir-lanes") o.virLanes = std::stoi(next()); else if (a == "--no-vir") o.noVir = true;
        else if (a == "--no-fast-forkm") o.fastForkm = false; else if (a == "--leaf-check") o.leafCheck = std::stoi(next()); else if (a == "--bench-leaves") { o.bench = true; o.benchLeaves = true; if (i + 1 < argc && argv[i + 1][0] != '-') o.benchIters = std::stoi(argv[++i]); }
        else if (a == "--stats-file") o.statsFile = next(); else if (a == "--node-check") o.nodeCheck = true;
        else if (a == "--batch") o.batch = std::stoi(next()); else if (a == "--lanes") o.lanes = std::stoi(next()); else if (a == "--mem") o.memMB = std::stoul(next());
        else if (a == "--score-mb") o.scoreMB = std::stoul(next()); else if (a == "--suggest-diff") o.suggestDiff = std::stod(next()); else if (a == "--no-graph") o.graph = false; else if (a == "--attn-cublas") o.fusedAttn = false; else if (a == "--test-attn") o.testAttn = true; else if (a == "--gemm-maxk") o.gemmMaxK = std::stoi(next()); else if (a == "--no-fused-loader") o.fusedLoader = false; else if (a == "--gn-fuse") o.gnFuse = true;
        else if (a == "--check") o.check = true; else if (a == "--bench") { o.bench = true; if (i + 1 < argc && argv[i + 1][0] != '-') o.benchIters = std::stoi(argv[++i]); }
        else if (a == "--seed") o.seedHex = next(); else if (a == "--header") o.headerHex = next(); else if (a == "--x0-out") o.x0Out = next(); else if (a == "--tokens") o.tokensStr = next();
        else if (a == "--verify-server") o.verifyServer = true; else if (a == "--port") o.port = std::stoi(next()); else if (a == "--host") o.host = next(); else if (a == "--threads") o.threads = std::stoi(next());
        else if (a == "-h" || a == "--help") { usage(); std::exit(0); }
        else throw std::runtime_error("unknown option " + a);
    }
    return o;
}
static std::array<uint8_t, 32> poiSeed(const uint8_t* header80, const std::array<uint8_t, 32>& modelHashU256) {
    TaggedHasher h("POI/seed"); h.update(header80, 80); h.update(modelHashU256.data(), 32); return h.digest();
}
static std::array<uint8_t, 32> poiOut(const std::array<uint8_t, 32>& seed, const uint8_t* x0) { TaggedHasher h("POI/out"); h.update(seed.data(), 32); h.update(x0, 32768); return h.digest(); }

// ------------------------------------------------------------------ Fork-M fast engine: self-check against libvelapoi
/** Index of the VIR node owning leaf `leaf`. */
static size_t leafNode(size_t leaf) { size_t lo = 0, hi = g_graph.nodes(); while (lo + 1 < hi) { size_t mid = (lo + hi) / 2; if (g_graph.node(mid).leaf0 <= leaf) lo = mid; else hi = mid; } return lo; }
/** Compare fast-engine outputs (x0, leaves) with the node engine (when loaded). Returns mismatching samples; -1 = engine error. */
static long leafCompareBuf(int B, size_t nL, size_t LB, const uint8_t* x0, const uint8_t* leaves, int dev, const std::vector<int>& tokens,
                           const std::vector<std::array<uint8_t, 32>>& seeds, bool verbose, double* nodeMs = nullptr) {
    long bad = 0; double nodeTotal = 0;
    for (int b = 0; b < B; ++b) {
        auto R = leavesCommitment(&leaves[b * LB], nL); auto hp = poiOut5(seeds[b], &x0[b * 32768], 32768, R);
        if (!g_vir.loaded()) { if (verbose) logln("  sample " + std::to_string(b) + ": hashpoi " + hex(hp.data(), 32) + " R " + hex(R.data(), 32) + " (no libvelapoi cross-check)"); continue; }
        VirAttempt out; std::string err; auto t0 = std::chrono::steady_clock::now();
        if (!g_vir.attempt(dev, seeds[b], tokens, out, true, err)) { logln("  node engine failed: " + err); return -1; }
        nodeTotal += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const bool x0ok = std::memcmp(out.x0.data(), &x0[b * 32768], 32768) == 0, rok = std::memcmp(out.r.data(), R.data(), 32) == 0, hok = std::memcmp(out.hashpoi.data(), hp.data(), 32) == 0;
        size_t firstBad = nL; size_t nbad = 0;
        for (size_t l = 0; l < nL; ++l) if (std::memcmp(&out.leaves[l * 32], &leaves[b * LB + l * 32], 32) != 0) { if (firstBad == nL) firstBad = l; ++nbad; }
        if (x0ok && rok && hok && nbad == 0) { if (verbose) logln("  sample " + std::to_string(b) + ": x0, " + std::to_string(nL) + " leaves, R, hashPoI all match the node engine"); continue; }
        ++bad;
        std::string msg = "  sample " + std::to_string(b) + ": MISMATCH x0 " + (x0ok ? "ok" : "DIFF") + ", R " + (rok ? "ok" : "DIFF") + ", hashPoI " + (hok ? "ok" : "DIFF") + ", leaves differing " + std::to_string(nbad) + "/" + std::to_string(nL);
        if (firstBad < nL) { size_t n = leafNode(firstBad); const auto& nd = g_graph.node(n); std::string ds; for (auto d : nd.dims) ds += (ds.empty() ? "[" : ",") + std::to_string(d); msg += "; first at leaf " + std::to_string(firstBad) + " = node " + std::to_string(n) + " " + virOpName(nd.op) + ds + "] leaf " + std::to_string(firstBad - nd.leaf0); }
        logln(msg);
    }
    if (nodeMs) *nodeMs = nodeTotal;
    return bad;
}
/** Run the fast engine on `seeds` (batch) and compare every output with the node engine (when loaded). Returns the number of mismatching samples; -1 = engine error. */
static long leafCompare(Engine& eng, int dev, const std::vector<int>& tokens, const std::vector<std::array<uint8_t, 32>>& seeds, bool verbose, double* fastMs = nullptr, double* nodeMs = nullptr) {
    const int B = eng.batch(); const size_t LB = eng.leafBytes(), nL = eng.leafCount();
    std::vector<uint8_t> sbuf(size_t(B) * 32), x0(size_t(B) * 32768), leaves(size_t(B) * LB);
    for (int b = 0; b < B; ++b) std::memcpy(&sbuf[b * 32], seeds[b].data(), 32);
    eng.setPrompt(tokens);
    eng.run(sbuf.data(), x0.data(), leaves.data());
    if (fastMs) *fastMs = eng.lastMs;
    return leafCompareBuf(B, nL, LB, x0.data(), leaves.data(), dev, tokens, seeds, verbose, nodeMs);
}
/**
 * Reference outputs of the consensus engine (libvelapoi, each with a verified proof) for the sd-turbo model: hashPoI commits to the
 * seed, x0 and all 9,415 leaves, so one equal value proves the whole attempt. No second engine has to fit next to the fast one.
 */
struct GoldenAttempt { const char* model; const char* header; std::vector<int> tokens; const char* hashpoi; };
static const GoldenAttempt GOLDEN[] = {
    {"4539e064ca8b7197e5c39e86a3e1454b632c62faade38b2ffb13b3875c08e6ad",
     "46d97dcf5f757fd1b03b159446470e247de968b9dd8d4a4ccf38c1024fd63dfe65d172dfe2b7ac08d9d7f4e14a1ba130e3bfbd97bee835caa8e4ca10392a281b15f3ff09a110ba5ad9be640f41c93172",
     {320, 736, 3240}, "484c42dd2de703871bd633bcd1d8c715f87b9d458d73ec91a4760306bb36c539"},
    {"4539e064ca8b7197e5c39e86a3e1454b632c62faade38b2ffb13b3875c08e6ad",
     "4aa80a258d6ed58a6082e3451c1e781da15acac5433f139c601a2a5178cb61d6d76aa7f1ce5745e24fa83ab802d2f41b468322b6adec0b1a6ae25da8b2a8b22796df5e854289fb3ff74795f9c12e33bf",
     {320, 13717, 525, 320, 18813, 10625, 536, 7689}, "9d7c4785873b08b91f9f5f007f13cd28177fd178f972b8dddf604b43d5e16ae7"}};
static bool goldenKnown() { return g_graph.nodes() && g_graph.hashHex() == GOLDEN[0].model; }
static EngineConfig baseConfig(const Opts& o, int batch) {
    EngineConfig cfg; cfg.batch = batch; cfg.graph = o.graph; cfg.fusedAttention = o.fusedAttn; cfg.customGemmMaxK = o.gemmMaxK; cfg.fusedLoader = o.fusedLoader; cfg.gnFuse = o.gnFuse; cfg.scoreBytes = o.scoreMB << 20;
    return cfg;
}
/** Start-up validation of the fast engine on one GPU against GOLDEN: both batch positions, two prompts. */
static bool goldenSelfCheck(const Opts& o, const DevModel& dm, int dev) {
    try {
        auto t0 = std::chrono::steady_clock::now();
        leafHashSelfTest(dev);
        EngineConfig cfg = baseConfig(o, 2); cfg.graph = false; cfg.arenaBytes = (o.memMB ? o.memMB : size_t(1024)) << 20; cfg.leafGraph = &g_graph;
        Engine eng(dm, cfg);
        const size_t LB = eng.leafBytes(), nL = eng.leafCount();
        std::vector<uint8_t> sbuf(2 * 32), x0(2 * 32768), leaves(2 * LB);
        for (const auto& g : GOLDEN) {
            const auto seed = g_graph.seed(unhex(g.header).data());
            for (int b = 0; b < 2; ++b) std::memcpy(&sbuf[b * 32], seed.data(), 32);
            eng.setPrompt(g.tokens);
            eng.run(sbuf.data(), x0.data(), leaves.data());
            for (int b = 0; b < 2; ++b) {
                const auto hp = poiOut5(seed, &x0[b * 32768], 32768, leavesCommitment(&leaves[b * LB], nL));
                if (hex(hp.data(), 32) != g.hashpoi) { logln("GPU " + std::to_string(dev) + ": Fork-M fast engine self-check FAILED (hashPoI " + hex(hp.data(), 32) + ", expected " + g.hashpoi + ")"); return false; }
            }
        }
        logln("GPU " + std::to_string(dev) + ": Fork-M fast engine self-check OK (2 reference attempts, " + std::to_string(g_graph.leafCount()) + " leaves, " + std::to_string(int(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count())) + " ms)");
        return true;
    } catch (const std::exception& e) { logln("GPU " + std::to_string(dev) + ": Fork-M fast engine self-check ERROR: " + e.what()); return false; }
}
static bool loadNodeEngine(const Opts& o) {
    if (g_vir.loaded() || o.noVir) return g_vir.loaded();
    std::string e; auto tv = std::chrono::steady_clock::now();
    if (g_vir.load(o.vir, e)) logln("Fork-M model " + o.vir + ": hash " + g_vir.hashHex() + ", " + std::to_string(g_vir.leafCount()) + " leaves (" + std::to_string(int(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv).count())) + " ms, " + (VirModel::cuda() ? "CUDA" : "CPU") + " node engine)");
    else logln("Fork-M node engine not loaded: " + e);
    return g_vir.loaded();
}
/** Prompt rule of the consensus (Vela Core CheckPromptForModel for sd-turbo): 1..75 token ids below 49,406. */
static bool promptValid(const std::vector<int>& t) {
    if (t.empty() || t.size() > 75) return false;
    for (int x : t) if (x < 0 || x >= 49406) return false;
    return true;
}
/**
 * Batch and arena per lane. A leaf-mode batch needs 640 MiB per sample for the engine to use its overlapping block arenas (379 MiB without), and every lane
 * keeps leaf, prompt and graph buffers outside the arena. Only what is needed is reserved; small cards get a smaller batch.
 */
static size_t planArena(const Opts& o, size_t freeB, int& batch) {
    if (o.memMB) return o.memMB << 20;
    const double freeMB = double(freeB >> 20);
    for (;; --batch) {
        const double avail = (freeMB - 400.0) / o.lanes - (120.0 + 44.0 * batch), need = 650.0 * batch + 40.0, least = 400.0 * batch + 40.0;
        if (avail >= least || batch == 1) return size_t(std::max(64.0, std::min(avail, need))) << 20;
    }
}
/** Startup validation of the fast engine on one GPU: GPU hash kernels vs host, VIR graph vs engine structure, outputs vs libvelapoi. */
static bool fastSelfCheck(const Opts& o, const DevModel& dm, int dev) {
    if (!o.fastForkm) { logln("Fork-M fast engine disabled (--no-fast-forkm)"); return false; }
    if (g_graph.nodes() == 0) return false;
    try {
        auto t0 = std::chrono::steady_clock::now();
        leafHashSelfTest(dev);
        if (g_vir.loaded() && g_vir.hashHex() != g_graph.hashHex()) { logln("Fork-M fast engine: VIR hash mismatch between the graph reader (" + g_graph.hashHex() + ") and libvelapoi (" + g_vir.hashHex() + ")"); return false; }
        std::vector<std::array<uint8_t, 32>> seeds = {sha256("supr-meow-vela fast-check 0", 27), sha256("supr-meow-vela fast-check 1", 27)};
        const std::vector<int> tokens = {320, 736, 3240};
        std::vector<uint8_t> sbuf(2 * 32), x0(2 * 32768), leaves;
        size_t LB = 0, nL = 0;
        double fastMs = 0, nodeMs = 0;
        {
            // Release the fast engine's arena BEFORE running libvelapoi so the node engine never OOMs on any VRAM size.
            EngineConfig cfg; cfg.batch = 2; cfg.graph = false; cfg.fusedAttention = o.fusedAttn; cfg.customGemmMaxK = o.gemmMaxK; cfg.fusedLoader = o.fusedLoader; cfg.gnFuse = o.gnFuse; cfg.scoreBytes = o.scoreMB << 20;
            cfg.arenaBytes = o.memMB ? (o.memMB << 20) : (1024u << 20);
            cfg.leafGraph = &g_graph;
            Engine eng(dm, cfg);
            LB = eng.leafBytes(); nL = eng.leafCount();
            leaves.resize(2 * LB);
            for (int b = 0; b < 2; ++b) std::memcpy(&sbuf[b * 32], seeds[b].data(), 32);
            eng.setPrompt(tokens);
            eng.run(sbuf.data(), x0.data(), leaves.data());
            fastMs = eng.lastMs;
        }
        long bad = leafCompareBuf(2, nL, LB, x0.data(), leaves.data(), dev, tokens, seeds, false, &nodeMs);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (bad != 0) { logln("Fork-M fast engine: self-check FAILED (" + std::to_string(bad) + " mismatching samples) — Fork-M jobs will use the node engine"); return false; }
        logln("Fork-M fast engine: self-check OK on GPU " + std::to_string(dev) + " (structure = " + std::to_string(g_graph.nodes()) + " VIR nodes / " + std::to_string(g_graph.leafCount()) + " leaves" + (g_vir.loaded() ? ", x0/leaves/R/hashPoI identical to the node engine" : ", NO libvelapoi cross-check") + "; " + std::to_string(int(sec * 1000)) + " ms, fast batch-2 forward " + std::to_string(int(fastMs)) + " ms" + (g_vir.loaded() ? ", node engine " + std::to_string(int(nodeMs / 2)) + " ms/attempt" : "") + ")");
        return true;
    } catch (const std::exception& e) { logln(std::string("Fork-M fast engine: self-check ERROR: ") + e.what() + " — Fork-M jobs will use the node engine"); return false; }
}
static int runLeafCheck(const Opts& o, const Poisd& model, const std::vector<int>& devs) {
    if (g_graph.nodes() == 0) { logln("--leaf-check needs the VIR model (--vir)"); return 1; }
    const int dev = devs[0];
    DevModel dm; dm.load(dev, model);
    leafHashSelfTest(dev); logln("GPU leaf hash kernels: OK vs host SHA-256");
    std::mt19937_64 rng(12345);
    std::vector<std::vector<int>> prompts = {{320, 736, 3240}, {1125, 320, 1125, 25, 320}, {49405}, {7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7}};
    struct Round { std::vector<int> tokens; std::vector<std::array<uint8_t, 32>> seeds; std::vector<uint8_t> x0, leaves; };
    std::vector<Round> rounds(o.leafCheck);
    size_t nL = 0, LB = 0, peak = 0; double fastTot = 0;
    {
        EngineConfig cfg; cfg.batch = o.batch; cfg.graph = o.graph; cfg.fusedAttention = o.fusedAttn; cfg.customGemmMaxK = o.gemmMaxK; cfg.fusedLoader = o.fusedLoader; cfg.gnFuse = o.gnFuse; cfg.scoreBytes = o.scoreMB << 20; if (o.memMB) cfg.arenaBytes = o.memMB << 20;
        cfg.leafGraph = &g_graph;
        Engine eng(dm, cfg);
        nL = eng.leafCount(); LB = eng.leafBytes();
        std::vector<uint8_t> sbuf(size_t(o.batch) * 32);
        for (int it = 0; it < o.leafCheck; ++it) {
            auto& rd = rounds[it];
            rd.tokens = prompts[it % prompts.size()];
            rd.seeds.resize(o.batch);
            for (auto& sd : rd.seeds) for (auto& b : sd) b = uint8_t(rng());
            for (int b = 0; b < o.batch; ++b) std::memcpy(&sbuf[b * 32], rd.seeds[b].data(), 32);
            rd.x0.resize(size_t(o.batch) * 32768); rd.leaves.resize(size_t(o.batch) * LB);
            eng.setPrompt(rd.tokens);
            eng.run(sbuf.data(), rd.x0.data(), rd.leaves.data());
            fastTot += eng.lastMs;
        }
        peak = eng.arenaPeak();
    }
    long totalBad = 0; int samples = 0; double nodeTot = 0;
    for (int it = 0; it < o.leafCheck; ++it) {
        const auto& rd = rounds[it];
        logln("leaf-check round " + std::to_string(it + 1) + "/" + std::to_string(o.leafCheck) + " (" + std::to_string(rd.tokens.size()) + " tokens, batch " + std::to_string(o.batch) + ")");
        double nm = 0;
        long bad = leafCompareBuf(o.batch, nL, LB, rd.x0.data(), rd.leaves.data(), dev, rd.tokens, rd.seeds, true, &nm);
        if (bad < 0) return 2;
        totalBad += bad; samples += o.batch; nodeTot += nm;
    }
    logln("leaf-check: " + std::to_string(samples - totalBad) + "/" + std::to_string(samples) + " samples identical to the node engine; fast engine " + std::to_string(fastTot / std::max(1, o.leafCheck)) + " ms per batch of " + std::to_string(o.batch) + (g_vir.loaded() ? ", node engine " + std::to_string(nodeTot / std::max(1, samples)) + " ms per attempt" : "") + "; arena peak " + std::to_string(peak >> 20) + " MiB");
    return totalBad ? 1 : 0;
}

// ------------------------------------------------------------------ single inference / check
static int runSingle(const Opts& o, const Poisd& model, const std::vector<int>& devs, std::array<uint8_t, 32> seed, const std::vector<int>& tokens, const char* expectHex) {
    DevModel dm; dm.load(devs[0], model);
    EngineConfig cfg; cfg.batch = o.batch; cfg.graph = o.graph; cfg.fusedAttention = o.fusedAttn; cfg.customGemmMaxK = o.gemmMaxK; cfg.fusedLoader = o.fusedLoader; cfg.gnFuse = o.gnFuse; cfg.scoreBytes = o.scoreMB << 20; if (o.memMB) cfg.arenaBytes = o.memMB << 20;
    Engine eng(dm, cfg);
    auto t0 = std::chrono::steady_clock::now();
    eng.setPrompt(tokens);
    double promptMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::vector<uint8_t> seeds(size_t(cfg.batch) * 32), x0(size_t(cfg.batch) * 32768);
    for (int b = 0; b < cfg.batch; ++b) std::memcpy(&seeds[b * 32], seed.data(), 32);
    eng.run(seeds.data(), x0.data());
    eng.run(seeds.data(), x0.data());
    auto d = sha256(x0.data(), 32768);
    std::string got = hex(d.data(), 32);
    auto hp = poiOut(seed, x0.data());
    bool same = true; for (int b = 1; b < cfg.batch; ++b) if (std::memcmp(x0.data(), &x0[b * 32768], 32768) != 0) same = false;
    logln("prompt (text encoder + cross KV): " + std::to_string(int(promptMs)) + " ms; batch " + std::to_string(cfg.batch) + " forward " + std::to_string(eng.lastMs) + " ms (" + std::to_string(1000.0 * cfg.batch / eng.lastMs) + " inf/s); arena peak " + std::to_string(eng.arenaPeak() >> 20) + " MiB");
    logln("seed " + hex(seed.data(), 32));
    logln("sha256(x0) = " + got);
    logln("hashpoi    = " + hex(hp.data(), 32));
    if (!o.x0Out.empty()) { FILE* f = std::fopen(o.x0Out.c_str(), "w"); if (f) { std::string hx = hex(x0.data(), 32768); std::fwrite(hx.data(), 1, hx.size(), f); std::fclose(f); logln("x0 hex written to " + o.x0Out); } }
    if (!same) { logln("FAIL: batch lanes disagree"); return 2; }
    if (expectHex) { if (got == expectHex) { logln("CHECK OK — matches the sdint.py test vector"); return 0; } logln(std::string("CHECK FAILED — expected ") + expectHex); return 1; }
    return 0;
}

// ------------------------------------------------------------------ benchmark
#ifdef MEOW_ATTN_STATS
namespace meow { void k_attn_stats_dump(); }
#endif
static int runBench(const Opts& o, const Poisd& model, const std::vector<int>& devs) {
    std::vector<int> tokens = {320, 736, 3240};
    std::atomic<uint64_t> total{0};
    std::atomic<bool> failed{false};
    std::vector<std::thread> ths; std::mutex mu;
    auto t0 = std::chrono::steady_clock::now();
    for (int dev : devs) ths.emplace_back([&, dev] {
        try {
            DevModel dm; dm.load(dev, model);
            size_t freeB = 0, totB = 0; cudaMemGetInfo(&freeB, &totB);
            int batch = o.batch; const size_t arena = planArena(o, freeB, batch); EngineConfig cfg = baseConfig(o, batch); cfg.arenaBytes = arena;
            if (o.benchLeaves) { if (g_graph.nodes() == 0) throw std::runtime_error("--bench-leaves needs the VIR model (--vir)"); cfg.leafGraph = &g_graph; }
            std::vector<std::unique_ptr<Engine>> lanes; for (int l = 0; l < o.lanes; ++l) { lanes.emplace_back(new Engine(dm, cfg)); lanes.back()->setPrompt(tokens); }
            std::vector<std::thread> lt; std::atomic<uint64_t> devTotal{0};
            std::exception_ptr laneError; std::mutex laneErrorMu;
            // warm-up (graph capture + cuBLASLt autotune) is excluded from the timed window
            { std::vector<uint8_t> seeds(size_t(batch) * 32, 7), x0(size_t(batch) * 32768); for (auto& e : lanes) { e->submit(seeds.data()); e->submit(seeds.data()); e->collect(x0.data()); e->collect(x0.data()); } }   // both pipeline slots captured
            cudaProfilerStart();                       // nsys --capture-range=cudaProfilerApi: profile only the steady state
            auto td = std::chrono::steady_clock::now();
            for (int l = 0; l < o.lanes; ++l) lt.emplace_back([&, l] {
                try {
                    std::mt19937_64 rng(dev * 100 + l); std::vector<uint8_t> seeds(size_t(batch) * 32), x0(size_t(batch) * 32768), leaves(size_t(batch) * lanes[l]->leafBytes());
                    // two batches in flight per lane: the GPU never waits for the host-side hashing / copies
                    for (auto& b : seeds) b = uint8_t(rng());
                    lanes[l]->submit(seeds.data());
                    for (int it = 0; it < o.benchIters; ++it) {
                        if (it + 1 < o.benchIters) { for (auto& b : seeds) b = uint8_t(rng()); lanes[l]->submit(seeds.data()); }
                        lanes[l]->collect(x0.data(), o.benchLeaves ? leaves.data() : nullptr);
                        for (int b = 0; b < batch; ++b) { auto s = std::array<uint8_t, 32>{}; std::memcpy(s.data(), &seeds[b * 32], 32);
                            if (o.benchLeaves) { auto R = leavesCommitment(&leaves[b * lanes[l]->leafBytes()], lanes[l]->leafCount()); poiOut5(s, &x0[b * 32768], 32768, R); } else poiOut(s, &x0[b * 32768]); }
                        devTotal += batch; total += batch;
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lock(laneErrorMu);
                    if (!laneError) laneError = std::current_exception();
                }
            });
            for (auto& t : lt) t.join();
            cudaProfilerStop();
            if (laneError) std::rethrow_exception(laneError);
            double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td).count();
            std::lock_guard<std::mutex> l(mu);
            logln("GPU " + std::to_string(dev) + ": " + std::to_string(devTotal.load()) + " inferences in " + std::to_string(s) + " s = " + std::to_string(devTotal / s) + " inf/s (batch " + std::to_string(batch) + " x " + std::to_string(o.lanes) + " lanes, last step " + std::to_string(lanes[0]->lastMs) + " ms, arena peak " + std::to_string(lanes[0]->arenaPeak() >> 20) + " MiB)");
        } catch (const std::exception& e) { failed = true; logln("GPU " + std::to_string(dev) + " bench error: " + e.what()); }
    });
    for (auto& t : ths) t.join();
#ifdef MEOW_ATTN_STATS
    meow::k_attn_stats_dump();
#endif
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    logln("TOTAL " + std::to_string(total.load()) + " inferences, " + std::to_string(total / s) + " inf/s incl. setup");
    return failed ? 1 : 0;
}

// ------------------------------------------------------------------ verify server
static int runVerifyServer(const Opts& o, const Poisd& model, const std::vector<int>& devs) {
    struct Slot { std::unique_ptr<DevModel> dm; std::unique_ptr<Engine> eng; std::mutex mu; int dev = 0; };
    std::vector<std::unique_ptr<Slot>> slots;
    for (int dev : devs) {
        auto s = std::make_unique<Slot>(); s->dev = dev; s->dm = std::make_unique<DevModel>(); s->dm->load(dev, model);
        if (slots.empty() && g_graph.nodes()) g_fastOk = fastSelfCheck(o, *s->dm, dev);
        EngineConfig cfg; cfg.batch = 1; cfg.graph = o.graph; cfg.fusedAttention = o.fusedAttn; cfg.customGemmMaxK = o.gemmMaxK; cfg.fusedLoader = o.fusedLoader; cfg.gnFuse = o.gnFuse; cfg.scoreBytes = o.scoreMB << 20; if (o.memMB) cfg.arenaBytes = o.memMB << 20;
        if (g_fastOk) cfg.leafGraph = &g_graph;        // one engine verifies v2 (x0) and Fork-M (x0 + leaves) shares
        s->eng = std::make_unique<Engine>(*s->dm, cfg); s->eng->setPrompt({320, 736, 3240});
        std::vector<uint8_t> seed(32, 1), x0(32768), lv(s->eng->leafBytes()); s->eng->run(seed.data(), x0.data(), g_fastOk ? lv.data() : nullptr);
        slots.push_back(std::move(s));
        logln("verify-server: GPU " + std::to_string(dev) + " ready (" + std::to_string(s ? 0 : slots.back()->eng->lastMs) + ")");
    }
    std::string mh = model.model_hash_natural(); auto mhU = model.model_hash_uint256();
    std::atomic<size_t> rr{0}; std::atomic<uint64_t> nreq{0}, nvalid{0}, nprove{0};
    Httpd srv(o.host, o.port, [&](const HttpRequest& r) -> HttpResponse {
        HttpResponse resp;
        if (r.method == "GET" && r.path == "/health") {
            json h = {{"status", "ok"}, {"engine", "supr-meow-vela"}, {"version", VERSION_STR}, {"model_hash", mh}, {"gpus", slots.size()}, {"requests", nreq.load()}, {"valid", nvalid.load()},
                      {"poi_versions", (g_vir.loaded() || g_fastOk) ? json::array({2, 3, 4}) : json::array({2})}, {"forkm_model_hash", g_fastOk ? json(g_graph.hashHex()) : g_vir.loaded() ? json(g_vir.hashHex()) : json(nullptr)},
                      {"forkm_fast_engine", g_fastOk.load()}, {"prove", g_vir.loaded()}, {"proofs", nprove.load()}};
            resp.body = h.dump(); return resp;
        }
        // Fork-M / zkml-lite v4: full attempt with leaves + q=2 proof for a block candidate (pool-side prover)
        if (r.method == "POST" && r.path == "/prove") {
            json q; try { q = json::parse(r.body); } catch (...) { resp.status = 400; resp.body = "{\"detail\":\"bad json\"}"; return resp; }
            if (!g_vir.loaded()) { resp.status = 503; resp.body = "{\"detail\":\"this verifier has no Fork-M model\"}"; return resp; }
            std::string hh = q.value("header80_hex", ""), mhq = q.value("model_hash_hex", ""); for (auto& c : mhq) c = char(tolower(c));
            std::vector<int> tokens; for (auto& t : q.value("prompt_tokens", json::array())) tokens.push_back(t.get<int>());
            unsigned queries = q.value("queries", 2u); bool bounded = q.value("mode", std::string("legacy")) == "bounded";
            std::vector<uint8_t> header; try { header = unhex(hh); } catch (...) { resp.status = 400; resp.body = "{\"detail\":\"bad hex\"}"; return resp; }
            if (header.size() != 80 || tokens.empty() || tokens.size() > 75 || queries > 64) { resp.status = 400; resp.body = "{\"detail\":\"header80_hex (80 bytes), prompt_tokens (1-75) and queries (0-64) required\"}"; return resp; }
            if (!mhq.empty() && mhq != g_vir.hashHex()) { resp.status = 409; resp.body = json{{"detail", "model_mismatch"}, {"model_hash", g_vir.hashHex()}}.dump(); return resp; }
            auto t0 = std::chrono::steady_clock::now();
            auto seed = g_vir.seed(header.data());
            VirProof out; std::string err; bool ok;
            { Slot& s = *slots[rr++ % slots.size()]; std::lock_guard<std::mutex> l(s.mu); ok = g_vir.prove(s.dev, seed, tokens, queries, bounded, out, err); }
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (!ok) { resp.status = 500; resp.body = json{{"detail", err}}.dump(); logln("prove FAILED " + err); return resp; }
            nprove++;
            resp.body = json{{"model_hash", g_vir.hashHex()}, {"model_id", 256}, {"x0_hex", hex(out.x0)}, {"r_hex", hex(out.r.data(), 32)}, {"hashpoi_hex", hex(out.hashpoi.data(), 32)},
                             {"leaf_count", out.leaves.size() / 32}, {"leaves_hex", hex(out.leaves)}, {"queries", queries}, {"mode", out.mode}, {"proof_bytes", out.proof.size()},
                             {"proof_verified", out.verified}, {"proof_hex", hex(out.proof)}, {"elapsed_s", sec}, {"gpu", true}}.dump();
            logln("prove " + out.mode + " " + std::to_string(out.proof.size()) + " B in " + std::to_string(int(sec * 1000)) + " ms" + (out.verified ? "" : " SELF-VERIFY FAILED: " + err));
            return resp;
        }
        if (r.method != "POST" || r.path != "/verify") { resp.status = 404; resp.body = "{\"error\":\"not found\"}"; return resp; }
        json q; try { q = json::parse(r.body); } catch (...) { resp.status = 400; resp.body = "{\"error\":\"bad json\"}"; return resp; }
        auto fail = [&](const char* reason) { resp.body = json{{"valid", false}, {"verify_ms", 0}, {"recomputed_hpoi_ok", false}, {"x0_match", false}, {"reason", reason}}.dump(); return resp; };
        nreq++;
        std::string hh = q.value("header80_hex", ""), xh = q.value("x0_hex", ""), ph = q.value("hashpoi_hex", ""), mhq = q.value("model_hash_hex", "");
        std::vector<int> tokens; for (auto& t : q.value("prompt_tokens", json::array())) tokens.push_back(t.get<int>());
        for (auto& c : mhq) c = char(tolower(c));
        const int pv = q.value("poi_version", 2);
        if (pv >= 3) {
            // Fork-M share: recompute x0 AND the leaves commitment R — fast leaf-exact engine when validated, else the node engine
            const bool fast = g_fastOk.load();
            if (!fast && !g_vir.loaded()) { resp.status = 503; resp.body = json{{"valid", false}, {"reason", "forkm_not_available"}, {"detail", "this verifier has no Fork-M model"}}.dump(); return resp; }
            if (mhq != (fast ? g_graph.hashHex() : g_vir.hashHex())) return fail("model_mismatch");
            std::string rh = q.value("r_hex", "");
            std::vector<uint8_t> header, x0c, hp, rb;
            try { header = unhex(hh); x0c = unhex(xh); hp = unhex(ph); if (!rh.empty()) rb = unhex(rh); } catch (...) { resp.status = 400; resp.body = "{\"error\":\"bad hex\"}"; return resp; }
            if (header.size() != 80) return fail("bad_header_len");
            if (x0c.size() != 32768) return fail("bad_x0_len");
            if (hp.size() != 32 || (!rb.empty() && rb.size() != 32)) return fail("bad_hpoi_len");
            if (tokens.empty() || tokens.size() > 75) return fail("bad_tokens");
            auto t0 = std::chrono::steady_clock::now();
            std::vector<uint8_t> x0(32768); std::array<uint8_t, 32> R{}, hpoi{};
            if (fast) {
                auto seed = g_graph.seed(header.data());
                Slot& s = *slots[rr++ % slots.size()]; std::lock_guard<std::mutex> l(s.mu);
                std::vector<uint8_t> leaves(s.eng->leafBytes());
                s.eng->setPrompt(tokens); s.eng->run(seed.data(), x0.data(), leaves.data());
                R = leavesCommitment(leaves.data(), s.eng->leafCount()); hpoi = poiOut5(seed, x0.data(), 32768, R);
            } else {
                auto seed = g_vir.seed(header.data());
                VirAttempt out; std::string err; bool ok;
                { Slot& s = *slots[rr++ % slots.size()]; std::lock_guard<std::mutex> l(s.mu); ok = g_vir.attempt(s.dev, seed, tokens, out, false, err); }
                if (!ok) { resp.status = 500; resp.body = json{{"detail", err}}.dump(); logln("verify v" + std::to_string(pv) + " ERROR " + err); return resp; }
                x0 = out.x0; R = out.r; hpoi = out.hashpoi;
            }
            int ms = int(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            bool x0ok = x0 == x0c, rok = rb.empty() || std::memcmp(R.data(), rb.data(), 32) == 0, hpok = std::memcmp(hpoi.data(), hp.data(), 32) == 0, valid = x0ok && rok && hpok;
            if (valid) nvalid++;
            resp.body = json{{"valid", valid}, {"verify_ms", ms}, {"recomputed_hpoi_ok", hpok}, {"x0_match", x0ok}, {"r_match", rok}, {"poi_version", pv}, {"engine", fast ? "fast" : "node"},
                             {"reason", valid ? json(nullptr) : json(!x0ok ? "x0_mismatch" : !rok ? "r_mismatch" : "hpoi_mismatch")}}.dump();
            logln(std::string("verify v") + std::to_string(pv) + " " + (valid ? "VALID" : "INVALID") + " " + std::to_string(ms) + " ms " + std::to_string(tokens.size()) + " tokens (" + (fast ? "fast" : "node") + " engine)");
            return resp;
        }
        if (mhq != mh) return fail("model_mismatch");
        std::vector<uint8_t> header, x0c, hp;
        try { header = unhex(hh); x0c = unhex(xh); hp = unhex(ph); } catch (...) { resp.status = 400; resp.body = "{\"error\":\"bad hex\"}"; return resp; }
        if (header.size() != 80) return fail("bad_header_len");
        if (x0c.size() != 32768) return fail("bad_x0_len");
        if (hp.size() != 32) return fail("bad_hpoi_len");
        if (tokens.empty() || tokens.size() > 75) return fail("bad_tokens");
        auto t0 = std::chrono::steady_clock::now();
        auto seed = poiSeed(header.data(), mhU);
        std::vector<uint8_t> x0(32768);
        { Slot& s = *slots[rr++ % slots.size()]; std::lock_guard<std::mutex> l(s.mu); s.eng->setPrompt(tokens); s.eng->run(seed.data(), x0.data()); }
        auto hpoi = poiOut(seed, x0.data());
        int ms = int(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        bool x0ok = x0 == x0c, hpok = std::memcmp(hpoi.data(), hp.data(), 32) == 0, valid = x0ok && hpok;
        if (valid) nvalid++;
        resp.body = json{{"valid", valid}, {"verify_ms", ms}, {"recomputed_hpoi_ok", hpok}, {"x0_match", x0ok}, {"reason", valid ? json(nullptr) : json(!x0ok ? "x0_mismatch" : "hpoi_mismatch")}}.dump();
        logln(std::string("verify ") + (valid ? "VALID" : "INVALID") + " " + std::to_string(ms) + " ms height-prompt " + std::to_string(tokens.size()) + " tokens");
        return resp;
    }, o.threads);
    srv.start();
    logln("verify-server listening on " + o.host + ":" + std::to_string(o.port) + " (model " + mh.substr(0, 16) + "…, " + std::to_string(slots.size()) + " GPU" +
          (g_fastOk ? ", Fork-M fast engine: /verify v2-v4" : g_vir.loaded() ? ", Fork-M node engine: /verify v2-v4" : ", NO Fork-M model: v2 only") + (g_vir.loaded() ? ", /prove" : ", no /prove") + ")");
    while (!g_stop) std::this_thread::sleep_for(std::chrono::milliseconds(200));
    srv.stop();
    return 0;
}

// ------------------------------------------------------------------ mining
struct LaneStats { std::atomic<uint64_t> inferences{0}; std::atomic<double> bestDiff{0}; };
static double hashDifficulty(const uint8_t* hLE) {
    // difficulty = (2^256-1) / hash  (hash as little-endian integer)
    long double v = 0; for (int i = 31; i >= 0; --i) v = v * 256 + hLE[i];
    if (v <= 0) return 1e300;
    return (long double)std::ldexp(1.0L, 256) / v;
}
static void mineLane(const Opts& o, const DevModel& dm, EngineConfig cfg, StratumClient& client, int dev, int lane, uint32_t en2, LaneStats& ls, std::array<uint8_t, 32> modelHashU256, std::string modelHashNat) {
    std::string tag = "GPU " + std::to_string(dev) + " lane " + std::to_string(lane) + ": ";
    try {
        // Fork-M (Vela mainnet height 15,000): on the first payload v3/v4 job the lane rebuilds its engine in leaf mode (the
        // fast leaf-exact engine, g_fastOk) and submits x0 + R + hashPoI. Without a validated fast engine the v2 engine is
        // released (its arena takes nearly all free VRAM) and the node-engine lane (mineLaneVir) mines instead.
        std::unique_ptr<Engine> engp; bool leaf = false;
        int B = cfg.batch;
        std::vector<uint8_t> seeds(size_t(B) * 32), x0(size_t(B) * 32768), leaves;
        std::vector<std::array<uint8_t, 32>> seedArr(B);
        std::vector<std::array<uint8_t, 80>> headers(B);
        uint64_t lastGen = 0; Job job; uint8_t tmpl[80]; bool have = false; uint32_t nonce = uint32_t(lane) << 28; std::string en2Hex;
        Job pendJob; std::vector<std::array<uint8_t, 80>> pendHeaders(B); std::vector<std::array<uint8_t, 32>> pendSeeds(B);
        { char b[16]; std::snprintf(b, sizeof(b), "%08x", en2); en2Hex = b; }
        bool warned = false, idleLogged = false; uint64_t badGen = 0;
        while (!g_stop) {
            Job j;
            if (!client.currentJob(j)) { std::this_thread::sleep_for(std::chrono::milliseconds(100)); continue; }
            const bool wantLeaf = j.poiVersion >= 3;
            if (wantLeaf && !g_fastOk) {
                if (engp) { engp.reset(); logln(tag + "Fork-M job (payload v" + std::to_string(j.poiVersion) + ") — v2 engine released, this lane idles"); idleLogged = true; }
                else if (!idleLogged) { logln(tag + "Fork-M job (payload v" + std::to_string(j.poiVersion) + ") — v2 lane idle, the Fork-M lane mines"); idleLogged = true; }
                have = false; lastGen = 0;
                std::this_thread::sleep_for(std::chrono::milliseconds(200)); continue;
            }
            idleLogged = false;
            if (engp && leaf != wantLeaf) { engp.reset(); have = false; lastGen = 0; logln(tag + (wantLeaf ? "Fork-M job (payload v" + std::to_string(j.poiVersion) + ") — switching to the leaf-exact engine" : "payload v2 job — switching back to the v2 engine")); }
            if (!engp) {
                EngineConfig c = cfg; if (wantLeaf) c.leafGraph = &g_graph;
                engp = std::make_unique<Engine>(dm, c); leaf = wantLeaf;
                if (leaf) leaves.assign(size_t(B) * engp->leafBytes(), 0);
            }
            Engine& eng = *engp;
            const std::string& wantHash = leaf ? g_graph.hashHex() : modelHashNat;
            if (j.generation != lastGen) {
                if (!j.modelHash.empty() && j.modelHash != wantHash) { if (!warned) { logln(tag + "job model_hash " + j.modelHash + " != loaded model " + wantHash + " — refusing to mine"); warned = true; } std::this_thread::sleep_for(std::chrono::seconds(5)); continue; }
                if (!promptValid(j.promptTokens)) {      // e.g. a gateway task no block can carry: wait for the next job instead of stopping
                    if (badGen != j.generation) { badGen = j.generation; logln(tag + "job " + j.id + " has an invalid prompt (" + std::to_string(j.promptTokens.size()) + " tokens; the model takes 1-75 ids below 49406), waiting for the next job"); }
                    std::this_thread::sleep_for(std::chrono::milliseconds(200)); continue;
                }
                // coinbase + merkle root with our extranonce
                std::vector<uint8_t> cb = j.coinbase1; auto en1 = unhex(j.extranonce1Hex); cb.insert(cb.end(), en1.begin(), en1.end()); auto e2 = unhex(en2Hex); cb.insert(cb.end(), e2.begin(), e2.end()); cb.insert(cb.end(), j.coinbase2.begin(), j.coinbase2.end());
                auto root = sha256d(cb.data(), cb.size());
                for (auto& br : j.branch) { uint8_t buf[64]; std::memcpy(buf, root.data(), 32); std::memcpy(buf + 32, br.data(), 32); root = sha256d(buf, 64); }
                auto le32 = [](uint8_t* p, uint32_t v) { p[0] = v; p[1] = v >> 8; p[2] = v >> 16; p[3] = v >> 24; };
                le32(tmpl, j.version); std::memcpy(tmpl + 4, j.prevHashLE.data(), 32); std::memcpy(tmpl + 36, root.data(), 32); le32(tmpl + 68, j.ntime); le32(tmpl + 72, j.bits);
                if (!have || j.promptTokens != job.promptTokens) { auto t0 = std::chrono::steady_clock::now(); eng.setPrompt(j.promptTokens); logln(tag + "prompt set (" + std::to_string(j.promptTokens.size()) + " tokens, " + std::to_string(int(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count())) + " ms)"); }
                if (leaf && (j.clean || !have)) logln(tag + "Fork-M job " + j.id + " height " + std::to_string(j.height) + " payload v" + std::to_string(j.poiVersion) + " diff " + std::to_string((long long)j.difficulty) + " (leaf-exact engine)");
                job = j; lastGen = j.generation; have = true;
            }
            // batch k is submitted while batch k-1 is being verified/hashed on the host (two in flight per lane)
            auto prepare = [&](std::vector<std::array<uint8_t, 80>>& hdrs, std::vector<std::array<uint8_t, 32>>& sds, std::vector<uint8_t>& sbuf) {
                for (int b = 0; b < B; ++b) {
                    std::memcpy(hdrs[b].data(), tmpl, 76); uint32_t n = nonce++; hdrs[b][76] = n; hdrs[b][77] = n >> 8; hdrs[b][78] = n >> 16; hdrs[b][79] = n >> 24;
                    sds[b] = leaf ? g_graph.seed(hdrs[b].data()) : poiSeed(hdrs[b].data(), modelHashU256); std::memcpy(&sbuf[b * 32], sds[b].data(), 32);
                }
            };
            if (eng.inFlight() == 0) { prepare(headers, seedArr, seeds); eng.submit(seeds.data()); pendJob = job; pendHeaders = headers; pendSeeds = seedArr; }
            // next batch on the current job
            prepare(headers, seedArr, seeds); eng.submit(seeds.data());
            // collect the previous batch (belongs to pendJob)
            eng.collect(x0.data(), leaf ? leaves.data() : nullptr);
            ls.inferences += B;
            const size_t LB = eng.leafBytes(), nL = eng.leafCount();
            for (int b = 0; b < B; ++b) {
                std::array<uint8_t, 32> R{}, hp;
                if (leaf) { R = leavesCommitment(&leaves[b * LB], nL); hp = poiOut5(pendSeeds[b], &x0[b * 32768], 32768, R); }
                else hp = poiOut(pendSeeds[b], &x0[b * 32768]);
                uint8_t h112[112]; std::memcpy(h112, pendHeaders[b].data(), 80); std::memcpy(h112 + 80, hp.data(), 32);
                auto hash = sha256d(h112, 112);
                double d = hashDifficulty(hash.data());
                double best = ls.bestDiff.load(); while (d > best && !ls.bestDiff.compare_exchange_weak(best, d)) {}
                if (hashMeetsTarget(hash.data(), pendJob.target)) {
                    uint32_t n = uint32_t(pendHeaders[b][76]) | (uint32_t(pendHeaders[b][77]) << 8) | (uint32_t(pendHeaders[b][78]) << 16) | (uint32_t(pendHeaders[b][79]) << 24);
                    char nb[16]; std::snprintf(nb, sizeof(nb), "%08x", n);
                    client.submit(pendJob, en2Hex, pendJob.ntimeHex, nb, hex(&x0[b * 32768], 32768), hex(hp.data(), 32), leaf ? hex(R.data(), 32) : std::string());
                    logln(tag + "share found, diff " + std::to_string((long long)d) + " (job " + pendJob.id + ", target " + std::to_string((long long)pendJob.difficulty) + ")");
                }
            }
            pendJob = job; pendHeaders = headers; pendSeeds = seedArr;
        }
    } catch (const std::exception& e) { logln(tag + "FATAL " + e.what()); g_minerFailed = true; g_stop = true; }
}

// Fork-M lane (payload v3/v4, Vela mainnet from height 15,000): one attempt at a time on the node's own engine
// (libvelapoi): seed = POI/seed(header80 || VIR model hash), VIR inference with every leaf digest, R, hashPoI =
// POI/out5(seed || x0 || R); the share carries x0, hashpoi AND R (r_hex). Idles while the pool still issues v2 jobs.
static void mineLaneVir(const Opts& o, StratumClient& client, int dev, int lane, uint32_t en2, LaneStats& ls) {
    std::string tag = "GPU " + std::to_string(dev) + " fork-m lane " + std::to_string(lane) + ": ";
    uint64_t lastGen = 0; Job job; uint8_t tmpl[80]; bool have = false; uint32_t nonce = (uint32_t(lane) + 8u) << 28; std::string en2Hex;
    { char b[16]; std::snprintf(b, sizeof(b), "%08x", en2); en2Hex = b; }
    bool warned = false, idleLogged = false; int errors = 0;
    VirAttempt out;
    while (!g_stop) {
        Job j;
        if (!client.currentJob(j)) { std::this_thread::sleep_for(std::chrono::milliseconds(100)); continue; }
        if (j.poiVersion < 3) {
            if (!idleLogged) { logln(tag + "ready, waiting for Fork-M jobs (pool still issues payload v" + std::to_string(j.poiVersion) + ")"); idleLogged = true; }
            have = false; lastGen = 0;
            std::this_thread::sleep_for(std::chrono::milliseconds(200)); continue;
        }
        idleLogged = false;
        if (j.generation != lastGen) {
            if (!j.modelHash.empty() && j.modelHash != g_vir.hashHex()) { if (!warned) { logln(tag + "job model_hash " + j.modelHash + " != loaded Fork-M model " + g_vir.hashHex() + " — refusing to mine"); warned = true; } std::this_thread::sleep_for(std::chrono::seconds(5)); continue; }
            if (!promptValid(j.promptTokens)) { std::this_thread::sleep_for(std::chrono::milliseconds(500)); continue; }
            std::vector<uint8_t> cb = j.coinbase1; auto en1 = unhex(j.extranonce1Hex); cb.insert(cb.end(), en1.begin(), en1.end()); auto e2 = unhex(en2Hex); cb.insert(cb.end(), e2.begin(), e2.end()); cb.insert(cb.end(), j.coinbase2.begin(), j.coinbase2.end());
            auto root = sha256d(cb.data(), cb.size());
            for (auto& br : j.branch) { uint8_t buf[64]; std::memcpy(buf, root.data(), 32); std::memcpy(buf + 32, br.data(), 32); root = sha256d(buf, 64); }
            auto le32 = [](uint8_t* p, uint32_t v) { p[0] = v; p[1] = v >> 8; p[2] = v >> 16; p[3] = v >> 24; };
            le32(tmpl, j.version); std::memcpy(tmpl + 4, j.prevHashLE.data(), 32); std::memcpy(tmpl + 36, root.data(), 32); le32(tmpl + 68, j.ntime); le32(tmpl + 72, j.bits);
            if (j.clean || !have) logln(tag + "Fork-M job " + j.id + " height " + std::to_string(j.height) + " payload v" + std::to_string(j.poiVersion) + " diff " + std::to_string((long long)j.difficulty));
            job = j; lastGen = j.generation; have = true;
        }
        std::array<uint8_t, 80> hdr; std::memcpy(hdr.data(), tmpl, 76); uint32_t n = nonce++; hdr[76] = n; hdr[77] = n >> 8; hdr[78] = n >> 16; hdr[79] = n >> 24;
        auto seed = g_vir.seed(hdr.data());
        std::string err;
        if (!g_vir.attempt(dev, seed, job.promptTokens, out, false, err)) {
            errors++;
            logln(tag + "attempt failed: " + err + (errors >= 3 ? " — retrying in 10 s (GPU memory still held by the v2 engine?)" : ""));
            std::this_thread::sleep_for(std::chrono::seconds(errors >= 3 ? 10 : 2));
            continue;
        }
        errors = 0; ls.inferences += 1;
        uint8_t h112[112]; std::memcpy(h112, hdr.data(), 80); std::memcpy(h112 + 80, out.hashpoi.data(), 32);
        auto hash = sha256d(h112, 112);
        double d = hashDifficulty(hash.data());
        double best = ls.bestDiff.load(); while (d > best && !ls.bestDiff.compare_exchange_weak(best, d)) {}
        if (hashMeetsTarget(hash.data(), job.target)) {
            char nb[16]; std::snprintf(nb, sizeof(nb), "%08x", n);
            client.submit(job, en2Hex, job.ntimeHex, nb, hex(out.x0), hex(out.hashpoi.data(), 32), hex(out.r.data(), 32));
            logln(tag + "share found, diff " + std::to_string((long long)d) + " (job " + job.id + ", target " + std::to_string((long long)job.difficulty) + ")");
        }
    }
}
static int runMiner(const Opts& o, const Poisd& model, const std::vector<int>& allDevs) {
    if (o.url.empty() || o.wallet.empty()) { usage(); return 1; }
    MinerStatsFile statsFile(o.statsFile);
    json snapshot = {{"schema", 1}, {"pid", MinerStatsFile::pid()}, {"version", VERSION_STR},
                     {"timestamp", std::time(nullptr)}, {"uptime", 0}, {"total_inf_s", 0},
                     {"shares", {{"accepted", 0}, {"rejected", 0}, {"stale", 0}}}, {"devices", json::array()}};
    if (!statsFile.write(snapshot)) { logln("Cannot write --stats-file " + o.statsFile); return 1; }
    std::string host = o.url; int port = 7601; size_t c = host.rfind(':'); if (c != std::string::npos) { port = std::stoi(host.substr(c + 1)); host = host.substr(0, c); }
    if (host.rfind("stratum+tcp://", 0) == 0) host = host.substr(14); if (host.rfind("stratum+ssl://", 0) == 0) host = host.substr(14);
    StratumClient client(host, port, o.tls, o.wallet, o.password, std::string("supr-meow-vela/") + VERSION_STR);
    client.log = logln;
    if (o.suggestDiff > 0) client.suggestDifficulty(o.suggestDiff);
    client.start();
    std::vector<std::unique_ptr<DevModel>> dms; std::vector<std::thread> ths; std::vector<std::unique_ptr<LaneStats>> stats;
    std::mt19937 rng(std::random_device{}());
    auto mhU = model.model_hash_uint256(); std::string mhN = model.model_hash_natural();
    int laneId = 0; std::vector<int> devs;
    for (int dev : allDevs) {
        auto dm = std::make_unique<DevModel>(); dm->load(dev, model);
        const bool golden = goldenKnown() && !o.nodeCheck && o.fastForkm;
        if (golden) {
            const bool ok = goldenSelfCheck(o, *dm, dev);
            if (devs.empty() && !g_fastOk) { g_fastOk = ok; if (!ok && allDevs.size() == 1) loadNodeEngine(o); }
            if (!ok && allDevs.size() > 1) { logln("GPU " + std::to_string(dev) + " is left out: its results are wrong or it has too little free memory"); continue; }
        } else if (devs.empty() && g_graph.nodes()) g_fastOk = fastSelfCheck(o, *dm, dev);
        devs.push_back(dev);
        size_t freeB = 0, totB = 0; cudaMemGetInfo(&freeB, &totB);
        int batch = o.batch; const size_t arena = planArena(o, freeB, batch);
        EngineConfig cfg = baseConfig(o, batch); cfg.arenaBytes = arena;
        logln("GPU " + std::to_string(dev) + ": model " + std::to_string(dm->bytes >> 20) + " MiB on device, " + std::to_string(freeB >> 20) + " MiB free, arena " + std::to_string(cfg.arenaBytes >> 20) + " MiB x " + std::to_string(o.lanes) + " lanes, batch " + std::to_string(batch) + (batch != o.batch ? " (reduced to fit the memory)" : ""));
        for (int l = 0; l < o.lanes; ++l) {
            stats.emplace_back(new LaneStats()); uint32_t en2 = (uint32_t(rng()) & 0xffff0000u) | uint32_t(laneId++);
            ths.emplace_back(mineLane, std::cref(o), std::cref(*dm), cfg, std::ref(client), dev, l, en2, std::ref(*stats.back()), mhU, mhN);
        }
        // Fork-M fallback lanes (height 15,000+) on the node engine, one attempt in flight each — only without a validated fast engine
        if (g_vir.loaded() && !g_fastOk) for (int l = 0; l < o.virLanes; ++l) {
            stats.emplace_back(new LaneStats()); uint32_t en2 = (uint32_t(rng()) & 0xffff0000u) | uint32_t(laneId++);
            ths.emplace_back(mineLaneVir, std::cref(o), std::ref(client), dev, l, en2, std::ref(*stats.back()));
        }
        dms.push_back(std::move(dm));
    }
    if (devs.empty()) { logln("No usable GPU"); g_minerFailed = true; g_stop = true; }
    if (g_fastOk) logln("Fork-M fast engine armed: model " + g_graph.hashHex().substr(0, 16) + "…, every lane switches to leaf-exact mining on the first poi_version >= 3 job");
    else if (g_vir.loaded()) logln("Fork-M node engine armed: model " + g_vir.hashHex().substr(0, 16) + "…, " + std::to_string(o.virLanes) + " lane(s) per GPU (used from the first poi_version >= 3 job)");
    else logln("Fork-M engine NOT available: this miner stops producing shares at Vela height 15,000 (" + std::string(VirModel::available() ? "put sd-turbo-int.vir next to the miner or use --vir" : "binary built without libvelapoi") + ")");
    const int lanesPerDev = o.lanes + ((g_vir.loaded() && !g_fastOk) ? o.virLanes : 0);
    // stats reporter
    uint64_t lastTot = 0; auto lastT = std::chrono::steady_clock::now(); auto start = lastT;
    std::vector<uint64_t> lastDev(devs.size(), 0);
    bool statsWriteFailed = false;
    while (!g_stop) {
        for (int i = 0; i < 100 && !g_stop; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        auto now = std::chrono::steady_clock::now(); double dt = std::chrono::duration<double>(now - lastT).count(); lastT = now;
        uint64_t tot = 0; std::string per; size_t si = 0; double best = 0;
        json devices = json::array();
        for (size_t di = 0; di < devs.size(); ++di) {
            uint64_t dsum = 0; for (int l = 0; l < lanesPerDev; ++l, ++si) { dsum += stats[si]->inferences; best = std::max(best, stats[si]->bestDiff.load()); }
            double r = (dsum - lastDev[di]) / dt; lastDev[di] = dsum; tot += dsum;
            GpuTelemetry t = gpuTelemetry(devs[di]);
            if (statsFile.enabled()) {
                auto available = [](int value) -> json { return value < 0 ? json(nullptr) : json(value); };
                devices.push_back({{"index", devs[di]}, {"pci_bus_id", t.pciBusId}, {"bus_number", available(t.busNumber)},
                                   {"inf_s", r}, {"temp", available(t.tempC)}, {"fan", available(t.fan)}, {"power_w", available(t.powerW)}});
            }
            char b[160]; std::snprintf(b, sizeof(b), " GPU%d %.1f inf/s%s%s", devs[di], r, t.tempC >= 0 ? (" " + std::to_string(t.tempC) + "C").c_str() : "", t.powerW >= 0 ? (" " + std::to_string(t.powerW) + "W").c_str() : "");
            per += b;
        }
        double rate = (tot - lastTot) / dt; lastTot = tot;
        double up = std::chrono::duration<double>(now - start).count();
        const auto accepted = client.stats.accepted.load(), rejected = client.stats.rejected.load(), stale = client.stats.stale.load();
        std::ostringstream line;
        line << std::fixed << std::setprecision(1) << "speed " << rate << " inf/s |" << per
             << " | shares A" << accepted << " R" << rejected << " S" << stale
             << " | best " << std::setprecision(0) << best << " | up " << up / 60 << "m";
        logln(line.str());
        if (statsFile.enabled()) {
            snapshot["timestamp"] = std::time(nullptr); snapshot["uptime"] = uint64_t(up);
            snapshot["total_inf_s"] = rate; snapshot["devices"] = std::move(devices);
            snapshot["shares"] = {{"accepted", accepted}, {"rejected", rejected}, {"stale", stale}};
            bool failed = !statsFile.write(snapshot);
            if (failed && !statsWriteFailed) logln("Cannot update --stats-file " + o.statsFile);
            statsWriteFailed = failed;
        }
    }
    client.stop();
    for (auto& t : ths) t.join();
    return g_minerFailed ? 1 : 0;
}

int main(int argc, char** argv) {
    Opts o;
    try { o = parse(argc, argv); } catch (const std::exception& e) { std::cerr << e.what() << "\n"; usage(); return 1; }
    std::signal(SIGINT, [](int) { g_stop = true; }); std::signal(SIGTERM, [](int) { g_stop = true; });
#if !defined(_WIN32)
    std::signal(SIGPIPE, SIG_IGN);   // a write to a closed TLS socket must reconnect, not kill the miner
#endif
    auto gpus = listGpus();
    if (gpus.empty()) { std::cerr << "no CUDA devices\n"; return 1; }
    std::vector<int> devs = o.devices; if (devs.empty()) for (auto& g : gpus) devs.push_back(g.index);
    for (auto& g : gpus) logln("GPU " + std::to_string(g.index) + ": " + g.name + " (sm_" + std::to_string(g.cc) + ", " + std::to_string(g.memBytes >> 20) + " MiB, " + std::to_string(g.sms) + " SMs)");
    Poisd model; std::string err;
    auto t0 = std::chrono::steady_clock::now();
    if (!model.load(o.model, err)) { std::cerr << "model: " << err << "\n"; return 1; }
    logln("model " + o.model + ": " + std::to_string(model.entries().size()) + " tensors, hash " + model.model_hash_natural() + " (" + std::to_string(int(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count())) + " ms)");
    if (!o.noVir) {
        // the fast leaf-exact engine only needs the graph (and the file hash for the seed)
        std::string eg; auto tv = std::chrono::steady_clock::now();
        if (g_graph.load(o.vir, eg, true)) logln("Fork-M VIR graph " + o.vir + ": " + std::to_string(g_graph.nodes()) + " nodes, " + std::to_string(g_graph.leafCount()) + " leaves, hash " + g_graph.hashHex() + " (" + std::to_string(int(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv).count())) + " ms)");
        else logln("Fork-M VIR graph not loaded: " + eg);
        // libvelapoi (the node's engine) proves blocks and cross-checks; mining needs it only when the built-in references do not apply
        if (o.verifyServer || o.leafCheck > 0 || o.nodeCheck || !o.fastForkm || !goldenKnown()) loadNodeEngine(o);
        if (!g_vir.loaded() && g_graph.nodes() == 0) logln("Fork-M NOT available — payload v3/v4 jobs (height 15,000+) cannot be mined or verified; put sd-turbo-int.vir next to the miner or pass --vir FILE");
    }
    try {
        if (o.testAttn) {
            DevModel dm; dm.load(devs[0], model); EngineConfig cfg; cfg.batch = 2; cfg.graph = false; Engine eng(dm, cfg);
            struct T { int B, Tq, Tk, heads; bool causal; int bits; } tests[] = {{1, 64, 64, 1, true, 20}, {1, 65, 64, 2, false, 23}, {1, 64, 65, 2, false, 23}, {1, 64, 64, 1, false, 20}, {2, 96, 77, 16, true, 24}, {1, 256, 256, 2, false, 28}, {2, 1024, 64, 10, false, 30}, {2, 4096, 77, 5, false, 31}, {1, 4096, 4096, 5, false, 31}};
            int fails = 0;
            for (int bits : {0, 14, 17, 20, 22, 23, 28, 31}) {
                long bad = eng.testAttention(1, 65, 257, 2, false, bits);
                logln("test-attn boundary scale=" + std::to_string(bits) + ": " + (bad ? std::to_string(bad) + " mismatches" : "OK"));
                fails += bad != 0;
            }
            for (auto& t : tests) { long bad = eng.testAttention(t.B, t.Tq, t.Tk, t.heads, t.causal, t.bits); logln("test-attn B=" + std::to_string(t.B) + " Tq=" + std::to_string(t.Tq) + " Tk=" + std::to_string(t.Tk) + " heads=" + std::to_string(t.heads) + (t.causal ? " causal" : "") + ": " + (bad ? std::to_string(bad) + " mismatches" : "OK")); fails += bad != 0; }
            return fails ? 1 : 0;
        }
        if (o.check) {
            auto seed = sha256("x", 1);
            for (int dev : devs) {
                logln("Checking GPU " + std::to_string(dev));
                int rc = runSingle(o, model, {dev}, seed, {320, 736, 3240}, "bef682cc9651fe8d42f075e98b907432f86a0b9e9a40e772fef99fc424f5c518");
                if (rc) return rc;
            }
            return 0;
        }
        if (!o.headerHex.empty()) {
            auto hdr = unhex(o.headerHex); if (hdr.size() != 80) throw std::runtime_error("--header must be 80 bytes");
            auto seed = poiSeed(hdr.data(), model.model_hash_uint256());
            return runSingle(o, model, devs, seed, o.tokensStr.empty() ? std::vector<int>{320, 736, 3240} : parseInts(o.tokensStr), nullptr);
        }
        if (!o.seedHex.empty()) { auto s = unhex(o.seedHex); if (s.size() != 32) throw std::runtime_error("--seed must be 32 bytes"); std::array<uint8_t, 32> seed; std::copy(s.begin(), s.end(), seed.begin()); return runSingle(o, model, devs, seed, o.tokensStr.empty() ? std::vector<int>{320, 736, 3240} : parseInts(o.tokensStr), nullptr); }
        if (o.leafCheck > 0) return runLeafCheck(o, model, devs);
        if (o.bench) return runBench(o, model, devs);
        if (o.verifyServer) return runVerifyServer(o, model, devs);
        return runMiner(o, model, devs);
    } catch (const std::exception& e) { logln(std::string("FATAL: ") + e.what()); return 1; }
}
