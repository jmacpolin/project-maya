// src/ds4/ds4_ablate.hpp - direction projection on Maya: unit directions r ([dim]) that the layers project out of
// their residual writes - y <- y - scale * r (r . y) - and the point each kind is projected at.  The use it is
// written for is abliteration, r a refusal direction (ds4_model.cu's ablate_write() and ablate_fold()).
//
// The direction comes from one of three GGUF files:
//   a llama-cvector-generator file   direction.<layer> F32 [dim]            (--ablate FILE --ablate-layer N)
//   a rank-1 abliteration adapter    general.type "adapter"; blk.N.{attn_output_b,ffn_down_shexp,ffn_down_exps}.weight
//                                    .lora_a = s r^T W, .lora_b = -r on every block (--ablate FILE; layer / scale from
//                                    its abliterate.direction_layer / abliterate.scale)
//   a GLP vector (docs/spec/GLP.md)  glp.mode "project" with glp.hook_point hc_fold_pre_engram, one `direction.N`
//                                    per layer and glp.alpha_default as its strength (--ablate FILE; --ablate-layer
//                                    is refused, the file names its own layers)
// Of an adapter only r and the scale are taken, not its A halves (s r^T W of the weights it was computed against).
// On those weights the two agree: (W - s r r^T W) x = y - s r (r . y) for each writer, and the MoE output is the sum
// of the shared and routed writers.  On other weights they differ by s r r^T (W - W_source) x, so this is the model
// llama.cpp --lora runs only on the adapter's own source weights.  An adapter that does not carry the same -r on all
// three writers of every block (one made for some blocks only, or without the routed experts, or any other LoRA) is
// refused: projecting every write is not what it does.
// A GLP vector is not one direction on every layer: it carries its own for each of the layers it names, and it is
// applied at another point - the fold that consumes a layer's MoE write loses the component of the MEAN of its hc
// copies (project_out_hc), and so does the attention write of the layer under that fold, the writer the site is
// calibrated with.  Its layers, its strength and its operation travel in its keys, and every key this reader cannot
// honour is a refusal: a file applied as if it were one of the two above changes the answers with nothing to show it.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "maya/artifact/gguf_reader.hpp"

namespace maya::ds4::ablate {

// the integer `key` of g, in [lo, hi]; absent -> true with `out` untouched
inline bool meta_int(const GgufFile& g, const std::string& path, const char* key, long long lo, long long hi,
                     long long& out, std::string& err) {
    const MetaValue* v = g.get(key);
    if (v == nullptr) return true;
    long long x = 0;
    switch (v->type) {
        case MetaType::U8: case MetaType::U16: case MetaType::U32: case MetaType::U64:
            if (v->u > (uint64_t) hi) { err = path + ": " + key + " out of range"; return false; }
            x = (long long) v->u;
            break;
        case MetaType::I8: case MetaType::I16: case MetaType::I32: case MetaType::I64:
            x = (long long) (int64_t) v->u;   // (the reader sign-extends into u)
            break;
        default:
            err = path + ": " + key + " is not an integer";
            return false;
    }
    if (x < lo || x > hi) { err = path + ": " + key + " out of range"; return false; }
    out = x;
    return true;
}

// the positive finite number `key` of g; absent -> true with `out` untouched
inline bool meta_pos(const GgufFile& g, const std::string& path, const char* key, double& out, std::string& err) {
    const MetaValue* v = g.get(key);
    if (v == nullptr) return true;
    const double x = v->is_num() ? v->num() : NAN;
    if (!std::isfinite(x) || !(x > 0.0) || x > 1e6) {
        err = path + ": " + key + " is not a positive finite number";
        return false;
    }
    out = x;
    return true;
}

// the F32 tensor `name` (its first `want` values; 0: all, up to 2^20), every byte of it inside the file
inline bool read_f32(const GgufFile& g, const std::string& path, const std::string& name, uint64_t want,
                     std::vector<float>& out, std::string& err) {
    const maya::TensorInfo* t = g.find(name);
    if (t == nullptr) { err = path + ": no " + name; return false; }
    if (t->type != 0) { err = path + ": " + name + " is not F32"; return false; }
    const uint64_t cap = want != 0 ? (1ull << 32) : (1ull << 20);   // (a routed lora_b is [1, dim, n_exp]: 2M at 384)
    uint64_t n = 1;
    for (uint64_t d : t->shape) {   // bound each dim and the running product first
        if (d == 0 || d > cap || n > cap / d) { err = path + ": " + name + " has an odd size"; return false; }
        n *= d;
    }
    if (want != 0) {
        if (n < want) { err = path + ": " + name + " has an odd size"; return false; }
        n = want;
    }
    const uint64_t size = g.file_size(), data = g.data_start(), bytes = n * 4;
    if (data > size || t->offset > size - data || bytes > size - data - t->offset) {   // (no sum that can wrap)
        err = path + ": " + name + " lies outside the file";
        return false;
    }
    out.resize((size_t) n);
    std::memcpy(out.data(), g.tensor_data(*t), (size_t) bytes);
    return true;
}

/// The direction of the open GGUF `g` (load_direction and load read the file, then call this): r unit length;
/// `scale` 0 takes the file's (an adapter's abliterate.scale x adapter.lora.alpha, else 1); `layer` 0 takes an
/// adapter's own, or a one-layer control vector's.  An adapter must cover the model's `n_layer` blocks exactly.
/// `what` describes the pick for the start-up log.
inline bool load_one(const GgufFile& g, const std::string& path, int layer, int n_layer, float& scale,
                     std::vector<float>& r, std::string& what, std::string& err) {
    try {
        const MetaValue* type = g.get("general.type");
        const bool adapter = type != nullptr && type->s == "adapter";
        if (adapter) {
            const std::string b0 = "blk.0.attn_output_b.weight.lora_b";
            if (!read_f32(g, path, b0, 0, r, err)) {
                err += " (not a rank-1 abliteration adapter)";
                return false;
            }
            const maya::TensorInfo* t0 = g.find(b0);
            if (t0->shape.size() != 2 || t0->shape[0] != 1) { err = path + ": " + b0 + " is not rank 1"; return false; }
            // the same -r on every writer of every block, or this is not a whole-model projection
            std::vector<float> b;
            for (int il = 0; il < n_layer; ++il)
                for (const char* w : {"attn_output_b", "ffn_down_shexp", "ffn_down_exps"}) {
                    const std::string base = "blk." + std::to_string(il) + "." + w + ".weight";
                    if (g.find(base + ".lora_a") == nullptr || g.find(base + ".lora_b") == nullptr) {
                        err = path + ": no " + base + " pair - only an adapter on every writer of every block is a "
                              "projection of every write";
                        return false;
                    }
                    if (!read_f32(g, path, base + ".lora_b", r.size(), b, err)) return false;
                    if (std::memcmp(b.data(), r.data(), r.size() * sizeof(float)) != 0) {
                        err = path + ": " + base + ".lora_b is not " + b0 + " - not a one-direction adapter";
                        return false;
                    }
                }
            if (g.find("blk." + std::to_string(n_layer) + ".attn_output_b.weight.lora_b") != nullptr) {
                err = path + ": an adapter for more than this model's " + std::to_string(n_layer) + " blocks";
                return false;
            }
            long long dl = layer;
            if (!meta_int(g, path, "abliterate.direction_layer", 1, 4096, dl, err)) return false;
            layer = (int) dl;
            if (scale == 0.0f) {
                double s = 1.0, alpha = 1.0;   // llama.cpp applies B A * alpha / rank, and the rank is 1
                if (!meta_pos(g, path, "abliterate.scale", s, err) || !meta_pos(g, path, "adapter.lora.alpha", alpha, err))
                    return false;
                scale = (float) (s * alpha);
            }
        } else {
            long long n_dirs = 0;
            if (!meta_int(g, path, "controlvector.layer_count", 0, 4096, n_dirs, err)) return false;
            if (layer <= 0) {
                if (n_dirs == 1) layer = 1;
                else {
                    err = path + ": a control vector with " + std::to_string(n_dirs) +
                          " directions: say which with --ablate-layer N (1-based)";
                    return false;
                }
            }
            const std::string tname = "direction." + std::to_string(layer);
            if (g.find(tname) == nullptr) {
                err = path + ": no " + tname + (n_dirs > 0 ? " (layers 1.." + std::to_string(n_dirs) + ")" : "");
                return false;
            }
            if (!read_f32(g, path, tname, 0, r, err)) return false;
            if (scale == 0.0f) {   // (a Maya direction file's own strength - maya.ablate.scale - else 1)
                double s = 1.0;
                if (!meta_pos(g, path, "maya.ablate.scale", s, err)) return false;
                scale = (float) s;
            }
        }
        if (!std::isfinite(scale) || !(scale > 0.0f)) {   // must not reach the GPU
            err = path + ": ablation scale is not a positive finite number";
            return false;
        }
        double ss = 0.0;
        for (float v : r) ss += (double) v * v;
        if (!(ss > 0.0) || !std::isfinite(ss)) {
            err = path + ": the direction is zero or not finite";
            return false;
        }
        const double inv = 1.0 / std::sqrt(ss);
        if (!std::isfinite(inv)) {   // a tiny-but-finite norm would overflow a float reciprocal; normalize in double
            err = path + ": the direction cannot be normalized (norm too small)";
            return false;
        }
        // an adapter's lora_b is -r; the projection r (r . y) does not care about the sign, r is kept as the direction
        for (float& v : r) v = (float) (adapter ? -(double) v * inv : (double) v * inv);
        char buf[200];
        if (adapter)
            std::snprintf(buf, sizeof buf, "adapter (direction layer %d), scale %.3g", layer, scale);
        else
            std::snprintf(buf, sizeof buf, "direction.%d, scale %.3g", layer, scale);
        what = "ds4: abliteration: " + path + " " + buf + ", projected out of every layer's attention and MoE writes";
        return true;
    } catch (const std::exception& e) {   // GgufFile refuses a malformed header by throwing
        err = path + ": " + e.what();
        return false;
    }
}


/// Whether the file speaks the glp.* namespace (docs/spec/GLP.md): the keys that say what to do with a direction per
/// layer.  maya-ds4 is the engine that applies those.
inline bool glp_file(const GgufFile& g) {
    for (const auto& kv : g.metadata())
        if (kv.first.rfind("glp.", 0) == 0) return true;
    return false;
}
/// The direction of the file at `path` (see the file comment); load() is the entry the engine calls, this is the
/// reader of the two file kinds that carry one direction.
inline bool load_direction(const std::string& path, int layer, int n_layer, float& scale, std::vector<float>& r,
                           std::string& what, std::string& err) {
    try {
        const GgufFile g(path);
        if (glp_file(g)) {   // (maya-mm3, the GLM engine and maya-ik2 read one direction: one of its layers
                            //  projected everywhere is not the vector, and it looks like an answer)
            err = path + ": a GLP vector (a direction per layer): this engine projects one direction out of every layer";
            return false;
        }
        return load_one(g, path, layer, n_layer, scale, r, what, err);
    } catch (const std::exception& e) {   // GgufFile refuses a malformed header by throwing
        err = path + ": " + e.what();
        return false;
    }
}

/// What --ablate names: the rows of unit directions the engine projects out, `dim` floats each, row N of the file's
/// `direction.N`.  A file that carries one direction (a control vector, an adapter) is one row (rows = 1) that every
/// write of every layer projects, as it always did.  A GLP vector is `rows = n_layer + 1` rows, the ones it does not
/// name zero - projecting along a zero row is a numeric no-op - and `fold_site`, which says they are applied at the
/// fold and at one writer instead (ds4_model.cu's ablate_fold / ablate_write).  `what` is the start-up line.
struct Vector {
    std::vector<float> r;
    int rows = 0, dim = 0;
    float scale = 0.0f;
    bool fold_site = false,   // a GLP vector at the hc fold: not every write of every layer
        fitted = true;        // one fitted direction: MAYA_ABLATE_CAPTURE reads its writes out (tools/ablate_fit.py)
    std::string what;
};

// A GLP vector's rows, its strength and its site (docs/spec/GLP.md).  `direction.N` steers layer N, no offset: at the
// fold that consumes that layer's MoE write, and at the attention writer of the layer under it (the row N file arms
// the writer of layer N-1 - the pair the site is defined with, and the reason a fold-only reader under-doses).
// What the file says the reader must do, and what it cannot do is a refusal rather than an approximation: the
// operation (project, not the additive control vector llama.cpp applies), the contract version, the hook the
// directions were measured at, the rank, and any alpha key this build does not apply.  Every one of those misread
// gives answers that look like answers.
inline bool load_glp(const GgufFile& g, const std::string& path, int layer, int n_layer, float scale, Vector& v,
                     std::string& err) {
    if (layer > 0) {
        err = path + ": a GLP vector names its own layers: --ablate-layer does not apply";
        return false;
    }
    const MetaValue* mode = g.get("glp.mode");
    if (mode == nullptr || mode->type != MetaType::STRING) {
        err = path + ": glp.mode is missing or is not a string";
        return false;
    }
    if (mode->s != "project") {
        err = path + ": glp.mode " + mode->s + (mode->s == "add"
              ? " - an additive vector: adding a direction is not projecting one out" : "");
        return false;
    }
    long long spec = 0;
    if (!meta_int(g, path, "glp.spec_version", 0, 4096, spec, err)) return false;
    if (spec != 3) {
        err = path + ": glp.spec_version " + std::to_string(spec) +
              (spec < 3 ? ": the hc fold site is version 3, the one this Maya applies" : ": newer than this Maya");
        return false;
    }
    const MetaValue* hook = g.get("glp.hook_point");
    if (hook == nullptr || hook->type != MetaType::STRING) {
        err = path + ": glp.hook_point is missing: the file does not say where it is applied";
        return false;
    }
    if (hook->s != "hc_fold_pre_engram") {
        err = path + ": glp.hook_point " + hook->s + " - DeepSeek on Maya applies the hc fold (hc_fold_pre_engram)";
        return false;
    }
    long long rank = 1;
    if (!meta_int(g, path, "glp.rank", 1, 4096, rank, err)) return false;
    if (rank != 1) {
        err = path + ": glp.rank " + std::to_string(rank) + ": a subspace a layer - this Maya projects one direction";
        return false;
    }
    for (const char* k : {"glp.dir_scales", "glp.layer_scales"})
        if (g.get(k) != nullptr) {
            err = path + std::string(": ") + k + ": a strength per direction or per layer is not applied here";
            return false;
        }
    const bool has_alpha = g.get("glp.alpha_default") != nullptr;   // (absent: meta_pos says nothing, so say it here)
    double a = 0.0;
    if (!meta_pos(g, path, "glp.alpha_default", a, err)) return false;
    if (!has_alpha) {
        err = path + ": glp.alpha_default is missing: a projective vector's strength is not a default";
        return false;
    }
    // one row a layer, the rows the file does not name left zero
    std::vector<float> one;
    int lo = 0, hi = 0, n = 0;
    v.dim = 0;
    v.rows = n_layer + 1;   // (row n_layer too: the writer of the last layer is armed with it)
    v.r.clear();
    for (const maya::TensorInfo& t : g.tensors()) {
        if (t.name.rfind("direction.", 0) != 0) continue;
        const std::string id = t.name.substr(10);
        long long N = -1;
        if (!id.empty() && id.size() < 10) {
            N = 0;
            for (const char c : id) {
                if (c < '0' || c > '9') { N = -1; break; }
                N = N * 10 + (c - '0');
            }
        }
        if (N < 0) {
            err = path + ": " + t.name + ": not a direction of a layer (a rank above 1 is glp.rank)";
            return false;
        }
        if (N == 0) {
            err = path + ": direction.0: the fold has no layer below the first one to consume";
            return false;
        }
        if (N > n_layer) {
            err = path + ": direction." + std::to_string(N) + " is above this model's " + std::to_string(n_layer) +
                  " layers";
            return false;
        }
        if (t.shape.size() != 1) { err = path + ": " + t.name + " is not one-dimensional"; return false; }
        if (!read_f32(g, path, t.name, 0, one, err)) return false;
        if (v.dim == 0) {
            v.dim = (int) one.size();
            v.r.assign((size_t) v.rows * (size_t) v.dim, 0.0f);
        } else if ((int) one.size() != v.dim) {
            err = path + ": " + t.name + " has " + std::to_string(one.size()) + " values, the vector's dim is " +
                  std::to_string(v.dim);
            return false;
        }
        double ss = 0.0;   // (the row is shipped unit length; normalizing it again is what load_one does too)
        for (const float x : one) ss += (double) x * x;
        if (!(ss > 0.0) || !std::isfinite(ss)) { err = path + ": " + t.name + " is zero or not finite"; return false; }
        const double inv = 1.0 / std::sqrt(ss);
        if (!std::isfinite(inv)) {
            err = path + ": " + t.name + " cannot be normalized (its norm is too small)";
            return false;
        }
        float* dst = v.r.data() + (size_t) N * (size_t) v.dim;
        for (const float x : one) *dst++ = (float) ((double) x * inv);
        if (n == 0 || (int) N < lo) lo = (int) N;
        if ((int) N > hi) hi = (int) N;
        ++n;
    }
    if (n == 0) { err = path + ": a GLP file with no direction tensors"; return false; }
    if (scale == 0.0f) scale = (float) a;
    if (!std::isfinite(scale) || !(scale > 0.0f)) {
        err = path + ": the ablation strength is not a positive finite number";
        return false;
    }
    v.scale = scale;
    v.fold_site = true;
    v.fitted = false;
    std::string base;   // what the directions were derived from, for the log: the file pins the checkpoint
    const MetaValue* bm = g.get("general.base_model.0.name");
    if (bm != nullptr && bm->type == MetaType::STRING) {
        base = bm->s;
        const MetaValue* rv = g.get("general.base_model.0.version");
        if (rv != nullptr && rv->type == MetaType::STRING && rv->s.size() >= 8) base += " " + rv->s.substr(0, 8);
    }
    char buf[200];
    std::snprintf(buf, sizeof buf, "GLP vector: %d directions (layers %d..%d), the fold of those layers and the "
                  "attention writer under each of them, strength %.4g", n, lo, hi, (double) v.scale);
    v.what = "ds4: abliteration: " + path + " " + buf + (base.empty() ? std::string() : ", for " + base);
    const MetaValue* der = g.get("glp.derived_at");
    if (der != nullptr && der->type == MetaType::STRING && der->s != hook->s)
        v.what += ", derived at " + der->s + " (the file says so; applied at the fold)";
    return true;
}

/// The vector `path` names, ready for the device: `scale` 0 takes the file's own strength, `layer` picks one
/// direction of a control vector (a GLP file refuses it - it names its own layers).  A file that speaks the glp.*
/// namespace is read as a GLP vector, and one of those that does not say enough to be applied is refused rather than
/// read as the control vector it is not; a file without those keys is what load_one has always taken.
inline bool load(const std::string& path, int layer, int n_layer, float scale, Vector& v, std::string& err) {
    try {
        const GgufFile g(path);
        if (!glp_file(g)) {
            if (!load_one(g, path, layer, n_layer, scale, v.r, v.what, err)) return false;
            v.dim = (int) v.r.size();
            v.rows = 1;
            v.scale = scale;
            v.fold_site = false;
            v.fitted = true;
            return true;
        }
        return load_glp(g, path, layer, n_layer, scale, v, err);
    } catch (const std::exception& e) {   // GgufFile refuses a malformed header by throwing
        err = path + ": " + e.what();
        return false;
    }
}

}  // namespace maya::ds4::ablate
