// tests/ds4_ablate_test.cpp - ds4_ablate.hpp's load_direction on synthetic GGUFs (no model, no GPU).
//
// What --ablate accepts, and what it must refuse before anything reaches the GPU:
//   * a control vector: one direction found on its own, several needing --ablate-layer, r returned unit length;
//   * a whole-model rank-1 abliteration adapter: r = -lora_b (unit), scale = abliterate.scale x adapter.lora.alpha;
//   * refused: an adapter missing a writer (no routed experts) or a block, one for a deeper model, one whose
//     writers carry different directions; a tensor offset that wraps around to bytes elsewhere in the file;
//     out-of-range metadata; a zero direction; a non-F32 direction; a truncated file; a bad caller scale.
//
// The fixtures are minimal GGUF v3 files written here (32-byte alignment, F32 tensors).
#include "../src/ds4/ds4_ablate.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {
using maya::ds4::ablate::load_direction;

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-70s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

template <class T> void put(std::vector<uint8_t>& b, T v) {
    const auto n = b.size();
    b.resize(n + sizeof(T));
    std::memcpy(b.data() + n, &v, sizeof(T));
}
void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put<uint64_t>(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

struct Kv {
    std::string key;
    uint32_t type;   // 4 u32, 5 i32, 6 f32, 8 string
    uint64_t u = 0;
    float f = 0.0f;
    std::string s;
};
Kv kv_u32(const std::string& k, uint32_t v) { return {k, 4, v, 0.0f, ""}; }
Kv kv_i32(const std::string& k, int32_t v) { return {k, 5, (uint64_t) (uint32_t) v, 0.0f, ""}; }
Kv kv_f32(const std::string& k, float v) { return {k, 6, 0, v, ""}; }
Kv kv_str(const std::string& k, const std::string& v) { return {k, 8, 0, 0.0f, v}; }

struct T {
    std::string name;
    std::vector<uint64_t> ne;
    std::vector<float> v;   // F32 payload (its size is the element count)
    uint32_t type = 0;
    uint64_t force_off = UINT64_MAX;   // a forged offset, else the next aligned slot
};

constexpr int kDim = 8;

std::filesystem::path write(const char* tag, const std::vector<Kv>& kvs, const std::vector<T>& ts, size_t cut = 0) {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);
    put<uint32_t>(b, 3);
    put<uint64_t>(b, ts.size());
    put<uint64_t>(b, kvs.size());
    for (const Kv& k : kvs) {
        put_str(b, k.key);
        put<uint32_t>(b, k.type);
        if (k.type == 4) put<uint32_t>(b, (uint32_t) k.u);
        else if (k.type == 5) put<int32_t>(b, (int32_t) (uint32_t) k.u);
        else if (k.type == 6) put<float>(b, k.f);
        else put_str(b, k.s);
    }
    std::vector<uint64_t> offs;
    uint64_t off = 0;
    for (const T& t : ts) {
        put_str(b, t.name);
        put<uint32_t>(b, (uint32_t) t.ne.size());
        for (uint64_t d : t.ne) put<uint64_t>(b, d);
        put<uint32_t>(b, t.type);
        put<uint64_t>(b, t.force_off != UINT64_MAX ? t.force_off : off);
        offs.push_back(off);
        off += (t.v.size() * 4 + 31) / 32 * 32;
    }
    const size_t data = (b.size() + 31) / 32 * 32;
    b.resize(data + off, 0);
    for (size_t i = 0; i < ts.size(); ++i) std::memcpy(b.data() + data + offs[i], ts[i].v.data(), ts[i].v.size() * 4);
    if (cut) b.resize(b.size() - cut);
    const auto path = std::filesystem::temp_directory_path() / (std::string("maya_ds4_ablate_") + tag + ".gguf");
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
    return path;
}

std::vector<float> dir(float base) {
    std::vector<float> v(kDim);
    for (int i = 0; i < kDim; ++i) v[i] = base + (float) i;
    return v;
}

// an abliteration adapter: blocks [0, n_blk), lora_b = -d on every writer (`skip` one, `odd` one differs)
std::vector<T> adapter_tensors(int n_blk, const std::string& skip = "", const std::string& odd = "") {
    std::vector<float> nb = dir(1.0f);
    for (float& x : nb) x = -x;
    std::vector<T> ts;
    for (int il = 0; il < n_blk; ++il)
        for (const char* w : {"attn_output_b", "ffn_down_shexp", "ffn_down_exps"}) {
            const std::string base = "blk." + std::to_string(il) + "." + w + ".weight";
            if (base == skip) continue;
            const bool exps = std::strcmp(w, "ffn_down_exps") == 0;
            const uint64_t n_exp = exps ? 2 : 1;
            std::vector<float> b;
            for (uint64_t e = 0; e < n_exp; ++e) b.insert(b.end(), nb.begin(), nb.end());
            if (base == odd) b[0] += 1.0f;
            std::vector<uint64_t> a_ne{4, 1}, b_ne{1, kDim};
            if (exps) a_ne.push_back(n_exp), b_ne.push_back(n_exp);
            ts.push_back({base + ".lora_a", a_ne, std::vector<float>(4 * n_exp, 0.5f)});
            ts.push_back({base + ".lora_b", b_ne, b});
        }
    return ts;
}
std::vector<Kv> adapter_kv(float scale = 0.5f, float alpha = 2.0f) {
    return {kv_str("general.type", "adapter"), kv_str("adapter.type", "lora"), kv_f32("adapter.lora.alpha", alpha),
            kv_u32("abliterate.direction_layer", 22), kv_f32("abliterate.scale", scale)};
}

// a GLP vector (docs/spec/GLP.md): the glp.* keys and one F32 direction.N a layer.  Defaults: what
// glp.deepseek-v41-flash-1017-GLP-27-L11-37-a3.5.gguf carries.
std::vector<Kv> glp_kv(const char* mode = "project", int spec = 3, const char* hook = "hc_fold_pre_engram",
                       int rank = 1, float alpha = 3.5f) {
    std::vector<Kv> k = {kv_str("general.architecture", "controlvector"), kv_str("glp.mode", mode),
                         kv_u32("glp.spec_version", (uint32_t) spec), kv_str("glp.hook_point", hook),
                         kv_u32("glp.rank", (uint32_t) rank),
                         kv_str("general.base_model.0.name", "DeepSeek-V4.1-Flash-1017"),
                         kv_str("general.base_model.0.version", "1bae0e1088993b9b82de08f59de5be5a34e42170")};
    if (alpha > 0.0f) k.push_back(kv_f32("glp.alpha_default", alpha));
    return k;
}
std::vector<T> glp_tensors(const std::vector<int>& layers) {
    std::vector<T> ts;
    for (const int L : layers) ts.push_back({"direction." + std::to_string(L), {kDim}, dir((float) L)});
    return ts;
}
void drop(std::vector<Kv>& k, const char* key) {
    for (size_t i = 0; i < k.size(); ++i)
        if (k[i].key == key) { k.erase(k.begin() + (long) i); return; }
}

bool loads_glp(const std::filesystem::path& p, int layer, int n_layer, float scale_in,
               maya::ds4::ablate::Vector* out = nullptr) {
    maya::ds4::ablate::Vector v;
    std::string err;
    const bool ok = maya::ds4::ablate::load(p.string(), layer, n_layer, scale_in, v, err);
    if (!ok) std::printf("      (%s)\n", err.c_str());
    if (out) *out = std::move(v);
    return ok;
}
bool zero_row(const maya::ds4::ablate::Vector& v, int row) {
    if (row < 0 || row >= v.rows) return false;
    for (int i = 0; i < v.dim; ++i)
        if (v.r[(size_t) row * v.dim + (size_t) i] != 0.0f) return false;
    return true;
}

bool unit_along(const std::vector<float>& r, const std::vector<float>& d) {
    if (r.size() != d.size()) return false;
    double nd = 0, dot = 0, nr = 0;
    for (size_t i = 0; i < d.size(); ++i) nd += (double) d[i] * d[i], dot += (double) r[i] * d[i], nr += (double) r[i] * r[i];
    return std::fabs(nr - 1.0) < 1e-6 && std::fabs(dot / std::sqrt(nd) - 1.0) < 1e-6;
}
bool unit_row(const maya::ds4::ablate::Vector& v, int row, const std::vector<float>& d) {
    if (row < 0 || row >= v.rows || v.dim != (int) d.size()) return false;
    const std::vector<float> r(v.r.begin() + (long) row * v.dim, v.r.begin() + (long) (row + 1) * v.dim);
    return unit_along(r, d);
}

bool loads(const std::filesystem::path& p, int layer, int n_layer, float scale_in, std::vector<float>* r_out = nullptr,
           float* scale_out = nullptr) {
    std::vector<float> r;
    std::string what, err;
    float s = scale_in;
    const bool ok = load_direction(p.string(), layer, n_layer, s, r, what, err);
    if (!ok) std::printf("      (%s)\n", err.c_str());
    if (r_out) *r_out = r;
    if (scale_out) *scale_out = s;
    return ok;
}
}  // namespace

int main() {
    std::vector<std::filesystem::path> made;
    auto mk = [&](std::filesystem::path p) { made.push_back(p); return p; };
    std::vector<float> r;
    float s = 0.0f;

    std::printf("control vectors\n");
    {
        const auto one = mk(write("cv1", {kv_i32("controlvector.layer_count", 1)}, {{"direction.1", {kDim}, dir(1.0f)}}));
        check(loads(one, 0, 2, 0.0f, &r, &s) && unit_along(r, dir(1.0f)) && s == 1.0f, "one direction: found, unit, scale 1");
        const auto three = mk(write("cv3", {kv_i32("controlvector.layer_count", 3)},
                                    {{"direction.1", {kDim}, dir(1.0f)}, {"direction.2", {kDim}, dir(5.0f)},
                                     {"direction.3", {kDim}, dir(9.0f)}}));
        check(!loads(three, 0, 2, 0.0f), "three directions without --ablate-layer: refused");
        check(loads(three, 2, 2, 0.0f, &r) && unit_along(r, dir(5.0f)), "--ablate-layer 2 picks direction.2");
        check(!loads(three, 4, 2, 0.0f), "--ablate-layer past the file: refused");
        loads(three, 2, 2, 0.25f, nullptr, &s);
        check(s == 0.25f, "a caller scale overrides the default");
        for (float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), -1.0f})
            check(!loads(three, 2, 2, bad), "a NaN / inf / negative caller scale: refused");
        const auto neg = mk(write("cvneg", {kv_i32("controlvector.layer_count", -5)}, {{"direction.1", {kDim}, dir(1.0f)}}));
        check(!loads(neg, 1, 2, 0.0f), "a negative controlvector.layer_count: refused");
        // a Maya direction file (<Model>-refusal-direction.gguf): its own strength, maya.ablate.scale
        const auto maya = mk(write("cvmaya", {kv_i32("controlvector.layer_count", 1), kv_f32("maya.ablate.scale", 1.25f),
                                              kv_u32("maya.ablate.fit_layer", 30), kv_str("maya.ablate.fitted_on", "Maya-S")},
                                   {{"direction.1", {kDim}, dir(1.0f)}}));
        check(loads(maya, 0, 2, 0.0f, &r, &s) && unit_along(r, dir(1.0f)) && s == 1.25f,
              "a Maya direction file: its maya.ablate.scale");
        loads(maya, 0, 2, 0.5f, nullptr, &s);
        check(s == 0.5f, "... a caller scale overrides it");
        const auto maya_bad = mk(write("cvmayabad", {kv_f32("maya.ablate.scale", -1.0f)}, {{"direction.1", {kDim}, dir(1.0f)}}));
        check(!loads(maya_bad, 1, 2, 0.0f), "a negative maya.ablate.scale: refused");
        const auto zero = mk(write("cvzero", {}, {{"direction.1", {kDim}, std::vector<float>(kDim, 0.0f)}}));
        check(!loads(zero, 1, 2, 0.0f), "a zero direction: refused");
        T f16{"direction.1", {kDim}, dir(1.0f)};
        f16.type = 1;
        check(!loads(mk(write("cvf16", {}, {f16})), 1, 2, 0.0f), "a non-F32 direction: refused");
        check(!loads(mk(write("cvcut", {}, {{"direction.1", {kDim}, dir(1.0f)}}, 20)), 1, 2, 0.0f),
              "a file cut short inside the tensor: refused");
        // an offset that wraps data_start + off back to the start of the file, where a forged direction could sit
        T wrap{"direction.1", {kDim}, dir(1.0f)};
        wrap.force_off = UINT64_MAX - 31;
        check(!loads(mk(write("cvwrap", {}, {wrap})), 1, 2, 0.0f), "a tensor offset that wraps around: refused");
        T past{"direction.1", {kDim}, dir(1.0f)};
        past.force_off = 1u << 20;
        check(!loads(mk(write("cvpast", {}, {past})), 1, 2, 0.0f), "a tensor offset past the end: refused");
        check(!loads("/nonexistent/maya_ds4_ablate.gguf", 1, 2, 0.0f), "a missing file: refused");
        std::vector<uint8_t> junk(64, 0x41);
        const auto jp = mk(std::filesystem::temp_directory_path() / "maya_ds4_ablate_junk.gguf");
        std::ofstream(jp, std::ios::binary).write(reinterpret_cast<const char*>(junk.data()), (std::streamsize) junk.size());
        check(!loads(jp, 1, 2, 0.0f), "not a GGUF: refused");
    }

    std::printf("adapters (2-block model)\n");
    {
        std::vector<float> d = dir(1.0f);
        const auto whole = mk(write("ad", adapter_kv(), adapter_tensors(2)));
        check(loads(whole, 0, 2, 0.0f, &r, &s) && unit_along(r, d), "whole-model adapter: r = -lora_b, unit");
        check(s == 1.0f, "scale = abliterate.scale 0.5 x adapter.lora.alpha 2");
        loads(whole, 0, 2, 0.3f, nullptr, &s);
        check(s == 0.3f, "a caller scale overrides the adapter's");
        check(!loads(mk(write("adnoexps", adapter_kv(), adapter_tensors(2, "blk.1.ffn_down_exps.weight"))), 0, 2, 0.0f),
              "a routed writer missing: refused");
        check(!loads(mk(write("adshort", adapter_kv(), adapter_tensors(1))), 0, 2, 0.0f),
              "a block missing: refused");
        check(!loads(mk(write("addeep", adapter_kv(), adapter_tensors(3))), 0, 2, 0.0f),
              "an adapter for a deeper model: refused");
        check(!loads(mk(write("adodd", adapter_kv(), adapter_tensors(2, "", "blk.1.ffn_down_shexp.weight"))), 0, 2, 0.0f),
              "a writer with a different direction: refused");
        std::vector<Kv> kv = adapter_kv();
        kv[3] = kv_u32("abliterate.direction_layer", 4000000000u);
        check(!loads(mk(write("adlayer", kv, adapter_tensors(2))), 0, 2, 0.0f),
              "abliterate.direction_layer out of int range: refused");
        check(!loads(mk(write("adscale", adapter_kv(-1.0f), adapter_tensors(2))), 0, 2, 0.0f),
              "a negative abliterate.scale: refused");
    }

    std::printf("GLP vectors\n");
    {
        // a 4-layer model, layers 1..3 steered: rows 0..4, the ones the file does not name zero
        const auto good = mk(write("glp", glp_kv(), glp_tensors({1, 2, 3})));
        maya::ds4::ablate::Vector v;
        check(loads_glp(good, 0, 4, 0.0f, &v) && v.fold_site && !v.fitted && v.dim == kDim && v.rows == 5,
              "a GLP vector: a row a layer, at the fold");
        check(v.scale == 3.5f, "glp.alpha_default is its strength");
        check(unit_row(v, 1, dir(1.0f)) && unit_row(v, 2, dir(2.0f)) && unit_row(v, 3, dir(3.0f)),
              "direction.N is row N (no offset)");
        check(zero_row(v, 0) && zero_row(v, 4), "a layer the file does not name keeps a zero row (a numeric no-op)");
        loads_glp(good, 0, 4, 1.0f, &v);
        check(v.scale == 1.0f, "--ablate-scale overrides glp.alpha_default");
        // the published shape: layers 11..13 of a 40-layer model
        const auto dsv = mk(write("glpdsv", glp_kv(), glp_tensors({11, 12, 13})));
        check(loads_glp(dsv, 0, 40, 0.0f, &v) && v.rows == 41 && unit_row(v, 11, dir(11.0f)) && unit_row(v, 13, dir(13.0f))
              && zero_row(v, 10) && zero_row(v, 40), "layers 11..13 of a 40-layer model: rows where they belong");
        check(!loads_glp(mk(write("glpadddl", glp_kv(), glp_tensors({1, 2, 3}))), 2, 4, 0.0f),
              "--ablate-layer with a GLP vector: refused, the file names its layers");
        // what a reader must not guess
        std::vector<Kv> k;
        check(!loads_glp(mk(write("glpadd", glp_kv("add"), glp_tensors({1}))), 0, 4, 0.0f),
              "glp.mode add: refused (adding a direction is not projecting one out)");
        k = glp_kv(); drop(k, "glp.mode");
        check(!loads_glp(mk(write("glpnomode", k, glp_tensors({1}))), 0, 4, 0.0f),
              "glp.* keys without glp.mode: refused, not read as a control vector");
        check(!loads_glp(mk(write("glpspec2", glp_kv("project", 2), glp_tensors({1}))), 0, 4, 0.0f),
              "glp.spec_version 2 at a fold site: refused (version 3 says the site)");
        check(!loads_glp(mk(write("glpspec4", glp_kv("project", 4), glp_tensors({1}))), 0, 4, 0.0f),
              "glp.spec_version 4: refused (newer than this reader)");
        check(!loads_glp(mk(write("glphook", glp_kv("project", 3, "residual_stream_post_layer"), glp_tensors({1}))),
                           0, 4, 0.0f), "another glp.hook_point: refused rather than applied elsewhere");
        k = glp_kv(); drop(k, "glp.hook_point");
        check(!loads_glp(mk(write("glpnohook", k, glp_tensors({1}))), 0, 4, 0.0f),
              "no glp.hook_point: refused (where it applies is not said)");
        check(!loads_glp(mk(write("glprank", glp_kv("project", 3, "hc_fold_pre_engram", 2), glp_tensors({1}))),
                           0, 4, 0.0f), "glp.rank 2: refused rather than applying direction 0 alone");
        k = glp_kv(); k.push_back(kv_str("glp.layer_scales", "1:0.5"));
        check(!loads_glp(mk(write("glplsc", k, glp_tensors({1}))), 0, 4, 0.0f), "glp.layer_scales: refused, not applied");
        k = glp_kv(); k.push_back(kv_str("glp.dir_scales", "1.0,0.5"));
        check(!loads_glp(mk(write("glpdsc", k, glp_tensors({1}))), 0, 4, 0.0f), "glp.dir_scales: refused, not applied");
        check(!loads_glp(mk(write("glpnoalpha", glp_kv("project", 3, "hc_fold_pre_engram", 1, 0.0f),
                                        glp_tensors({1}))), 0, 4, 0.0f), "no glp.alpha_default: refused");
        check(!loads_glp(mk(write("glpzero", glp_kv(), glp_tensors({0, 1}))), 0, 4, 0.0f), "direction.0: refused");
        check(!loads_glp(mk(write("glpdeep", glp_kv(), glp_tensors({1, 5}))), 0, 4, 0.0f),
              "a direction above the model's layers: refused");
        check(!loads_glp(mk(write("glpnone", glp_kv(), glp_tensors({}))), 0, 4, 0.0f), "no direction tensors: refused");
        T wide{"direction.1", {kDim, 1}, dir(1.0f)};
        check(!loads_glp(mk(write("glp2d", glp_kv(), {wide})), 0, 4, 0.0f),
              "a direction that is not one-dimensional: refused");
        {
            std::vector<T> ts = glp_tensors({1});
            ts.push_back({"direction.2", {kDim + 2}, std::vector<float>(kDim + 2, 0.2f)});
            check(!loads_glp(mk(write("glpdim", glp_kv(), ts)), 0, 4, 0.0f),
                  "two directions of different widths: refused");
        }
        {
            std::vector<T> ts = glp_tensors({1});
            ts.push_back({"direction.1.1", {kDim}, dir(4.0f)});
            check(!loads_glp(mk(write("glpsub", glp_kv(), ts)), 0, 4, 0.0f),
                  "a direction.1.1 (rank > 1) name: refused");
        }
        // and the files that were always taken: one row, projected by every write of every layer, as before
        const auto cv = mk(write("cvlegacy", {kv_i32("controlvector.layer_count", 1)}, {{"direction.1", {kDim}, dir(1.0f)}}));
        check(loads_glp(cv, 0, 4, 0.0f, &v) && !v.fold_site && v.fitted && v.rows == 1 && unit_row(v, 0, dir(1.0f)),
              "a control vector through load(): one row, every write, unchanged");
        {   // and by the engines that read one direction (maya-mm3, the GLM engine, maya-ik2): one of its layers
            // projected out of every layer is not the vector, and a wrong one of those looks like an answer
            check(!loads(mk(write("glponedir", glp_kv(), glp_tensors({1}))), 1, 4, 0.0f, &r, &s),
                  "a GLP vector where one direction is read: refused, not one of its layers everywhere");
            check(loads(cv, 0, 4, 0.0f, &r, &s), "a control vector: still read there");
        }
    }

    for (const auto& p : made) {
        std::error_code ec;
        std::filesystem::remove(p, ec);
    }
    std::printf("%s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
