// Compiled once per CPU backend. Separate namespaces avoid COMDAT folding
// portable call sites into instructions unavailable on pre-AVX hosts.
#include "api.hpp"
#include <istream>
#include <streambuf>
#include <string>
#ifdef TN_AVX2
#define tn tn_avx2
#endif
#include "src/tn_revision.h"
#include "src/engine.hpp"

namespace {
struct Weights : std::streambuf {
    Weights(const uint8_t *p, size_t n) {
        // std::streambuf exposes a non-const get area even for read-only input.
        auto *begin = reinterpret_cast<char *>(const_cast<uint8_t *>(p));
        setg(begin, begin, begin + n);
    }
};

struct NeuralModel final : TnModel {
    const tn::Engine decoder;

    explicit NeuralModel(std::istream &weights) : decoder(weights) {}

    int render(const TnNote &x, const float *input, int count, float *out, int capacity) const override {
        tn::Request r;
        r.tone = x.tone;
        r.velocity = x.velocity;
        r.volume = x.volume;
        r.length = x.length;
        r.comp = x.compression;
        r.loop = x.loop != 0;
        r.offset = x.offset;
        r.consonant = x.consonant;
        r.cutoff = x.cutoff;
        r.tempo = x.tempo;
        const auto copy = [&](const int32_t *src, tn::Vec &dst) {
            if (src && x.count) {
                dst.resize(x.count);
                std::transform(src, src + x.count, dst.begin(),
                               [](int32_t v) { return static_cast<float>(v); });
            }
        };
        copy(x.pitches, r.pitches);
        std::wstring flags;
        for (const auto *p = x.flags; *p; ++p)
            flags.push_back(wchar_t(*p));
        tn::Controls controls(flags);
        copy(x.mt, controls.curves[0]);
        copy(x.mb, controls.curves[1]);
        copy(x.ex, controls.curves[2]);
        copy(x.gr, controls.curves[3]);
        copy(x.dn, controls.dn.offsets);
        controls.prepare(r.pitches.size());
        auto audio = decoder.render(tn::Vec(input, input + count), r, controls);
        if (audio.empty() || audio.size() > size_t(capacity))
            return -1;
        std::copy(audio.begin(), audio.end(), out);
        return int(audio.size());
    }
};
} // namespace

#ifdef TN_AVX2
TnModel *makeAvx2(const uint8_t *bytes, size_t n) {
#else
TnModel *makePortable(const uint8_t *bytes, size_t n) {
#endif
    Weights view(bytes, n);
    std::istream data(&view);
    return new NeuralModel(data);
}
