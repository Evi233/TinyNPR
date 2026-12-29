#pragma once
#include "denoise.hpp"
namespace tn {
struct Frame {
    std::array<Row<W>, NumGroups> wave;
    AirFrame noise;
    AirFrame adjusted;
};
struct NeutralEngine : ToneProfile {
    Separator sep;
    Decoder net;
    Articulation fine;
    explicit NeutralEngine(std::istream &f) : NeutralEngine(f, "TNPR0403") {
        ensure(f.peek() == std::char_traits<char>::eof(), "Unexpected trailing data");
    }

  protected:
    // Both decoder revisions start with exactly the same three networks.
    NeutralEngine(std::istream &f, const char (&magic)[9]) {
        char signature[8];
        int w = 0, depth = 0;
        f.read(signature, 8);
        f.read(reinterpret_cast<char *>(&w), 4);
        f.read(reinterpret_cast<char *>(&depth), 4);
        ensure(f.good() && !std::memcmp(signature, magic, 8) && w == D && depth == DEPTH,
               "Incompatible neural resampler");
        sep.load(f);
        net.load(f);
        fine.load(f);
    }
    static float sample(const Row<W> &v, float index) {
        int i = int(index);
        float u = index - i;
        float a = v[(i + W - 1) % W], b = v[i % W], c = v[(i + 1) % W], d = v[(i + 2) % W];
        return b + .5f * u * (c - a + u * (2 * a - 5 * b + 4 * c - d + u * (3 * (b - c) + d - a)));
    }
    static void generate(const Fields &m, float hz, std::mt19937 &rng, Frame &dst, float delta,
                         bool dynamic) {
        std::array<Cpx, 2 * H> z{};
        for (int q = 0; q < NumGroups; ++q) {
            std::fill_n(z.begin(), W / 2 + 1, Cpx{});
            for (int k = PartialCut[q]; k < PartialCut[q + 1]; ++k) {
                float roll = unit((.496f * SR - hz * (k + 1)) / (.06f * SR));
                if (roll <= 0)
                    break;
                float a = std::exp(clamp(m.harm[k], -16.f, 1.f)) * roll * float(W / std::sqrt(2.));
                z[k + 1] = std::polar(a, m.phase[k]);
            }
            fft<W>().realInverse(z.data(), dst.wave[q].data());
        }
        Spectrum phase;
        for (int i = 0; i <= H; ++i) {
            float angle = float(rng() & 0xffffffu) * (1.f / 16777216.f) * float(2 * PI);
            phase[i] = std::polar(1.f, angle);
        }
        AirControl::synth(m, 0, phase, dst.noise);
        if (dynamic)
            AirControl::synth(m, delta, phase, dst.adjusted);
    }

  public:
    Vec render(const Vec &original, const Request &r, const Denoise &dn, Vec *hstem = nullptr,
               Vec *nstem = nullptr) const {
        dn.validate();
        Segment note(r, int(original.size()));
        int length = note.keep;
        Vec y(length);
        float maxLevel = 0.f;
        for (int i = note.first; i < note.last; i++)
            maxLevel = max(maxLevel, std::abs(original[i]));
        if (maxLevel < 1.e-6f || r.volume <= 0) {
            if (hstem)
                *hstem = y;
            if (nstem)
                *nstem = y;
            return y;
        }
        std::vector<Token> source;
        sep.separate(original.data() + note.first, note.last - note.first, &source, nullptr);
        std::vector<Fields> field;
        net.decode(source, note, field);
        Vec voiced, strong;
        profile(note, original, field, 6.f, &voiced, &strong);
        auto gains = fine.predict(r, note, original, field);
        const bool dynamic = dn.amount != 50 || !dn.offsets.empty();
        auto change = [&](int j) {
            float amount = dn.at(double(j) * H, r.tempo);
            return (amount <= 50.f ? voiced[j] : strong[j]) * (amount - 50.f) / 50.f;
        };
        Vec hv(length), nv(length), reference(dynamic ? length : 0);
        float outPeak = 1.e-5f;
        std::mt19937 rng(99173u);
        Frame frames[2];
        double phase = 0;
        generate(field[0], note.frames[0].c[1], rng, frames[0], change(0), dynamic);
        float peak = 1e-5f;
        for (int j = 0; j * H < length; j++) {
            float f0 = note.frames[j].c[1], f1 = note.frames[j + 1].c[1];
            auto &prev = frames[j % 2];
            auto &curr = frames[1 - j % 2];
            generate(field[j + 1], f1, rng, curr, change(j + 1), dynamic);
            const auto &w = field[j].window;
            int lim = min(H, length - j * H);
            for (int k = 0; k < lim; k++) {
                int i = j * H + k;
                phase += double(mix(f0, f1, float(k) / H)) / SR;
                phase -= std::floor(phase);
                float address = float(phase * W);
                int l = k / (H / 8);
                float u = float(k % (H / 8)) / (H / 8);
                float g = mix(w[l], l == 7 ? 1.f : w[l + 1], u);
                float b = mix(w[8 + l], l == 7 ? 1.f : w[8 + l + 1], u) * float(PI * .5);
                int tick = i / FineHop;
                float fraction = float(i % FineHop) / FineHop;
                const auto &m = gains[tick];
                const auto &n = gains[tick + 1];
                float sum = 0;
                for (int q = 0; q < NumGroups; ++q) {
                    float v = mix(sample(prev.wave[q], address), sample(curr.wave[q], address), g);
                    sum += v * mix(m[q], n[q], fraction);
                }
                hv[i] = sum;
                const float c = std::cos(b), s = std::sin(b);
                auto blend = [&](const AirFrame &left, const AirFrame &right) {
                    float noise = 0;
                    for (int q = 0; q < AirBands; ++q) {
                        float v = left[q][H + k] * c + right[q][k] * s;
                        noise += v * mix(m[NumGroups + q], n[NumGroups + q], fraction);
                    }
                    return noise;
                };
                float neutral = blend(prev.noise, curr.noise);
                nv[i] = neutral;
                if (dynamic) {
                    reference[i] = neutral;
                    nv[i] = blend(prev.adjusted, curr.adjusted);
                }
                peak = max(peak, std::abs(hv[i] + neutral));
                outPeak = max(outPeak, std::abs(hv[i] + nv[i]));
            }
        }
        // Preserve the harmonic path at exactly the neutral level. Only a
        // real peak above the safety ceiling may rescale the whole signal.
        float gain =
            clamp(std::pow(.5f / peak, clamp(float(r.comp) * .01f, -1.f, 2.f)), .10f, 3.f) * r.volume * .01f;
        gain = quietGain(original, r, note, hv, dynamic ? reference : nv, min(gain, .97f / peak));
        gain = min(gain, .97f / outPeak);
        for (int i = 0; i < length; i++) {
            hv[i] *= gain;
            nv[i] *= gain;
            y[i] = hv[i] + nv[i];
            ensure(finite(y[i]), "Invalid neural audio");
        }
        if (hstem)
            *hstem = std::move(hv);
        if (nstem)
            *nstem = std::move(nv);
        return y;
    }
};
} // namespace tn
