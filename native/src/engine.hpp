#pragma once
#include "rough.hpp"
#include "neutral.hpp"

namespace tn {
// Existing projects do not pass through the expressive synthesis loop.
// Use the same network parameters and FP32 accumulation as 0.4.3.
struct Engine : NeutralEngine {
    ControlNet voice;
    PulseNet pulseNet;
    explicit Engine(std::istream &f) : NeutralEngine(f, TN_MODEL_MAGIC) {
        voice.load(f);
        pulseNet.load(f);
        ensure(f.peek() == std::char_traits<char>::eof(), "Unexpected trailing data");
    }
    Vec render(const Vec &original, const Request &r, const Controls &ctl, Vec *hstem = nullptr,
               Vec *nstem = nullptr) const {
        ctl.check(r.pitches.size());
        const auto &dn = ctl.dn;
#if TN_EXPRESSIVE_REV >= 2
        if (!ctl.active())
            return NeutralEngine::render(original, r, dn, hstem, nstem);
        constexpr bool styled = true;
#endif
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
#if TN_EXPRESSIVE_REV < 2
        const bool styled = ctl.active();
#endif
        auto effects = styled ? voice.predict(note, field, gains, ctl, r.tempo) : std::vector<Effect>();
        Excitation source2(r, pulseNet);
        const bool dynamic = dn.amount != 50 || !dn.offsets.empty();
        auto change = [&](int j) {
            float amount = dn.at(double(j) * H, r.tempo);
            return (amount <= 50.f ? voiced[j] : strong[j]) * (amount - 50.f) / 50.f;
        };
        Vec hv(length), nv(length), reference((dynamic || styled) ? length : 0);
        Vec clean(styled ? length : 0);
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
                float hz = mix(f0, f1, float(k) / H);
                phase += double(hz) / SR;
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
                float expressive = 0;
                Excitation::Pulse pulse{};
                if (styled)
                    pulse = source2.step(hz, effects[tick], effects[tick + 1], fraction);
                auto scalar = [&](int q) {
                    return mix(effects[tick].gain[q], effects[tick + 1].gain[q], fraction);
                };
                static constexpr float mass[] = {.06f, .35f, .58f, .85f, .97f, 1.f, .99f, .9f};
                static constexpr float drift[] = {0, .16f, .30f, .47f, .54f, .38f, .22f, .115f};
                for (int q = 0; q < NumGroups; ++q) {
                    const auto &p = prev.wave[q];
                    const auto &c = curr.wave[q];
                    const float weight = mix(m[q], n[q], fraction);
                    float v = mix(sample(p, address), sample(c, address), g);
                    sum += v * weight;
                    if (styled) {
                        if (pulse.drift && q > 0) {
                            float u = address + W * pulse.drift * drift[q];
                            if (u < 0)
                                u += W;
                            else if (u >= W)
                                u -= W;
                            v = mix(sample(p, u), sample(c, u), g);
                        }
                        float mod =
                            (1 + mass[q] * pulse.drive) * (1.f + (1.f - mass[q] * .65f) * pulse.pressure);
                        expressive += v * weight * scalar(q) * mod;
                    }
                }
                if (styled) {
                    clean[i] = sum;
                    hv[i] = expressive +
                            pulse.bass *
                                mix(sample(prev.wave[0], address), sample(curr.wave[0], address), g) *
                                mix(m[0], n[0], fraction);
                } else
                    hv[i] = sum;
                float c = std::cos(b), s = std::sin(b);
                auto blend = [&](const AirFrame &left, const AirFrame &right, bool style) {
                    float noise = 0;
                    for (int q = 0; q < AirBands; ++q) {
                        float v = left[q][H + k] * c + right[q][k] * s;
                        if (style)
                            v *= scalar(q + 8) * (1 + pulse.breath);
                        noise += v * mix(m[NumGroups + q], n[NumGroups + q], fraction);
                    }
                    return noise;
                };
                float neutral = blend(prev.noise, curr.noise, false);
                nv[i] = neutral;
                if (dynamic || styled) {
                    reference[i] = neutral;
                    nv[i] = dynamic ? blend(prev.adjusted, curr.adjusted, styled)
                                    : blend(prev.noise, curr.noise, true);
                }
                peak = max(peak, std::abs(sum + neutral));
                outPeak = max(outPeak, std::abs(hv[i] + nv[i]));
            }
        }
        // Normalize from the neutral branch. Preserve expression dynamics until the peak ceiling.
        float gain =
            clamp(std::pow(.5f / peak, clamp(float(r.comp) * .01f, -1.f, 2.f)), .10f, 3.f) * r.volume * .01f;
        gain = quietGain(original, r, note, styled ? clean : hv, (dynamic || styled) ? reference : nv,
                         min(gain, .97f / peak));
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
