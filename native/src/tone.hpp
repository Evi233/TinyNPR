#pragma once
#include "decoder.hpp"
namespace tn {
struct ToneProfile {
    static float ease(float q) {
        float a = unit(q);
        return a * a * (3 - 2 * a);
    }
    // Balance the output stems in the neural decoder domain. Keep the
    // noise floor subdued in the midrange, leaving the airy bands intact.
    static void profile(const Segment &note, const Vec &src, std::vector<Fields> &field, float strength,
                        Vec *voicedWeights = nullptr, Vec *strongWeights = nullptr) {
        int n = int(field.size());
        if (voicedWeights)
            voicedWeights->resize(n);
        if (strongWeights)
            strongWeights->resize(n);
        Vec original(n), est(n), voice(n), reliability(n);
        float mx = -180.f, maxest = -180.f;
        for (int j = 0; j < n; j++) {
            const auto &a = note.frames[j];
            float hz = a.c[1];
            auto &v = field[j];
            float hp = 0, np = 0;
            for (int k = 0; k < K && (k + 1) * hz < .49f * SR; k++)
                hp += std::exp(2 * clamp(v.harm[k], -16.f, 1.f));
            for (int k = 0; k < B; k++)
                np += std::exp(2 * clamp(v.noise[k], -16.f, 1.f));
            voice[j] = 10 * std::log10((hp + 1.e-13f) / (np + 1.e-13f));
            est[j] = 10 * std::log10(hp + np + 1.e-13f);
            int center = note.first + int(std::lround((a.center + a.c[0]) * H));
            float e = 0;
            for (int k = -512; k < 512; k++) {
                float window = bands().hann[2 * (k + 512)];
                float x = src[clamp(center + k, 0, int(src.size()) - 1)];
                e += square(x * window);
            }
            original[j] = 10 * std::log10(e / 384 + 1.e-13f);
            if (j * H < note.keep) {
                mx = max(mx, original[j]);
                maxest = max(maxest, est[j]);
            }
        }
        for (int j = 0; j < n; j++) {
            float shadow = est[j] - maxest;
            float excess = shadow - (original[j] - mx);
            // A quiet transition must not inherit the energy of an adjacent
            // vowel. Limit the correction to dips visible in the dry signal.
            float active = ease((maxest - est[j] - 2.f) / 8.f);
            reliability[j] =
                active * (.45f * clamp(excess - 1.f, 0.f, 7.f) + .80f * ease((voice[j] + 25) / 25));
        }
        for (int j = 0; j < n; j++) {
            const auto &a = note.frames[j];
            auto &v = field[j];
            auto smooth = [&](const Vec &arr) {
                return .2f * arr[max(0, j - 1)] + .6f * arr[j] + .2f * arr[min(n - 1, j + 1)];
            };
            float w = ease((smooth(voice) - 3) / 12);
            if (voicedWeights)
                (*voicedWeights)[j] = w;
            // A breath-dominant vowel may have only a weak periodic component.
            // Above neutral, retain control there while protecting unvoiced bursts.
            if (strongWeights)
                (*strongWeights)[j] = ease((smooth(voice) + 10) / 17);
            float attenuation = smooth(reliability);
            for (int k = 0; k < K; k++) {
                float f = a.c[1] * (k + 1);
                float lift = (.95f * ease((f - 1800) / 1150) - .5f * ease((f - 6400) / 2800)) * w;
                v.harm[k] += .11512925465f * (lift - attenuation);
            }
            for (int k = 0; k < B; k++) {
                float f = float(730 * std::expm1(k * std::log1p((SR / 2.) / 730.) / (B - 1)));
                float amount = (1.f - .96f * ease((f - 1650.f) / 3300.f));
                v.noise[k] -= .11512925465f * (strength * w * amount + attenuation);
            }
        }
    }
    // UTAU peak compensation must not normalize isolated consonants and rests
    // to a full voiced vowel. Measure only the requested region, relative to the
    // recording. This caps output level; it never increases a network prediction.
    static float quietGain(const Vec &x, const Request &r, const Segment &note, const Vec &hv, const Vec &nv,
                           float gain) {
        double peak = 0;
        for (float v : x)
            peak = max(peak, double(std::abs(v)));
        if (peak <= 1.e-7)
            return 0;
        double start = r.offset * .001 * SR, c = r.consonant * .001 * SR,
               vel = std::exp2(1 - r.velocity * .01);
        double end =
            r.cutoff < 0 ? start - r.cutoff * .001 * SR : double(x.size() / 128 * 128) - r.cutoff * .001 * SR;
        double speed = min(1., (end - start - c) / (r.length * .001 * SR));
        double energy = 0, predicted = 0;
        for (int i = 0; i < note.keep; i++) {
            double dt = i - c * vel;
            double q = dt < 0 ? start + i / vel : start + c + dt * speed;
            if (dt >= 0 && r.loop) {
                double span = max(1., end - start - c);
                q = start + c + span - std::abs(std::fmod(dt, 2 * span) - span);
            }
            int p = clamp(int(q), 0, int(x.size()) - 1);
            energy += double(x[p]) * x[p];
            double y = hv[i] + nv[i];
            predicted += y * y;
        }
        if (energy < 1.e-15)
            return 0;
        double rel = std::sqrt(energy / note.keep) / peak;
        if (rel >= .18 || predicted <= 1.e-20)
            return gain;
        double depth = clamp((-20 * std::log10(rel) - 15.) / 9., 0., 1.);
        depth *= depth * (3 - 2 * depth);
        double reference = std::pow(.5 / peak, clamp(r.comp * .01, -1., 2.)) * r.volume * .01;
        double ceiling = reference * std::sqrt(energy / predicted);
        return ceiling < gain ? float(gain * std::pow(ceiling / gain, depth)) : gain;
    }
};
} // namespace tn
