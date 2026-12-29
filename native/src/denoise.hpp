#pragma once
#include "articulation.hpp"

namespace tn {
// Curve coordinates are signed percentage points at the same 5-tick grid
// as UTAU pitch. Dn is an independent phoneme-level setting.
struct Denoise {
    int amount = 50;
    Vec offsets;

    static int flag(const std::wstring &flags) {
        for (size_t i = 0; i + 2 < flags.size(); ++i) {
            if (flags[i] != L'D' || flags[i + 1] != L'n')
                continue;
            size_t j = i + 2;
            bool negative = flags[j] == L'-';
            if (negative || flags[j] == L'+')
                ++j;
            if (j == flags.size() || flags[j] < L'0' || flags[j] > L'9')
                continue;
            int a = 0;
            while (j < flags.size() && flags[j] >= L'0' && flags[j] <= L'9') {
                a = min(100, 10 * a + int(flags[j++] - L'0'));
            }
            return negative ? 0 : a;
        }
        return 50;
    }

    void validate() const {
        for (float v : offsets)
            ensure(finite(v) && std::abs(v) <= 100.f, "Invalid TDNC point");
    }

    // A command line with no variation must be equivalent to a single Dn.
    float at(double sample, double tempo) const {
        if (offsets.empty())
            return float(amount);
        double position = clamp(sample * (tempo * 96. / (60. * SR)), 0., double(offsets.size() - 1));
        int i = int(position);
        float delta = mix(offsets[i], offsets[min(i + 1, int(offsets.size() - 1))], float(position - i));
        return clamp(amount + delta, 0.f, 100.f);
    }
};

using Spectrum = std::array<Cpx, H + 1>;
using AirFrame = std::array<Row<2 * H>, AirBands>;

struct AirControl {
    // The head was trained with the 6 dB voiced profile. Give it precisely
    // that input, then vary only its aperiodic output. At Dn0 remove that
    // fixed attenuation. At Dn100 reduce additional low/mid and upper noise.
    struct Table {
        Row<B> restore{}, reduce{};
        Table() {
            for (int b = 0; b < B; ++b) {
                float f = float(730 * std::expm1(b * std::log1p((SR / 2.) / 730.) / (B - 1)));
                restore[b] = 6.f * (1.f - .96f * ToneProfile::ease((f - 1650.f) / 3300.f));
                reduce[b] = 10.f - 4.f * ToneProfile::ease((f - 3000.f) / 5500.f);
            }
        }
    };

    static void synth(const Fields &fields, float delta, const Spectrum &phase, AirFrame &out) {
        static const Table table;
        const auto &grid = bands();
        Row<B> energy;
        for (int b = 0; b < B; ++b) {
            float diff = -delta * (delta < 0 ? table.restore[b] : table.reduce[b]);
            float amp = fields.noise[b] + .11512925465f * diff;
            energy[b] = std::exp(2 * clamp(amp, -16.f, 1.f)) * grid.weight[b];
        }
        // Same 39/133 FFT cutoffs and shared phases as the trained 3-band basis.
        constexpr int cut[] = {0, 39, 133, H + 1};
        std::array<Cpx, 2 * H> z;
        for (int band = 0; band < AirBands; ++band) {
            std::fill_n(z.begin(), H + 1, Cpx{});
            for (int i = cut[band]; i < cut[band + 1]; ++i) {
                float power = i > 0 && i < H ? grid.index[2 * i].interp(energy.data()) : 0;
                z[i] = phase[i] * (std::sqrt(max(power, 1e-20f)) * float(2 * H / std::sqrt(2.)));
            }
            fft<2 * H>().realInverse(z.data(), out[band].data());
        }
    }
};
} // namespace tn
