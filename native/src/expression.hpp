#pragma once
#include "denoise.hpp"

namespace tn {
// Four independent UTAU flags plus pitch-grid offsets. Excitement uses
// upper-case E: the lower-case e flag is reserved for loop timing.
enum class Axis { Tension = 0, Air = 1, Excitement = 2, Growl = 3 };
struct Controls {
    Denoise dn;
    std::array<int, 4> amount{};
    std::array<Vec, 4> curves{};
    static constexpr const wchar_t *tags[4] = {L"Mt", L"Mb", L"Ex", L"Gr"};
    static constexpr const wchar_t *codes[4] = {L"--tn-mt=", L"--tn-mb=", L"--tn-ex=", L"--tn-gr="};
    static int minimum(int k) { return k == 3 ? 0 : -100; }
    static int parse(const std::wstring &s, const wchar_t *tag, int lower, bool last = false) {
        const size_t len = std::char_traits<wchar_t>::length(tag);
        int value = 0;
        for (size_t i = 0; i + len < s.size(); ++i) {
            if (s.compare(i, len, tag) != 0)
                continue;
            size_t j = i + len;
            bool neg = s[j] == L'-';
            if (neg || s[j] == L'+')
                ++j;
            if (j >= s.size() || s[j] < L'0' || s[j] > L'9')
                continue;
            int v = 0;
            for (; j < s.size() && s[j] >= L'0' && s[j] <= L'9'; j++)
                v = min(100, 10 * v + int(s[j] - L'0'));
            value = clamp(neg ? -v : v, lower, 100);
            if (!last)
                return value;
            i = j - 1;
        }
        return value;
    }
    explicit Controls(const std::wstring &flags) {
        dn.amount = Denoise::flag(flags);
        for (int k = 0; k < 4; k++)
            amount[k] = parse(flags, tags[k], minimum(k));
#if TN_EXPRESSIVE_REV >= 3
        // BRE is emitted as B0 even when untouched. A saved signed Mb or Gr
        // takes precedence over its alias. Curve offsets are added only once.
        if (!amount[1])
            amount[1] = parse(flags, L"B", 0, true);
        if (!amount[3])
            amount[3] = parse(flags, L"HG", 0, true);
#endif
    }
    void check(size_t points) const {
        ensure(dn.offsets.empty() || dn.offsets.size() == points, "Denoise curve length mismatch");
        dn.validate();
        for (const Vec &v : curves) {
            ensure(v.empty() || v.size() == points, "Expression curve length mismatch");
            for (float value : v)
                ensure(finite(value) && value >= -100 && value <= 100, "Invalid control point");
        }
    }
    // Fold a constant curve into its numerical flag after checking all points.
    // This makes equal-and-opposite settings use the exact neutral render path.
    void prepare(size_t points) {
        check(points);
        auto fold = [](Vec &v, int &value, int lo) {
            if (v.empty())
                return;
            int merged = clamp(value + int(v.front()), lo, 100);
            for (float x : v)
                if (clamp(value + int(x), lo, 100) != merged)
                    return;
            value = merged;
            v.clear();
        };
        fold(dn.offsets, dn.amount, 0);
        for (int k = 0; k < 4; k++)
            fold(curves[k], amount[k], minimum(k));
    }
    bool active() const {
        for (int k = 0; k < 4; k++)
            if (amount[k] || !curves[k].empty())
                return true;
        return false;
    }
    float at(int k, double sample, double tempo) const {
        const Vec &v = curves[k];
        float intensity = float(amount[k]);
        if (!v.empty()) {
            double t = clamp(sample * tempo * 96. / (60. * SR), 0., double(v.size() - 1));
            size_t i = size_t(t);
            intensity += mix(v[i], v[min(i + 1, v.size() - 1)], float(t - i));
        }
        return clamp(intensity * .01f, float(minimum(k)) * .01f, 1.f);
    }
};

struct Effect {
    Levels gain;
    Row<4> grain{};
    float tilt = 0;
    Effect() { gain.fill(1.f); }
};

struct VoiceBlock {
    Row<320> taps;
    Linear<64, 64> layer;
    void load(std::istream &f) {
        readFloats(f, taps.data(), taps.size());
        layer.load(f);
    }
    void apply(std::vector<FineState> &x, std::vector<FineState> &y) const {
        for (int i = 0; i < int(x.size()); i++) {
            auto u = x[i];
            for (int j = 0; j < 5; j++) {
                const auto &row = x[clamp(i + j - 2, 0, int(x.size()) - 1)];
                for (int k = 0; k < 64; k++)
                    u[k] += row[k] * taps[64 * j + k];
            }
            layer.apply(u.data(), y[i].data());
            silu<64>(y[i].data());
            for (int j = 0; j < 64; j++)
                y[i][j] += x[i][j];
        }
        x.swap(y);
    }
};

struct ControlNet {
    Linear<24, 64> embed;
    std::array<VoiceBlock, 3> blocks;
    Linear<64, 112> head;

    void load(std::istream &f) {
        embed.load(f);
        for (auto &b : blocks)
            b.load(f);
        head.load(f);
    }

    struct Stats {
        Levels power;
#if TN_EXPRESSIVE_REV >= 2
        Row<20> partial{};
#endif
        float total, h, n, low, mid, body, high, tilt, f0;
    };

    static float db(float e) { return 10 * std::log10(max(e, 1.e-12f)); }

    static Stats summary(float f0, const Fields &v, const Levels &g) {
        Stats o{};
        for (int band = 0; band < NumGroups; band++) {
            for (int k = PartialCut[band]; k < PartialCut[band + 1]; k++) {
                float edge = unit((.496f * SR - f0 * (k + 1)) / (.06f * SR));
                if (edge <= 0)
                    break;
                float a = std::exp(clamp(v.harm[k], -16.f, 1.f)) * edge;
                o.power[band] += a * a;
#if TN_EXPRESSIVE_REV >= 2
                if (k < int(o.partial.size()))
                    o.partial[k] = a * a * square(g[band]);
#endif
            }
        }
        const auto &grid = bands();
        Row<B> energy;
        for (int k = 0; k < B; k++)
            energy[k] = std::exp(2 * clamp(v.noise[k], -16.f, 1.f)) * grid.weight[k];
        for (int k = 1; k < H; k++)
            o.power[8 + (k >= 39) + (k >= 133)] += grid.index[2 * k].interp(energy.data());
        for (int k = 0; k < 11; k++)
            o.power[k] *= square(g[k]);
        auto sum = [&](int i, int j) {
            return db(std::accumulate(o.power.begin() + i, o.power.begin() + j, 0.f));
        };
        o.total = sum(0, 11);
        o.h = sum(0, 8);
        o.n = sum(8, 11);
        o.low = sum(0, 2);
        o.mid = sum(2, 6);
        o.body = sum(3, 7);
        o.high = sum(5, 8);
        o.tilt = o.body - o.low;
        o.f0 = std::log2(f0 / 250);
        return o;
    }

    static Row<24> feature(const std::vector<Stats> &stats, int j, float peak) {
        auto at = [&](int i) -> const Stats & { return stats[clamp(i, 0, int(stats.size()) - 1)]; };
        const auto &s = stats[j];
        float rel = s.total - peak;
        float ratio = s.h - s.n;
        Row<24> x;
        for (int k = 0; k < 11; k++)
            x[k] = clamp(db(s.power[k]) - s.total, -62.f, 0.f) * .05f + 1.f;
        x[11] = s.f0;
        x[12] = rel / 18;
        x[13] = ratio / 20;
        x[14] = (s.mid - s.low) / 18;
        x[15] = s.tilt / 20;
        x[16] = (s.high - s.h) / 20;
        x[17] = (s.total - at(j - 2).total) / 12;
        x[18] = (at(j + 2).total - s.total) / 12;
        x[19] = (max(at(j - 4).total, at(j + 4).total) - s.total) / 12;
        x[20] = (s.tilt - at(j - 2).tilt) / 14;
        x[21] = (at(j + 2).tilt - s.tilt) / 14;
        x[22] = ToneProfile::ease((ratio + 4) / 17) * ToneProfile::ease((rel + 36) / 23);
        x[23] = ToneProfile::ease((s.total - at(j - 4).total) / 10);
        for (auto &a : x)
            a = clamp(a, -2.6f, 2.6f);
        return x;
    }

    std::vector<Effect> predict(const Segment &note, const std::vector<Fields> &field,
                                const std::vector<Levels> &levels, const Controls &ctl, double tempo) const {
        const int n = int(field.size());
        float peak = -180;
        std::vector<Stats> stats(n);
        for (int i = 0; i < n; i++) {
            stats[i] = summary(note.frames[i].c[1], field[i], levels[i * SubSteps]);
            if (i * H < note.keep)
                peak = max(peak, stats[i].total);
        }
        std::vector<FineState> state(n), temp(n);
        for (int i = 0; i < n; i++) {
            auto u = feature(stats, i, peak);
            embed.apply(u.data(), state[i].data());
            silu<64>(state[i].data());
        }
        for (auto &b : blocks)
            b.apply(state, temp);
        std::vector<Row<112>> y(n);
        for (int i = 0; i < n; i++) {
            head.apply(state[i].data(), y[i].data());
            for (float &v : y[i])
                v = 1.7f * std::tanh(v / 1.7f);
        }
        static constexpr float scale[16] = {6, 7, 8, 9, 10, 11, 12, 12, 13, 12, 13, 4, 1, 1, 1, 1};
        std::vector<Effect> out(n * SubSteps);
        for (int tick = 0; tick < n * SubSteps; tick++) {
            int i = tick / SubSteps;
            int j = min(i + 1, n - 1);
            float w = float(tick % SubSteps) / SubSteps;
            Row<16> q{};
            bool engaged = false;
            float grit = 0, tension = 0;
            for (int a = 0; a < 4; a++) {
                float x = ctl.at(a, double(tick) * FineHop, tempo);
                if (x == 0)
                    continue;
                engaged = true;
                int start = 16 * (2 * a + (x < 0));
                if (a == 0) {
#if TN_EXPRESSIVE_REV >= 3
                    // Two separately calibrated heads. Keep zero exact, raise
                    // the midrange, and retain a monotonic response up to 100.
                    const float bend = x > 0.f ? .58f : .24f;
                    tension = x * (1.f + bend * (1.f - std::abs(x)));
                    x = 1.45f * tension;
#else
                    x *= 1.28f;
#endif
                }
                if (a == 2)
                    x *= 1.16f;
                if (a == 3)
                    grit = x;
                for (int k = 0; k < (a == 3 ? 16 : 12); k++)
                    q[k] += std::abs(x) * mix(y[i][start + k], y[j][start + k], w) * scale[k];
            }
            if (!engaged)
                continue;
            // Distinguish a short articulation accent from a sustained glottal tilt.
            float intensity = ctl.at(2, double(tick) * FineHop, tempo);
            if (intensity != 0) {
                float accent =
                    mix(y[i][16 * (4 + (intensity < 0)) + 11], y[j][16 * (4 + (intensity < 0)) + 11], w) * 4;
                q[11] += std::abs(intensity) * (1.55f * accent - .64f * (intensity > 0 ? 1.f : -1.f));
            }
            // Retain unvoiced consonants and the noise floor of quiet tails.
            const auto &a = stats[i];
            const auto &b = stats[j];
            float snr = mix(a.h - a.n, b.h - b.n, w);
            float voiced = ToneProfile::ease((snr + 7) / 12) *
                           ToneProfile::ease((mix(a.total, b.total, w) - peak + 36) / 18);
            if (voiced <= 0)
                continue;
            for (float &v : q)
                v *= voiced;
            // Several heads may ask for the same upper partials. Use a
            // joint headroom budget so a combination retains its carrier.
            float edge = -100.f;
            for (int k = 2; k < 8; k++)
                edge = max(edge, q[k] - q[0]);
            // Reserve extra upper-partial range only for learned positive Mt.
            // Give it back progressively when other bright controls are stacked.
            const float extension = max(0.f, tension) * (1.f - .35f * grit - .15f * max(0.f, intensity));
            float budget = 10.f + 10.f * extension;
            if (edge > budget) {
                float compression = (budget + 4.f * std::tanh((edge - budget) * .25f)) / edge;
                for (int k = 0; k < 8; k++)
                    q[k] *= compression;
            }
            float carrier = mix(db(a.power[0]) - a.h, db(b.power[0]) - b.h, w);
            float guard = ToneProfile::ease((-carrier - 7.f) / 13.f);
            const float headroom = 9.5f - 6.f * guard + (10.f - 5.f * guard) * extension;
            for (int k = 1; k < 8; k++) {
                float diff = q[k] - q[0] - headroom;
                if (diff > 0)
                    q[k] = q[0] + headroom + 3.5f * std::tanh(diff / 3.5f);
            }
#if TN_EXPRESSIVE_REV >= 2
            // A single resonant overtone or a family of integer multiples
            // can mask the pitch when the growl head increases their level.
            if (grit > 0.f || tension > 0.f) {
                float total = 0.f;
                Row<20> p{};
                for (int k = 0; k < 8; ++k) {
                    if (PartialCut[k] >= int(p.size()))
                        break;
                    float gain = std::exp(.2302585093f * q[k]);
                    for (int h = PartialCut[k]; h < min(PartialCut[k + 1], int(p.size())); ++h) {
                        p[h] = mix(a.partial[h], b.partial[h], w) * gain;
                        total += p[h];
                    }
                }
                float correction = 0.f;
                for (int h = 3; h <= 9; ++h) {
                    float group = 0.f;
                    for (int k = h - 1; k < int(p.size()); k += h)
                        group += p[k];
                    float excess = db(group) - db(total - group);
                    float limit = h <= 3 ? 9.6f : 5.f;
                    float amount = min(14.f, max(0.f, db(group) - db(p[0]) - limit));
                    correction = max(correction, ToneProfile::ease((excess - 4.f) / 3.5f) * amount);
                }
                correction *= ToneProfile::ease((max(grit, tension) - .28f) / .50f) * voiced;
                q[0] += correction;
                q[1] += correction * .35f;
            }
#endif
            // Preserve aspiration on already breathy voices. Prevent low
            // hiss from concealing the pitch or simply raising the floor.
            for (int k = 8; k < 11; k++) {
                float cap = (k == 8 ? 3.5f : 6.5f) + 7.f * ToneProfile::ease((snr - 17.f) / 16.f);
                float over = q[k] - cap;
                if (over > 0)
                    q[k] = cap + 1.5f * std::tanh(over / 1.5f);
            }
            auto &target = out[tick];
            // Retain the original level through timbre changes. The network's
            // separate accent is the only deliberate overall loudness change.
            float before = 1.e-12f, after = 1.e-12f;
            for (int k = 0; k < 11; k++) {
                float p = mix(stats[i].power[k], stats[j].power[k], w);
                float amount = clamp(q[k], -19.f, k < 8 ? 15.f : 17.f);
                target.gain[k] = std::exp(.11512925465f * amount);
                before += p;
                after += p * square(target.gain[k]);
            }
            float normalize = clamp(std::sqrt(before / after), .3f, 2.85f) *
                              std::exp(.11512925465f * clamp(q[11], -3.5f, 4.2f));
            for (float &a : target.gain)
                a *= normalize;
            if (grit > 0) {
                target.tilt = mix(stats[i].tilt, stats[j].tilt, w);
                for (int k = 0; k < 4; k++)
                    target.grain[k] = clamp(q[12 + k], 0.f, grit);
            }
        }
        return out;
    }
};
} // namespace tn
