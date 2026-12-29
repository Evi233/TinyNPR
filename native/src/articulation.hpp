#pragma once
#include "tone.hpp"

namespace tn {
constexpr int SubSteps = 4;
constexpr int FineHop = H / SubSteps;
constexpr int NumGroups = 8;
constexpr int PartialCut[] = {0, 1, 2, 3, 5, 9, 17, 32, K};
constexpr int NoiseCut[] = {0, 39, 73, B};
constexpr int DryCut[] = {0,  2,  3,  4,  5,  6,  7,  8,  9,   11,  13,  15, 18,
                          21, 25, 30, 36, 44, 55, 69, 86, 110, 144, 184, 257};
using FineInput = Row<40>;
using FineState = Row<64>;
constexpr int AirBands = 3;
using Levels = Row<NumGroups + AirBands>;

struct Temporal {
    Row<320> tap;
    Linear<64, 64> linear;

    void load(std::istream &f) {
        readFloats(f, tap.data(), tap.size());
        linear.load(f);
    }

    void apply(std::vector<FineState> &x, std::vector<FineState> &out, int d) const {
        int n = int(x.size());
        for (int i = 0; i < n; ++i) {
            FineState z = x[i];
            for (int j = 0; j < 5; ++j) {
                const auto &v = x[clamp(i + (j - 2) * d, 0, n - 1)];
                for (int k = 0; k < 64; ++k)
                    z[k] += tap[j * 64 + k] * v[k];
            }
            auto &y = out[i];
            linear.apply(z.data(), y.data());
            silu<64>(y.data());
            for (int k = 0; k < 64; ++k)
                y[k] += x[i][k];
        }
        x.swap(out);
    }
};

struct Articulation {
    Linear<120, 64> input;
    std::array<Temporal, 4> layers;
    Linear<64, 16> output;

    void load(std::istream &f) {
        input.load(f);
        for (auto &a : layers)
            a.load(f);
        output.load(f);
    }

    // Matched to the position of each original 128-sample input window
    // used during training. Includes reverse motion of a reflected loop.
    static std::vector<int> centers(const Request &r, const Segment &note, int size) {
        double off = r.offset * .001 * SR, cons = r.consonant * .001 * SR;
        double end = r.cutoff < 0 ? off - r.cutoff * .001 * SR : size / 128 * 128 - r.cutoff * .001 * SR;
        double speed = min(1., (end - off - cons) / (r.length * .001 * SR));
        double vel = std::exp2(1 - r.velocity * .01);
        double left = std::floor((off + cons) / 128 + .5);
        double start = (left + .5) * 128;
        double span = max(128., (std::floor(end / 128 + .5) - left - 1) * 128);
        std::vector<int> index(note.frames.size() * SubSteps);
        for (int i = 0; i < int(index.size()); ++i) {
            double t = i * FineHop, age = t - cons * vel;
            double p = off + cons + age * speed;
            if (age < 0)
                p = off + t / vel;
            else if (r.loop) {
                const double u = max(0., off + cons + age - start);
                p = start + span - std::abs(std::fmod(u, 2 * span) - span);
            }
            index[i] = int(std::floor(p + .5));
        }
        return index;
    }

    static Row<16> condition(const Anchor &a, const Fields &field) {
        Row<16> u{};
        float total = 0;
        for (int q = 0; q < NumGroups; ++q) {
            float p = 0;
            for (int k = PartialCut[q]; k < PartialCut[q + 1] && (k + 1) * a.c[1] < .49f * SR; ++k)
                p += std::exp(2 * clamp(field.harm[k], -16.f, 1.f));
            total += p;
            u[q] = p;
        }
        for (int q = 0; q < 3; ++q) {
            float p = 0;
            for (int k = NoiseCut[q]; k < NoiseCut[q + 1]; ++k)
                p += std::exp(2 * clamp(field.noise[k], -16.f, 1.f));
            total += p;
            u[q + 8] = p;
        }
        u[11] = total;
        for (int k = 0; k < 12; ++k)
            u[k] = (.5f * std::log(u[k] + 1.e-13f) + 6) * .25f;
        u[12] = a.c[2];
        u[13] = a.c[9];
        u[14] = a.c[3];
        u[15] = a.c[5] * .5f;
        return u;
    }

    std::vector<Levels> predict(const Request &r, const Segment &note, const Vec &src,
                                const std::vector<Fields> &fields) const {
        const int coarse = int(note.frames.size());
        const int n = coarse * SubSteps;
        auto pos = centers(r, note, int(src.size()));
        const auto &win = bands().hann;
        float peak = 1.e-11f;
        std::vector<Row<16>> ctrl(coarse);
        for (int j = 0; j < coarse; ++j) {
            ctrl[j] = condition(note.frames[j], fields[j]);
            if (j * H >= note.keep)
                continue;
            float energy = 0;
            for (int k = 0; k < 1024; ++k) {
                int at = clamp(pos[j * SubSteps] + k - 512, note.first, note.last - 1);
                energy += square(src[at] * win[k * 2]);
            }
            peak = max(peak, energy / 384);
        }
        std::vector<FineInput> x(n);
        for (int i = 0; i < n; ++i) {
            auto &v = x[i];
            std::array<Cpx, 512> dry;
            for (int k = 0; k < 512; ++k) {
                int at = clamp(pos[i] + k - 256, note.first, note.last - 1);
                dry[k] = Cpx(src[at] * win[k * 4], 0);
            }
            fft<512>().run(dry.data());
            for (int b = 0; b < 24; ++b) {
                float sum = 0;
                for (int k = DryCut[b]; k < DryCut[b + 1]; ++k)
                    sum += std::norm(dry[k]);
                float level = (sum * (16.f / (3 * 512 * 512)) + 1.e-13f) / peak;
                v[b] = (.5f * clamp(std::log(level), -10.f, 2.f) + 3.5f) * .35f;
            }
            int j = i / SubSteps, next = min(j + 1, coarse - 1);
            for (int k = 0; k < 16; ++k)
                v[k + 24] = mix(ctrl[j][k], ctrl[next][k], float(i % SubSteps) / SubSteps);
        }
        std::vector<FineState> state(n), temp(n);
        for (int i = 0; i < n; ++i) {
            Row<120> u;
            for (int j = 0; j < 40; ++j) {
                u[j] = x[i][j];
                u[j + 40] = x[max(0, i - 3)][j] - u[j];
                u[j + 80] = x[min(n - 1, i + 3)][j] - u[j];
            }
            input.apply(u.data(), state[i].data());
            silu<64>(state[i].data());
        }
        constexpr int stride[] = {1, 2, 4, 1};
        for (int k = 0; k < 4; ++k)
            layers[k].apply(state, temp, stride[k]);
        std::vector<Levels> gains(n);
        for (int i = 0; i < n; ++i) {
            Row<16> y;
            output.apply(state[i].data(), y.data());
            float weight = logistic(y[9] + .45f);
            for (int k = 0; k < NumGroups; ++k) {
                gains[i][k] = std::exp(weight * 1.9f * std::tanh(y[k] / 1.9f));
            }
            const float shared = .85f * std::tanh(y[8] / .85f);
            for (int k = 0; k < AirBands; ++k) {
                float local = .82f * std::tanh(y[10 + k] / .82f);
                gains[i][NumGroups + k] = std::exp(weight * (shared + local));
            }
        }
        return gains;
    }
};
} // namespace tn
