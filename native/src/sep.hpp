#pragma once
#include "math.hpp"
namespace tn {
using Token = Row<S>;
struct Separator {
    static constexpr int L = N / 2 + 1;
    struct Spec {
        std::array<Cpx, L> z, phase, delta;
        Row<L> mag, level, deviation;
        float top;
    };
    using Pixel = Row<16>;
    struct Context {
        Row<160> space;
        Linear<16, 16> fc;
        void load(std::istream &f) {
            readFloats(f, space.data(), space.size());
            fc.load(f);
        }
        void filter(const Pixel *src, Pixel *dest, int rows, int start, int stop) const {
            for (int i = start; i < stop; i++)
                for (int j = 0; j < L; j++) {
                    int index = i * L + j;
                    const auto *center = src[index].data();
                    Pixel sum;
#if defined(TN_AVX2)
                    for (int u = 0; u < 16; u += 8) {
                        auto p = _mm256_loadu_ps(center + u);
                        for (int k = 0; k < 5; k++) {
                            int t = i + k - 2;
                            if (t >= 0 && t < rows)
                                p = _mm256_fmadd_ps(_mm256_loadu_ps(src[t * L + j].data() + u),
                                                    _mm256_loadu_ps(space.data() + 16 * k + u), p);
                        }
                        for (int k = 0; k < 5; k++) {
                            int v = j + k - 2;
                            if (v >= 0 && v < L)
                                p = _mm256_fmadd_ps(_mm256_loadu_ps(src[i * L + v].data() + u),
                                                    _mm256_loadu_ps(space.data() + 80 + 16 * k + u), p);
                        }
                        _mm256_storeu_ps(sum.data() + u, p);
                    }
#else
                    for (int u = 0; u < 16; ++u) {
                        float a = center[u];
                        for (int k = 0; k < 5; k++) {
                            int t = i + k - 2;
                            if (t >= 0 && t < rows)
                                a += src[t * L + j][u] * space[16 * k + u];
                        }
                        for (int k = 0; k < 5; k++) {
                            int v = j + k - 2;
                            if (v >= 0 && v < L)
                                a += src[i * L + v][u] * space[80 + 16 * k + u];
                        }
                        sum[u] = a;
                    }
#endif
                    auto *out = dest[index].data();
                    fc.apply(sum.data(), out);
                    silu<16>(out);
                    for (int k = 0; k < 16; k++)
                        out[k] += center[k];
                }
        }
    };
    Linear<16, 16> first;
    Context conv1, conv2;
    Linear<16, 2> last;
    void load(std::istream &f) {
        first.load(f);
        conv1.load(f);
        conv2.load(f);
        last.load(f);
    }
    Cpx mask(const float *x) const {
        float y[2];
        last.apply(x, y);
        return Cpx(logistic(y[0]), .58f * std::tanh(y[1]));
    }
    void analyze(const float *x, int samples, int frame, Spec &v) const {
        std::array<Cpx, N> z;
        auto &hann = bands().hann;
        for (int i = 0; i < N; i++) {
            int j = frame * H - N / 2 + i;
            z[i] = Cpx(j < 0 || j >= samples ? 0.f : x[j] * hann[i], 0.f);
        }
        fft<N>().run(z.data());
        float top = -100.f;
        for (int k = 0; k < L; k++) {
            v.z[k] = z[k];
            v.mag[k] = std::sqrt(std::norm(z[k]));
            v.phase[k] = z[k] * (1.f / (v.mag[k] + 1.e-6f));
            v.level[k] = std::log(v.mag[k] + .00001f);
            top = max(top, v.level[k]);
        }
        v.top = top;
    }
    void separate(const float *x, int samples, std::vector<Token> *input, Vec *harmonic) const {
        // Process bounded tiles. The halo covers all temporal features, even at
        // tile boundaries. Only the current tile is retained in memory.
        const auto &grid = bands();
        const int frames = samples / H + 1;
        Vec norm;
        if (input)
            input->resize(frames);
        if (harmonic) {
            harmonic->assign(samples, 0);
            norm.assign(samples, 0);
        }
        constexpr int tile = 64;
        std::vector<Pixel> a1(min(tile + 8, frames) * L), a2(a1.size());
        std::vector<Spec> buf(min(tile + 16, frames));
        for (int base = 0; base < frames; base += tile) {
            int end = min(base + tile, frames), from = max(base - 8, 0), to = min(end + 8, frames);
            int lo = max(0, base - 4), hi = min(frames, end + 4);
            auto at = [&](int i) -> Spec & { return buf[clamp(i, from, to - 1) - from]; };
            for (int i = from; i < to; i++)
                analyze(x, samples, i, at(i));
            for (int i = max(0, lo - 2); i < min(frames, hi + 2); i++) {
                auto &v = at(i);
                auto &prev = at(max(i - 1, 0));
                auto &current = at(i == 0 ? 1 : i);
                int a = max(i - 2, 0), b = min(i + 2, frames - 1);
                for (int k = 0; k < L; k++) {
                    v.delta[k] = current.phase[k] * std::conj(prev.phase[k]);
                    float s = 0;
                    for (int j = a; j <= b; j++)
                        s += at(j).level[k];
                    v.deviation[k] = std::abs(v.level[k] - s / (b - a + 1));
                }
            }
            for (int i = lo; i < hi; i++) {
                auto &v = at(i);
                auto &prev = at(i - 1);
                auto &next = at(i + 1);
                int a = max(0, i - 2), b = min(frames - 1, i + 2);
                for (int k = 0; k < L; k++) {
                    float lvl = v.level[k], freq5 = 0, freq13 = 0, power7 = 0, tm = 0, mad = 0;
                    int l5 = max(k - 2, 0), r5 = min(k + 2, L - 1);
                    int l7 = max(k - 3, 0), r7 = min(k + 3, L - 1);
                    int l13 = max(k - 6, 0), r13 = min(k + 6, L - 1);
                    for (int j = l5; j <= r5; ++j)
                        freq5 += v.level[j];
                    for (int j = l13; j <= r13; ++j)
                        freq13 += v.level[j];
                    for (int j = l7; j <= r7; ++j)
                        power7 += square(v.mag[j]);
                    Cpx avg(0, 0);
                    for (int j = a; j <= b; j++) {
                        auto &q = at(j);
                        tm += q.level[k];
                        mad += q.deviation[k];
                        avg += q.delta[k];
                    }
                    float inv = 1.f / (b - a + 1);
                    avg *= inv;
                    Cpx lag = v.delta[k], nxt = next.delta[k], rot = nxt * std::conj(lag);
                    float xx = avg.real(), yy = avg.imag();
                    float u[16] = {grid.freq[k],
                                   (lvl - v.top + 5) * .3f,
                                   (lvl + 1.5f) * .32f,
                                   (v.top - 2) * .42f,
                                   lvl - freq13 / (r13 - l13 + 1),
                                   lvl - freq5 / (r5 - l5 + 1),
                                   lvl - tm * inv,
                                   lvl - .5f * std::log(power7 / (r7 - l7 + 1) + 1.e-9f),
                                   rot.real(),
                                   rot.imag(),
                                   std::norm(avg),
                                   (lag.real() + nxt.real()) * xx + (lag.imag() + nxt.imag()) * yy - 1,
                                   lag.real() * yy - lag.imag() * xx,
                                   nxt.real() * yy - nxt.imag() * xx,
                                   next.level[k] - prev.level[k],
                                   mad * inv};
                    auto *q = a1[(i - lo) * L + k].data();
                    first.apply(u, q);
                    silu<16>(q);
                }
            }
            conv1.filter(a1.data(), a2.data(), hi - lo, max(0, base - lo - 2), min(hi - lo, end - lo + 2));
            conv2.filter(a2.data(), a1.data(), hi - lo, base - lo, end - lo);
            for (int i = base; i < end; i++) {
                auto &v = at(i);
                Token feat{};
                std::array<Cpx, N> h;
                for (int k = 0; k < L; k++) {
                    h[k] = v.z[k] * mask(a1[(i - lo) * L + k].data());
                    if (input) {
                        grid.index[k].add(feat.data(), std::norm(v.z[k]));
                        grid.index[k].add(feat.data() + B, std::norm(h[k]));
                        grid.index[k].add(feat.data() + 2 * B, std::norm(v.z[k] - h[k]));
                    }
                }
                if (input) {
                    for (float &q : feat)
                        q = .5f * std::log(q * (16.f / (3 * N * N)) + 1.e-13f);
                    (*input)[i] = feat;
                }
                if (harmonic) {
                    Row<N> wave;
                    fft<N>().realInverse(h.data(), wave.data());
                    for (int k = 0; k < N; k++) {
                        int j = i * H - N / 2 + k;
                        if (j >= 0 && j < samples) {
                            (*harmonic)[j] += wave[k] * grid.hann[k];
                            norm[j] += square(grid.hann[k]);
                        }
                    }
                }
            }
        }
        if (harmonic)
            for (int i = 0; i < samples; i++)
                (*harmonic)[i] /= max(1.e-6f, norm[i]);
    }
};
} // namespace tn
