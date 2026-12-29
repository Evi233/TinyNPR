#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(TN_AVX2)
#include <immintrin.h>
#endif

namespace tn {
using std::clamp;
using std::max;
using std::min;
using Vec = std::vector<float>;
using Path = std::filesystem::path;
using Cpx = std::complex<float>;
template <size_t Size> using Row = std::array<float, Size>;
constexpr double PI = 3.14159265358979323846;
constexpr int SR = 44100, N = 2048, H = 512, B = 112, K = 96, D = 144, DEPTH = 4, S = 3 * B, W = 512, R = 4;
inline void ensure(bool ok, const char *msg) {
    if (!ok)
        throw std::runtime_error(msg);
}
inline bool finite(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, 4);
    return (bits & 0x7f800000u) != 0x7f800000u;
}
inline float mix(float a, float b, float t) {
    return a + (b - a) * t;
}
inline float unit(float x) {
    return clamp(x, 0.f, 1.f);
}
inline float square(float x) {
    return x * x;
}
inline int mirror(int i, int n) {
    i = std::abs(i % (n * 2));
    return i >= n ? n * 2 - 1 - i : i;
}
inline float logistic(float x) {
    return 1.f / (1.f + std::exp(clamp(-x, -60.f, 60.f)));
}
#if defined(TN_AVX2)
inline __m256 exp8(__m256 x) {
    // Range reduce around the nearest power of 2, then use a Taylor polynomial.
    auto scale = [](float a) { return _mm256_set1_ps(a); };
    x = _mm256_max_ps(scale(-60.f), _mm256_min_ps(x, scale(60.f)));
    auto k = _mm256_round_ps(_mm256_mul_ps(x, scale(1.44269504089f)),
                             _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    auto u = _mm256_fnmadd_ps(k, scale(.693145751953125f), x);
    u = _mm256_fnmadd_ps(k, scale(1.42860677e-6f), u);
    auto v = scale(1.f / 5040);
    v = _mm256_fmadd_ps(v, u, scale(1.f / 720));
    v = _mm256_fmadd_ps(v, u, scale(1.f / 120));
    v = _mm256_fmadd_ps(v, u, scale(1.f / 24));
    v = _mm256_fmadd_ps(v, u, scale(1.f / 6));
    v = _mm256_fmadd_ps(v, u, scale(.5f));
    v = _mm256_fmadd_ps(v, u, scale(1));
    v = _mm256_fmadd_ps(v, u, scale(1));
    auto e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(v, _mm256_castsi256_ps(e));
}
template <int L> inline void silu(float *y) {
    static_assert(L % 8 == 0);
    for (int j = 0; j < L; j += 8) {
        auto a = _mm256_loadu_ps(y + j);
        auto e = exp8(_mm256_sub_ps(_mm256_setzero_ps(), a));
        _mm256_storeu_ps(y + j, _mm256_div_ps(a, _mm256_add_ps(e, _mm256_set1_ps(1))));
    }
}
#else
template <int L> inline void silu(float *y) {
    for (int i = 0; i < L; ++i)
        y[i] *= logistic(y[i]);
}
#endif
inline void readFloats(std::istream &f, float *dst, size_t n) {
    f.read(reinterpret_cast<char *>(dst), std::streamsize(n * 4));
    ensure(f.good(), "Truncated neural parameters");
    for (size_t i = 0; i < n; ++i)
        ensure(finite(dst[i]), "Invalid neural parameters");
}
template <int I, int O> struct Linear {
    Vec weight;
    Row<O> bias;
    void load(std::istream &f) {
        Vec w(I * O);
        readFloats(f, w.data(), w.size());
        readFloats(f, bias.data(), O);
        weight.resize(I * O);
        for (int i = 0; i < I; i++)
            for (int j = 0; j < O; j++)
                weight[i * O + j] = w[j * I + i];
    }
    void apply(const float *x, float *y) const {
#if defined(TN_AVX2)
        if constexpr (O % 8 == 0) {
            constexpr int V = O % 32 == 0 ? 4 : (O % 24 == 0 ? 3 : 2);
            static_assert(O % (V * 8) == 0);
            for (int j = 0; j < O; j += V * 8) {
                __m256 accum[V];
                for (int k = 0; k < V; k++)
                    accum[k] = _mm256_loadu_ps(bias.data() + j + 8 * k);
                for (int i = 0; i < I; i++) {
                    auto a = _mm256_broadcast_ss(x + i);
                    const float *row = weight.data() + i * O + j;
                    for (int k = 0; k < V; k++)
                        accum[k] = _mm256_fmadd_ps(a, _mm256_loadu_ps(row + k * 8), accum[k]);
                }
                for (int k = 0; k < V; k++)
                    _mm256_storeu_ps(y + j + k * 8, accum[k]);
            }
        } else
#endif
        {
            for (int j = 0; j < O; j++) {
                float v = bias[j];
                for (int i = 0; i < I; i++)
                    v += weight[i * O + j] * x[i];
                y[j] = v;
            }
        }
    }
};
template <int L> struct FFT {
    std::array<int, L> flip{};
    std::array<Cpx, L / 2> tw{};
    FFT() {
        for (int i = 0; i < L; ++i) {
            int j = 0;
            for (int k = L; k > 1; k /= 2)
                j = 2 * j + ((i / (L / k)) & 1);
            flip[i] = j;
        }
        for (int j = 0; j < L / 2; j++)
            tw[j] = Cpx(float(std::cos(2 * PI * j / L)), float(-std::sin(2 * PI * j / L)));
    }
    void run(Cpx *x, bool inverse = false) const {
        for (int i = 0; i < L; i++)
            if (flip[i] > i)
                std::swap(x[i], x[flip[i]]);
        for (int h = 1; h < L; h *= 2) {
            for (int off = 0; off < L; off += 2 * h) {
                for (int j = 0; j < h; j++) {
                    auto t = tw[j * (L / (2 * h))];
                    auto a = x[off + j], b = x[off + j + h] * (inverse ? std::conj(t) : t);
                    x[off + j] = a + b;
                    x[off + j + h] = a - b;
                }
            }
        }
    }
    void realInverse(Cpx *z, float *out) const {
        z[0] = Cpx(z[0].real(), 0);
        z[L / 2] = Cpx(z[L / 2].real(), 0);
        for (int j = 1; j < L / 2; j++)
            z[L - j] = std::conj(z[j]);
        run(z, true);
        for (int j = 0; j < L; j++)
            out[j] = z[j].real() / L;
    }
};
template <int L> inline const FFT<L> &fft() {
    static const FFT<L> q;
    return q;
}
struct Knot {
    int a;
    float b;
    float interp(const float *v) const { return mix(v[a], v[a + 1], b); }
    void add(float *dst, float x) const {
        dst[a] += x * (1 - b);
        dst[a + 1] += x * b;
    }
};
struct Bands {
    std::array<Knot, N / 2 + 1> index{};
    Row<B> weight{};
    Row<N> hann{};
    Row<N / 2 + 1> freq{};
    Bands() {
        std::array<double, B> grid;
        for (int k = 0; k < B; k++)
            grid[k] = 730. * std::expm1(k * std::log1p((SR / 2.) / 730.) / (B - 1));
        for (int k = 0; k <= N / 2; k++) {
            double f = double(k) * SR / N;
            int a = clamp(int(std::upper_bound(grid.begin(), grid.end(), f) - grid.begin()) - 1, 0, B - 2);
            index[k] = {a, unit(float((f - grid[a]) / (grid[a + 1] - grid[a])))};
            freq[k] = float((std::log(k + 5.) - 4.5) * .6);
            if (k > 0 && k < N / 2 && !(k % 2))
                index[k].add(weight.data(), 1.f);
        }
        for (float &w : weight)
            w = 1.f / max(1.e-9f, w);
        for (int i = 0; i < N; i++)
            hann[i] = float(.5 - .5 * std::cos(2 * PI * i / N));
    }
};
inline const Bands &bands() {
    static const Bands b;
    return b;
}
template <int L> inline void softmax(float *x) {
    const float a = *std::max_element(x, x + L);
    float sum = 0;
    for (int i = 0; i < L; i++) {
        x[i] = std::exp(max(x[i] - a, -70.f));
        sum += x[i];
    }
    for (int i = 0; i < L; i++)
        x[i] /= sum;
}
#include "score.hpp"
} // namespace tn
