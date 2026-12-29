#pragma once
#include "sep.hpp"
namespace tn {
struct Anchor {
    int center;
    Row<14> c;
};
struct Segment {
    int first, last, keep;
    std::vector<Anchor> frames;
    Segment(const Request &r, int size) {
        ensure(r.length >= 1 && r.length <= 60000 && r.offset >= 0 && r.offset < 1000. * size / SR &&
                   r.consonant >= 0 && r.consonant <= 10000,
               "Invalid offset or duration");
        double off = r.offset * .001 * SR, cons = r.consonant * .001 * SR,
               vel = std::exp2(1 - r.velocity * .01);
        double end =
            r.cutoff < 0 ? off - r.cutoff * .001 * SR : double(size / 128 * 128) - r.cutoff * .001 * SR;
        double tail = end - off - cons, dur = r.length * .001 * SR;
        ensure(tail > 0 && end <= size + SR * .006 && vel >= .015 && vel <= 8,
               "Invalid consonant, velocity or cutoff");
        first = max(0, int(std::floor((off - 9 * H) / H)) * H);
        // Only encode the portion needed by the target timeline and its neural context.
        last = min(size, int(std::ceil((min(end, off + cons + dur + 5 * H) + 9 * H) / H)) * H);
        keep = int(dur);
        off -= first;
        PitchCurve score(r);
        int count = keep / H + 4;
        frames.resize(count);
        auto clip = [](double x, double low, double high) { return float(clamp(x, low, high)); };
        double speed = r.loop ? 1. : min(1., tail / dur);
        double left = std::floor((off + cons) / 128 + .5);
        double start = (left + .5) * 128,
               span = max(128., (std::floor((off + cons + tail) / 128 + .5) - left - 1) * 128);
        for (int j = 0; j < count; j++) {
            double t = double(j * H), elapsed = t - cons * vel;
            double position = off + cons + elapsed * speed;
            if (elapsed < 0)
                position = off + t / vel;
            else if (r.loop) {
                double u = max(0., off + cons + elapsed - start);
                position = start + span - std::abs(std::fmod(u, 2 * span) - span);
            }
            auto &s = frames[j];
            double hz = score.hz(t / SR);
            s.center = int(std::floor(position / H + .5));
            s.c = {float(position / H - s.center),
                   float(hz),
                   float(std::log2(hz / 250)),
                   0,
                   0,
                   clip(elapsed / (4 * H), -2, 2),
                   clip(elapsed / max(1., dur), -1, 1),
                   clip(t / (5 * H), 0, 1),
                   clip((dur - t) / (4 * H), -1, 1),
                   .5f * clip(std::log2(elapsed < 0 ? 1. / vel : speed), -5, 3),
                   .5f * clip(std::log2(max(.005, speed)), -5, 3),
                   float(std::log2(vel)),
                   float(r.loop),
                   .5f * clip(std::log2(dur / SR * 2), -3, 4)};
            if (j) {
                s.c[3] = frames[j - 1].c[4] = clip(12. * (s.c[2] - frames[j - 1].c[2]), -2, 2);
            }
        }
    }
};
using Hidden = Row<D>;
using Extra = Row<4>;
struct Normalize {
    Hidden scale, bias;
    void load(std::istream &f) {
        readFloats(f, scale.data(), D);
        readFloats(f, bias.data(), D);
    }
    void apply(Hidden &v) const {
        float avg = std::accumulate(v.begin(), v.end(), 0.f) / D;
        float var = 0;
        for (float q : v)
            var += square(q - avg);
        float inv = 1.f / std::sqrt(var / D + 1.e-5f);
        for (int j = 0; j < D; j++)
            v[j] = scale[j] * ((v[j] - avg) * inv) + bias[j];
    }
};
struct Block {
    Row<5 * D> context;
    Normalize norm;
    Linear<D, D> fc1, fc2;
    void load(std::istream &f) {
        readFloats(f, context.data(), context.size());
        norm.load(f);
        fc1.load(f);
        fc2.load(f);
    }
    void apply(std::vector<Hidden> &raw, std::vector<Hidden> &buf) const {
        const int n = int(raw.size());
        for (int j = 0; j < n; j++) {
            buf[j] = raw[j];
            norm.apply(buf[j]);
        }
        for (int j = 0; j < n; j++) {
            Hidden z = buf[j], q;
            for (int k = 0; k < 5; k++) {
                const auto &x = buf[clamp(j + k - 2, 0, n - 1)];
                for (int d = 0; d < D; d++)
                    z[d] += x[d] * context[k * D + d];
            }
            fc1.apply(z.data(), q.data());
            silu<D>(q.data());
            fc2.apply(q.data(), z.data());
            for (int d = 0; d < D; d++)
                raw[j][d] += z[d];
        }
    }
};
struct Fields {
    Row<K> harm, phase;
    Row<B> noise;
    Row<16> window;
};
struct Decoder {
    Row<3> noiseLevel;
    Row<2> bias;
    Linear<24, 32> att1;
    Linear<32, 1> att2;
    Linear<S + 16, D> enc;
    std::array<Block, DEPTH> blocks;
    Normalize norm;
    Linear<D, 2 * B + 32> out;
    Linear<24, 32> h1;
    Linear<32, 16> h2;
    Linear<16, 3> h3;
    Linear<68, 48> t1;
    Linear<48, 16> t2;
    void load(std::istream &f) {
        readFloats(f, noiseLevel.data(), 3);
        readFloats(f, bias.data(), 2);
        att1.load(f);
        att2.load(f);
        enc.load(f);
        for (auto &block : blocks)
            block.load(f);
        norm.load(f);
        out.load(f);
        h1.load(f);
        h2.load(f);
        h3.load(f);
        t1.load(f);
        t2.load(f);
    }
    static float top(const float *x) { return *std::max_element(x, x + B); }
    static float avg(const float *x, int length) { return std::accumulate(x, x + length, 0.f) / length; }
    static const Token &at(const std::vector<Token> &x, int i) { return x[clamp(i, 0, int(x.size()) - 1)]; }
    void align(const std::vector<Token> &src, const Anchor &a, float gain, Token &token) const {
        const auto &c = a.c;
        const auto &mid = at(src, a.center);
        Row<2 * R + 1> weight;
        for (int j = 0; j < 2 * R + 1; j++) {
            const float *e = at(src, a.center + j - R).data();
            float dt = (j - R) - c[0], en = top(e), diff = 0, ab = 0;
            for (int k = 0; k < B; k++) {
                float delta = e[k] - mid[k];
                diff += delta;
                ab += std::abs(delta);
            }
            float row[24] = {dt * .5f,
                             square(dt) * .125f,
                             std::abs(dt) * .5f,
                             (en + gain + 3) * .4f,
                             en - top(e + B),
                             en - top(e + 2 * B),
                             ab / B,
                             diff / B,
                             (avg(e, B) + gain) * .15f + 1,
                             (avg(e, 32) + gain) * .15f + 1,
                             (avg(e + 64, B - 64) + gain) * .15f + 1,
                             dt * c[9]};
            std::copy_n(c.data() + 2, 12, row + 12);
            float u[32], v;
            att1.apply(row, u);
            silu<32>(u);
            att2.apply(u, &v);
            weight[j] = v + bias[0] * dt * dt + bias[1] * dt;
        }
        softmax<2 * R + 1>(weight.data());
        token.fill(0);
        for (int j = 0; j < 2 * R + 1; j++) {
            auto &e = at(src, a.center + j - R);
            for (int k = 0; k < S; k++)
                token[k] += weight[j] * (e[k] + gain);
        }
    }
    void decode(const std::vector<Token> &src, const Segment &note, std::vector<Fields> &result) const {
        int n = int(note.frames.size());
        float peak = -1.e9f;
        for (int j = 0; j <= note.keep / H; j++) {
            auto &v = at(src, note.frames[j].center);
            float sum = 0;
            for (int k = 0; k < B; k++)
                sum += std::exp(2 * v[k]);
            peak = max(peak, .5f * std::log(max(1.e-20f, sum)));
        }
        float gain = clamp(-1.8f - peak, -3.f, 7.f);
        std::vector<Token> token(n);
        std::vector<Extra> extra(n);
        std::vector<Hidden> hidden(n), buf(n);
        std::vector<Row<32>> code(n);
        result.resize(n);
        for (int j = 0; j < n; j++) {
            auto &e = note.frames[j];
            auto &a = token[j];
            align(src, e, gain, a);
            float lv = top(a.data());
            extra[j] = {(lv + 3) * .4f, (top(a.data() + B) - lv) * .4f, (top(a.data() + 2 * B) - lv) * .4f,
                        avg(a.data(), B) * .15f + 1};
            Row<S + 16> in;
            for (int k = 0; k < S; k++)
                in[k] = (a[k] - lv + 4) * .32f;
            std::copy_n(e.c.data() + 2, 12, in.data() + S);
            std::copy_n(extra[j].data(), 4, in.data() + S + 12);
            enc.apply(in.data(), hidden[j].data());
        }
        for (auto &block : blocks)
            block.apply(hidden, buf);
        for (int j = 0; j < n; j++) {
            auto &r = result[j];
            norm.apply(hidden[j]);
            Row<2 * B + 32> o;
            out.apply(hidden[j].data(), o.data());
            std::copy_n(o.data() + 2 * B, 32, code[j].data());
            auto &v = token[j];
            float lv = top(v.data());
            for (int k = 0; k < B; k++) {
                r.noise[k] = -7.5f + o[B + k] + noiseLevel[0] * (v[k] + 7.5f) +
                             noiseLevel[1] * (v[k + 2 * B] + 8) + noiseLevel[2] * (lv + 3);
            }
            float f0 = note.frames[j].c[1], ref = 0;
            for (int k = 0; k < K; k++) {
                float freq = f0 * (k + 1);
                if (freq >= .496f * SR) {
                    r.harm[k] = -80;
                    r.phase[k] = 0;
                    continue;
                }
                float idx = min(float(B - 1),
                                float(std::log1p(freq / 730.) * ((B - 1) / std::log1p((SR / 2.) / 730))));
                float ks = std::log2(float(k + 1));
                auto interp = [](const float *x, float a) {
                    int f = clamp(int(a), 0, B - 2);
                    return mix(x[f], x[f + 1], unit(a - f));
                };
                auto raw = [&](float z) { return .4f * (interp(v.data(), z) + 6); };
                float x[24] = {idx / 32 - 1.5f,
                               std::log2(f0 / 250),
                               ks * .5f - 1,
                               1.f / (ks + 1),
                               interp(o.data(), idx),
                               interp(o.data(), idx - 2),
                               interp(o.data(), idx + 2),
                               raw(idx),
                               .4f * (interp(v.data() + B, idx) + 6),
                               .4f * (interp(v.data() + 2 * B, idx) + 8),
                               raw(idx - 3),
                               raw(idx + 3)};
                std::copy_n(code[j].data(), 12, x + 12);
                float a[32], b[16], y[3];
                h1.apply(x, a);
                silu<32>(a);
                h2.apply(a, b);
                silu<16>(b);
                h3.apply(b, y);
                r.harm[k] = y[0] - 6;
                float angle = float(PI) * k + float(PI) * std::tanh(y[1]);
                if (k == 0)
                    ref = angle;
                r.phase[k] = angle - ref;
            }
        }
        for (int j = 0; j < n; j++) {
            int next = min(j + 1, n - 1);
            float x[68], a[48];
            std::copy_n(code[j].data(), 32, x);
            std::copy_n(code[next].data(), 32, x + 32);
            for (int k = 0; k < 4; k++)
                x[64 + k] = extra[next][k] - extra[j][k];
            float *win = result[j].window.data();
            t1.apply(x, a);
            silu<48>(a);
            t2.apply(a, win);
            for (int k = 0; k < 16; k++)
                win[k] = clamp(win[k], -5.f, 5.f);
            for (int l = 0; l <= 8; l += 8) {
                softmax<8>(win + l);
                float s = 0;
                for (int k = 0; k < 8; k++) {
                    float v = win[l + k];
                    win[l + k] = s;
                    s += v;
                }
            }
        }
    }
};
} // namespace tn
