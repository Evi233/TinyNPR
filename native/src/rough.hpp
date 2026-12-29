#pragma once
#include "expression.hpp"

namespace tn {
// The variational decoder learns 16-cycle blocks of normalized pulse variation.
// It is shared by all singers. No change to score time or inter-phone timing.
struct PulseNet {
    Linear<12, 64> input;
    Linear<64, 64> middle, output;
    void load(std::istream &f) {
        input.load(f);
        middle.load(f);
        output.load(f);
    }
    void decode(const Row<12> &u, Row<64> &dst) const {
        Row<64> a, b;
        input.apply(u.data(), a.data());
        silu<64>(a.data());
        middle.apply(a.data(), b.data());
        silu<64>(b.data());
        output.apply(b.data(), dst.data());
    }
};

struct Excitation {
    double cycle = 0, index = 0;
    double slowHz;
    float spread = 0;
    const PulseNet &net;
    unsigned random = 921381u;
    Row<64> left{}, right{};
    bool ready = false;

    Excitation(const Request &r, const PulseNet &pulse) : net(pulse) {
        double hz = 440. * std::exp2((r.tone - 69) / 12.);
        slowHz = clamp(29. + .069 * hz, 42., 80.);
        random += unsigned(r.tone * 193 + int(r.offset * 37));
    }
    float draw() {
        random ^= random << 13;
        random ^= random >> 17;
        random ^= random << 5;
        return float(random & 0xffffffu) / 8388608.f - 1;
    }
    void generate(Row<64> &wave, float hz, float tilt, float strong) {
        Row<12> u;
        for (int i = 0; i < 8; i++)
            u[i] = .86f * (draw() + draw() + draw() + draw()) * .98f;
        u[8] = clamp(std::log2(hz / 250.f), -1.f, 1.3f);
        u[9] = clamp(tilt / 20, -1.5f, 1.25f);
        u[10] = clamp((strong - .57f) * 1.9f, -1.f, 1.f);
        u[11] = clamp((strong - .69f) * 2.1f, -1.f, 1.f);
        net.decode(u, wave);
        // A smooth bound on the latent envelope, not a saturation on audio.
        for (float &v : wave)
            v = 2.f * std::tanh(.5f * v);
    }
    struct Pulse {
        float drive = 0, drift = 0, breath = 0, bass = 0, pressure = 0;
    };
    Pulse step(float hz, const Effect &a, const Effect &b, float w) {
        float amount = mix(a.grain[0], b.grain[0], w);
        float irregular = mix(a.grain[1], b.grain[1], w);
        float color = mix(a.grain[2], b.grain[2], w);
        float push = mix(a.grain[3], b.grain[3], w);
        if (amount + irregular + color + push <= 0)
            return {};
        if (!ready) {
            generate(left, hz, a.tilt, push);
            generate(right, hz, a.tilt, push);
            ready = true;
        }
        index += clamp(double(hz), 110., 650.) / SR;
        if (index >= 8.) {
            index -= 8.;
            left = right;
            generate(right, hz, a.tilt, push);
        }
        int tick = int(index);
        float speed = ToneProfile::ease(float(index - tick));
        auto read = [&](int k, int q) {
            float cross = ToneProfile::ease(k / 8.f);
            int j = 4 * (k % 8) + q;
            if (k == 8)
                return right[32 + q];
            return mix(left[32 + j], right[j], cross);
        };
        auto texture = [&](int q) { return mix(read(tick, q), read(tick + 1, q), speed); };
        float gain = texture(0), upper = texture(1), timing = texture(2), hiss = texture(3);
        // A second, slower periodic source supplies the subharmonics that
        // are absent in clean training vowels. VAE timing decorrelates it.
        // Avoid locking this oscillator to integer divisions of the
        // note frequency. A slowly varying source keeps the intended pitch
        // cycle dominant even for relatively low notes.
        spread += .0037f * (timing + .6f * hiss - spread);
        cycle += slowHz / SR * clamp(1. + .38 * spread + .23 * timing + .16 * gain, .54, 1.67);
        if (cycle >= 1.)
            cycle -= 1.;
        float omega = float(2 * PI * cycle);
        float first = std::sin(omega), second = std::sin(omega * 2 + .65f + .55f * timing);
        float pushWave = first * (1 + .24f * gain) + .27f * second;
        // At strong settings let the reconstructed cycle-to-cycle envelopes
        // dominate the upper partials, with reduced motion in the bass.
        float full = ToneProfile::ease((amount - .28f) * 2.6f);
        float high = ToneProfile::ease((hz - 172.f) * .005f);
        float strain = full * (.56f + .44f * high);
        float drive = amount * ((.78f + .27f * strain) * pushWave + (.52f + .40f * strain) * upper);
        drive = drive / std::sqrt(1.f + .92f * drive * drive);
        float drift =
            irregular * (.021f * std::cos(omega) + .010f * second + .039f * timing) * (1.f + .55f * strain);
        float breath = color * (.52f * pushWave + .53f * hiss);
        breath = breath / std::sqrt(1.f + 1.10f * breath * breath);
        float bass = .046f * push * first;
        float pressure = push * ((.12f + .066f * strain) * gain + (.043f + .04f * strain) * first);
        return {drive, drift, breath, bass, pressure};
    }
};
} // namespace tn
