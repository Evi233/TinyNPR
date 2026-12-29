// UTAU argument types and score pitch coordinates.
#pragma once
struct Request {
    int tone = 60, velocity = 100, volume = 100, length = 500, comp = 86;
    double offset = 0, consonant = 0, cutoff = 0, tempo = 120;
    bool loop = false;
    Vec pitches;
};
struct PitchCurve {
    Vec v, d;
    double rate, base;
    PitchCurve(const Request &r)
        : v(r.pitches), rate(r.tempo * 96. / 60.), base(440. * std::exp2((r.tone - 69) / 12.)) {
        v.push_back(0);
        int n = int(v.size());
        d.resize(n);
        ensure(rate > 0 && rate < 1.e6 && std::isfinite(base) && base > 1 && base < 4000, "Invalid note");
        if (n == 1)
            return;
        if (n == 2) {
            d[0] = d[1] = v[1] - v[0];
            return;
        }
        Vec slope(n + 3);
        for (int i = 0; i < n - 1; i++)
            slope[i + 2] = v[i + 1] - v[i];
        slope[1] = 2 * slope[2] - slope[3];
        slope[0] = 2 * slope[1] - slope[2];
        slope[n + 1] = 2 * slope[n] - slope[n - 1];
        slope[n + 2] = 2 * slope[n + 1] - slope[n];
        for (int i = 0; i < n; i++) {
            float a = std::abs(slope[i + 3] - slope[i + 2]), b = std::abs(slope[i + 1] - slope[i]);
            d[i] =
                a + b > 0 ? (a * slope[i + 1] + b * slope[i + 2]) / (a + b) : .5f * (slope[i + 3] + slope[i]);
        }
    }
    double hz(double t) const {
        double x = clamp(t * rate, 0., double(v.size() - 1));
        int i = int(x);
        double u = x - i;
        double cents = v[i];
        if (i + 1 < int(v.size())) {
            double change = v[i + 1] - v[i];
            cents += u * (d[i] + u * (3 * change - 2 * d[i] - d[i + 1] + u * (d[i] + d[i + 1] - 2 * change)));
        }
        return clamp(base * std::exp2(cents / 1200.), 35., 1800.);
    }
};
