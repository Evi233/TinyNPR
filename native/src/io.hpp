#pragma once
// PCM/float RIFF reader, rate conversion, WAV writer and UTAU argument parser.
#include <iostream>
#include <cstdio>
#include <cwctype>
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
using namespace tn;
using std::wstring;
namespace {
int16_t s16(const uint8_t *p) {
    int16_t a;
    std::memcpy(&a, p, 2);
    return a;
}
uint32_t u32(const uint8_t *p) {
    uint32_t a;
    std::memcpy(&a, p, 4);
    return a;
}
void put16(std::ostream &f, int v) {
    uint16_t a = uint16_t(v);
    f.write((char *)&a, 2);
}
void put32(std::ostream &f, int v) {
    uint32_t a = uint32_t(v);
    f.write((char *)&a, 4);
}

// Reuse a normalized sinc kernel for each fractional phase (147 phases for 48 kHz).
// Bound the table size for WAV files with unusual coprime sample rates.
float at(const Vec &x, int i) {
    if (x.size() < 2)
        return x.front();
    int period = 2 * int(x.size() - 1), j = std::abs(i % period);
    return x[min(j, period - j)];
}
Vec rateConvert(const Vec &x, int rate) {
    const int divisor = std::gcd(rate, SR), step = rate / divisor, period = SR / divisor;
    const double cutoff = min(1., double(SR) / rate);
    const int radius = int(std::ceil(14. / cutoff)), width = 2 * radius;
    const int phases = min(period, 4096);
    std::vector<double> coeff(size_t(phases) * width);
    for (int p = 0; p < phases; p++) {
        auto *dst = coeff.data() + p * width;
        double frac = double(p) / phases, den = 0;
        for (int j = 0; j < width; j++) {
            double a = j - radius + 1 - frac;
            double b = a * cutoff * PI;
            dst[j] = (std::abs(b) < 1.e-8 ? 1. : std::sin(b) / b) * (.5 + .5 * std::cos(PI * a / radius));
            den += dst[j];
        }
        for (int j = 0; j < width; j++)
            dst[j] /= den;
    }
    Vec out(size_t(std::lround(double(x.size()) * SR / rate)));
    int src = 0, p = 0;
    for (float &v : out) {
        int ip = int((int64_t(p) * phases + period / 2) / period);
        int first = src - radius + 1;
        if (ip == phases) {
            first++;
            ip = 0;
        }
        auto *row = coeff.data() + ip * width;
        double sum = 0;
        if (first >= 0 && first + width <= int(x.size())) {
            for (int j = 0; j < width; j++)
                sum += row[j] * x[first + j];
        } else {
            for (int j = 0; j < width; j++)
                sum += row[j] * at(x, first + j);
        }
        v = float(sum);
        p += step;
        src += p / period;
        p %= period;
    }
    return out;
}
Vec readWav(const Path &file) {
    std::ifstream f(file, std::ios::binary);
    ensure(f.good(), "Cannot open input WAV");
    f.seekg(0, std::ios::end);
    auto length = f.tellg();
    ensure(length >= 44 && length <= 512 * 1024 * 1024, "Unexpected WAV length");
    std::vector<uint8_t> data(static_cast<size_t>(length));
    f.seekg(0);
    f.read((char *)data.data(), length);
    ensure(f.good() && std::memcmp(data.data(), "RIFF", 4) == 0 &&
               std::memcmp(data.data() + 8, "WAVE", 4) == 0,
           "Input must be a RIFF WAV");
    int fmt = 0, rate = 0, step = 0, bits = 0, channels = 0;
    size_t start = 0, bytes = 0;
    const size_t riffEnd = 8ull + u32(data.data() + 4);
    ensure(riffEnd >= 44 && riffEnd <= data.size(), "Invalid or truncated RIFF length");
    for (size_t pos = 12; pos + 8 <= riffEnd;) {
        auto p = data.data() + pos;
        size_t len = u32(p + 4);
        pos += 8;
        ensure(len <= riffEnd - pos, "Truncated WAV chunk");
        if (std::memcmp(p, "fmt ", 4) == 0 && len >= 16) {
            fmt = s16(p + 8) & 65535;
            channels = s16(p + 10);
            rate = int(u32(p + 12));
            step = s16(p + 20);
            bits = s16(p + 22);
            if (fmt == 65534 && len >= 40)
                fmt = s16(p + 32);
        } else if (std::memcmp(p, "data", 4) == 0) {
            start = pos;
            bytes = len;
        }
        pos += len + (len & 1);
    }
    ensure(start > 0 && channels > 0 && channels <= 64 && step >= channels * (bits / 8) && step > 0 &&
               bytes % step == 0 && bytes / step >= 2 && rate >= 8000 && rate <= 192000,
           "Invalid WAV parameters");
    ensure((fmt == 1 && (bits == 8 || bits == 16 || bits == 24 || bits == 32)) ||
               (fmt == 3 && (bits == 32 || bits == 64)),
           "PCM or float WAV required");
    ensure(bytes / step <= size_t(rate) * 300, "Recording exceeds 5 minutes");
    Vec audio(bytes / step);
    for (size_t i = 0; i < audio.size(); ++i) {
        const auto p = data.data() + start + i * step;
        float v = 0;
        if (fmt == 3 && bits == 32)
            std::memcpy(&v, p, 4);
        else if (fmt == 3) {
            double d;
            std::memcpy(&d, p, 8);
            v = float(d);
        } else if (bits == 8)
            v = (p[0] - 128) / 128.f;
        else if (bits == 16)
            v = s16(p) / 32768.f;
        else if (bits == 24)
            v = (int(p[0]) + (int(p[1]) << 8) + int(int8_t(p[2])) * 65536) / 8388608.f;
        else
            v = int32_t(u32(p)) / 2147483648.f;
        uint32_t word;
        std::memcpy(&word, &v, 4);
        ensure((word & 0x7f800000u) != 0x7f800000u, "Nonfinite sample in input");
        audio[i] = v;
    }
    return rate == SR ? std::move(audio) : rateConvert(audio, rate);
}
void writeWav(const Path &file, const Vec &y, int keep, float gain) {
    std::ofstream f(file, std::ios::binary);
    ensure(f.good(), "Cannot write output WAV");
    int len = min(keep, int(y.size()));
    f.write("RIFF", 4);
    put32(f, 36 + 2 * len);
    f.write("WAVEfmt ", 8);
    put32(f, 16);
    put16(f, 1);
    put16(f, 1);
    put32(f, SR);
    put32(f, SR * 2);
    put16(f, 2);
    put16(f, 16);
    f.write("data", 4);
    put32(f, 2 * len);
    std::vector<int16_t> pcm(len);
    for (int i = 0; i < len; i++)
        pcm[i] = int16_t(std::lround(clamp(y[i] * gain, -1.f, 1.f) * 32767.f));
    f.write(reinterpret_cast<char *>(pcm.data()), len * 2);
    f.close();
    ensure(f.good(), "Output write failed");
}
int midi(const wstring &name) {
    ensure(name.size() >= 2, "Note format e.g. C4, F#3");
    const wstring keys = L"C D EF G A B";
    auto value = keys.find(wchar_t(std::towupper(name[0])));
    ensure(value != wstring::npos && keys[value] != L' ', "Bad note name");
    int semitone = int(value);
    size_t i = 1;
    if (name[i] == L'#') {
        semitone++;
        i++;
    } else if (name[i] == L'b') {
        semitone--;
        i++;
    }
    size_t used;
    int octave = std::stoi(name.substr(i), &used);
    ensure(i + used == name.size() && octave >= -1 && octave <= 9, "Bad octave");
    return semitone + (octave + 1) * 12;
}
int flagInt(const wstring &flags, wchar_t flag, int fallback) {
    auto i = flags.find(flag);
    if (i == wstring::npos || ++i >= flags.size())
        return fallback;
    if (!std::iswdigit(flags[i]) && flags[i] != L'-' && flags[i] != L'+')
        return fallback;
    return std::stoi(flags.substr(i));
}
Vec decode(const wstring &code) {
    static const wstring digits = L"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    Vec v;
    for (size_t i = 0; i < code.size();) {
        if (code[i] == L'#') {
            auto end = code.find(L'#', i + 1);
            ensure(!v.empty() && end != wstring::npos, "Bad pitch RLE");
            const auto text = code.substr(i + 1, end - i - 1);
            ensure(!text.empty() && text.find_first_not_of(L"0123456789") == wstring::npos,
                   "Invalid pitch repeat");
            auto count = std::stoul(text);
            ensure(count <= 200000 && count + v.size() <= 200000, "Pitch RLE too long");
            float last = v.back();
            v.insert(v.end(), count, last);
            i = end + 1;
        } else {
            ensure(i + 1 < code.size(), "Truncated pitch");
            auto a = digits.find(code[i]), b = digits.find(code[i + 1]);
            i += 2;
            ensure(a != wstring::npos && b != wstring::npos, "Bad pitch digits");
            int val = int(a * 64 + b);
            v.push_back(float(val >= 2048 ? val - 4096 : val));
        }
    }
    return v;
}
double number(const wchar_t *raw) {
    size_t n;
    wstring value = raw;
    double x = std::stod(value, &n);
    uint64_t word;
    std::memcpy(&word, &x, 8);
    ensure((word & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL && n == value.size() &&
               std::abs(x) <= 1.e7,
           "Invalid number");
    return x;
}
} // namespace
