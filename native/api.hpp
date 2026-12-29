#pragma once
#include <cstdint>
#include <cstddef>

#if defined(_WIN32)
#define TN_API extern "C" __declspec(dllexport)
#else
#define TN_API extern "C" __attribute__((visibility("default")))
#endif

// This structure is pinned by TinyNprEngine.cs for the duration of a call.
// Optional arrays are signed integer offsets on the 5-tick pitch grid.
struct TnNote {
    int32_t tone, velocity, volume, length, compression, loop;
    double offset, consonant, cutoff, tempo;
    int32_t count;
    const int32_t *pitches, *mt, *mb, *ex, *gr, *dn;
    const char16_t *flags;
};

struct TnModel {
    virtual int render(const TnNote &, const float *, int, float *, int) const = 0;
    virtual ~TnModel() = default;
};

TnModel *makePortable(const uint8_t *, size_t);
TnModel *makeAvx2(const uint8_t *, size_t);
