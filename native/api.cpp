#include "api.hpp"
#include <new>

// The caller supplies a complete TinyNPR 0.1.0 FP32 model.
// Never keep pointers into managed buffers after a call.
TN_API TnModel *tn051_create(const uint8_t *model, int bytes, int avx2) noexcept {
    if (!model || bytes != 1299900)
        return nullptr;
    try {
#ifdef TN_HAS_AVX2
        if (avx2)
            return makeAvx2(model, bytes);
#else
        (void)avx2;
#endif
        return makePortable(model, bytes);
    } catch (...) {
        return nullptr;
    }
}

TN_API void tn051_destroy(TnModel *model) noexcept {
    delete model;
}

TN_API int tn051_render(const TnModel *model, const TnNote *note, int size, const float *source, int count,
                        float *out, int capacity) noexcept {
    if (!model || !note || size != sizeof(TnNote) || !source || count < 2 || count > 300 * 44100 || !out ||
        !note->flags || note->count < 0 || note->count > 200000 || (note->count && !note->pitches) ||
        note->length < 1 || note->length > 60000 || capacity < int64_t(note->length) * 441 / 10)
        return -1;
    try {
        return model->render(*note, source, count, out, capacity);
    } catch (const std::bad_alloc &) {
        return -2;
    } catch (...) {
        return -3;
    }
}
