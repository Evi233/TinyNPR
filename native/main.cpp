#include "src/tn_revision.h"
#include "src/engine.hpp"
#include "src/io.hpp"

using namespace tn;
// A long grid has a random identifier, never a caller-supplied file path.
// Its lifetime is one external process or one wavtool batch.
static std::vector<wstring> readGrid(const Path &output, const wstring &id) {
    ensure(id.size() == 32 && id.find_first_not_of(L"0123456789abcdef") == wstring::npos,
           "Invalid grid handle");
    const auto file = output.parent_path() / (L"tn-" + id + L".tngrid");
    std::ifstream f(file, std::ios::binary | std::ios::ate);
    const std::streamoff bytes = f.tellg();
    ensure(f.good() && bytes > 0 && bytes <= 4 * 1024 * 1024, "Missing or oversized expression grid");
    std::string s(size_t(bytes), ' ');
    f.seekg(0);
    f.read(s.data(), bytes);
    ensure(f.good() &&
               s.find_first_not_of(" ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789/+#-=") ==
                   std::string::npos,
           "Invalid expression grid");
    std::vector<wstring> args;
    for (size_t start = 0; start < s.size();) {
        size_t last = s.find(' ', start);
        if (last == std::string::npos)
            last = s.size();
        ensure(last > start && args.size() < 6, "Invalid grid fields");
        args.emplace_back(s.begin() + start, s.begin() + last);
        start = last + 1;
    }
    ensure(!args.empty(), "Missing grid pitch");
    return args;
}

static void checkOutput(const Path &dst, const Path &src, const Path &model, const Path &exe) {
    if (std::filesystem::exists(dst)) {
        ensure(!std::filesystem::equivalent(src, dst) && !std::filesystem::equivalent(exe, dst) &&
                   !std::filesystem::equivalent(model, dst),
               "Output would replace input, model or resampler");
    }
}
int wmain(int argc, wchar_t **argv) {
    try {
        if (argc == 1 || (argc == 2 && wstring(argv[1]) == L"--help")) {
            std::cout << "TinyNPR " TN_MODEL_VERSION " Expressive" TN_BUILD_SUFFIX
                         " | 44.1 kHz | Windows x64 AVX2 + FMA | FP32\n"
                      << "input.wav output.wav C4 velocity flags offset duration consonant cutoff [volume "
                         "modulation !tempo pitch]\n"
                      << "Dn0..100 (50 default), higher reduces voiced noise. Optional "
                         "--tn-dn=BASE64_INT12_OFFSETS after pitch.\n"
                      << "--separate input.wav harmonic.wav noise.wav\n--self-test\n";
            std::cout
                << "Mt tension, Mb breath, Ex excitement (-100..100), Gr growl (0..100). All default to 0.\n"
#if TN_EXPRESSIVE_REV >= 3
                << "BRE (B0..100) and HG0..100 are accepted as aliases of Mb and Gr.\n"
#endif
                << "Curve offsets: --tn-mt= --tn-mb= --tn-ex= --tn-gr= on the same grid as pitch.\n";
            return 0;
        }
        std::vector<wchar_t> path(32768);
        const DWORD n = GetModuleFileNameW(nullptr, path.data(), DWORD(path.size()));
        ensure(n && n < path.size(), "Cannot locate the resampler executable");
        const auto exe = Path(wstring(path.data(), n));
        const auto modelFile = exe.parent_path() / L"tinynpr.fp32";
        std::ifstream stream(modelFile, std::ios::binary);
        ensure(stream.good(), "Place tinynpr.fp32 next to TinyNPR.exe");
        Engine model(stream);
        if (argc == 2 && wstring(argv[1]) == L"--self-test") {
            std::cout << "TinyNPR " TN_MODEL_VERSION " | raw FP32 | layout OK\n";
            return 0;
        }
        if (argc == 5 && wstring(argv[1]) == L"--separate") {
            Path input(argv[2]), harm(argv[3]), noise(argv[4]);
            checkOutput(harm, input, modelFile, exe);
            checkOutput(noise, input, modelFile, exe);
            ensure(_wcsicmp(std::filesystem::weakly_canonical(harm).c_str(),
                            std::filesystem::weakly_canonical(noise).c_str()) != 0,
                   "Choose two distinct output paths");
            ensure(!(std::filesystem::exists(harm) && std::filesystem::exists(noise) &&
                     std::filesystem::equivalent(harm, noise)),
                   "Output audio files must be distinct");
            auto x = readWav(input);
            Vec h;
            model.sep.separate(x.data(), int(x.size()), nullptr, &h);
            for (size_t i = 0; i < x.size(); ++i)
                x[i] -= h[i];
            // Float output preserves exact additivity even when separated peaks exceed full scale.
            auto save = [](const Path &p, const Vec &v) {
                std::ofstream s(p, std::ios::binary);
                ensure(s.good(), "Cannot create output waveform");
                int n = int(v.size()) * 4;
                s.write("RIFF", 4);
                put32(s, 36 + n);
                s.write("WAVEfmt ", 8);
                put32(s, 16);
                put16(s, 3);
                put16(s, 1);
                put32(s, SR);
                put32(s, SR * 4);
                put16(s, 4);
                put16(s, 32);
                s.write("data", 4);
                put32(s, n);
                s.write(reinterpret_cast<const char *>(v.data()), n);
                s.close();
                ensure(s.good(), "Cannot write audio");
            };
            save(harm, h);
            save(noise, x);
            return 0;
        }
        ensure(argc >= 10, "Too few resampler arguments");
        Path input(argv[1]), output(argv[2]);
        checkOutput(output, input, modelFile, exe);
        Request r;
        r.tone = midi(argv[3]);
        r.velocity = int(number(argv[4]));
        wstring flags = argv[5];
        r.loop = flags.find(L'e') != wstring::npos;
        r.comp = flagInt(flags, L'P', 86);
        r.offset = number(argv[6]);
        r.length = int(number(argv[7]));
        r.consonant = number(argv[8]);
        r.cutoff = number(argv[9]);
        if (argc >= 11)
            r.volume = int(number(argv[10]));
        if (argc >= 13) {
            const auto a = argv[12];
            r.tempo = number(a + (*a == L'!'));
        }
        std::vector<wstring> grid;
        if (argc >= 14) {
            const wstring pitch = argv[13];
            if (pitch.rfind(L"--tn-grid=", 0) == 0) {
                ensure(argc == 14, "Duplicate grid arguments");
                grid = readGrid(output, pitch.substr(10));
            } else {
                grid.assign(argv + 13, argv + argc);
            }
            r.pitches = decode(grid.front());
            ensure(r.pitches.size() <= 200000, "Pitch grid too long");
        }
        Controls ctl(flags);
        Denoise &dn = ctl.dn;
        constexpr wchar_t prefix[] = L"--tn-dn=";
        bool hasCurve = false;
        for (size_t k = 1; k < grid.size(); k++) {
            const wstring &arg = grid[k];
            if (arg.rfind(prefix, 0) == 0) {
                ensure(!hasCurve && arg.size() > std::size(prefix) - 1, "Empty or duplicate denoise curve");
                dn.offsets = decode(arg.substr(std::size(prefix) - 1));
                ensure(dn.offsets.size() == r.pitches.size(),
                       "Denoise curve and pitch must share the same grid");
                hasCurve = true;
            } else {
                bool known = false;
                for (int a = 0; a < 4; a++) {
                    const wstring name = Controls::codes[a];
                    if (arg.rfind(name, 0) != 0)
                        continue;
                    ensure(ctl.curves[a].empty() && arg.size() > name.size(),
                           "Duplicate or empty expression");
                    ctl.curves[a] = decode(arg.substr(name.size()));
                    known = true;
                    break;
                }
                ensure(known || arg.rfind(L"--tn-", 0) != 0, "Unknown TinyNPR curve type");
            }
        }
        ctl.prepare(r.pitches.size());
        auto x = readWav(input);
        auto y = model.render(x, r, ctl);

        writeWav(output, y, int(y.size()), 1.f);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "TinyNPR: " << e.what() << "\n";
        return 2;
    }
}
