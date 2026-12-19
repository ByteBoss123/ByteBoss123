// detector_cli: run the streaming detectors over a 25 Hz CSV (t,ax,ay,gz).
//   detector_cli trip.csv [brake.on_thr=3.75] [swerve.lobe_thr=0.3] ...
//   detector_cli trip.csv --bench 200     (replays the trip 200x, reports ns/sample)
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "detector.hpp"

struct Sample { double t, ax, ay, gz; };

static std::vector<Sample> read_csv(const char* path) {
    std::ifstream f(path);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path); std::exit(1); }
    std::vector<Sample> v;
    std::string line;
    std::getline(f, line);  // header
    while (std::getline(f, line)) {
        Sample s{};
        if (std::sscanf(line.c_str(), "%lf,%lf,%lf,%lf", &s.t, &s.ax, &s.ay, &s.gz) == 4) v.push_back(s);
    }
    return v;
}

static void set_param(ded::BrakeParams& b, ded::SwerveParams& s, const std::string& kv) {
    const auto eq = kv.find('=');
    if (eq == std::string::npos) return;
    const std::string k = kv.substr(0, eq);
    const double v = std::atof(kv.c_str() + eq + 1);
    if (k == "brake.on_thr") b.on_thr = v;
    else if (k == "brake.off_ratio") b.off_ratio = v;
    else if (k == "brake.yaw_gate") b.yaw_gate = v;
    else if (k == "brake.min_dur") b.min_dur = v;
    else if (k == "brake.merge_gap") b.merge_gap = v;
    else if (k == "brake.turn_lockout") b.turn_lockout = v;
    else if (k == "brake.turn_yaw") b.turn_yaw = v;
    else if (k == "swerve.lobe_thr") s.lobe_thr = v;
    else if (k == "swerve.off_ratio") s.off_ratio = v;
    else if (k == "swerve.max_gap") s.max_gap = v;
    else if (k == "swerve.net_max") s.net_max = v;
    else if (k == "swerve.lobe_area_max") s.lobe_area_max = v;
    else if (k == "swerve.min_lobe_dur") s.min_lobe_dur = v;
    else if (k == "swerve.min_peak_ah") s.min_peak_ah = v;
    else { std::fprintf(stderr, "unknown param %s\n", k.c_str()); std::exit(2); }
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s trip.csv [k=v ...] [--bench N]\n", argv[0]); return 1; }
    ded::BrakeParams bp; ded::SwerveParams sp;
    int bench = 0;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--bench" && i + 1 < argc) bench = std::atoi(argv[++i]);
        else set_param(bp, sp, a);
    }
    const auto data = read_csv(argv[1]);

    if (bench > 0) {
        size_t n_events = 0;
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < bench; ++r) {
            ded::Pipeline p(bp, sp);
            ded::Event b{}, s{};
            for (const auto& x : data) n_events += __builtin_popcount(p.step(x.t, x.ax, x.ay, x.gz, &b, &s));
        }
        const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
        const double per = ns / (double(bench) * data.size());
        std::printf("samples=%zu reps=%d ns_per_sample=%.1f realtime_factor=%.0f events=%zu\n",
                    data.size(), bench, per, (1e9 / ded::kFs) / per, n_events);
        return 0;
    }

    ded::Pipeline p(bp, sp);
    ded::Event b{}, s{};
    std::printf("detector,start,end,emit_t,score\n");
    for (const auto& x : data) {
        const int m = p.step(x.t, x.ax, x.ay, x.gz, &b, &s);
        if (m & 1) std::printf("hard_brake,%.6f,%.6f,%.6f,%.9f\n", b.start, b.end, b.emit_t, b.score);
        if (m & 2) std::printf("hard_swerve,%.6f,%.6f,%.6f,%.9f\n", s.start, s.end, s.emit_t, s.score);
    }
    return 0;
}
