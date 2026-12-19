// Streaming hard-brake / hard-swerve detectors for onboard use.
// Port of src/ded/rules.py + the causal filter in src/ded/signals.py.
// O(1) state, no heap allocation per sample, no dependencies beyond <cmath>.
#pragma once
#include <cmath>
#include <optional>

namespace ded {

constexpr double kFs = 25.0;
constexpr double kDt = 1.0 / kFs;

struct Event {
    double start, end, emit_t, score;
};

// 2nd-order Butterworth low-pass, bilinear transform with prewarping,
// direct form I, initialised to steady state on the first sample.
class Biquad {
  public:
    explicit Biquad(double fc, double fs = kFs) {
        const double pi = 3.14159265358979323846;
        const double k = std::tan(pi * fc / fs);
        const double q = 1.0 / std::sqrt(2.0);
        const double norm = 1.0 / (1.0 + k / q + k * k);
        b0_ = k * k * norm;
        b1_ = 2.0 * b0_;
        b2_ = b0_;
        a1_ = 2.0 * (k * k - 1.0) * norm;
        a2_ = (1.0 - k / q + k * k) * norm;
    }
    double step(double x) {
        if (!init_) { x1_ = x2_ = y1_ = y2_ = x; init_ = true; }
        const double y = b0_ * x + b1_ * x1_ + b2_ * x2_ - a1_ * y1_ - a2_ * y2_;
        x2_ = x1_; x1_ = x;
        y2_ = y1_; y1_ = y;
        return y;
    }
  private:
    double b0_, b1_, b2_, a1_, a2_;
    double x1_ = 0, x2_ = 0, y1_ = 0, y2_ = 0;
    bool init_ = false;
};

struct BrakeParams {
    double on_thr = 3.0, off_ratio = 0.5, yaw_gate = 0.15, min_dur = 0.3;
    double merge_gap = 1.5, turn_lockout = 1.5, turn_yaw = 0.3;
};

struct SwerveParams {
    double lobe_thr = 0.25, off_ratio = 0.5, max_gap = 2.0, net_max = 0.35;
    double lobe_area_max = 0.9, min_lobe_dur = 0.2, min_peak_ah = 2.5;
};

class BrakeDetector {
  public:
    explicit BrakeDetector(const BrakeParams& p) : p_(p) {}
    std::optional<Event> step(double t, double ah, double gz) {
        std::optional<Event> out;
        if (std::fabs(gz) > p_.turn_yaw) last_turn_t_ = t;
        if (active_) {
            peak_ = std::fmax(peak_, ah);
            max_yaw_ = std::fmax(max_yaw_, std::fabs(gz));
            if (ah < p_.on_thr * p_.off_ratio) { active_ = false; pending_ = true; end_ = t; }
            return out;
        }
        if (pending_) {
            if (ah > p_.on_thr && t - end_ <= p_.merge_gap) {
                active_ = true; pending_ = false;
                peak_ = std::fmax(peak_, ah);
                max_yaw_ = std::fmax(max_yaw_, std::fabs(gz));
                return out;
            }
            if (t - end_ <= p_.merge_gap) max_yaw_ = std::fmax(max_yaw_, std::fabs(gz));
            if (t - end_ > p_.merge_gap) {
                pending_ = false;
                if (end_ - start_ >= p_.min_dur && max_yaw_ < p_.yaw_gate)
                    out = Event{start_, end_, t, peak_};
            }
        }
        if (!active_ && !pending_ && ah > p_.on_thr && t - last_turn_t_ > p_.turn_lockout) {
            active_ = true; start_ = t; peak_ = ah; max_yaw_ = std::fabs(gz);
        }
        return out;
    }
  private:
    BrakeParams p_;
    bool active_ = false, pending_ = false;
    double start_ = 0, end_ = 0, peak_ = 0, max_yaw_ = 0, last_turn_t_ = -1e9;
};

class SwerveDetector {
  public:
    explicit SwerveDetector(const SwerveParams& p) : p_(p) {}
    std::optional<Event> step(double t, double gz, double ah) {
        std::optional<Event> out;
        if (in_lobe_) {
            const bool same_sign = (gz > 0) == (sign_ > 0);
            if (std::fabs(gz) < p_.lobe_thr * p_.off_ratio || !same_sign) {
                out = close_lobe(t);
            } else {
                l_peak_ = std::fmax(l_peak_, std::fabs(gz));
                l_area_ += gz * kDt;
                l_ah_ = std::fmax(l_ah_, ah);
                return out;
            }
        }
        if (!in_lobe_ && std::fabs(gz) > p_.lobe_thr) {
            in_lobe_ = true;
            sign_ = gz > 0 ? 1 : -1;
            l_start_ = t; l_peak_ = std::fabs(gz); l_area_ = gz * kDt; l_ah_ = ah;
        }
        if (has_prev_ && !in_lobe_ && t - prev_.end > p_.max_gap) has_prev_ = false;
        return out;
    }
  private:
    struct Lobe { int sign; double start, end, peak, area, peak_ah; };
    std::optional<Event> close_lobe(double t) {
        in_lobe_ = false;
        const Lobe lobe{sign_, l_start_, t, l_peak_, l_area_, l_ah_};
        if (t - l_start_ < p_.min_lobe_dur) return std::nullopt;
        if (std::fabs(l_area_) > p_.lobe_area_max) { has_prev_ = false; return std::nullopt; }
        const bool had_prev = has_prev_;
        const Lobe prev = prev_;
        prev_ = lobe; has_prev_ = true;
        if (!had_prev) return std::nullopt;
        if (prev.sign != lobe.sign && lobe.start - prev.end <= p_.max_gap &&
            std::fabs(prev.area + lobe.area) <= p_.net_max &&
            std::fmax(prev.peak_ah, lobe.peak_ah) >= p_.min_peak_ah) {
            has_prev_ = false;
            return Event{prev.start, t, t, std::fmin(prev.peak, lobe.peak)};
        }
        return std::nullopt;
    }
    SwerveParams p_;
    bool in_lobe_ = false, has_prev_ = false;
    int sign_ = 0;
    double l_start_ = 0, l_peak_ = 0, l_area_ = 0, l_ah_ = 0;
    Lobe prev_{0, 0, 0, 0, 0, 0};
};

// One object per vehicle stream: filters the raw earth-frame horizontal
// acceleration and yaw rate, then feeds both detectors.
class Pipeline {
  public:
    Pipeline(const BrakeParams& bp, const SwerveParams& sp, double fc = 1.0)
        : fax_(fc), fay_(fc), fgz_(fc), brake_(bp), swerve_(sp) {}
    // returns bitmask: 1 = brake event in *b, 2 = swerve event in *s
    int step(double t, double ax, double ay, double gz, Event* b, Event* s) {
        const double axf = fax_.step(ax), ayf = fay_.step(ay), gzf = fgz_.step(gz);
        const double ah = std::hypot(axf, ayf);
        int mask = 0;
        if (auto e = brake_.step(t, ah, gzf)) { *b = *e; mask |= 1; }
        if (auto e = swerve_.step(t, gzf, ah)) { *s = *e; mask |= 2; }
        return mask;
    }
  private:
    Biquad fax_, fay_, fgz_;
    BrakeDetector brake_;
    SwerveDetector swerve_;
};

}  // namespace ded
