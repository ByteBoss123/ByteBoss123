// ROS 2 node: subscribes to an IMU topic (earth-frame linear acceleration and
// yaw rate, as in the labeled dataset), runs the same streaming detectors as
// cpp/detector.hpp, and publishes each event as JSON on /driving_events.
#include <cstdio>
#include <memory>
#include <string>

#include "detector.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/imu.hpp"
#include "std_msgs/msg/string.hpp"

class DetectorNode : public rclcpp::Node {
  public:
    DetectorNode() : Node("driving_event_detector") {
        ded::BrakeParams bp; ded::SwerveParams sp;
        bp.on_thr = declare_parameter("brake_on_thr", 3.75);
        sp.lobe_thr = declare_parameter("swerve_lobe_thr", 0.30);
        out_path_ = declare_parameter("events_csv", std::string(""));
        pipe_ = std::make_unique<ded::Pipeline>(bp, sp);
        pub_ = create_publisher<std_msgs::msg::String>("driving_events", rclcpp::QoS(100).reliable());
        sub_ = create_subscription<sensor_msgs::msg::Imu>(
            "imu", rclcpp::QoS(rclcpp::KeepLast(100000)).reliable(),
            [this](sensor_msgs::msg::Imu::ConstSharedPtr m) { on_imu(*m); });
        if (!out_path_.empty()) {
            f_ = std::fopen(out_path_.c_str(), "w");
            std::fprintf(f_, "detector,start,end,emit_t,score\n");
        }
        RCLCPP_INFO(get_logger(), "detector up: brake_on_thr=%.2f swerve_lobe_thr=%.2f",
                    bp.on_thr, sp.lobe_thr);
    }
    ~DetectorNode() override { if (f_) std::fclose(f_); }

  private:
    void on_imu(const sensor_msgs::msg::Imu& m) {
        const double t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9;
        ded::Event b{}, s{};
        const int mask = pipe_->step(t, m.linear_acceleration.x, m.linear_acceleration.y,
                                     m.angular_velocity.z, &b, &s);
        if (mask & 1) emit("hard_brake", b);
        if (mask & 2) emit("hard_swerve", s);
        ++n_;
    }
    void emit(const char* kind, const ded::Event& e) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "{\"detector\":\"%s\",\"start\":%.6f,\"end\":%.6f,\"emit_t\":%.6f,\"score\":%.9f}",
                      kind, e.start, e.end, e.emit_t, e.score);
        std_msgs::msg::String msg; msg.data = buf;
        pub_->publish(msg);
        RCLCPP_INFO(get_logger(), "%s", buf);
        if (f_) { std::fprintf(f_, "%s,%.6f,%.6f,%.6f,%.9f\n", kind, e.start, e.end, e.emit_t, e.score); std::fflush(f_); }
    }
    std::unique_ptr<ded::Pipeline> pipe_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pub_;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr sub_;
    std::string out_path_;
    FILE* f_ = nullptr;
    long n_ = 0;
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<DetectorNode>());
    rclcpp::shutdown();
    return 0;
}
