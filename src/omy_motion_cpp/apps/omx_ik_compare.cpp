// OMX 역기구학 비교 - turtlebot3 해석적 IK 두 벌 (Python) vs 우리 수치 IK (C++, kPositionAxis)
//   기준 데이터: export_omx_reference.py 가 만든 reference.csv (+ 같은 폴더의 omx.urdf)
//   판정은 모두 URDF FK 하나로 - 해를 URDF FK 에 넣어 목표 위치 / 공구 축에 닿았는지 봄
//     FK 일치   해석적 fk 결과가 URDF FK 와 같은지 (기구학 모델 자체 검증)
//     도달      해가 위치 tol_pos, 축 tol_rot 안에 들어오면 성공. 해를 냈는데 못 닿으면 "틀린 해"
//     같은 해   mission 해와 수치 해가 같은 자세인지 (elbow 방향이 같은지)
//     시간      목표마다 20 번 불러 중앙값 (Python 쪽도 같은 방식)
//   표는 전체 / 앞쪽 (손끝이 joint1 축보다 앞, 실제로 집기·놓기 하는 영역) 두 번
//     해석적 IK 입력 (x, y, z, pitch) 는 손끝이 앞쪽이라고 가정 → 뒤로 넘어간 자세는 표현 못 함
//
//   ros2 run omy_motion_cpp omx_ik_compare [data_dir]
// 결과 - <data_dir>/results.csv (목표별), summary.csv (방법별 표)
#include "omy_motion_cpp/app_common.hpp"
#include "omy_motion_cpp/csv.hpp"
#include "omy_motion_cpp/kinematics.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <map>

using namespace omy_motion;

namespace
{

constexpr int kOmxDof = 4;
constexpr int kTimingRepeats = 20;   // export_omx_reference.py TIMING_REPEATS
constexpr double kJoint1X = 0.012;   // link1 → joint1 축 (URDF joint1 origin)
const char * kMethods[] = {"mission", "grasp", "cpp_single", "cpp_restarts"};

struct Outcome
{
  bool returned = false;   // 해를 냈는지
  bool reached = false;    // 그 해가 URDF FK 로 목표에 닿는지
  double pos_err = NAN;    // m
  double axis_err = NAN;   // rad
  double us = NAN;
  JointVector q;
};

JointVector readQ(const CsvTable & t, size_t r, const std::string & prefix)
{
  JointVector q(kOmxDof);
  for (int k = 0; k < kOmxDof; ++k) {
    q[k] = t.num(r, prefix + std::to_string(k));
  }
  return q;
}

template<typename Fn>
double medianUs(Fn && fn)
{
  std::vector<double> ts;
  for (int k = 0; k < kTimingRepeats; ++k) {
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    ts.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
  }
  return median(ts);
}

}  // namespace

int main(int argc, char ** argv)
{
  const std::string dir = argc > 1 ? argv[1] : resultsDir("omx_ik");
  const Kinematics kin(readFile(dir + "/omx.urdf"), "link1", "end_effector_link");
  const CsvTable ref = readCsv(dir + "/reference.csv");
  IkOptions opt;
  opt.task = IkTask::kPositionAxis;
  const JointVector zero = JointVector::Zero(kOmxDof);

  auto judge = [&](Outcome & o, const Eigen::Isometry3d & target) {
    const auto [pos, axis] = kin.poseError(o.q, target, opt);
    o.pos_err = pos;
    o.axis_err = axis;
    o.reached = pos < opt.tol_pos && axis < opt.tol_rot;
  };

  std::ofstream f(dir + "/results.csv");
  f << "i,g0,mission_fk_err_mm,grasp_fk_err_mm";
  for (const char * m : kMethods) {
    f << ',' << m << "_returned," << m << "_reached," << m << "_pos_err_mm," << m << "_us";
  }
  f << ",front,same_as_mission\n" << std::setprecision(10);

  std::map<std::string, std::vector<Outcome>> all;
  std::vector<bool> front;
  std::vector<double> yaw_deg;
  std::vector<double> fk_err_mm[2];
  int same = 0, both = 0;
  for (size_t r = 0; r < ref.rows.size(); ++r) {
    const JointVector g = readQ(ref, r, "g");
    const Eigen::Isometry3d target = kin.fk(g);
    // 팔 평면 (joint1 방향) 에서 손끝의 joint1 축 기준 거리. 음수 = 머리 위로 넘어가 뒤쪽
    const Eigen::Vector2d heading(std::cos(g[0]), std::sin(g[0]));
    front.push_back((target.translation().head<2>() - Eigen::Vector2d(kJoint1X, 0.0)).dot(heading) >= 0.0);
    yaw_deg.push_back(std::abs(g[0]) * 180.0 / M_PI);

    // 해석적 fk 가 URDF FK 와 같은 위치를 내는지
    const char * analytic[] = {"mission", "grasp"};
    for (int m = 0; m < 2; ++m) {
      const std::string a = analytic[m];
      const Eigen::Vector3d p(ref.num(r, a + "_fk_x"), ref.num(r, a + "_fk_y"), ref.num(r, a + "_fk_z"));
      fk_err_mm[m].push_back(1000.0 * (p - target.translation()).norm());
    }

    std::map<std::string, Outcome> row;
    for (const char * a : analytic) {
      Outcome o;
      o.returned = ref.num(r, std::string(a) + "_ok") > 0.5;
      o.us = ref.num(r, std::string(a) + "_us");
      if (o.returned) {
        o.q = readQ(ref, r, std::string(a) + "_q");
        judge(o, target);
      }
      row[a] = o;
    }
    {
      Outcome o;
      const IkResult res = kin.ik(target, zero, opt);
      o.returned = res.success;
      o.q = res.q;
      o.us = medianUs([&] { kin.ik(target, zero, opt); });
      judge(o, target);
      row["cpp_single"] = o;
    }
    {
      Outcome o;
      const auto q = kin.ikWithRestarts(target, zero, {}, 30, 0, opt);
      o.returned = q.has_value();
      o.us = medianUs([&] { kin.ikWithRestarts(target, zero, {}, 30, 0, opt); });
      if (q) {
        o.q = *q;
        judge(o, target);
      }
      row["cpp_restarts"] = o;
    }

    int same_row = -1;
    if (row["mission"].reached && row["cpp_restarts"].reached) {
      ++both;
      same_row = (row["mission"].q - row["cpp_restarts"].q).cwiseAbs().maxCoeff() < 1e-3;
      same += same_row;
    }
    f << r << ',' << g[0] << ',' << fk_err_mm[0].back() << ',' << fk_err_mm[1].back();
    for (const char * m : kMethods) {
      const Outcome & o = row[m];
      f << ',' << o.returned << ',' << o.reached << ',' << 1000.0 * o.pos_err << ',' << o.us;
      all[m].push_back(o);
    }
    f << ',' << front.back() << ',' << same_row << '\n';
  }

  std::ofstream sf(dir + "/summary.csv");
  sf << "subset,method,n,returned_pct,reached_pct,wrong_solutions,max_pos_err_mm,median_us,p90_us\n"
     << std::setprecision(6);
  std::printf("%zu targets (joint angles sampled inside URDF ∩ mission ∩ grasp limits)\n\n", ref.rows.size());
  std::printf("FK vs URDF        max position error: mission %.3g mm, grasp %.3g mm\n",
              *std::max_element(fk_err_mm[0].begin(), fk_err_mm[0].end()),
              *std::max_element(fk_err_mm[1].begin(), fk_err_mm[1].end()));
  for (const bool front_only : {false, true}) {
    const char * subset = front_only ? "front" : "all";
    const size_t n = front_only ? std::count(front.begin(), front.end(), true) : front.size();
    std::printf("\n[%s] %zu targets%s\n", subset, n, front_only ? " (tip in front of joint1 axis)" : "");
    std::printf("%-14s %9s %9s %7s %13s %10s %8s\n", "method", "returned", "reached", "wrong", "max err (mm)",
                "median us", "p90 us");
    for (const char * m : kMethods) {
      int returned = 0, reached = 0, wrong = 0;
      double max_err = 0.0;
      std::vector<double> us;
      for (size_t r = 0; r < front.size(); ++r) {
        if (front_only && !front[r]) {
          continue;
        }
        const Outcome & o = all[m][r];
        returned += o.returned;
        reached += o.reached;
        wrong += o.returned && !o.reached;
        if (o.returned) {
          max_err = std::max(max_err, 1000.0 * o.pos_err);
        }
        us.push_back(o.us);
      }
      const double ret_pct = 100.0 * returned / n, reach_pct = 100.0 * reached / n;
      sf << subset << ',' << m << ',' << n << ',' << ret_pct << ',' << reach_pct << ',' << wrong << ',' << max_err
         << ',' << median(us) << ',' << percentile(us, 90) << '\n';
      std::printf("%-14s %8.1f%% %8.1f%% %7d %13.3g %10.1f %8.1f\n", m, ret_pct, reach_pct, wrong, max_err,
                  median(us), percentile(us, 90));
    }
  }

  // grasp 해의 위치 오차는 yaw (= |q1|) 에 따라 커짐 → 구간별 최대
  std::printf("\ngrasp IK position error by |yaw| (front targets)\n");
  std::ofstream yf(dir + "/grasp_error_by_yaw.csv");
  yf << "max_yaw_deg,n,max_pos_err_mm,median_pos_err_mm\n";
  for (const double lim : {10.0, 30.0, 50.0, 70.0, 90.0, 180.0}) {
    std::vector<double> err;
    for (size_t r = 0; r < front.size(); ++r) {
      if (front[r] && yaw_deg[r] <= lim && all["grasp"][r].returned) {
        err.push_back(1000.0 * all["grasp"][r].pos_err);
      }
    }
    if (err.empty()) {
      continue;
    }
    const double mx = *std::max_element(err.begin(), err.end());
    yf << lim << ',' << err.size() << ',' << mx << ',' << median(err) << '\n';
    std::printf("  |yaw| <= %3.0f deg: n %4zu, max %5.1f mm, median %5.1f mm\n", lim, err.size(), mx, median(err));
  }
  std::printf("\nmission and cpp_restarts both reached %d targets; same joint solution on %d (%.1f%%)\n", both, same,
              both ? 100.0 * same / both : 0.0);
  std::printf("-> %s/results.csv, summary.csv, grasp_error_by_yaw.csv\n", dir.c_str());
  return 0;
}
