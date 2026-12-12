// turtlebot3 놓기 동작 비교 - arm_server.py 지금 방식 (관절 직선 보간, 충돌 검사 없음) vs 우리 RRT-Connect
//   장면: export_tb3_drop_scenarios.py 의 scenarios.csv (+ 같은 폴더 URDF / SRDF)
//   arm_server do_drop 순서 그대로 4 구간
//     stow → above (캔 쥠) → drop (캔 쥠) → [그리퍼 열기, 캔 놓음] → above → stow
//   장애물: 쓰레기통 원통 (arm_server bin_object 와 같은 크기), 쥔 캔 (콜라 355 ml) 은 link5 에 붙임
//   판정: 경로를 관절 0.01 rad 간격으로 촘촘하게 해서 패딩 없는 장면으로 점마다 충돌 판정
//     direct  지금 방식. 두 자세 사이 관절 직선
//     rrt     통 / 캔을 padding 만큼 키운 장면에서 계획 → 패딩 없는 장면으로 검증
//   모델 그대로 (strict) 는 실물과 안 맞는 곳이 둘 → 옵션으로 각각 풀어서 비교
//     --hardware-bounds  관절 범위에 mission omx_ik LIMITS 포함 (실물은 URDF 보다 넓게 씀: joint3 -1.5 vs -0.94)
//     --allow-stow-contacts  접은 자세에서 이미 닿아 있는 두 쌍만 허용
//                            link2-link5 (메쉬상 10.9 mm 겹침), 쥔 캔-base_scan (URDF 는 LDS-01, 실물은 LDS-03)
//
//   ros2 run omy_motion_cpp tb3_drop_compare [data_dir] [--hardware-bounds] [--allow-stow-contacts]
// 결과 - <data_dir>/segments_<mode>.csv (장면 x 구간), summary_<mode>.csv  (mode = strict / hw / hw_stow)
#include "omy_motion_cpp/app_common.hpp"
#include "omy_motion_cpp/collision_checker.hpp"
#include "omy_motion_cpp/csv.hpp"
#include "omy_motion_cpp/kinematics.hpp"
#include "omy_motion_cpp/rrt_connect.hpp"

#include <moveit/robot_model/robot_model.h>
#include <srdfdom/model.h>
#include <urdf/model.h>

#include <cstdio>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>

using namespace omy_motion;

namespace
{

constexpr int kOmxDof = 4;
// arm_server.py 기본값
const JointVector kStow = (JointVector(kOmxDof) << 0.0, -2.08, 1.52, 0.63).finished();
const JointVector kLook = (JointVector(kOmxDof) << 0.0, -1.57, 1.37, 0.26).finished();
constexpr double kBinRadius = 0.095, kBinHeight = 0.20;
constexpr double kGripperHolding = 0.005;   // 캔을 쥐었을 때 gripper_left_joint (arm_server 주석: 실측 +0.0051)
constexpr double kGripperOpen = 0.010;
// 콜라 355 ml 캔
constexpr double kCanRadius = 0.033, kCanHeight = 0.122;
constexpr double kPadding = 0.01;           // 계획용 장애물 여유 (m)
constexpr double kCheckStep = 0.01;         // 검증 간격 (rad)
const std::vector<std::string> kTouchLinks{"link5", "gripper_left_link", "gripper_right_link"};

struct SegmentResult
{
  size_t direct_collisions = 0;
  std::string direct_contact;
  bool rrt_success = false;
  size_t rrt_collisions = 0;
  double rrt_ms = 0.0, direct_len = 0.0, rrt_len = 0.0;
};

std::string firstContact(const CollisionChecker & c, const std::vector<JointVector> & pts)
{
  for (const auto & q : pts) {
    if (!c.isValid(q)) {
      const auto con = c.contacts(q);
      if (con.empty()) {
        return "joint bounds";
      }
      return con.begin()->first + "|" + con.begin()->second;
    }
  }
  return "";
}

// 원통을 세워 둔 쓰레기통 + (있으면) 쥔 캔
void setupScene(CollisionChecker & c, double bx, double by, double pad, const Eigen::Isometry3d * can_pose,
                const JointVector & q_hold, bool allow_stow_contacts)
{
  Eigen::Isometry3d bin = Eigen::Isometry3d::Identity();
  bin.translation() = Eigen::Vector3d(bx, by, kBinHeight / 2);
  c.addCylinder("bin", kBinRadius, kBinHeight, bin, pad);
  c.allowCollision("link2", {"link5"}, allow_stow_contacts);
  if (can_pose) {
    c.addCylinder("can", kCanRadius, kCanHeight, *can_pose, pad);
    c.attach("can", "link5", kTouchLinks, q_hold);
    c.allowCollision("can", {"base_scan"}, allow_stow_contacts);
    c.setGripper(kGripperHolding);
  } else {
    c.setGripper(kGripperOpen);
  }
}

void clearScene(CollisionChecker & c, const JointVector & q)
{
  if (c.scene()->getCurrentState().hasAttachedBody("can")) {
    c.detach("can", q);
  }
  c.removeObject("can");
  c.removeObject("bin");
}

}  // namespace

int main(int argc, char ** argv)
{
  std::string dir = resultsDir("tb3_drop");
  bool hardware_bounds = false, allow_stow_contacts = false;
  for (int k = 1; k < argc; ++k) {
    const std::string a = argv[k];
    if (a == "--hardware-bounds") {
      hardware_bounds = true;
    } else if (a == "--allow-stow-contacts") {
      allow_stow_contacts = true;
    } else {
      dir = a;
    }
  }
  const std::string mode = !hardware_bounds ? (allow_stow_contacts ? "stow" : "strict") :
    (allow_stow_contacts ? "hw_stow" : "hw");
  auto urdf = std::make_shared<urdf::Model>();
  if (!urdf->initString(readFile(dir + "/turtlebot3_manipulation.urdf"))) {
    std::fprintf(stderr, "failed to parse URDF\n");
    return 1;
  }
  auto srdf = std::make_shared<srdf::Model>();
  srdf->initString(*urdf, readFile(dir + "/turtlebot3_manipulation.srdf"));
  const auto model = std::make_shared<moveit::core::RobotModel>(urdf, srdf);
  // base_footprint 기준 손끝 (쥔 캔 위치)
  const Kinematics kin(readFile(dir + "/turtlebot3_manipulation.urdf"), "base_footprint", "end_effector_link");

  CollisionChecker exact(model, "arm", "gripper_", "gripper_");
  CollisionChecker plan(model, "arm", "gripper_", "gripper_");
  // 접은 자세가 URDF 한계 밖 → 계획 범위를 그 자세까지 (+0.02 rad) 넓힘. 실물은 이미 그 자세를 씀
  JointVector lo = exact.lower(), hi = exact.upper();
  if (hardware_bounds) {
    // aruco/turtlebot3_mission/omx_ik.py LIMITS
    lo = lo.cwiseMin((JointVector(kOmxDof) << -0.9 * M_PI, -1.5, -1.5, -1.7).finished());
    hi = hi.cwiseMax((JointVector(kOmxDof) << 0.9 * M_PI, 1.5, 1.4, 1.97).finished());
  }
  for (const JointVector & q : {kStow, kLook}) {
    lo = lo.cwiseMin((q.array() - 0.02).matrix());
    hi = hi.cwiseMax((q.array() + 0.02).matrix());
  }
  exact.setBounds(lo, hi);
  plan.setBounds(lo, hi);

  const CsvTable sc = readCsv(dir + "/scenarios.csv");
  std::printf("mode %s (hardware bounds %d, allow stow contacts %d)\n", mode.c_str(), hardware_bounds,
              allow_stow_contacts);
  std::ofstream f(dir + "/segments_" + mode + ".csv");
  f << "i,set,segment,holding,direct_collisions,direct_contact,rrt_success,rrt_collisions,rrt_ms,direct_len,rrt_len\n"
    << std::setprecision(8);
  const char * kSegNames[] = {"stow_to_above", "above_to_drop", "drop_to_above", "above_to_stow"};

  // set → [구간] 집계
  struct Agg { int n = 0, direct_bad = 0, rrt_ok = 0, rrt_bad = 0; std::vector<double> ms; std::map<std::string, int> contacts; };
  std::map<std::string, std::map<std::string, Agg>> agg;
  std::map<std::string, int> scenes, scenes_direct_bad, scenes_rrt_ok;

  for (size_t r = 0; r < sc.rows.size(); ++r) {
    if (sc.num(r, "ok") < 0.5) {
      continue;
    }
    const std::string set = sc.str(r, "set");
    const double bx = sc.num(r, "bx"), by = sc.num(r, "by");
    JointVector qa(kOmxDof), qd(kOmxDof);
    for (int k = 0; k < kOmxDof; ++k) {
      qa[k] = sc.num(r, "q_above" + std::to_string(k));
      qd[k] = sc.num(r, "q_drop" + std::to_string(k));
    }
    // 캔은 접은 자세에서 손끝에 쥔 채로 시작 (원통 축 = 손끝 z, 손가락이 y 로 집음)
    const Eigen::Isometry3d can_pose = kin.fk(kStow);
    const std::vector<std::pair<JointVector, JointVector>> segs{{kStow, qa}, {qa, qd}, {qd, qa}, {qa, kStow}};

    ++scenes[set];
    bool scene_direct_bad = false, scene_rrt_ok = true;
    for (int s = 0; s < 4; ++s) {
      const bool holding = s < 2;
      const auto & [a, b] = segs[s];
      // 캔은 쥔 시점 자세 (stow) 에서 붙임. 놓은 뒤 구간은 캔 없이
      setupScene(exact, bx, by, 0.0, holding ? &can_pose : nullptr, kStow, allow_stow_contacts);
      setupScene(plan, bx, by, kPadding, holding ? &can_pose : nullptr, kStow, allow_stow_contacts);

      SegmentResult res;
      const std::vector<JointVector> direct = densify({a, b}, kCheckStep);
      res.direct_collisions = countCollisions(exact, direct);
      res.direct_contact = firstContact(exact, direct);
      res.direct_len = CollisionChecker::distance(a, b);

      RrtOptions opt;
      opt.seed = static_cast<unsigned>(r * 4 + s);
      RrtConnect rrt(plan, opt);
      const RrtResult rr = rrt.plan(a, b);
      res.rrt_success = rr.success;
      res.rrt_ms = rr.plan_ms + rr.simplify_ms;
      if (rr.success) {
        res.rrt_collisions = countCollisions(exact, densify(rr.path, kCheckStep));
        res.rrt_len = pathLength(rr.path);
      }
      clearScene(exact, kStow);
      clearScene(plan, kStow);

      f << r << ',' << set << ',' << kSegNames[s] << ',' << holding << ',' << res.direct_collisions << ','
        << res.direct_contact << ',' << res.rrt_success << ',' << res.rrt_collisions << ',' << res.rrt_ms << ','
        << res.direct_len << ',' << res.rrt_len << '\n';

      Agg & g = agg[set][kSegNames[s]];
      ++g.n;
      if (res.direct_collisions > 0) {
        ++g.direct_bad;
        ++g.contacts[res.direct_contact];
        scene_direct_bad = true;
      }
      const bool rrt_clean = res.rrt_success && res.rrt_collisions == 0;
      g.rrt_ok += rrt_clean;
      g.rrt_bad += res.rrt_success && res.rrt_collisions > 0;
      g.ms.push_back(res.rrt_ms);
      scene_rrt_ok = scene_rrt_ok && rrt_clean;
    }
    scenes_direct_bad[set] += scene_direct_bad;
    scenes_rrt_ok[set] += scene_rrt_ok;
  }

  std::ofstream sf(dir + "/summary_" + mode + ".csv");
  sf << "set,segment,n,direct_collision_pct,rrt_clean_pct,rrt_unsafe,median_rrt_ms,p90_rrt_ms\n" << std::setprecision(6);
  for (const auto & [set, segs] : agg) {
    std::printf("\n[%s] %d solvable scenes: direct collides in %d (%.1f%%), RRT clean in all 4 segments %d (%.1f%%)\n",
                set.c_str(), scenes[set], scenes_direct_bad[set], 100.0 * scenes_direct_bad[set] / scenes[set],
                scenes_rrt_ok[set], 100.0 * scenes_rrt_ok[set] / scenes[set]);
    std::printf("%-15s %5s %15s %12s %11s %10s %9s\n", "segment", "n", "direct collide", "rrt clean", "rrt unsafe",
                "median ms", "p90 ms");
    for (const char * name : kSegNames) {
      const Agg & g = segs.at(name);
      sf << set << ',' << name << ',' << g.n << ',' << 100.0 * g.direct_bad / g.n << ',' << 100.0 * g.rrt_ok / g.n
         << ',' << g.rrt_bad << ',' << median(g.ms) << ',' << percentile(g.ms, 90) << '\n';
      std::printf("%-15s %5d %14.1f%% %11.1f%% %11d %10.1f %9.1f\n", name, g.n, 100.0 * g.direct_bad / g.n,
                  100.0 * g.rrt_ok / g.n, g.rrt_bad, median(g.ms), percentile(g.ms, 90));
      for (const auto & [c, k] : g.contacts) {
        std::printf("    direct contact %-40s %d\n", c.c_str(), k);
      }
    }
  }
  std::printf("\n-> %s/segments_%s.csv, summary_%s.csv\n", dir.c_str(), mode.c_str(), mode.c_str());
  return 0;
}
