// OMX (OpenMANIPULATOR-X, 4축) 에서 같은 Kinematics 검증
//   FK       q = 0 에서 손끝 위치 = URDF 관절 원점 합 (손으로 계산한 값)
//   야코비안 FK 수치 미분과 비교
//   IK       kPose (6D) 는 4축으로 못 맞춤 → kPositionAxis 로 위치 + 접근 방향을 맞춤
//            해가 기하 조건 (q1 = 목표 방위각, q2 + q3 + q4 = pitch) 을 만족하는지 확인
#include "omy_motion_cpp/csv.hpp"
#include "omy_motion_cpp/kinematics.hpp"

#include <gtest/gtest.h>

#include <array>
#include <random>

using namespace omy_motion;

namespace
{

// joint1 축이 link1 원점에서 x 로 12 mm 떨어져 있음 (URDF joint1 origin)
constexpr double kJoint1X = 0.012;

IkOptions axisTask()
{
  IkOptions opt;
  opt.task = IkTask::kPositionAxis;
  opt.tool_axis = Eigen::Vector3d::UnitX();
  return opt;
}

class OmxTest : public ::testing::Test
{
protected:
  static void SetUpTestSuite()
  {
    kin_ = std::make_unique<Kinematics>(readFile(std::string(TEST_DATA_DIR) + "/omx.urdf"), "link1",
                                        "end_effector_link");
  }
  // 관절 범위 안에서 균일하게 뽑은 자세 (고정 시드)
  static std::vector<JointVector> randomPoses(int n, unsigned seed)
  {
    std::mt19937_64 rng(seed);
    std::vector<JointVector> out;
    for (int k = 0; k < n; ++k) {
      JointVector q(kin_->dof());
      for (int i = 0; i < kin_->dof(); ++i) {
        q[i] = std::uniform_real_distribution<double>(kin_->lower()[i], kin_->upper()[i])(rng);
      }
      out.push_back(q);
    }
    return out;
  }
  static std::unique_ptr<Kinematics> kin_;
};
std::unique_ptr<Kinematics> OmxTest::kin_;

}  // namespace

TEST_F(OmxTest, ChainHasFourJoints)
{
  const std::vector<std::string> expected{"joint1", "joint2", "joint3", "joint4"};
  EXPECT_EQ(kin_->jointNames(), expected);
  EXPECT_EQ(kin_->dof(), 4);
  EXPECT_NEAR(kin_->upper()[3], 1.97, 1e-12);
}

TEST_F(OmxTest, FkAtZeroMatchesUrdfOffsets)
{
  const Eigen::Isometry3d t = kin_->fk(JointVector::Zero(4));
  // x: 0.012 + 0.024 + 0.124 + 0.126, z: 0.017 + 0.0595 + 0.128
  EXPECT_NEAR(t.translation().x(), 0.286, 1e-12);
  EXPECT_NEAR(t.translation().y(), 0.0, 1e-12);
  EXPECT_NEAR(t.translation().z(), 0.2045, 1e-12);
  EXPECT_TRUE(t.linear().isIdentity(1e-12));
}

TEST_F(OmxTest, JacobianMatchesFiniteDifference)
{
  const double h = 1e-7;
  for (const JointVector & q : randomPoses(50, 1)) {
    const Jacobian jac = kin_->jacobian(q);
    ASSERT_EQ(jac.cols(), 4);
    const Eigen::Isometry3d t0 = kin_->fk(q);
    for (int k = 0; k < 4; ++k) {
      JointVector qh = q;
      qh[k] += h;
      const Eigen::Isometry3d t1 = kin_->fk(qh);
      EXPECT_LT((jac.block<3, 1>(0, k) - (t1.translation() - t0.translation()) / h).norm(), 1e-5);
      EXPECT_LT((jac.block<3, 1>(3, k) - rotationError(t1.linear(), t0.linear()) / h).norm(), 1e-5);
    }
  }
}

TEST_F(OmxTest, AxisTaskRoundTrip)
{
  // FK 로 만든 (도달 가능한) 목표를 0 자세에서 시작해 풂
  const IkOptions opt = axisTask();
  const std::vector<JointVector> poses = randomPoses(500, 2);
  int single = 0, restart = 0;
  for (const JointVector & q : poses) {
    const Eigen::Isometry3d target = kin_->fk(q);
    const IkResult r = kin_->ik(target, JointVector::Zero(4), opt);
    if (r.success) {
      ++single;
      const auto [pos, rot] = kin_->poseError(r.q, target, opt);
      EXPECT_LT(pos, opt.tol_pos);
      EXPECT_LT(rot, opt.tol_rot);
    }
    const auto rq = kin_->ikWithRestarts(target, JointVector::Zero(4), {}, 30, 0, opt);
    if (rq) {
      ++restart;
      const auto [pos, rot] = kin_->poseError(*rq, target, opt);
      EXPECT_LT(pos, opt.tol_pos);
      EXPECT_LT(rot, opt.tol_rot);
    }
  }
  // 측정값: 단일 시작 427/500 (85.4 %), 재시작 500/500
  EXPECT_GE(single, 400);
  EXPECT_EQ(restart, 500);
}

TEST_F(OmxTest, FullPoseTaskCannotMatchArbitraryOrientation)
{
  // 방위각과 다른 yaw 로 돌린 자세는 4축으로 못 맞춤 → kPose 는 실패해야 정상 (거짓 성공 없음)
  const Eigen::Isometry3d target = approachPose(0.20, 0.0, 0.10, 0.5, 0.3);
  EXPECT_FALSE(kin_->ik(target, JointVector::Zero(4)).success);
}

TEST_F(OmxTest, ApproachPoseSolutionMatchesGeometry)
{
  // 집기 / 내려놓기 비슷한 관절각에서 손끝 위치와 pitch (= q2 + q3 + q4) 만 꺼내 목표를 다시 만듦
  //   (임의로 고른 점은 도달 못 할 수 있어서 관절각에서 출발). yaw 는 위치만으로 계산
  const std::vector<std::array<double, 4>> joints{
    {0.0, 0.5, 0.2, 0.8}, {0.4, 0.3, -0.2, 0.3}, {-0.5, 0.9, 0.1, 0.5}, {0.2, -0.3, 0.2, -0.1}, {0.0, 0.2, 0.3, 1.0},
  };
  const IkOptions opt = axisTask();
  for (const auto & j : joints) {
    const Eigen::Vector3d p = kin_->fk(Eigen::Vector4d(j[0], j[1], j[2], j[3])).translation();
    const double pitch = j[1] + j[2] + j[3];
    const double yaw = std::atan2(p.y(), p.x() - kJoint1X);
    const auto q = kin_->ikWithRestarts(approachPose(p.x(), p.y(), p.z(), yaw, pitch), JointVector::Zero(4), {}, 30,
                                        0, opt);
    ASSERT_TRUE(q.has_value()) << p.transpose() << " pitch " << pitch;
    EXPECT_NEAR((*q)[0], yaw, 1e-3);
    EXPECT_NEAR((*q)[1] + (*q)[2] + (*q)[3], pitch, 2e-3);
  }
}

// turtlebot3 mission 의 해석적 IK (aruco/turtlebot3_mission/omx_ik.py) 와 교차 검증
//   test/data/omx_reference.csv = export_omx_reference.py 결과 앞 200 행
TEST_F(OmxTest, MatchesMissionAnalyticIk)
{
  const CsvTable ref = readCsv(std::string(TEST_DATA_DIR) + "/omx_reference.csv");
  const IkOptions opt = axisTask();
  auto q = [&](size_t r, const std::string & prefix) {
    JointVector v(4);
    for (int k = 0; k < 4; ++k) {
      v[k] = ref.num(r, prefix + std::to_string(k));
    }
    return v;
  };
  int front = 0;
  for (size_t r = 0; r < ref.rows.size(); ++r) {
    const Eigen::Isometry3d target = kin_->fk(q(r, "g"));
    // 서로 다르게 유도한 두 FK (URDF 체인 / 평면 2링크 식) 가 같은 위치
    const Eigen::Vector3d p(ref.num(r, "mission_fk_x"), ref.num(r, "mission_fk_y"), ref.num(r, "mission_fk_z"));
    EXPECT_LT((p - target.translation()).norm(), 1e-12) << "row " << r;
    // 손끝이 joint1 축 앞쪽인 목표: 해석적 해는 URDF FK 로도 닿고, 수치 IK 도 풂
    const Eigen::Vector2d heading(std::cos(ref.num(r, "g0")), std::sin(ref.num(r, "g0")));
    if ((target.translation().head<2>() - Eigen::Vector2d(kJoint1X, 0.0)).dot(heading) < 0.0) {
      continue;
    }
    ++front;
    ASSERT_GT(ref.num(r, "mission_ok"), 0.5) << "row " << r;
    const auto [pos, rot] = kin_->poseError(q(r, "mission_q"), target, opt);
    EXPECT_LT(pos, 1e-9) << "row " << r;
    EXPECT_LT(rot, 1e-9) << "row " << r;
    EXPECT_TRUE(kin_->ikWithRestarts(target, JointVector::Zero(4), {}, 30, 0, opt).has_value()) << "row " << r;
  }
  EXPECT_GT(front, 100);
}
