// turtlebot3 + OMX 실물 모델 (turtlebot3_manipulation URDF / SRDF) 에서 CollisionChecker 검증
//   arm_server.py 의 실기 자세 (look, stow) 와 SRDF home, 놓기 때 쓰는 통 (원통) 장애물
#include "omy_motion_cpp/collision_checker.hpp"
#include "omy_motion_cpp/csv.hpp"

#include <moveit/robot_model/robot_model.h>
#include <srdfdom/model.h>
#include <urdf/model.h>

#include <gtest/gtest.h>

#include <set>

using namespace omy_motion;

namespace
{

JointVector joints(std::initializer_list<double> v)
{
  JointVector q(static_cast<int>(v.size()));
  int i = 0;
  for (double x : v) {
    q[i++] = x;
  }
  return q;
}

// arm_server.py look_pose / stow_pose (실기 검증 자세)
const JointVector kLook = joints({0.0, -1.57, 1.37, 0.26});
const JointVector kStow = joints({0.0, -2.08, 1.52, 0.63});

class Tb3CollisionTest : public ::testing::Test
{
protected:
  static void SetUpTestSuite()
  {
    const std::string dir = TEST_DATA_DIR;
    auto urdf = std::make_shared<urdf::Model>();
    ASSERT_TRUE(urdf->initString(readFile(dir + "/turtlebot3_manipulation.urdf")));
    auto srdf = std::make_shared<srdf::Model>();
    ASSERT_TRUE(srdf->initString(*urdf, readFile(dir + "/turtlebot3_manipulation.srdf")));
    model_ = std::make_shared<moveit::core::RobotModel>(urdf, srdf);
  }
  static moveit::core::RobotModelConstPtr model_;
};
moveit::core::RobotModelConstPtr Tb3CollisionTest::model_;

}  // namespace

TEST_F(Tb3CollisionTest, GroupAndGripperFromModel)
{
  CollisionChecker c(model_, "arm", "gripper_", "gripper_");
  EXPECT_EQ(c.lower().size(), 4);
  EXPECT_EQ(c.scene()->getPlanningFrame(), "base_footprint");
  const auto links = c.gripperLinks();
  EXPECT_EQ(links.size(), 2u);
}

TEST_F(Tb3CollisionTest, VerifiedPoses)
{
  CollisionChecker c(model_, "arm", "gripper_", "gripper_");
  EXPECT_TRUE(c.isValid(kLook));
  EXPECT_TRUE(c.isValid(joints({0.0, -1.0, 0.7, 0.3})));   // SRDF home
  // 접은 자세는 URDF 관절 한계 밖 (joint2 >= -1.79, joint3 <= 1.38) → 기본 범위로는 무효
  EXPECT_FALSE(c.isValid(kStow));
  // 범위와 별개로 메쉬상 link5 가 link2 에 10.9 mm 겹침 (실물에서 닿는지 확인 필요)
  //   contacts 는 범위 밖 자세도 그 자세로 검사해야 함 (예전에는 직전 자세를 검사)
  const std::set<std::pair<std::string, std::string>> expected{{"link2", "link5"}};
  EXPECT_EQ(c.contacts(kStow), expected);
}

TEST_F(Tb3CollisionTest, BinCylinderBlocksArm)
{
  CollisionChecker c(model_, "arm", "gripper_", "gripper_");
  ASSERT_TRUE(c.isValid(kLook));
  // link5 (손목 몸체) 자리에 원통을 두면 막히고, 지우면 다시 비어 있음 (pose 가 planning frame 기준으로 들어가는지)
  //   end_effector_link 는 손가락 끝 앞 빈 공간 (충돌 형상 없음) 이라 거기 두면 안 막힘
  moveit::core::RobotState st(model_);
  st.setToDefaultValues();
  st.setJointGroupPositions("arm", std::vector<double>(kLook.data(), kLook.data() + 4));
  st.update();
  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  pose.translation() = st.getGlobalLinkTransform("link5").translation();
  c.addCylinder("obstacle", 0.02, 0.05, pose);
  EXPECT_FALSE(c.isValid(kLook));
  c.removeObject("obstacle");
  EXPECT_TRUE(c.isValid(kLook));
}
