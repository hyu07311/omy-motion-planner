// 직렬 체인의 FK / 기하 야코비안 / DLS 역기구학 (관절 수는 URDF 에서 정해짐)
//   omy_bringup/scripts/omy_ik_demo.py 의 Kinematics, ik_with_restarts 를 Eigen 으로 1:1 이식 (OMY-F3M 6축)
//   기구학 정보는 URDF 문자열에서 직접 읽음 (치수 하드코딩 없음)
//   4축 OMX 처럼 6D 자세를 다 맞출 수 없는 팔은 IkTask::kPositionAxis (위치 + 공구 축 방향) 로 풂
#pragma once

#include <Eigen/Geometry>

#include <optional>
#include <string>
#include <vector>

namespace omy_motion
{

// 관절 수는 실행 중에 정해지지만 저장은 스택에 (최대 kMaxDof) → IK 반복마다 힙 할당 없음
constexpr int kMaxDof = 8;
using JointVector = Eigen::Matrix<double, Eigen::Dynamic, 1, Eigen::ColMajor, kMaxDof, 1>;
using Jacobian = Eigen::Matrix<double, 6, Eigen::Dynamic, Eigen::ColMajor, 6, kMaxDof>;

enum class IkTask
{
  kPose,          // 위치 + 자세 (6D) - OMY 같은 6축
  kPositionAxis,  // 위치 + 공구 축 하나의 방향 (5D) - 축 둘레 회전은 자유. OMX 같은 4축
};

// 6주차 ik() 기본값 그대로
struct IkOptions
{
  double damping = 0.05;
  int max_iter = 500;
  double tol_pos = 1e-4;   // m
  double tol_rot = 1e-3;   // rad
  double max_step = 0.2;   // rad (|dq| 상한)
  IkTask task = IkTask::kPose;
  Eigen::Vector3d tool_axis = Eigen::Vector3d::UnitX();  // kPositionAxis 에서 맞출 축 (tip 좌표계)
};

struct IkResult
{
  bool success = false;
  JointVector q;
  int iterations = 0;
  double pos_err = 0.0;    // m
  double rot_err = 0.0;    // rad
};

// r_current 를 r_target 으로 돌리는 회전의 축각 벡터 (axis * angle)
Eigen::Vector3d rotationError(const Eigen::Matrix3d & r_target, const Eigen::Matrix3d & r_current);

// 현재 축 방향 a_current 를 a_target 으로 돌리는 최소 회전의 축각 벡터 (두 축에 수직)
Eigen::Vector3d axisError(const Eigen::Vector3d & a_target, const Eigen::Vector3d & a_current);

// 각도를 -pi ~ pi 로 (Python 의 (q + pi) % 2pi - pi 와 같은 floor 나머지)
JointVector wrap(const JointVector & q);

class Kinematics
{
public:
  // base → tip 체인. 회전관절이 없거나 kMaxDof 보다 많으면 예외
  Kinematics(const std::string & urdf_xml, const std::string & base = "link0",
             const std::string & tip = "end_effector_link");

  int dof() const { return static_cast<int>(joint_names_.size()); }

  const std::vector<std::string> & jointNames() const { return joint_names_; }
  const JointVector & lower() const { return lower_; }
  const JointVector & upper() const { return upper_; }

  Eigen::Isometry3d fk(const JointVector & q) const;
  // FK 한 번으로 끝점 변환과 야코비안 6x6 (열 i = [z_i x (p_e - p_i); z_i])
  Eigen::Isometry3d fkJacobian(const JointVector & q, Jacobian & jac) const;
  Jacobian jacobian(const JointVector & q) const;

  JointVector clip(const JointVector & q) const { return q.cwiseMax(lower_).cwiseMin(upper_); }

  // 위치 오차 (m), 자세 오차 (rad). kPositionAxis 면 자세 오차 = 공구 축 사이 각도
  std::pair<double, double> poseError(const JointVector & q, const Eigen::Isometry3d & target,
                                      const IkOptions & opt = IkOptions()) const;

  // 감쇠 최소자승 (Levenberg-Marquardt 형) 반복. 수렴 못하면 success=false
  IkResult ik(const Eigen::Isometry3d & target, const JointVector & q0,
              const IkOptions & opt = IkOptions()) const;

  // ik_with_restarts 와 같은 순서로 초기값을 바꿔 가며 풀고 q_now 에 가장 가까운 해
  //   1) q_now  2) 마지막 관절 (OMY joint6) 만 +-90, +-180 도 돌린 자세  3) random_seeds (위에서 못 풀었을 때만, 해 3개면 중단)
  //   random_seeds 가 비어 있으면 내부 난수 (mt19937_64, seed) 로 tries 개 생성
  std::optional<JointVector> ikWithRestarts(const Eigen::Isometry3d & target, const JointVector & q_now,
                                         const std::vector<JointVector> & random_seeds = {},
                                         int tries = 30, unsigned seed = 0,
                                         const IkOptions & opt = IkOptions()) const;

  // 샘플 범위: 관절 범위를 +-pi 로 자름 (IK 무작위 시드, RRT 샘플에 같이 사용)
  JointVector sampleLower() const { return lower_.cwiseMax(-M_PI); }
  JointVector sampleUpper() const { return upper_.cwiseMin(M_PI); }

private:
  struct Element
  {
    Eigen::Isometry3d origin;
    bool revolute;
    Eigen::Vector3d axis;
  };
  std::vector<Element> chain_;
  std::vector<std::string> joint_names_;
  JointVector lower_, upper_;
};

// 손끝이 아래를 향하는 목표 자세 (end_effector_link 의 -y 가 아래, yaw 는 z 축 회전)
Eigen::Isometry3d gripperDownPose(double x, double y, double z, double yaw = 0.0);

// 공구 x 축이 수평에서 pitch 만큼 아래를 향하는 목표 자세 (R = Rz(yaw) Ry(pitch), pitch = pi/2 이면 바로 아래)
//   OMX 처럼 joint2~4 가 모두 y 축이면 도달 가능한 자세가 이 꼴 (yaw = joint1 방향)
Eigen::Isometry3d approachPose(double x, double y, double z, double yaw, double pitch);

// R = Rz(yaw) Ry(pitch) Rx(roll) (URDF rpy 규칙)
Eigen::Matrix3d rpyToMatrix(double r, double p, double y);

}  // namespace omy_motion
