#include "omy_motion_cpp/kinematics.hpp"

#include <urdf/model.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace omy_motion
{

Eigen::Matrix3d rpyToMatrix(double r, double p, double y)
{
  return (Eigen::AngleAxisd(y, Eigen::Vector3d::UnitZ()) *
          Eigen::AngleAxisd(p, Eigen::Vector3d::UnitY()) *
          Eigen::AngleAxisd(r, Eigen::Vector3d::UnitX())).toRotationMatrix();
}

Eigen::Vector3d rotationError(const Eigen::Matrix3d & r_target, const Eigen::Matrix3d & r_current)
{
  // AngleAxis 변환은 180 도 근처도 안정적 (Python 은 이 구간만 고유벡터로 따로 처리)
  const Eigen::AngleAxisd aa(r_target * r_current.transpose());
  if (aa.angle() < 1e-9) {
    return Eigen::Vector3d::Zero();
  }
  return aa.axis() * aa.angle();
}

Eigen::Vector3d axisError(const Eigen::Vector3d & a_target, const Eigen::Vector3d & a_current)
{
  const Eigen::Vector3d c = a_current.cross(a_target);
  const double s = c.norm(), d = a_current.dot(a_target);
  if (s > 1e-12) {
    return c / s * std::atan2(s, d);
  }
  if (d > 0.0) {
    return Eigen::Vector3d::Zero();
  }
  // 정반대 방향: 아무 수직 축으로 180 도
  return a_current.unitOrthogonal() * M_PI;
}

JointVector wrap(const JointVector & q)
{
  JointVector out(q.size());
  for (int i = 0; i < q.size(); ++i) {
    const double x = q[i] + M_PI;
    out[i] = x - 2.0 * M_PI * std::floor(x / (2.0 * M_PI)) - M_PI;
  }
  return out;
}

Kinematics::Kinematics(const std::string & urdf_xml, const std::string & base, const std::string & tip)
{
  urdf::Model model;
  if (!model.initString(urdf_xml)) {
    throw std::runtime_error("failed to parse URDF");
  }
  // tip 에서 base 까지 부모를 따라 올라간 뒤 뒤집음 (= urdf_parser_py 의 get_chain)
  std::vector<urdf::JointConstSharedPtr> joints;
  for (auto link = model.getLink(tip); link && link->name != base; link = link->getParent()) {
    if (!link->parent_joint) {
      throw std::runtime_error("link " + tip + " is not below " + base);
    }
    joints.push_back(link->parent_joint);
  }
  std::reverse(joints.begin(), joints.end());

  std::vector<double> lower, upper;
  for (const auto & j : joints) {
    const auto & o = j->parent_to_joint_origin_transform;
    double r, p, y;
    o.rotation.getRPY(r, p, y);
    Element e;
    e.origin = Eigen::Isometry3d::Identity();
    e.origin.linear() = rpyToMatrix(r, p, y);
    e.origin.translation() = Eigen::Vector3d(o.position.x, o.position.y, o.position.z);
    e.axis = Eigen::Vector3d(j->axis.x, j->axis.y, j->axis.z).normalized();
    e.revolute = j->type == urdf::Joint::REVOLUTE || j->type == urdf::Joint::CONTINUOUS;
    if (e.revolute) {
      joint_names_.push_back(j->name);
      const bool continuous = j->type == urdf::Joint::CONTINUOUS;
      lower.push_back(continuous ? -M_PI : j->limits->lower);
      upper.push_back(continuous ? M_PI : j->limits->upper);
    } else if (j->type != urdf::Joint::FIXED) {
      throw std::runtime_error("unsupported joint type in chain: " + j->name);
    }
    chain_.push_back(e);
  }
  if (joint_names_.empty() || joint_names_.size() > kMaxDof) {
    throw std::runtime_error("expected 1.." + std::to_string(kMaxDof) + " revolute joints, got " +
                             std::to_string(joint_names_.size()));
  }
  lower_.resize(dof());
  upper_.resize(dof());
  for (int i = 0; i < dof(); ++i) {
    lower_[i] = lower[i];
    upper_[i] = upper[i];
  }
}

Eigen::Isometry3d Kinematics::fk(const JointVector & q) const
{
  Eigen::Isometry3d t = Eigen::Isometry3d::Identity();
  int i = 0;
  for (const auto & e : chain_) {
    t = t * e.origin;
    if (e.revolute) {
      t.linear() = t.linear() * Eigen::AngleAxisd(q[i++], e.axis).toRotationMatrix();
    }
  }
  return t;
}

Eigen::Isometry3d Kinematics::fkJacobian(const JointVector & q, Jacobian & jac) const
{
  Eigen::Isometry3d t = Eigen::Isometry3d::Identity();
  const int n = dof();
  Eigen::Matrix<double, 3, Eigen::Dynamic, Eigen::ColMajor, 3, kMaxDof> z(3, n), p(3, n);
  int i = 0;
  for (const auto & e : chain_) {
    t = t * e.origin;
    if (e.revolute) {
      z.col(i) = t.linear() * e.axis;
      p.col(i) = t.translation();
      t.linear() = t.linear() * Eigen::AngleAxisd(q[i], e.axis).toRotationMatrix();
      ++i;
    }
  }
  const Eigen::Vector3d p_end = t.translation();
  jac.resize(6, n);
  for (int k = 0; k < n; ++k) {
    jac.block<3, 1>(0, k) = z.col(k).cross(p_end - p.col(k));
    jac.block<3, 1>(3, k) = z.col(k);
  }
  return t;
}

Jacobian Kinematics::jacobian(const JointVector & q) const
{
  Jacobian jac;
  fkJacobian(q, jac);
  return jac;
}

std::pair<double, double> Kinematics::poseError(const JointVector & q, const Eigen::Isometry3d & target,
                                                const IkOptions & opt) const
{
  const Eigen::Isometry3d t = fk(q);
  const double rot = opt.task == IkTask::kPose ?
    rotationError(target.linear(), t.linear()).norm() :
    axisError(target.linear() * opt.tool_axis, t.linear() * opt.tool_axis).norm();
  return {(target.translation() - t.translation()).norm(), rot};
}

IkResult Kinematics::ik(const Eigen::Isometry3d & target, const JointVector & q0, const IkOptions & opt) const
{
  IkResult res;
  JointVector q = clip(q0);
  const Eigen::Matrix<double, 6, 6> damp = opt.damping * opt.damping * Eigen::Matrix<double, 6, 6>::Identity();
  const Eigen::Vector3d axis = opt.tool_axis.normalized();
  Jacobian jac;
  Eigen::Matrix<double, 6, 1> err;
  for (int it = 0; it < opt.max_iter; ++it) {
    // 같은 반복에서 Python 은 fk 를 두 번 (오차, 야코비안) 부르지만 여기서는 한 번
    const Eigen::Isometry3d t = fkJacobian(q, jac);
    err.head<3>() = target.translation() - t.translation();
    if (opt.task == IkTask::kPose) {
      err.tail<3>() = rotationError(target.linear(), t.linear());
    } else {
      const Eigen::Vector3d a = t.linear() * axis;
      err.tail<3>() = axisError(target.linear() * axis, a);
      // 축 둘레 회전은 축 방향을 바꾸지 않음 → 각속도 행에서 그 성분을 빼서 풀지 않게 함
      jac.bottomRows<3>() = (Eigen::Matrix3d::Identity() - a * a.transpose()) * jac.bottomRows<3>();
    }
    res.pos_err = err.head<3>().norm();
    res.rot_err = err.tail<3>().norm();
    res.iterations = it;
    if (res.pos_err < opt.tol_pos && res.rot_err < opt.tol_rot) {
      res.success = true;
      res.q = q;
      return res;
    }
    JointVector dq = jac.transpose() * (jac * jac.transpose() + damp).ldlt().solve(err);
    const double norm = dq.norm();
    if (norm > opt.max_step) {
      dq *= opt.max_step / norm;
    }
    q = clip(q + dq);
  }
  res.iterations = opt.max_iter;
  res.q = q;
  return res;
}

std::optional<JointVector> Kinematics::ikWithRestarts(
  const Eigen::Isometry3d & target, const JointVector & q_now,
  const std::vector<JointVector> & random_seeds, int tries, unsigned seed, const IkOptions & opt) const
{
  std::vector<JointVector> seeds{q_now};
  for (double dq_last : {M_PI / 2, -M_PI / 2, M_PI, -M_PI}) {
    JointVector q = q_now;
    q[dof() - 1] += dq_last;
    seeds.push_back(clip(q));
  }
  const size_t n_fixed = seeds.size();
  if (random_seeds.empty()) {
    std::mt19937_64 rng(seed);
    const JointVector lo = sampleLower(), hi = sampleUpper();
    for (int k = 0; k < tries; ++k) {
      JointVector q(dof());
      for (int i = 0; i < dof(); ++i) {
        q[i] = std::uniform_real_distribution<double>(lo[i], hi[i])(rng);
      }
      seeds.push_back(q);
    }
  } else {
    seeds.insert(seeds.end(), random_seeds.begin(), random_seeds.end());
  }

  std::vector<JointVector> solutions;
  for (size_t i = 0; i < seeds.size(); ++i) {
    if (i >= n_fixed && solutions.size() >= 3) {
      break;
    }
    if (i == n_fixed && !solutions.empty()) {
      break;
    }
    const IkResult r = ik(target, seeds[i], opt);
    if (!r.success) {
      continue;
    }
    // joint3 (+-150 도) 를 제외한 관절은 지금 각도에 가장 가까운 2pi 배수로 맞춤
    const JointVector wrapped = q_now + wrap(r.q - q_now);
    JointVector q(dof());
    for (int k = 0; k < dof(); ++k) {
      q[k] = std::abs(upper_[k]) > M_PI ? wrapped[k] : r.q[k];
    }
    solutions.push_back(clip(q));
  }
  if (solutions.empty()) {
    return std::nullopt;
  }
  return *std::min_element(solutions.begin(), solutions.end(), [&](const JointVector & a, const JointVector & b) {
    return (a - q_now).norm() < (b - q_now).norm();
  });
}

Eigen::Isometry3d gripperDownPose(double x, double y, double z, double yaw)
{
  Eigen::Isometry3d t = Eigen::Isometry3d::Identity();
  t.linear() = rpyToMatrix(0.0, 0.0, yaw) * rpyToMatrix(M_PI / 2, 0.0, 0.0);
  t.translation() = Eigen::Vector3d(x, y, z);
  return t;
}

Eigen::Isometry3d approachPose(double x, double y, double z, double yaw, double pitch)
{
  Eigen::Isometry3d t = Eigen::Isometry3d::Identity();
  t.linear() = rpyToMatrix(0.0, pitch, yaw);
  t.translation() = Eigen::Vector3d(x, y, z);
  return t;
}

}  // namespace omy_motion
