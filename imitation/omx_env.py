"""OpenMANIPULATOR-X 캔 집어 받침대에 세워 놓기 — MuJoCo 환경

canbot(TurtleBot3 + OMX) 의 집기 · 놓기 과정을 시뮬레이션으로 옮긴 것.
치수는 ../src/omy_motion_cpp/test/data/omx.urdf (OMX 공식 URDF) 그대로, 충돌 모양은 캡슐 · 상자로 단순화.

좌표: 월드 = 팔 베이스(link1) 프레임, z=0 이 바닥면. x 전방, y 왼쪽.
제어: 20 Hz. 행동 = [관절 목표 변화량 4개 (rad), 그리퍼 명령 (+1 닫기, -1 열기)].
관측: 관절각 · 그리퍼 위치 · 손끝(grip) 위치 · 캔 위치(측정) · 캔 위쪽 방향 z 성분 · 받침대 위치(측정) 등 (OBS_NAMES).
측정 노이즈: 에피소드마다 캔 · 받침대 위치에 고정 편향 N(0, σ) (카메라 · 손눈 보정 오차에 해당).
"""
import math

import mujoco
import numpy as np

# ---- OMX 치수 (URDF) ----
J1_OFF = np.array([0.012, 0.0, 0.017])   # link1 -> joint1
J2_Z = 0.0595                            # joint1 -> joint2
UPPER = (0.024, 0.128)                   # joint2 -> joint3 (x, z)
FORE = 0.124                             # joint3 -> joint4
GRIP_D = 0.108                           # joint4 -> 손가락 패드 중심 (grip site)
FINGER_XY = (0.0817, 0.021)              # joint4 -> 손가락 원점
Q_LIM = np.array([[-0.9 * math.pi, 0.9 * math.pi], [-1.5, 1.5], [-1.5, 1.4], [-1.7, 1.97]])
G_OPEN, G_CLOSE = 0.019, -0.010          # 그리퍼 관절 (URDF: + 열림)

# ---- 물체 ----
CAN_R, CAN_HH = 0.033, 0.061             # 355 ml 캔 (지름 66 mm, 높이 122 mm)
STAND_R, STAND_HH = 0.045, 0.015         # 받침대 (높이 30 mm)

DT_CTRL = 0.05
SUBSTEPS = 25                            # timestep 0.002 s
DQ_MAX = 0.06                            # 한 제어 주기 최대 관절 변화 [rad]

XML = f"""
<mujoco model="omx_can">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" cone="elliptic" impratio="10"/>
  <default>
    <joint armature="0.01" damping="0.2"/>
    <geom contype="1" conaffinity="1" friction="1.0 0.01 0.001" rgba="0.75 0.75 0.78 1"/>
    <position kp="40" kv="1.5" forcerange="-4 4"/>
  </default>
  <visual><global offwidth="960" offheight="720"/></visual>
  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="1 1 0.01" rgba="0.55 0.5 0.45 1"/>
    <geom name="base" type="box" pos="-0.02 0 0.01" size="0.04 0.04 0.01" contype="0" conaffinity="0"/>
    <body name="link2" pos="{J1_OFF[0]} 0 {J1_OFF[2]}" gravcomp="1">
      <joint name="joint1" axis="0 0 1" range="{Q_LIM[0][0]} {Q_LIM[0][1]}"/>
      <geom type="capsule" fromto="0 0 0 0 0 {J2_Z}" size="0.014" mass="0.1"/>
      <body name="link3" pos="0 0 {J2_Z}" gravcomp="1">
        <joint name="joint2" axis="0 1 0" range="{Q_LIM[1][0]} {Q_LIM[1][1]}"/>
        <geom type="capsule" fromto="0 0 0 {UPPER[0]} 0 {UPPER[1]}" size="0.014" mass="0.14"/>
        <body name="link4" pos="{UPPER[0]} 0 {UPPER[1]}" gravcomp="1">
          <joint name="joint3" axis="0 1 0" range="{Q_LIM[2][0]} {Q_LIM[2][1]}"/>
          <geom type="capsule" fromto="0 0 0 {FORE} 0 0" size="0.013" mass="0.13"/>
          <body name="link5" pos="{FORE} 0 0" gravcomp="1">
            <joint name="joint4" axis="0 1 0" range="{Q_LIM[3][0]} {Q_LIM[3][1]}"/>
            <geom name="palm" type="box" pos="0.04 0 0" size="0.03 0.028 0.014" mass="0.14"/>
            <geom type="box" pos="0.077 0 0" size="0.008 0.046 0.008" contype="0" conaffinity="0" density="0"/>
            <site name="grip" pos="{GRIP_D} 0 0" size="0.004" rgba="1 0 0 1"/>
            <body name="finger_l" pos="{FINGER_XY[0]} {FINGER_XY[1]} 0" gravcomp="1">
              <joint name="grip_l" type="slide" axis="0 1 0" range="{G_CLOSE} {G_OPEN}" damping="1"/>
              <geom type="box" pos="0.012 0 0" size="0.012 0.004 0.008" contype="0" conaffinity="0" density="0"
                    rgba="0.2 0.2 0.2 1"/>
              <geom name="pad_l" type="box" pos="{GRIP_D - FINGER_XY[0]} 0 0" size="0.02 0.003 0.01"
                    friction="1.5 0.02 0.002" condim="6" mass="0.01" rgba="0.2 0.2 0.2 1"/>
            </body>
            <body name="finger_r" pos="{FINGER_XY[0]} {-FINGER_XY[1]} 0" gravcomp="1">
              <joint name="grip_r" type="slide" axis="0 -1 0" range="{G_CLOSE} {G_OPEN}" damping="1"/>
              <geom type="box" pos="0.012 0 0" size="0.012 0.004 0.008" contype="0" conaffinity="0" density="0"
                    rgba="0.2 0.2 0.2 1"/>
              <geom name="pad_r" type="box" pos="{GRIP_D - FINGER_XY[0]} 0 0" size="0.02 0.003 0.01"
                    friction="1.5 0.02 0.002" condim="6" mass="0.01" rgba="0.2 0.2 0.2 1"/>
            </body>
          </body>
        </body>
      </body>
    </body>
    <body name="stand" pos="0 0.27 {STAND_HH}">
      <geom name="stand" type="cylinder" size="{STAND_R} {STAND_HH}" rgba="0.95 0.95 0.95 1"/>
    </body>
    <body name="can" pos="0.28 0 {CAN_HH}">
      <freejoint name="can"/>
      <geom name="can" type="cylinder" size="{CAN_R} {CAN_HH}" mass="0.05" condim="6"
            friction="1.2 0.02 0.002" rgba="0.8 0.1 0.1 1"/>
    </body>
  </worldbody>
  <contact>
    <exclude body1="link5" body2="finger_l"/>
    <exclude body1="link5" body2="finger_r"/>
  </contact>
  <actuator>
    <position name="a1" joint="joint1"/>
    <position name="a2" joint="joint2"/>
    <position name="a3" joint="joint3"/>
    <position name="a4" joint="joint4"/>
    <position name="g_l" joint="grip_l" kp="120" kv="2" forcerange="-3 3"/>
    <position name="g_r" joint="grip_r" kp="120" kv="2" forcerange="-3 3"/>
  </actuator>
</mujoco>
"""

HOME_Q = np.array([0.0, -0.4356, 0.8744, -0.4387])   # 관찰 자세: 손끝 (0.20, 0, 0.15), 수평

OBS_NAMES = (["q1", "q2", "q3", "q4", "grip_q"] + ["grip_x", "grip_y", "grip_z"]
             + ["can_x", "can_y", "can_z"] + ["can_up_z"] + ["stand_x", "stand_y", "stand_z"]
             + ["d_can_x", "d_can_y", "d_can_z"] + ["d_stand_x", "d_stand_y", "d_stand_z"])


# ---- 해석적 IK / FK (joint1 축 오프셋 12 mm 를 축 위치로 정확히 반영) ----
def fk(q, d=GRIP_D):
    """관절각 -> (손끝 위치 xyz, pitch). pitch = 수평에서 아래로 기울어진 각."""
    q1, q2, q3, q4 = q
    r = UPPER[0] * math.cos(q2) + UPPER[1] * math.sin(q2) + FORE * math.cos(q2 + q3) + d * math.cos(q2 + q3 + q4)
    z = (J1_OFF[2] + J2_Z - UPPER[0] * math.sin(q2) + UPPER[1] * math.cos(q2)
         - FORE * math.sin(q2 + q3) - d * math.sin(q2 + q3 + q4))
    return np.array([J1_OFF[0] + r * math.cos(q1), r * math.sin(q1), z]), q2 + q3 + q4


def ik(p, pitch=0.0, d=GRIP_D):
    """손끝 위치 p (xyz), pitch -> 관절각 4개 (팔꿈치 위). 도달 불가 · 한계 밖이면 None."""
    x, y = p[0] - J1_OFF[0], p[1]
    q1 = math.atan2(y, x)
    r = math.hypot(x, y)
    wr = r - d * math.cos(pitch)
    wz = p[2] + d * math.sin(pitch) - (J1_OFF[2] + J2_Z)
    L1, L2 = math.hypot(*UPPER), FORE
    D2 = wr * wr + wz * wz
    c = (D2 - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    if abs(c) > 1:
        return None
    rel = math.acos(c)
    a1 = math.atan2(wz, wr) + math.atan2(L2 * math.sin(rel), L1 + L2 * math.cos(rel))
    a2 = a1 - rel
    q2 = math.atan2(UPPER[1], UPPER[0]) - a1
    q3 = -a2 - q2
    q4 = pitch - q2 - q3
    q = np.array([q1, q2, q3, q4])
    if np.any(q < Q_LIM[:, 0] - 1e-6) or np.any(q > Q_LIM[:, 1] + 1e-6):
        return None
    return q


class OmxCanEnv:
    def __init__(self, noise=0.0, horizon=260, seed=0):
        self.model = mujoco.MjModel.from_xml_string(XML)
        self.data = mujoco.MjData(self.model)
        self.noise = noise
        self.horizon = horizon
        self.rng = np.random.default_rng(seed)
        m = self.model
        self.qadr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}")] for i in range(1, 5)]
        self.gadr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "grip_l")]
        self.gadr_r = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "grip_r")]
        self.can_adr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "can")]
        self.grip_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "grip")
        self.stand_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "stand")
        self.can_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "can")

    # ---- 에피소드 ----
    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        rng = self.rng
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        # 캔: 전방 ±30°, 거리 0.25~0.32 m / 받침대: 왼쪽 55~80°, 0.24~0.30 m
        a, r = rng.uniform(-0.52, 0.52), rng.uniform(0.25, 0.32)
        self.can0 = np.array([r * math.cos(a), r * math.sin(a), CAN_HH])
        a, r = rng.uniform(0.96, 1.40), rng.uniform(0.24, 0.30)
        m.body_pos[self.stand_bid] = [r * math.cos(a), r * math.sin(a), STAND_HH]
        d.qpos[self.can_adr:self.can_adr + 3] = self.can0
        d.qpos[self.can_adr + 3:self.can_adr + 7] = [1, 0, 0, 0]
        d.qpos[self.qadr] = HOME_Q
        d.qpos[self.gadr] = d.qpos[self.gadr_r] = G_OPEN
        d.ctrl[:4] = HOME_Q
        d.ctrl[4:6] = G_OPEN
        self.grip_cmd = -1.0
        # 측정 편향 (에피소드 동안 고정)
        self.can_bias = rng.normal(0, self.noise, 3) * np.array([1, 1, 0.5])
        self.stand_bias = rng.normal(0, self.noise, 3) * np.array([1, 1, 0.5])
        mujoco.mj_forward(m, d)
        self.t = 0
        return self.obs()

    def step(self, action):
        a = np.asarray(action, dtype=float)
        dq = np.clip(a[:4], -DQ_MAX, DQ_MAX)
        q_tgt = np.clip(self.q() + dq, Q_LIM[:, 0], Q_LIM[:, 1])
        self.grip_cmd = 1.0 if a[4] > 0 else -1.0
        g = G_CLOSE if self.grip_cmd > 0 else G_OPEN
        self.data.ctrl[:4] = q_tgt
        self.data.ctrl[4:6] = g
        mujoco.mj_step(self.model, self.data, nstep=SUBSTEPS)
        self.t += 1
        return self.obs(), self.t >= self.horizon

    # ---- 상태 ----
    def q(self):
        return self.data.qpos[self.qadr].copy()

    def grip_q(self):
        return float(self.data.qpos[self.gadr])

    def grip_pos(self):
        return self.data.site_xpos[self.grip_sid].copy()

    def can_pos(self):
        return self.data.xpos[self.can_bid].copy()

    def can_up_z(self):
        return float(self.data.xmat[self.can_bid][8])

    def stand_pos(self):
        return self.model.body_pos[self.stand_bid].copy()

    def stand_top(self):
        return STAND_HH * 2

    def obs(self):
        grip = self.grip_pos()
        can = self.can_pos() + self.can_bias
        stand = self.stand_pos() + self.stand_bias
        return np.concatenate([self.q(), [self.grip_q()], grip, can, [self.can_up_z()], stand,
                               can - grip, stand - can]).astype(np.float32)

    def success(self):
        """캔이 받침대 위에 서 있고(중심 2 cm 이내, 기울기 15° 이내) 그리퍼가 놓은 상태."""
        c, s = self.can_pos(), self.stand_pos()
        on = (np.linalg.norm(c[:2] - s[:2]) < 0.02 and abs(c[2] - (self.stand_top() + CAN_HH)) < 0.01
              and self.can_up_z() > math.cos(math.radians(15)))
        released = self.grip_q() > 0.016
        return bool(on and released)
