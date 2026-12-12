#!/usr/bin/env python3
"""
turtlebot3 놓기 (/drop/place) 장면 내보내기 - arm_server.py do_drop 과 같은 계산 (ROS 필요 없음)
  통 위치: bin_lidar_aligner 가 맞춘 결과 = base_link 에서 정면 center_dist, 거리 ±dist_tol, 방향 ±yaw_tol
    nominal  정렬 성공 범위 그대로
    wide     정렬이 어긋났을 때 (거리 0.18~0.30 m, 방향 ±15 도)
  관절 목표: 통 중심 위 drop_height + drop_lift, drop_height 두 점을 link1 로 옮겨
             drop_pitch_candidates_deg 순서로 mission omx_ik.ik 를 풀어 둘 다 풀리는 첫 pitch (arm_server 와 같음)

  python3 export_tb3_drop_scenarios.py [--n 200] [--seed 0] [--tb3 DIR] [--out DIR]
결과 - ~/robot_ws/motion_cpp_results/tb3_drop/
  turtlebot3_manipulation.urdf / .srdf   C++ tb3_drop_compare 가 같은 모델을 읽음
  scenarios.csv   i, set, 통 중심 (base_footprint) bx by, ok, pitch_deg, q_above0..3, q_drop0..3
"""
import argparse
import csv
import importlib.util
import math
import os
import random
import shutil
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'test', 'data')

# arm_server.py 파라미터 기본값
DROP_HEIGHT = 0.30
DROP_LIFT = 0.05
DROP_PITCHES_DEG = [0.0, 10.0, 20.0, 30.0, -10.0]
# bin_lidar_aligner.py 파라미터 기본값
CENTER_DIST = 0.23
DIST_TOL = 0.01
YAW_TOL_DEG = 3.0

SETS = {
    'nominal': ((CENTER_DIST - DIST_TOL, CENTER_DIST + DIST_TOL), YAW_TOL_DEG),
    'wide': ((0.18, 0.30), 15.0),
}


def joint_xyz(root, name):
    return [float(v) for v in root.find(f"joint[@name='{name}']/origin").get('xyz').split()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=200, help='set 마다 장면 수')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tb3', default=os.path.expanduser('~/turtlebot3_ws/src/turtlebot3'))
    ap.add_argument('--out', default=os.path.expanduser('~/robot_ws/motion_cpp_results/tb3_drop'))
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location(
        'omx_ik_mission', os.path.join(args.tb3, 'aruco', 'turtlebot3_mission', 'omx_ik.py'))
    mission = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mission)

    # base_footprint → base_link → link1 (모두 고정, 회전 없음)
    urdf = os.path.join(DATA, 'turtlebot3_manipulation.urdf')
    root = ET.parse(urdf).getroot()
    base_link_z = joint_xyz(root, 'base_joint')[2]
    lx, ly, lz = joint_xyz(root, 'base_fixed')
    link1 = (lx, ly, base_link_z + lz)

    rng = random.Random(args.seed)
    rows = []
    for name, ((d_lo, d_hi), yaw_deg) in SETS.items():
        for _ in range(args.n):
            d = rng.uniform(d_lo, d_hi)
            a = math.radians(rng.uniform(-yaw_deg, yaw_deg))
            bx, by = d * math.cos(a), d * math.sin(a)   # base_link 과 base_footprint 는 xy 가 같음
            pts = [(bx - link1[0], by - link1[1], h - link1[2]) for h in (DROP_HEIGHT + DROP_LIFT, DROP_HEIGHT)]
            plan = None
            for deg in DROP_PITCHES_DEG:
                qs = [mission.ik(*pt, math.radians(deg)) for pt in pts]
                if all(q is not None for q in qs):
                    plan = (deg, qs)
                    break
            row = [len(rows), name, bx, by]
            if plan is None:
                row += [0, math.nan] + [math.nan] * 8
            else:
                deg, (qa, qd) = plan
                row += [1, deg, *qa, *qd]
            rows.append(row)

    os.makedirs(args.out, exist_ok=True)
    for f in ('turtlebot3_manipulation.urdf', 'turtlebot3_manipulation.srdf'):
        shutil.copyfile(os.path.join(DATA, f), os.path.join(args.out, f))
    path = os.path.join(args.out, 'scenarios.csv')
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['i', 'set', 'bx', 'by', 'ok', 'pitch_deg'] + [f'q_above{k}' for k in range(4)] +
                   [f'q_drop{k}' for k in range(4)])
        for r in rows:
            w.writerow(r[:2] + [repr(v) for v in r[2:]])
    for name in SETS:
        sub = [r for r in rows if r[1] == name]
        ok = sum(r[4] for r in sub)
        pitches = sorted({r[5] for r in sub if r[4]})
        print(f'{name:8s} {ok}/{len(sub)} solvable, pitches used {pitches}')
    print(f'-> {path}')


if __name__ == '__main__':
    main()
