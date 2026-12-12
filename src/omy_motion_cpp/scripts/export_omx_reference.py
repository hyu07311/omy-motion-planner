#!/usr/bin/env python3
"""
OMX 해석적 IK (turtlebot3 레포) 와 C++ 수치 IK 비교용 기준 데이터 내보내기 (ROS 필요 없음)
  turtlebot3 레포의 omx_ik.py 두 벌을 파일에서 그대로 읽어 실제 로봇이 쓰는 코드와 같은 결과를 냄
    mission  aruco/turtlebot3_mission/omx_ik.py          (arm_server 가 사용)
    grasp    pick&place/omx_cola_grasp/omx_cola_grasp/omx_ik.py  (grasp_node 가 사용)
  목표: 관절각을 세 관절 범위 (URDF, mission, grasp) 의 교집합에서 균일하게 뽑고
        위치와 pitch 는 mission fk 로 계산 (C++ 에서 URDF FK 와 같은지 따로 확인)

  python3 export_omx_reference.py [--n 2000] [--seed 0] [--tb3 DIR] [--urdf FILE] [--out DIR]
결과 - ~/robot_ws/motion_cpp_results/omx_ik/
  omx.urdf       --urdf 복사본 (C++ omx_ik_compare 가 같은 파일을 읽음)
  reference.csv
  i, 목표 관절각 g0..3, 목표 x y z pitch,
  mission / grasp 각각: fk 결과 (fk_x fk_y fk_z fk_pitch), ik 해 (ok, q0..3), 한 번 호출 시간 us
"""
import argparse
import csv
import importlib.util
import math
import os
import random
import shutil
import statistics
import time
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
TIMING_REPEATS = 20   # 목표마다 ik 를 이만큼 불러 중앙값 (한 번은 너무 짧아 perf_counter 해상도에 묻힘)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def urdf_limits(path, joints=('joint1', 'joint2', 'joint3', 'joint4')):
    root = ET.parse(path).getroot()
    out = []
    for name in joints:
        lim = root.find(f"joint[@name='{name}']/limit")
        out.append((float(lim.get('lower')), float(lim.get('upper'))))
    return out


def intersect(*limit_sets):
    return [(max(s[i][0] for s in limit_sets), min(s[i][1] for s in limit_sets)) for i in range(4)]


def median_us(fn, repeats=TIMING_REPEATS):
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tb3', default=os.path.expanduser('~/turtlebot3_ws/src/turtlebot3'))
    ap.add_argument('--urdf', default=os.path.join(HERE, '..', 'test', 'data', 'omx.urdf'))
    ap.add_argument('--out', default=os.path.expanduser('~/robot_ws/motion_cpp_results/omx_ik'))
    args = ap.parse_args()

    mission = load_module('omx_ik_mission', os.path.join(args.tb3, 'aruco', 'turtlebot3_mission', 'omx_ik.py'))
    grasp = load_module('omx_ik_grasp', os.path.join(args.tb3, 'pick&place', 'omx_cola_grasp', 'omx_cola_grasp',
                                                     'omx_ik.py'))
    limits = intersect(urdf_limits(args.urdf), mission.LIMITS, grasp.OmxGeometry().limits)
    print('sampling joint ranges (URDF ∩ mission ∩ grasp):')
    for k, (lo, hi) in enumerate(limits):
        print(f'  joint{k + 1}: {lo:+.4f} .. {hi:+.4f}')

    rng = random.Random(args.seed)
    rows = []
    for i in range(args.n):
        g = [rng.uniform(lo, hi) for lo, hi in limits]
        (x, y, z), pitch = mission.fk(g)
        row = [i, *g, x, y, z, pitch]
        # mission: fk -> ((x, y, z), pitch), ik(x, y, z, pitch) -> list | None
        (mx, my, mz), mp = mission.fk(g)
        q = mission.ik(x, y, z, pitch)
        us = median_us(lambda: mission.ik(x, y, z, pitch))
        row += [mx, my, mz, mp, int(q is not None), *(q or [math.nan] * 4), us]
        # grasp: fk -> (x, y, z, pitch), ik 기본값 elbow_up (grasp_node 의 plan_grasp_candidates 와 같음)
        gx, gy, gz, gp = grasp.fk(g)
        q = grasp.ik(x, y, z, pitch)
        us = median_us(lambda: grasp.ik(x, y, z, pitch))
        row += [gx, gy, gz, gp, int(q is not None), *(q or [math.nan] * 4), us]
        rows.append(row)

    os.makedirs(args.out, exist_ok=True)
    shutil.copyfile(args.urdf, os.path.join(args.out, 'omx.urdf'))
    path = os.path.join(args.out, 'reference.csv')
    header = ['i', 'g0', 'g1', 'g2', 'g3', 'x', 'y', 'z', 'pitch']
    for m in ('mission', 'grasp'):
        header += [f'{m}_fk_x', f'{m}_fk_y', f'{m}_fk_z', f'{m}_fk_pitch', f'{m}_ok',
                   f'{m}_q0', f'{m}_q1', f'{m}_q2', f'{m}_q3', f'{m}_us']
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([r[0]] + [repr(v) for v in r[1:]])
    print(f'{args.n} targets -> {path}')


if __name__ == '__main__':
    main()
