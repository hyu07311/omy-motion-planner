"""시뮬레이션 캡처: 같은 측정 오차 에피소드에서 전문가 vs 모방학습 + PPO

  MUJOCO_GL=osmesa env -u PYTHONPATH ~/venvs/imitation/bin/python render_rl.py [--seed 2000011]
  MUJOCO_GL=osmesa ... render_rl.py --preview 2000003 2000011 2000041   # 후보 미리보기 (scratch 용)
  → figures/rl_compare.gif · rl_compare.mp4 · rl_compare_frames.png · rl_grasp_closeup.png

에피소드는 analyze_rl.py 의 평가 에피소드(σ 5 mm, 시드 2000000~) 중 좌우 측정 오차가 6 mm 이상이고
전문가는 캔을 넘어뜨렸으며 PPO 시드 0 · 1 · 2 가 모두 성공한 것에서 골랐다 (대표 예시, 전체 성공률은 RESULTS_RL.md).
화면의 팔은 시뮬레이션의 단순화한 충돌 모양(캡슐 · 상자) 그대로다.
"""
import argparse
import math
import os
import subprocess

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import rl
from expert import expert_action
from omx_env import DQ_MAX, J1_OFF, OmxCanEnv

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
NOISE = 0.005
W, H = 640, 480


def font(size):
    for p in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def make_policy(P):
    if P is None:
        return expert_action

    def act(o):
        y = rl._np_forward(P, o)
        return np.append(np.tanh(y[:4]) * DQ_MAX, 1.0 if y[4] > 0 else -1.0)
    return act


def cam_main(env):
    c = mujoco.MjvCamera()
    c.lookat[:] = [0.13, 0.10, 0.05]
    c.distance, c.azimuth, c.elevation = 0.78, -125, -28
    return c


def cam_side(env, can0):
    """접근 방향에 수직으로, 캔 높이에서 옆으로 본 시점 (쥐는 높이가 보이게)."""
    u = (can0[:2] - J1_OFF[:2]) / np.linalg.norm(can0[:2] - J1_OFF[:2])
    c = mujoco.MjvCamera()
    c.lookat[:] = [can0[0] - u[0] * 0.03, can0[1] - u[1] * 0.03, 0.06]
    c.distance, c.elevation = 0.36, -8
    c.azimuth = math.degrees(math.atan2(u[1], u[0])) - 90     # 접근축의 오른쪽에서 봄
    return c


def rollout(P, seed, side=False, every=1):
    """한 에피소드를 실행하며 프레임 · 상태 기록. 반환: frames, info(주기별), 처음 쥔 주기."""
    env = OmxCanEnv(noise=NOISE)
    o = env.reset(seed=seed)
    can0 = env.can_pos()
    r = mujoco.Renderer(env.model, H, W)
    cam = cam_side(env, can0) if side else cam_main(env)
    act = make_policy(P)
    frames, info, close_t = [], [], None
    done = False
    while True:
        if env.t % every == 0:
            r.update_scene(env.data, camera=cam)
            frames.append(r.render().copy())
            info.append(dict(t=env.t, up=env.can_up_z(), grip_z=env.grip_pos()[2], can_z=env.can_pos()[2]))
        if done:
            break
        a = act(o)
        if close_t is None and a[4] > 0:
            close_t = env.t
        o, done = env.step(a)
    r.close()
    return frames, info, close_t, env.success()


def label(img, text, sub=None, color=(25, 25, 25)):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 44 if sub else 34], fill=(255, 255, 255))
    d.text((12, 4), text, font=font(20), fill=color)
    if sub:
        d.text((12, 27), sub, font=font(13), fill=(100, 100, 100))
    return np.asarray(im)


def load_policies():
    ppo = torch.load(os.path.join(HERE, "ckpt", "il_ppo_s1.pt"), weights_only=False).numpy_params()
    return {"expert": None, "ppo": ppo}


def preview(seeds):
    pols = load_policies()
    rows = []
    for s in seeds:
        for name, P in pols.items():
            fr, _, _, ok = rollout(P, s, every=1)
            pick = [fr[min(i, len(fr) - 1)] for i in (0, 30, 45, 60, 90, 160)]
            rows.append(np.concatenate([label(f[::2, ::2].repeat(2, 0).repeat(2, 1), f"{s} {name} {'O' if ok else 'X'}")
                                        for f in pick], axis=1))
    out = os.path.join(os.environ.get("PREVIEW_DIR", "/tmp"), "rl_preview.png")
    Image.fromarray(np.concatenate(rows, axis=0)).resize((6 * 320, len(rows) * 240)).save(out)
    print("→", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2000011)
    ap.add_argument("--preview", type=int, nargs="*")
    a = ap.parse_args()
    if a.preview:
        return preview(a.preview)
    pols = load_policies()
    title = {"expert": "스크립트 전문가 (scripted expert)", "ppo": "모방학습 + PPO"}
    rate = {"expert": "σ 5 mm 전체 성공률 77%", "ppo": "σ 5 mm 전체 성공률 84% (시드 3개 평균)"}
    runs = {k: rollout(P, a.seed) for k, P in pols.items()}
    T = max(len(r[0]) for r in runs.values())

    # 1) 나란히 놓은 영상 (20 Hz 시뮬레이션 → 실시간 속도)
    vid_dir = os.path.join(FIG, "_frames")
    os.makedirs(vid_dir, exist_ok=True)
    for i in range(T):
        cols = []
        for k in ("expert", "ppo"):
            fr, info, _, ok = runs[k]
            j = min(i, len(fr) - 1)
            status = ""
            if i >= len(fr) - 1 or i > 200:
                status = " — 성공" if ok else " — 실패"
            cols.append(label(fr[j], title[k] + status, f"{rate[k]} · t = {info[j]['t'] * 0.05:.1f} s",
                              color=(0, 140, 110) if status == " — 성공" else (200, 30, 80) if status else (25, 25, 25)))
        bar = np.full((H, 6, 3), 255, np.uint8)
        Image.fromarray(np.concatenate([cols[0], bar, cols[1]], axis=1)).save(os.path.join(vid_dir, f"{i:04d}.png"))
    mp4 = os.path.join(FIG, "rl_compare.mp4")
    gif = os.path.join(FIG, "rl_compare.gif")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "20", "-i", os.path.join(vid_dir, "%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", mp4], check=True)
    # GIF: 처음 9초만, 10 fps · 폭 900 px (README 용으로 가볍게)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp4, "-t", "9", "-vf",
                    "fps=10,scale=900:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse",
                    gif], check=True)
    for f in os.listdir(vid_dir):
        os.remove(os.path.join(vid_dir, f))
    os.rmdir(vid_dir)

    # 2) 장면 띠: 두 줄 × 5컷, 왼쪽에 줄 설명
    times = [0.0, 1.6, 1.9, 2.4, 8.0]
    side = {"expert": ["스크립트 전문가", "캔 중심 높이로 접근 →", "옆면을 쳐서 넘어뜨림", "→ 실패"],
            "ppo": ["모방학습 + PPO", "캔 아래쪽으로 접근 →", "바로 쥐어 세워 놓음", "→ 성공"]}
    rows = []
    for k in ("expert", "ppo"):
        fr, info, _, ok = runs[k]
        tag = Image.new("RGB", (300, H), (255, 255, 255))
        d = ImageDraw.Draw(tag)
        d.text((16, H // 2 - 70), side[k][0], font=font(30), fill=(25, 25, 25))
        for n, line in enumerate(side[k][1:]):
            col = ((0, 140, 110) if ok else (200, 30, 80)) if n == 2 else (90, 90, 90)
            d.text((16, H // 2 - 20 + n * 34), line, font=font(22), fill=col)
        cells = [np.asarray(tag)]
        for t in times:
            j = min(int(round(t / 0.05)), len(fr) - 1)
            cells.append(np.full((H, 8, 3), 255, np.uint8))
            cells.append(label(fr[j], f"t = {t:.1f} s"))
        rows.append(np.concatenate(cells, axis=1))
        rows.append(np.full((12, rows[-1].shape[1], 3), 255, np.uint8))
    strip = Image.fromarray(np.concatenate(rows[:-1], axis=0))
    strip = strip.resize((strip.width * 3 // 5, strip.height * 3 // 5), Image.LANCZOS)
    strip.save(os.path.join(FIG, "rl_compare_frames.png"))

    # 3) 쥐는 순간 옆에서 본 확대
    cells = []
    for k in ("expert", "ppo"):
        fr, info, close_t, ok = rollout(pols[k], a.seed, side=True)
        # 쥐는 순간. 전문가는 정렬이 안 돼 쥐지 못하므로, 캔이 처음 기울기 시작한(3° 이상) 접촉 순간을 쓴다
        tilt = [i for i, x in enumerate(info) if x["up"] < math.cos(math.radians(3))]
        if close_t is not None and close_t < 80:
            j = close_t
        else:
            j = tilt[0] if tilt else 38
        j = min(j, len(fr) - 1)
        dz = (info[j]["grip_z"] - info[j]["can_z"]) * 1000
        what = "쥐는 순간" if (close_t is not None and close_t < 80) else "접촉 순간 (캔이 기울기 시작)"
        cells.append(label(fr[j], title[k], f"{what} · t = {j * 0.05:.2f} s · 손끝 높이 = 캔 중심 {dz:+.0f} mm"))
        cells.append(np.full((H, 6, 3), 255, np.uint8))
    Image.fromarray(np.concatenate(cells[:-1], axis=1)).save(os.path.join(FIG, "rl_grasp_closeup.png"))
    print(f"seed {a.seed}: 전문가 {'성공' if runs['expert'][3] else '실패'}, PPO {'성공' if runs['ppo'][3] else '실패'}")
    print("→ figures/rl_compare.gif · rl_compare.mp4 · rl_compare_frames.png · rl_grasp_closeup.png")


if __name__ == "__main__":
    main()
