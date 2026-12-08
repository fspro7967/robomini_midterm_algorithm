#!/usr/bin/env python3
"""把一次 Task4 运行的日志画成图（技术文档插图）。

    python3 tools/plot_run.py --run output/run3.csv --truth output/truth3.csv \
        --hits output/hits_run3.csv --out docs/figures

输出：
  speed_timeline.png   整场：真值转速 vs 拟合模型转速，阶段底色，开火/命中时刻
  speed_big_zoom.png   单个大能量机关阶段放大
"""

import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "PingFang SC", "HarmonyOS Sans SC", "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

STAGE_COLOR = {"fixed": "#e8eef7", "random_fixed": "#eef7e8", "small": "#f7f1e8", "big": "#f7e8ee"}
STAGE_NAME = {"fixed": "固定靶", "random_fixed": "随机固定靶", "small": "小能量机关", "big": "大能量机关"}


def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def stage_spans(truth):
    spans, cur, t0 = [], None, None
    for r in truth:
        t = float(r["t"])
        if r["mode"] != cur:
            if cur is not None:
                spans.append((cur, t0, t))
            cur, t0 = r["mode"], t
    spans.append((cur, t0, float(truth[-1]["t"])))
    return spans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--hits")
    ap.add_argument("--out", default="docs/figures")
    ap.add_argument("--tmax", type=float, default=40.0, help="时间轴图只画前 tmax 秒（仿真时间）")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    run = load(args.run)
    truth = load(args.truth)
    t_run = np.array([float(r["t"]) for r in run])
    # ψ 与 RuneState.target_angles 同向（atan2(z, x)），target_angles = θ0 − hub_angle，
    # 所以机关转速 = −dψ/dt；两条曲线统一画成"机关转速"
    ms = -np.array([float(r["model_speed"]) if r["model_speed"] else np.nan for r in run])
    fire = np.array([int(r["mode"]) == 2 for r in run])
    t_tr = np.array([float(r["t"]) for r in truth])
    keep = t_tr <= t_tr[0] + args.tmax
    truth = [r for r, k in zip(truth, keep) if k]
    t_tr = t_tr[keep]
    sp_tr = np.array([float(r["speed"]) for r in truth])
    spans = stage_spans(truth)
    hits_t = []
    if args.hits and os.path.exists(args.hits):
        hits_t = [float(r["sim_stamp"]) for r in load(args.hits) if r["valid"] == "1"]

    def decorate(ax, t0, t1):
        for mode, a, b in spans:
            if b < t0 or a > t1:
                continue
            ax.axvspan(max(a, t0), min(b, t1), color=STAGE_COLOR.get(mode, "#eee"), zorder=0)
            ax.text((max(a, t0) + min(b, t1)) / 2, 1.02, STAGE_NAME.get(mode, mode), transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=8)

    # ---------------- 整场
    fig, ax = plt.subplots(figsize=(13, 4.2))
    decorate(ax, t_tr[0], t_tr[-1])
    ax.plot(t_tr, sp_tr, color="#222", lw=1.6, label="真值转速（裁判 /rune/state，仅评估）")
    ax.plot(t_run, ms, color="#d6336c", lw=1.2, label="算法估计转速（模型）")
    ax.scatter(t_run[fire], np.full(fire.sum(), -0.25), marker="|", color="#1c7ed6", s=60, label="开火")
    if hits_t:
        ax.scatter(hits_t, np.full(len(hits_t), -0.45), marker="v", color="#2b8a3e", s=25, label="有效命中")
    ax.set_xlabel("仿真时间 (s)")
    ax.set_ylabel("机关转速 (rad/s)")
    ax.set_ylim(-0.6, 2.4)
    ax.set_xlim(t_tr[0], t_tr[-1])
    sel_run = t_run <= t_tr[-1]
    ax.lines[1].set_data(t_run[sel_run], ms[sel_run])
    ax.legend(loc="upper right", fontsize=8, ncol=4)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "speed_timeline.png"), dpi=130)
    plt.close(fig)

    # ---------------- 最长的一个大符阶段
    bigs = [(a, b) for m, a, b in spans if m == "big"]
    if bigs:
        a, b = max(bigs, key=lambda x: x[1] - x[0])
        fig, ax = plt.subplots(figsize=(8, 3.8))
        sel_tr = (t_tr >= a) & (t_tr <= b)
        sel = (t_run >= a) & (t_run <= b)
        ax.plot(t_tr[sel_tr] - a, sp_tr[sel_tr], color="#222", lw=2, label="真值转速")
        ax.plot(t_run[sel] - a, ms[sel], color="#d6336c", lw=1.4, label="估计转速")
        kinds = np.array([r["model"] for r in run])[sel]
        ts = t_run[sel] - a
        if np.any(kinds == "sine"):
            ax.axvline(ts[np.argmax(kinds == "sine")], color="#868e96", ls="--", lw=1)
            ax.text(ts[np.argmax(kinds == "sine")] + 0.03, 0.15, "正弦模型接管", fontsize=8, color="#495057")
        ax.scatter(ts[fire[sel]], np.full(fire[sel].sum(), 0.05), marker="|", color="#1c7ed6", s=80, label="开火")
        hs = [h - a for h in hits_t if a <= h <= b]
        ax.scatter(hs, np.full(len(hs), -0.1), marker="v", color="#2b8a3e", s=30, label="有效命中")
        ax.set_xlabel("阶段内时间 (s)")
        ax.set_ylabel("rad/s")
        ax.set_ylim(-0.25, 2.3)
        ax.legend(fontsize=8, loc="upper right")
        ax.set_title("大能量机关：spd = a·sin(ωt) + 2.090 − a 的在线拟合")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "speed_big_zoom.png"), dpi=130)
        plt.close(fig)
    print("figures ->", args.out)


if __name__ == "__main__":
    main()
