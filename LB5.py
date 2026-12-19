import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.signal import find_peaks

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.size"] = 10

LAM = 3.1
N = 14
L_SL = 1.6
D = 2.0
A_WG = 2.3
LEVEL = 0.707

K = 2 * np.pi / LAM
LAM_V = LAM / np.sqrt(1 - (LAM / (2 * A_WG)) ** 2)
BETA = 2 * np.pi / LAM_V
DELTA = np.pi - BETA * D


def f1(th):
    a = K * L_SL / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        v = (np.cos(a * np.sin(th)) - np.cos(a)) / ((1 - np.cos(a)) * np.cos(th))
    return np.nan_to_num(v, nan=0.0)


def psi(th):
    return K * D * np.sin(th) + DELTA


def fc(th):
    p = psi(th)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.sin(N * p / 2) / (N * np.sin(p / 2))
    v = np.where(np.abs(np.sin(p / 2)) < 1e-12, 1.0, v)
    return v


_TH = np.radians(np.linspace(-90, 90, 1800001))
FMAX = float(np.max(np.abs(f1(_TH) * fc(_TH))))


def fh(th):
    return np.abs(f1(th) * fc(th)) / FMAX


def fe(th):
    return np.ones_like(np.asarray(th, dtype=float))


def analyse():
    th_deg = np.linspace(-90, 90, 1800001)
    th = np.radians(th_deg)
    y = fh(th)
    i0 = int(np.argmax(y))
    res = {"theta0": float(th_deg[i0]), "fmax_raw": FMAX}
    g = lambda a: float(fh(np.radians(a)) - LEVEL)
    j = i0
    while y[j] > LEVEL:
        j -= 1
    left = brentq(g, th_deg[j], th_deg[j + 1], xtol=1e-12)
    j = i0
    while y[j] > LEVEL:
        j += 1
    right = brentq(g, th_deg[j - 1], th_deg[j], xtol=1e-12)
    res["left07"], res["right07"], res["width07"] = float(left), float(right), float(right - left)
    mins, _ = find_peaks(-y)
    nulls = [float(th_deg[i]) for i in mins if y[i] < 1e-4]
    nulls += [-90.0, 90.0]            # F1(+-90 deg) = 0
    res["nulls"] = sorted(nulls)
    maxs, _ = find_peaks(y)
    res["maxima"] = [(float(th_deg[i]), float(y[i])) for i in maxs]
    res["sidelobes"] = [(float(th_deg[i]), float(y[i])) for i in maxs if i != i0]
    return res


def analytic_nulls():
    out = []
    for m in range(-N, N + 1):
        if m % N == 0:
            continue
        s = (2 * np.pi * m / N - DELTA) / (K * D)
        if abs(s) <= 1:
            out.append((m, float(np.degrees(np.arcsin(s)))))
    return sorted(out, key=lambda t: t[1])


def main():
    r = analyse()
    an = analytic_nulls()
    out = {
        "params": {"lambda": LAM, "N": N, "l": L_SL, "d": D, "a": A_WG, "k": K,
                   "lambda_v": LAM_V, "beta": BETA, "beta_d": BETA * D, "delta": DELTA,
                   "k_d": K * D, "kl2": K * L_SL / 2, "cos_kl2": float(np.cos(K * L_SL / 2)),
                   "d_over_lambda": D / LAM, "l_over_lambda": L_SL / LAM,
                   "sin_theta0": -DELTA / (K * D), "theta0_analytic": float(np.degrees(np.arcsin(-DELTA / (K * D)))),
                   "lambda_v_half": LAM_V / 2},
        "analytic_nulls": an,
        "H": r,
    }
    with open("results5.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
    for ax, (lo, hi), ttl in zip(axs, [(-90, 90), (-15, 15)], ["θ = −90…+90°", "Збільшений фрагмент θ = −15…+15°"]):
        t = np.linspace(lo, hi, 40001)
        ax.plot(t, fh(np.radians(t)), color="tab:orange", lw=1.6, label=r"$F_H(\theta)$, площина Н")
        ax.plot(t, fe(np.radians(t)), color="tab:green", lw=1.6, ls="--", label=r"$F_E(\theta)$, площина Е")
        ax.plot([r["left07"], r["right07"]], [LEVEL, LEVEL], "o", color="red", ms=6, zorder=5, label="рівень 0,707")
        ax.plot([r["left07"], r["right07"]], [LEVEL, LEVEL], ":", color="red", lw=0.9)
        for a in (r["left07"], r["right07"]):
            ax.plot([a, a], [0, LEVEL], ":", color="red", lw=0.8)
        nz = [a for a in r["nulls"] if lo <= a <= hi]
        ax.plot(nz, [0] * len(nz), "o", color="blue", ms=4.5, zorder=5, label="нулі (θmin)")
        sl = [(a, v) for a, v in r["sidelobes"] if lo <= a <= hi]
        ax.plot([a for a, _ in sl], [v for _, v in sl], "o", color="black", ms=4.5, zorder=5, label="макс. бічних пелюсток (θmax)")
        ax.plot([r["theta0"]], [1], "o", color="purple", ms=5, zorder=5, label="головний максимум")
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.02, 1.05)
        ax.set_xlabel("θ, °")
        ax.set_ylabel("F(θ)")
        ax.grid(alpha=0.35)
        ax.set_title(ttl)
    axs[1].annotate(f"({str(round(r['left07'], 2)).replace('.', ',')}°; 0,707)", (r["left07"], LEVEL),
                    xytext=(-95, -30), textcoords="offset points", fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.6))
    axs[1].annotate(f"({str(round(r['right07'], 2)).replace('.', ',')}°; 0,707)", (r["right07"], LEVEL),
                    xytext=(15, 22), textcoords="offset points", fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.6))
    axs[0].legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig("fig5_linear.png", dpi=200)
    plt.close(fig)

    fig = plt.figure(figsize=(6.2, 5.4))
    ax = fig.add_subplot(111, projection="polar")
    t = np.radians(np.linspace(-90, 90, 36001))
    ax.plot(t, fh(t), color="tab:blue", lw=1.8, label=r"$F_H(\theta)$")
    ax.plot(t, fe(t), color="tab:red", lw=1.4, ls="--", label=r"$F_E(\theta)$")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_thetamin(-90)
    ax.set_thetamax(90)
    ax.set_rlim(0, 1.02)
    ax.set_rticks([0.2, 0.4, 0.6, 0.707, 1.0])
    ax.set_yticklabels([])
    for rr, tt in zip([0.2, 0.4, 0.6, 0.707, 1.0], ["0,2", "0,4", "0,6", "0,707", "1,0"]):
        ax.text(np.radians(4), rr, tt, fontsize=7, color="dimgray", ha="left", va="center")
    ax.set_title("ХвЩА (полярна система координат)", pad=10)
    ax.grid(alpha=0.4)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.0), fontsize=8)
    fig.tight_layout()
    fig.savefig("fig5_polar.png", dpi=200)
    plt.close(fig)

    p = out["params"]
    print(json.dumps(p, indent=1))
    print("аналіт. нулі:", [(m, round(a, 2)) for m, a in an])
    print("головний max:", round(r["theta0"], 3), "ширина:", round(r["width07"], 3),
          "(", round(r["left07"], 3), ";", round(r["right07"], 3), ")")
    print("нулі:", [round(a, 2) for a in r["nulls"]])
    print("бічні:", [(round(a, 2), round(v, 4)) for a, v in r["sidelobes"]])


if __name__ == "__main__":
    main()