import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import jv
from scipy.optimize import brentq
from scipy.signal import find_peaks

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.size"] = 10

LAM = 0.031
D = 1.3
F_FOC = 0.4
LEVEL = 0.707

K = 2 * np.pi / LAM
R0 = D / 2
P = 2 * F_FOC
V = 3.5 * R0 / P


def _u(th):
    return K * R0 * np.sin(th)


def _safe(u):
    u = np.array(u, dtype=float)
    u = np.where(np.abs(u) < 1e-9, 1e-9, u)
    u = np.where(np.abs(np.abs(u) - V) < 1e-7, u + 2e-7, u)
    u = np.where(np.abs(np.abs(u) - 1.5 * V) < 1e-7, u + 2e-7, u)
    return u


def _terms(u):
    t1 = 0.74 * (V * jv(1, V) * jv(0, u) - u * jv(1, u) * jv(0, V)) / (V ** 2 - u ** 2)
    t2 = 0.26 * jv(1, u) / u
    t3 = 0.25 * (u * jv(1, u) * jv(2, 1.5 * V) - 1.5 * V * jv(1, 1.5 * V) * jv(2, u)) / ((1.5 * V) ** 2 - u ** 2)
    return t1, t2, t3


NORM = 0.74 * jv(1, V) / V + 0.13


def F_H(th):
    u = _safe(_u(th))
    t1, t2, t3 = _terms(u)
    return np.cos(th / 2) ** 2 * (t1 + t2 - t3) / NORM


def F_E(th):
    u = _safe(_u(th))
    t1, t2, t3 = _terms(u)
    return np.cos(th / 2) ** 2 * (t1 + t2 + t3) / NORM


def analyse(func):
    th_deg = np.linspace(0, 90, 360001)
    th = np.radians(th_deg)
    y = func(th)
    a = np.abs(y)
    res = {}
    idx = np.where((a[:-1] >= LEVEL) & (a[1:] < LEVEL))[0][0]
    t07 = brentq(lambda x: abs(func(np.radians(x))) - LEVEL, th_deg[idx], th_deg[idx + 1], xtol=1e-12)
    res["theta07"], res["width07"] = float(t07), float(2 * t07)
    # нулі: зміна знаку F
    s = np.sign(y)
    zc = np.where(s[:-1] * s[1:] < 0)[0]
    nulls = [float(brentq(lambda x: func(np.radians(x)), th_deg[i], th_deg[i + 1], xtol=1e-12)) for i in zc]
    res["nulls"] = nulls
    mx, _ = find_peaks(a)
    res["sidelobes"] = [(float(th_deg[i]), float(a[i])) for i in mx if th_deg[i] > 0.01]
    res["f_end"] = float(a[-1])
    return res


def main():
    resH, resE = analyse(F_H), analyse(F_E)
    out = {
        "params": {"lambda": LAM, "D": D, "f": F_FOC, "k": K, "R0": R0, "p": P, "v": V,
                   "kR0": K * R0, "norm": NORM, "J1v": float(jv(1, V)), "J1v_over_v": float(jv(1, V) / V),
                   "u_eq_v_deg": float(np.degrees(np.arcsin(V / (K * R0)))),
                   "u_eq_15v_deg": float(np.degrees(np.arcsin(1.5 * V / (K * R0)))),
                   "D_over_lambda": D / LAM,
                   "kvp_ideal": float((np.pi * D / LAM) ** 2)},
        "H": resH, "E": resE,
    }
    # КСД за шириною ДС (наближено)
    wE, wH = resE["width07"], resH["width07"]
    out["params"]["D_est"] = float(41253 / (wE * wH))
    with open("results7.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    colors = {"H": "tab:orange", "E": "tab:green"}
    ls = {"H": "-", "E": "--"}
    funcs = {"H": F_H, "E": F_E}
    res = {"H": resH, "E": resE}

    def draw(ax, lo, hi, annotate):
        t = np.linspace(lo, hi, 60001)
        for k in ("H", "E"):
            ax.plot(t, np.abs(funcs[k](np.radians(t))), color=colors[k], ls=ls[k], lw=1.5,
                    label=rf"$F_{k}(\theta)$, площина {'Н' if k == 'H' else 'Е'}")
        for k in ("H", "E"):
            r = res[k]
            if r["theta07"] <= hi:
                ax.plot([r["theta07"]], [LEVEL], "o", color="red", ms=6, zorder=5)
            nz = [x for x in r["nulls"] if x <= hi]
            ax.plot(nz, [0] * len(nz), "o", color="blue", ms=3.5 if hi > 20 else 5, zorder=5)
            sl = [(a, v) for a, v in r["sidelobes"] if a <= hi]
            ax.plot([a for a, _ in sl], [v for _, v in sl], "o", color="black", ms=3.5 if hi > 20 else 5, zorder=5)
        ax.plot([], [], "o", color="red", label="рівень 0,707")
        ax.plot([], [], "o", color="blue", label="нулі (θmin)")
        ax.plot([], [], "o", color="black", label="макс. бічних пелюсток (θmax)")
        ax.axhline(LEVEL, color="red", lw=0.7, ls=":")
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.02, 1.05)
        ax.set_xlabel("θ, °")
        ax.set_ylabel("|F(θ)|")
        ax.grid(alpha=0.35)
        if annotate:
            for k, off in (("H", (10, 14)), ("E", (10, -24))):
                r = res[k]
                txt = f"{k}: ({str(round(r['theta07'], 3)).replace('.', ',')}°; 0,707)"
                ax.annotate(txt, (r["theta07"], LEVEL), xytext=off, textcoords="offset points", fontsize=8,
                            arrowprops=dict(arrowstyle="->", lw=0.6))

    # ---- лінійний графік ----
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
    draw(axs[0], 0, 90, False)
    axs[0].set_title("θ = 0…90°")
    axs[0].legend(fontsize=7.5, loc="upper right")
    draw(axs[1], 0, 6, True)
    axs[1].set_title("Збільшений фрагмент θ = 0…6°")
    fig.tight_layout()
    fig.savefig("fig7_linear.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.6))
    draw(ax, 0, 20, False)
    ax.set_ylim(-0.01, 0.4)
    ax.set_title("Бічні пелюстки, θ = 0…20° (збільшений масштаб за вертикаллю)")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig("fig7_linear_zoom.png", dpi=200)
    plt.close(fig)

    fig = plt.figure(figsize=(6.2, 5.4))
    ax = fig.add_subplot(111, projection="polar")
    t = np.radians(np.linspace(-90, 90, 72001))
    ax.plot(t, np.abs(F_H(np.abs(t))), color="tab:blue", lw=1.3, label=r"$F_H(\theta)$")
    ax.plot(t, np.abs(F_E(np.abs(t))), color="tab:red", lw=1.0, ls="--", label=r"$F_E(\theta)$")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_thetamin(-90)
    ax.set_thetamax(90)
    ax.set_rlim(0, 1.02)
    ax.set_rticks([0.2, 0.4, 0.6, 0.707, 1.0])
    ax.set_yticklabels([])
    for rr, tt in zip([0.2, 0.4, 0.6, 0.707, 1.0], ["0,2", "0,4", "0,6", "0,707", "1,0"]):
        ax.text(np.radians(4), rr, tt, fontsize=7, color="dimgray", ha="left", va="center")
    ax.set_title("ДзА (полярна система координат)", pad=10)
    ax.grid(alpha=0.4)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.0), fontsize=8)
    fig.tight_layout()
    fig.savefig("fig7_polar.png", dpi=200)
    plt.close(fig)

    print(json.dumps(out["params"], indent=1))
    for k in ("H", "E"):
        r = res[k]
        print(f"\n{k}: 2θ0,707 = {r['width07']:.4f}°  нулів: {len(r['nulls'])}, бічних: {len(r['sidelobes'])}")
        print("  перші нулі:", [round(x, 3) for x in r["nulls"][:8]])
        print("  перші бічні:", [(round(a, 3), round(v, 4)) for a, v in r["sidelobes"][:8]])
        print("  F(90°) =", round(r["f_end"], 6))


if __name__ == "__main__":
    main()