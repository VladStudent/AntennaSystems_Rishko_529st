"""
Лабораторна робота №4. Дослідження діелектричної стрижневої антени (ДСА).
Варіант 19: lambda = 3,1 см, h = 20 см.
Розрахунок нормованих ДС одно- та двострижневої ДСА в площинах Е та Н.

Модель:
  стрижень = лінійна неперервна система довжиною l з уповільненням xi:
      F_c(theta)  = sin(psi)/psi,  psi = (pi*l/lambda)*(xi - cos(theta))
  множник елементарного випромінювача (розкрив стрижня, хвиля з уповільненням xi):
      площина Е:  F1E = (1 + xi*cos(theta)) / (1 + xi)
      площина Н:  F1H = (xi + cos(theta))   / (1 + xi)
  двострижнева ДСА (стрижні в площині Н, синфазно, відстань h):
      F_2 = |cos(pi*h/lambda * sin(theta))|
  оптимальне уповільнення (умова Хансена-Вудьярда):
      xi_opt = 1 + lambda/(2*l)
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.signal import find_peaks

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.size"] = 10

# ---------------- вихідні дані (варіант 19) ----------------
LAM = 3.1          # см
H = 20.0           # см, відстань між стрижнями
L = 23.7           # см, довжина стрижня
EPS_R = 2.2
D_SER = 2.3        # см
LEVEL = 0.707

XI = 1.0 + LAM / (2.0 * L)          # оптимальний коефіцієнт уповільнення
K = 2 * np.pi / LAM


def psi(th):
    return (np.pi * L / LAM) * (XI - np.cos(th))


def fc_norm(th):
    p = psi(th)
    p0 = psi(0.0)
    return (np.sin(p) / p) / (np.sin(p0) / p0)


def f1e(th):
    return (1 + XI * np.cos(th)) / (1 + XI)


def f1h(th):
    return (XI + np.cos(th)) / (1 + XI)


def fe1(th):
    return np.abs(f1e(th) * fc_norm(th))


def fh1(th):
    return np.abs(f1h(th) * fc_norm(th))


def f2(th):
    return np.abs(np.cos(np.pi * H / LAM * np.sin(th)))


def fe2(th):
    return fe1(th)            # у площині Е множник системи = 1


def fh2(th):
    return fh1(th) * f2(th)


PATTERNS = {"E1": fe1, "H1": fh1, "E2": fe2, "H2": fh2}


def analyse(func):
    th_deg = np.linspace(0, 90, 900001)
    th = np.radians(th_deg)
    y = func(th)
    res = {}
    # ширина на рівні 0,707 (перетин зверху вниз)
    idx = np.where((y[:-1] >= LEVEL) & (y[1:] < LEVEL))[0][0]
    t07 = brentq(lambda a: func(np.radians(a)) - LEVEL, th_deg[idx], th_deg[idx + 1], xtol=1e-12)
    res["theta07"] = t07
    res["width07"] = 2 * t07
    # нулі: локальні мінімуми з нульовим значенням
    mins, _ = find_peaks(-y)
    nulls = [float(th_deg[i]) for i in mins if y[i] < 1e-4]
    if y[-1] < 1e-4:
        nulls.append(90.0)
    res["nulls"] = nulls
    # бічні пелюстки: локальні максимуми, окрім головного
    maxs, _ = find_peaks(y)
    res["sidelobes"] = [(float(th_deg[i]), float(y[i])) for i in maxs if th_deg[i] > 0.01]
    res["end90"] = float(y[-1])
    return res


def analytic_nulls():
    rod = []
    m = 1
    while True:
        c = XI - m * LAM / L
        if c < 0:
            break
        rod.append(float(np.degrees(np.arccos(c))))
        m += 1
    arr = []
    n = 0
    while True:
        s = (2 * n + 1) * LAM / (2 * H)
        if s > 1:
            break
        arr.append(float(np.degrees(np.arcsin(s))))
        n += 1
    return rod, arr


def plot_linear(ax, keys, labels, colors, res, zoom=None, annotate=True):
    xmax = 90 if zoom is None else zoom
    th_deg = np.linspace(0, xmax, 20001)
    th = np.radians(th_deg)
    styles = ["-", "--"]
    for i, (k, lab, c) in enumerate(zip(keys, labels, colors)):
        ax.plot(th_deg, PATTERNS[k](th), color=c, lw=1.8 if i == 0 else 1.4,
                ls=styles[i], label=lab)
    for i, (k, c) in enumerate(zip(keys, colors)):
        r = res[k]
        t = r["theta07"]
        if t <= xmax:
            ax.plot([t], [LEVEL], "o", color="red", ms=6, zorder=5)
            ax.plot([0, t], [LEVEL, LEVEL], ":", color="red", lw=0.8)
            ax.plot([t, t], [0, LEVEL], ":", color="red", lw=0.8)
            if annotate:
                txt = f"(0,707; {t:.2f}°)".replace(".", ",")
                off = (10, 12) if i == 0 else (10, -22)
                ax.annotate(txt, (t, LEVEL), xytext=off,
                            textcoords="offset points", fontsize=8,
                            arrowprops=dict(arrowstyle="->", lw=0.6))
        for nz in r["nulls"]:
            if nz <= xmax:
                ax.plot([nz], [0], "o", color="blue", ms=4.5, zorder=5)
        for a, v in r["sidelobes"]:
            if a <= xmax:
                ax.plot([a], [v], "o", color="black", ms=4.5, zorder=5)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.01, 1.02)
    ax.set_xlabel("θ, °")
    ax.set_ylabel("F(θ)")
    ax.grid(alpha=0.35)
    ax.minorticks_on()


def legend_extra(ax):
    from matplotlib.lines import Line2D
    h, l = ax.get_legend_handles_labels()
    h += [Line2D([], [], marker="o", color="red", ls="", ms=6),
          Line2D([], [], marker="o", color="blue", ls="", ms=5),
          Line2D([], [], marker="o", color="black", ls="", ms=5)]
    l += ["рівень 0,707", "нулі (θmin)", "макс. бічних пелюсток (θmax)"]
    ax.legend(h, l, loc="upper right", fontsize=8)


def polar(ax, keys, labels, colors, title):
    th_deg = np.linspace(-90, 90, 36001)
    th = np.radians(th_deg)
    for i, (k, lab, c) in enumerate(zip(keys, labels, colors)):
        ax.plot(th, PATTERNS[k](np.abs(th)), color=c, lw=1.8 if i == 0 else 1.3,
                ls=["-", "--"][i], label=lab)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_thetamin(-90)
    ax.set_thetamax(90)
    ax.set_rlim(0, 1)
    ax.set_title(title, pad=10)
    ax.set_rticks([0.2, 0.4, 0.6, 0.707, 1.0])
    ax.set_yticklabels([])
    for r, t in zip([0.2, 0.4, 0.6, 0.707, 1.0], ["0,2", "0,4", "0,6", "0,707", "1,0"]):
        ax.text(np.radians(4), r, t, fontsize=7, color="dimgray", ha="left", va="center")
    ax.grid(alpha=0.4)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.0), fontsize=8)


def main():
    res = {k: analyse(f) for k, f in PATTERNS.items()}
    rod_n, arr_n = analytic_nulls()

    out = {
        "params": {"lambda": LAM, "h": H, "l": L, "eps_r": EPS_R, "d_ser": D_SER,
                   "xi": XI, "k": K, "l_over_lambda": L / LAM, "h_over_lambda": H / LAM,
                   "psi0": float(psi(0.0)), "fc0_raw": float(np.sin(psi(0.0)) / psi(0.0)),
                   "kh": float(K * H)},
        "analytic_nulls_rod": rod_n,
        "analytic_nulls_array": arr_n,
        "results": res,
    }
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- Рис.: одностержнева, лінійний ----
    fig, ax = plt.subplots(figsize=(10, 5))
    plot_linear(ax, ["E1", "H1"], [r"$F_E(\theta)$, площина Е", r"$F_H(\theta)$, площина Н"],
                ["tab:green", "tab:orange"], res)
    legend_extra(ax)
    ax.set_title("Одностержнева ДСА: нормовані ДС у площинах Е та Н")
    fig.tight_layout()
    fig.savefig("fig_single_linear.png", dpi=200)
    plt.close(fig)

    # ---- Рис.: одностержнева, полярний ----
    fig = plt.figure(figsize=(6, 5.2))
    ax = fig.add_subplot(111, projection="polar")
    polar(ax, ["E1", "H1"], [r"$F_E(\theta)$", r"$F_H(\theta)$"], ["tab:red", "tab:blue"],
          "Одностержнева ДСА (полярна система)")
    fig.tight_layout()
    fig.savefig("fig_single_polar.png", dpi=200)
    plt.close(fig)

    # ---- Рис.: двостержнева, лінійний (повний + збільшений головний сектор) ----
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
    plot_linear(axs[0], ["E2", "H2"], [r"$F_E(\theta)$, площина Е", r"$F_H(\theta)$, площина Н"],
                ["tab:green", "tab:orange"], res, annotate=False)
    axs[0].set_title("Двостержнева ДСА, θ = 0…90°")
    legend_extra(axs[0])
    plot_linear(axs[1], ["E2", "H2"], [r"$F_E(\theta)$", r"$F_H(\theta)$"],
                ["tab:green", "tab:orange"], res, zoom=12, annotate=True)
    axs[1].set_title("Збільшений фрагмент θ = 0…12°")
    fig.tight_layout()
    fig.savefig("fig_double_linear.png", dpi=200)
    plt.close(fig)

    # ---- Рис.: двостержнева, полярний ----
    fig = plt.figure(figsize=(6, 5.2))
    ax = fig.add_subplot(111, projection="polar")
    polar(ax, ["E2", "H2"], [r"$F_E(\theta)$", r"$F_H(\theta)$"], ["tab:red", "tab:blue"],
          "Двостержнева ДСА (полярна система)")
    fig.tight_layout()
    fig.savefig("fig_double_polar.png", dpi=200)
    plt.close(fig)

    # ---- вивід у консоль ----
    print(json.dumps(out["params"], indent=1))
    print("нулі стрижня (аналіт.):", [round(x, 2) for x in rod_n])
    print("нулі множника системи (аналіт.):", [round(x, 2) for x in arr_n])
    for k in PATTERNS:
        r = res[k]
        print(f"\n{k}: 2θ0.707 = {r['width07']:.3f}°  (θ0.707 = {r['theta07']:.3f}°)")
        print("  нулі:", [round(x, 2) for x in r["nulls"]])
        print("  бічні:", [(round(a, 2), round(v, 4)) for a, v in r["sidelobes"]])
        print("  F(90°) =", round(r["end90"], 4))


if __name__ == "__main__":
    main()