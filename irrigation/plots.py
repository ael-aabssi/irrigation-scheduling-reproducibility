"""Figures at final physical size. No interpolation of simulation results."""

import numpy as np, pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image

D = None
out = None


def get(name):
    return pd.read_csv(D / "tables" / f"{name}.csv")


def reg(name):
    return pd.read_csv(D / "tables" / f"{name}.csv")


mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "axes.labelpad": 4,
        "xtick.major.pad": 3,
        "ytick.major.pad": 3,
        "axes.edgecolor": "#202124",
        "text.color": "#151618",
        "axes.labelcolor": "#151618",
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "hatch.linewidth": 0.55,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)
navy = "#113B58"
orange = "#9F410B"
teal = "#00655F"
dark = "#232527"
grey = "#62646B"


def output(fig, n):
    file = out / f"Fig{n}"
    fig.savefig(str(file) + ".png", dpi=600, facecolor="white")
    fig.savefig(str(file) + ".pdf", facecolor="white")
    fig.savefig(str(file) + ".eps", facecolor="white")
    plt.close(fig)
    with Image.open(str(file) + ".png") as im:
        img = im.convert("RGB")
        img.save(str(file) + ".tif", compression="tiff_lzw", dpi=(600, 600))
        img.save(str(file) + ".png", dpi=(600, 600), optimize=True)
        assert img.width in (4110, 4111)


def axes(ax, axis="y"):
    ax.grid(axis=axis, color="#DADDE0", linewidth=0.44)
    ax.set_axisbelow(True)
    ax.tick_params(length=3)


def label(ax, l):
    ax.text(0.024, 0.964, l, weight="bold", fontsize=10, transform=ax.transAxes, va="top")


def legend(fig, ax, columns):
    fig.legend(
        *ax.get_legend_handles_labels(),
        ncol=columns,
        loc="upper center",
        bbox_to_anchor=(0.5, 1),
        handlelength=2.2,
        columnspacing=1.9,
    )


def farm():
    f = get("farm_comparison")
    r = get("farm_mean").set_index("metric")["mean"]
    fig, a = plt.subplots(2, 2, figsize=(174 / 25.4, 122 / 25.4))
    fig.subplots_adjust(left=0.104, right=0.987, bottom=0.111, top=0.902, wspace=0.276, hspace=0.32)
    for i, (ax, col, yl, lim) in enumerate(
        zip(
            a.flat,
            ["T", "E", "stress", "end"],
            [
                "Transpiration (mm)",
                "Soil evaporation (mm)",
                "Days with reduced uptake",
                "End storage (mm)",
            ],
            [(375, 950), (200, 535), (95, 332), (300, 402)],
        )
    ):
        axes(ax)
        label(ax, "abcd"[i])
        for k, txt, color, m, ls in [
            ("mpc", "Seasonal MPC", navy, "o", "-"),
            ("hybrid", "PPO–MPC", orange, "s", "--"),
        ]:
            z = f[f.arm == k]
            ax.plot(
                z.cut,
                z[col],
                label=txt,
                color=color,
                marker=m,
                mfc=color if k == "mpc" else "white",
                ls=ls,
                lw=1.25,
                ms=4.3,
                mew=1.15,
            )
        ax.axhline(r[col], color=grey, lw=1.2, ls=(0, (1.5, 2)), label="Farm replay")
        ax.set(xlim=(-2, 52), xticks=[0, 10, 20, 30, 40, 50], ylabel=yl)
        if i > 1:
            ax.set_xlabel("Nominal cut (%)")
    legend(fig, a.flat[0], 3)
    output(fig, 4)


def stages():
    x = get("contrast_by_cut")
    fig, a = plt.subplots(1, 2, figsize=(174 / 25.4, 79 / 25.4), sharey=True)
    fig.subplots_adjust(left=0.092, right=0.982, top=0.865, bottom=0.176, wspace=0.10)
    for i, (ax, s, c) in enumerate(
        zip(a, ["original", "observed_cap"], ["16", format(get("T7_caps").upper.max(), ".2f")])
    ):
        f = x[x.scenario == s]
        axes(ax)
        ax.axhline(0, color=grey, lw=0.8)
        for col, label_, mk, color, ls in zip(
            ["winter", "spring", "enlarge", "mature"],
            ["Winter induction", "Spring", "Fruit enlargement", "Maturation"],
            ["o", "s", "^", "D"],
            [grey, orange, navy, teal],
            [":", (0, (5, 2)), "-", (0, (4, 1, 1, 1))],
        ):
            ax.plot(
                f.cut,
                f["delta_" + col],
                marker=mk,
                color=color,
                ls=ls,
                lw=1.28,
                ms=4.6,
                markerfacecolor="white" if col in ["spring", "mature"] else color,
                mew=1.05,
                label=label_,
            )
        ax.text(0.018, 0.96, "ab"[i], transform=ax.transAxes, fontsize=10, weight="bold", va="top")
        ax.text(0.108, 0.953, c + " mm/day", transform=ax.transAxes, va="top", fontsize=9)
        ax.set(xlim=(-2, 52), xticks=range(0, 51, 10), xlabel="Nominal cut (%)")
    a[0].set_ylabel("Transpiration difference (mm)")
    legend(fig, a[0], 4)
    output(fig, 5)


def uncertainty():
    f = get("contrast_sensitivity").set_index("scenario")
    v = get("contrast_by_fit")
    rows = [
        "original",
        "fw-20",
        "fw+20",
        "tew-20",
        "tew+20",
        "rew-20",
        "rew+20",
        "single",
        "same_day",
    ]
    names = [
        "Original",
        "Wetted fraction  −20%",
        "Wetted fraction  +20%",
        "TEW  −20%",
        "TEW  +20%",
        "REW  −20%",
        "REW  +20%",
        "Single store",
        "Same-day wetting",
    ]
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(174 / 25.4, 95 / 25.4), gridspec_kw={"width_ratios": [1.4, 1]}
    )
    fig.subplots_adjust(left=0.23, right=0.98, top=0.887, bottom=0.155, wspace=0.15)
    y = np.array([0, 1.4, 2.4, 3.8, 4.8, 6.2, 7.2, 8.6, 9.6])
    for ax, l in [(a, "a"), (b, "b")]:
        axes(ax, "x")
        ax.set(ylim=(10.22, -0.72), yticks=y)
        ax.tick_params(axis="y", length=0, pad=6)
        ax.text(0.005, 1.048, l, transform=ax.transAxes, weight="bold", fontsize=10)
    a.set(
        yticklabels=names,
        xlabel="Transpiration difference (mm)",
    )
    b.set(yticklabels=[], xlabel="Dominance count", xlim=(0, max(10, 1.2 * f.mpc_win.max())))
    a.axvline(f.loc["original", "delta_T"], ls=(0, (3, 3)), color=grey, lw=0.7)
    for t, key in zip(y, rows):
        pts = v.loc[v.scenario == key, "delta_T"]
        row = f.loc[key]
        a.hlines(t, pts.min(), pts.max(), color=navy, linewidth=1.15)
        a.scatter(pts, np.full(len(pts), t), s=11, ec=navy, fc="white", lw=0.6, zorder=3)
        a.scatter(row.delta_T, t, color=orange, s=24, marker="D", zorder=4)
        b.barh(t, row.mpc_win, color=navy, height=0.53)
        b.text(row.mpc_win + 12, t, str(int(row.mpc_win)), ha="left", va="center", fontsize=8.3)
    fig.legend(
        handles=[
            Line2D(
                [], [], marker="o", ms=4, mfc="white", color=navy, lw=0.9, label="Structure means"
            ),
            Line2D([], [], marker="D", color=orange, ms=4, lw=0, label="All pairs"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.445, 1.005),
        handlelength=1.7,
        columnspacing=1.1,
        ncol=2,
    )
    b.text(0.55, 1.042, "Seasonal MPC", transform=b.transAxes, ha="center")
    output(fig, 6)


def weather():
    z = reg("contrasts")
    f = (
        z[(z.run == "hybrid") & (z.comparator == "mpc") & (z.margin == 2)]
        .set_index("site")
        .loc[["Station", "Souss-Massa", "Haouz", "Tadla", "Triffa", "Triffa_adjusted"]]
    )
    fig, a = plt.subplots(figsize=(174 / 25.4, 97 / 25.4))
    fig.subplots_adjust(left=0.179, right=0.972, top=0.84, bottom=0.158)
    axes(a, "x")
    y = np.arange(len(f))
    a.axvline(0, c=dark, lw=0.7)
    pos = y * 0.0
    neg = y * 0.0
    for name, txt, fc, edge, hatch in [
        ("avoided_B3_evaporation_conditional_mm", "Evaporation avoided", "#BAD2E6", navy, "////"),
        ("avoided_drainage_mm", "Drainage avoided", navy, navy, None),
        ("storage_drawdown_contribution_mm", "Extra drawdown", "#F0D6BB", orange, "...."),
    ]:
        vals = f[name].values
        a.barh(
            y,
            vals,
            left=np.where(vals < 0, neg, pos),
            color=fc,
            edgecolor=edge,
            linewidth=0.7,
            hatch=hatch,
            label=txt,
            height=0.52,
        )
        pos += np.maximum(0, vals)
        neg += np.minimum(0, vals)
    assert np.allclose(pos + neg, f.delta_T_mm)
    a.scatter(
        f.delta_T_mm,
        y,
        marker="D",
        c=dark,
        edgecolors="white",
        linewidths=0.95,
        s=38,
        label="Net transpiration difference",
        zorder=5,
    )
    a.set(
        yticks=y,
        yticklabels=["Station", "Souss-Massa", "Haouz", "Tadla", "Triffa", "Triffa adjusted"],
        ylim=(5.58, -0.58),
        xlabel="Contribution to the transpiration difference (mm)",
    )
    a.tick_params(axis="y", length=0, pad=8)
    legend(fig, a, 2)
    output(fig, 7)


def learning():
    df = get("learning")
    fig, a = plt.subplots(1, 2, figsize=(174 / 25.4, 73 / 25.4), sharey=True)
    fig.subplots_adjust(left=0.094, right=0.98, top=0.865, bottom=0.195, wspace=0.098)
    from matplotlib.patches import Patch

    for i, arm in enumerate(["ppo", "hybrid"]):
        ax = a[i]
        axes(ax)
        y = df[df.arm == arm].pivot(index="steps", columns="seed", values="score")
        x = y.index / 1000.0
        ax.fill_between(
            x, y.quantile(0.25, axis=1), y.quantile(0.75, axis=1), color="#CFDEEB", lw=0
        )
        ax.plot(x, y, color=grey, lw=0.54)
        ax.plot(x, y.median(axis=1), color=navy, lw=1.7, marker="o", ms=3)
        ax.set(
            xlim=(-3, 208), xticks=[0, 50, 100, 150, 200], xlabel="Training transitions (thousands)"
        )
        label(ax, "ab"[i])
        ax.text(0.11, 0.955, ["PPO", "PPO–MPC"][i], transform=ax.transAxes, va="top")
    a[0].set_ylabel("Mean development return (mm)")
    fig.legend(
        handles=[
            Line2D([], [], lw=0.65, color=grey, label="Individual seed"),
            Patch(color="#CFDEEB", label="Interquartile range"),
            Line2D([], [], color=navy, marker="o", lw=1.7, ms=3, label="Median"),
        ],
        ncol=3,
        loc="upper center",
    )
    output(fig, "S2")


from matplotlib.patches import Rectangle, FancyArrowPatch


def site():
    f = plt.figure(figsize=(174 / 25.4, 84 / 25.4))
    ax = f.add_axes([0.01, 0.055, 0.44, 0.9])
    ax.axis("off")
    ax.text(0.02, 0.99, "a    Profile representation", weight="bold", va="top", fontsize=10)
    ax.text(
        0.02, 0.87, "Three simulated soil layers\nDaily drip irrigation", va="top", linespacing=1.36
    )
    ax.text(0.02, 0.641, "Depth", weight="bold")
    ax.text(0.43, 0.641, "Probe reading", weight="bold")
    for i, (z0, z1, z) in enumerate([(0, 45, 30), (45, 90, 60), (90, 150, 120)]):
        y = 0.595 - 0.00355 * z1
        h = 0.00355 * (z1 - z0)
        ax.add_patch(
            Rectangle(
                (0.02, y),
                0.91,
                h,
                facecolor=["#E8F1F5", "#F3F5F5", "#F8EEE7"][i],
                edgecolor="white",
            )
        )
        ax.text(0.045, y + 0.5 * h, f"{z0}–{z1} cm", va="center")
        ax.plot([0.422, 0.422], [y, y + h], lw=1.2, color=navy)
        ax.plot(0.422, 0.595 - z * 0.00355, marker="o", ms=5, color=navy)
        ax.text(0.48, 0.595 - z * 0.00355, str(z) + " cm", va="center", color=navy)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax = f.add_axes([0.565, 0.17, 0.423, 0.66])
    axes(ax)
    t = get("orchard_climate")
    ax.bar(t.month, t.rain_mm, width=0.62, color=navy, label="Rain")
    ax.plot(t.month, t.et0_station_mm, "s-", color=orange, ms=3.8, lw=1.45, label="Reference ET")
    ax.set(
        xticks=np.arange(1, 13),
        xticklabels=list("JFMAMJJASOND"),
        ylabel="Mean monthly total (mm)",
        xlabel="Calendar month",
        xlim=(0.3, 12.7),
        ylim=(0, t.et0_station_mm.max() * 1.14),
    )
    ax.text(
        -0.12,
        1.167,
        "b    Station weather, 2021–2024",
        transform=ax.transAxes,
        weight="bold",
        fontsize=10,
        va="top",
    )
    ax.legend(
        ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.098), columnspacing=1.4, handlelength=1.6
    )
    output(f, 1)


def pathway():
    f = plt.figure(figsize=(174 / 25.4, 115 / 25.4))
    ax = f.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set(xlim=(0, 100), ylim=(0, 100))

    def box(x, y, w, h, txt, edge=navy, fill="#F3F7FA", size=8.8, strong=False):
        ax.add_patch(Rectangle((x, y), w, h, ec=edge, fc=fill, lw=0.85))
        ax.text(
            x + w / 2,
            y + h / 2,
            txt,
            fontsize=size,
            ha="center",
            va="center",
            color=dark,
            weight="bold" if strong else "normal",
            linespacing=1.2,
        )

    def path(x, y, X, Y):
        ax.add_patch(
            FancyArrowPatch((x, y), (X, Y), arrowstyle="-|>", color=dark, lw=0.9, mutation_scale=10)
        )

    def seg(x, y, X, Y):
        ax.plot([x, X], [y, Y], color=dark, lw=0.9)

    box(
        2,
        83,
        91,
        15,
        "Morning information   •   Stage, remaining quota, recent doses and weather\nSoil water through yesterday   •   Three-day forecast from yesterday’s weather",
        strong=True,
    )
    for x, h, t in [
        (2, "Farm-derived rules", "Monthly profile or Kc\nand previous rain"),
        (33, "Seasonal MPC", "Search three days\nagainst a seasonal target"),
        (64, "PPO and hybrid", "Propose 0–2 times\nthe reference dose"),
    ]:
        c = x + 14.5
        path(c, 83, c, 76)
        box(x, 58, 29, 18, h + "\n" + t, size=8.5)
        path(c, 58, c, 51)
    box(
        2,
        35,
        91,
        16,
        "Daily dose   •   Rain rule, minimum pulse, capacity and remaining quota\nMPC searches feasible doses. The hybrid also pays for revising the proposal.\nThe other policies use the closest feasible depth.",
        edge=teal,
        fill="#EDF6F4",
    )
    path(47.5, 35, 47.5, 28)
    box(
        2,
        12,
        91,
        16,
        "Simulated orchard   •   Fitted soil and crop parameters, actual daily weather\nTranspiration, soil evaporation, drainage and end-of-day storage",
        edge=orange,
        fill="#FAF2EC",
        strong=True,
    )
    seg(93, 20, 97, 20)
    seg(97, 20, 97, 90.5)
    path(97, 90.5, 93, 90.5)
    ax.text(
        47.5,
        5.6,
        "Next morning   •   Add probe error, restore missing values and filter the readings.",
        ha="center",
        color=dark,
    )
    output(f, 2)


def profiles():
    t = get("monthly_profiles")
    t = t[t.period.str.startswith("2024")]
    f, a = plt.subplots(2, 2, figsize=(174 / 25.4, 119 / 25.4))
    f.subplots_adjust(left=0.113, right=0.98, top=0.857, bottom=0.115, hspace=0.43, wspace=0.31)
    for j, (ax, obs, tar, model, yl) in enumerate(
        zip(
            a.flat,
            ["ETc_original", "raw_theta_30", "raw_theta_60", "raw_theta_120"],
            ["ETc_target", "theta_30", "theta_60", "theta_120"],
            ["eta_mm", "theta_L1", "theta_L2", "theta_L3"],
            ["ET (mm/day)", "30 cm (m³/m³)", "60 cm (m³/m³)", "120 cm (m³/m³)"],
        )
    ):
        axes(ax)
        x = np.arange(1, 13)
        g = t.groupby("period")
        ax.fill_between(
            x, g[model].min(), g[model].max(), facecolor="#DFE9EF", label="Range of simulations"
        )
        for k, l, sty, color in [
            (obs, "Recorded", "o:", dark),
            (tar, "Corrected median", "s--", orange),
            (model, "B3 median", "^-", navy),
        ]:
            ax.plot(
                x,
                g[k].median(),
                sty,
                color=color,
                lw=1.2,
                ms=3.7,
                label=l,
                mfc="white" if k == tar else color,
                mew=0.85,
            )
        ax.text(-0.16, 1.04, "abcd"[j], transform=ax.transAxes, weight="bold", fontsize=10)
        ax.set(xticks=x, xticklabels=list("JFMAMJJASOND"), xlim=(0.7, 12.3), ylabel=yl)
        if j > 1:
            ax.set_xlabel("Month in 2024")
    legend(f, a.flat[0], 2)
    output(f, 3)


def storms():
    t = get("rain_windows")
    f, ax = plt.subplots(figsize=(174 / 25.4, 82 / 25.4))
    f.subplots_adjust(left=0.115, right=0.98, top=0.82, bottom=0.23)
    axes(ax)
    x = np.arange(t.date.nunique())
    g = t.groupby("date")
    for val, name, c, s, dx in [
        ("raw_st", "Recorded", dark, "o", -0.22),
        ("probe_storage_mm", "Corrected", orange, "s", 0),
        ("storage_mm", "B3", navy, "^", 0.22),
    ]:
        m = g[val].median()
        ax.errorbar(
            x + dx,
            m,
            yerr=np.vstack([m - g[val].min(), g[val].max() - m]),
            label=name,
            color=c,
            fmt=s,
            ms=5,
            capsize=3,
            lw=1.0,
        )
    ax.axhline(0, color=grey, linewidth=0.7)
    ax.set(
        xticks=x,
        xticklabels=[pd.Timestamp(k).strftime("%d %b\n%Y") for k in m.index],
        ylabel="Storage change (mm)",
        xlim=(-0.6, len(x) - 0.4),
    )
    legend(f, ax, 3)
    output(f, "S1")


def plot(work, demo):
    global D, out
    D = work
    out = work / "figures"
    out.mkdir(exist_ok=True)
    if demo:
        z = get("S1_period_budget").iloc[0]
        f, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        cols = ["winter", "spring", "enlarge", "mature"]
        y = [z["delta_" + k] for k in cols]
        ax.bar(
            ["Winter", "Spring", "Enlargement", "Maturation"],
            y,
            color=[navy if v >= 0 else orange for v in y],
        )
        ax.axhline(0, color=dark, lw=0.85)
        ax.set_ylabel("Hybrid minus seasonal MPC, transpiration (mm)")
        ax.set_title("Synthetic example only  ·  One simulated season")
        f.savefig(out / "synthetic.png", dpi=200)
        plt.close(f)
        return
    site()
    pathway()
    profiles()
    if (D / "tables/rain_windows.csv").stat().st_size > 8:
        storms()
    learning()
    farm()
    stages()
    uncertainty()
    weather()
