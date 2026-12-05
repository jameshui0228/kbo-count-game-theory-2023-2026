#!/usr/bin/env python3
"""
Authentic Python / Matplotlib Data-Analyst Figures for KBO Count Game Theory & Markov Chain (2023-2026).
Clean Tufte / FanGraphs / MLB R&D aesthetic — zero AI callout boxes, zero smart-quote clutter.
Outputs 240-DPI PNG + crisp SVG to KU_SDA_매거진_KBO카운트게임이론/charts/.
"""
import json
import os
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
from matplotlib.colors import TwoSlopeNorm
from matplotlib import font_manager

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRATCH = REPO_ROOT / "outputs" / "data"
FONTS_DIR = pathlib.Path(os.environ.get("PRETENDARD_FONT_DIR", "./fonts"))
OUT_DIR = REPO_ROOT / "magazine" / "charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for ttf in sorted(FONTS_DIR.glob("Pretendard-*.ttf")):
    font_manager.fontManager.addfont(str(ttf))

plt.rcParams.update({
    "font.family": "Pretendard",
    "axes.unicode_minus": False,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#4B5563",
    "axes.linewidth": 0.8,
    "xtick.color": "#4B5563",
    "ytick.color": "#4B5563",
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "text.color": "#1A1D24",
    "grid.color": "#E5E9F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "svg.fonttype": "path",
})

BLUE = "#0E5A8A"        # Pitcher-favorable / Optimal
NAVY = "#1E2D44"        # Deep structural dark
BRICK = "#B83B33"       # Batter-favorable / Penalty
AMBER = "#C67B1E"       # Secondary highlight
SLATE = "#64748B"       # Muted annotation
GREY = "#94A3B8"
LIGHT_GREY = "#CBD5E1"

data = json.loads((SCRATCH / "kbo_count_gametheory_verified.json").read_text(encoding="utf-8"))


def clean_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(direction="out", length=3.5, width=0.8, colors="#4B5563")
    if grid_axis:
        ax.grid(True, axis=grid_axis, zorder=0)
        ax.set_axisbelow(True)


def save_fig(fig, name: str):
    png_p = OUT_DIR / f"{name}.png"
    svg_p = OUT_DIR / f"{name}.svg"
    fig.savefig(png_p, dpi=240, bbox_inches="tight", pad_inches=0.18, facecolor="#FFFFFF")
    fig.savefig(svg_p, bbox_inches="tight", pad_inches=0.18, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved {name}: {png_p.stat().st_size//1024} KB (PNG) / {svg_p.stat().st_size//1024} KB (SVG)")


# ==============================================================================
# FIG 1: 12-State Absorbing Markov Count-Value Heatmap + Count Leverage Spread
# ==============================================================================
def build_fig1():
    fig = plt.figure(figsize=(10.8, 5.1))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.05, 1.15], wspace=0.28)

    # (a) 4x3 Count-Value Heatmap (Balls 0..3 rows x Strikes 0..2 cols)
    ax1 = fig.add_subplot(gs[0])
    cnts = {(r["balls"], r["strikes"]): r for r in data["markov_counts"]}
    mat = np.zeros((4, 3))
    for b in range(4):
        for s in range(3):
            mat[b, s] = cnts[(b, s)]["woba"]

    norm = TwoSlopeNorm(vmin=0.19, vcenter=0.330, vmax=0.58)
    im = ax1.imshow(mat, cmap="RdBu_r", norm=norm, aspect="auto")

    for b in range(4):
        for s in range(3):
            r = cnts[(b, s)]
            val = r["woba"]
            txt_col = "#FFFFFF" if (val < 0.245 or val > 0.485) else "#111827"
            sub_col = "#E2E8F0" if txt_col == "#FFFFFF" else "#475569"
            ax1.text(s, b - 0.11, f".{int(round(val*1000)):03d}", ha="center", va="center",
                     fontsize=11.5, fontweight="bold", color=txt_col)
            ax1.text(s, b + 0.19, f"K {r['k_pct']:.0f}% · BB {r['bb_pct']:.0f}%", ha="center", va="center",
                     fontsize=7.6, color=sub_col)

    ax1.set_xticks([0, 1, 2])
    ax1.set_xticklabels(["0 스트라이크", "1 스트라이크", "2 스트라이크"], fontsize=9.0, fontweight="bold")
    ax1.set_yticks([0, 1, 2, 3])
    ax1.set_yticklabels(["0 볼", "1 볼", "2 볼", "3 볼"], fontsize=9.0, fontweight="bold")
    ax1.tick_params(length=0)
    for sp in ax1.spines.values():
        sp.set_visible(False)
    # Crisp white cell separators
    ax1.set_xticks(np.arange(-0.5, 3, 1), minor=True)
    ax1.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    ax1.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=2.0)
    ax1.tick_params(which="minor", length=0)
    ax1.set_title("(a) 12개 카운트별 기대 최종 wOBA (마르코프 균형)", loc="left", fontsize=10.4, fontweight="bold", pad=10)

    # (b) Count Leverage Decomposition: Strike Reward (-ΔwOBA) vs Ball Penalty (+ΔwOBA)
    ax2 = fig.add_subplot(gs[1])
    clean_ax(ax2, "x")
    recs = sorted(data["markov_counts"], key=lambda x: x["spread"])
    y_pos = np.arange(len(recs))
    d_strike = [r["delta_strike"] * 1000 for r in recs]  # negative (pitcher gain)
    d_ball = [r["delta_ball"] * 1000 for r in recs]      # positive (batter gain)

    ax2.barh(y_pos, d_strike, height=0.62, color=BLUE, alpha=0.88, label="스트라이크 (투수 이득)", zorder=3)
    ax2.barh(y_pos, d_ball, height=0.62, color=BRICK, alpha=0.85, label="볼 (타자 이득)", zorder=3)
    ax2.axvline(0, color="#334155", lw=1.0, zorder=4)

    for i, r in enumerate(recs):
        sp_p = int(round(r["spread"] * 1000))
        ax2.text(r["delta_ball"] * 1000 + 10, i, f"격차 {sp_p}p", va="center", ha="left",
                 fontsize=8.0, fontweight="bold" if r["count"] in ("3-2", "2-2", "0-2", "0-0") else "normal",
                 color=NAVY if r["count"] in ("3-2", "2-2", "0-2", "0-0") else SLATE)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r["count"] for r in recs], fontsize=8.8)
    for lbl in ax2.get_yticklabels():
        if lbl.get_text() in ("3-2", "2-2", "0-2", "0-0"):
            lbl.set_fontweight("bold")
    ax2.set_xlim(-430, 415)
    ax2.set_xticks([-400, -200, 0, 200, 300])
    ax2.set_xticklabels(["-400p", "-200p", "0", "+200p", "+300p"])
    ax2.set_xlabel("1구 판정에 따른 기대 wOBA 변화 (×1000)", fontsize=8.6, color=SLATE)
    ax2.set_title("(b) 카운트별 1구 레버리지 분해 (볼 대 스트라이크)", loc="left", fontsize=10.4, fontweight="bold", pad=20)
    ax2.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.055), ncol=2, fontsize=7.8, handletextpad=0.35, columnspacing=0.9)

    fig.suptitle("KBO 12개 카운트 마르코프 기대가치 행렬 (2023–2026, 882,837구)",
                 x=0.06, y=1.04, ha="left", fontsize=13.3, fontweight="bold", color="#111827")
    fig.text(0.06, 0.97, "흡수 마르코프 기본행렬 (I−Q)⁻¹R은 실측 최종 wOBA와 최대 오차 .002로 일치하며, 초구(0-0) 1구만으로도 94p 격차가 갈린다.",
             ha="left", fontsize=9.1, color=SLATE)
    fig.text(0.06, -0.025, "자료: 2023–2026 KBO 정규시즌 223,645 정규화 타석(882,837구). 0-0 기대 잔여 투구수 3.92구, 0-2 2.51구, 3-2 1.40구.",
             ha="left", fontsize=7.9, color="#94A3B8")
    save_fig(fig, "fig1_markov_count_value_matrix")


# ==============================================================================
# FIG 2: 0-2 Count 2D Spatial Expected-wOBA Surface + Radial Optimization Curve
# ==============================================================================
def build_fig2():
    fig = plt.figure(figsize=(11.2, 5.25))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.08, 1.12], wspace=0.40)

    # (a) 2D Kernel-Smoothed Expected wOBA Surface on 0-2 + Actual Pitch Density Contours
    ax1 = fig.add_subplot(gs[0])
    surf = data["count_02"]["surface_2d"]
    gx = np.array(surf["gx"])
    gz = np.array(surf["gz"])
    W = np.array([[np.nan if v is None else v for v in row] for row in surf["woba_grid"]], dtype=float)
    D = np.array(surf["dens_grid"], dtype=float)

    norm = TwoSlopeNorm(vmin=0.175, vcenter=0.212, vmax=0.285)
    im = ax1.contourf(gx, gz, W, levels=np.linspace(0.175, 0.285, 15), cmap="RdBu_r", norm=norm, extend="both", zorder=1)
    # Actual pitch density contours (where KBO pitchers actually throw at 0-2!)
    cs = ax1.contour(gx, gz, D, levels=[0.20, 0.45, 0.70, 0.88], colors="#111827", linewidths=0.95, alpha=0.72, linestyles="-", zorder=3)
    ax1.clabel(cs, fmt={0.20: "20%", 0.45: "45%", 0.70: "70%", 0.88: "밀집"}, fontsize=7.0, inline=True)

    # Strike zone box ([-0.83, +0.83] ft x [0, 1] norm_z) & 10cm Shadow outer perimeter
    sz_rect = patches.Rectangle((-0.83, 0.0), 1.66, 1.0, lw=1.8, ec="#111827", fc="none", ls="--", zorder=4)
    ax1.add_patch(sz_rect)
    sh_rect = patches.Rectangle((-1.16, -0.20), 2.32, 1.40, lw=1.0, ec=BLUE, fc="none", ls=":", zorder=4)
    ax1.add_patch(sh_rect)

    ax1.text(0.0, 0.50, "한복판\n.256", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#FFFFFF", zorder=5)
    ax1.text(-1.02, 0.52, "몸쪽\n.165", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#FFFFFF", zorder=5)
    ax1.text(1.38, -0.44, "낭비 유인구(>30cm)\n23.4% 집중 · .224", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#111827",
             bbox=dict(boxstyle="square,pad=0.18", fc="#FFFFFF", ec="none", alpha=0.78), zorder=5)

    cbar = fig.colorbar(im, ax=ax1, fraction=0.042, pad=0.025)
    cbar.set_label("기대 wOBA", fontsize=8.0, color=SLATE)
    cbar.set_ticks([0.18, 0.20, 0.22, 0.25, 0.28])
    cbar.set_ticklabels([".180", ".200", ".220", ".250", ".280"])
    cbar.ax.tick_params(labelsize=7.8)

    ax1.set_xlim(-1.50, 1.80)
    ax1.set_ylim(-0.62, 1.50)
    ax1.set_xlabel("좌우 위치 (ft · −몸쪽 / +바깥쪽, 점선=ABS 존)", fontsize=8.4, color=SLATE)
    ax1.set_ylabel("정규화 존 높이 (0=하단, 1=상단)", fontsize=8.4, color=SLATE)
    ax1.set_title("(a) 0-2 카운트 2D 기대 wOBA 곡면과 실제 투구 밀도", loc="left", fontsize=10.3, fontweight="bold", pad=10)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # (b) Fine-Grained Radial Optimization Curve + Actual Pitch Share Bars (Dual Axis)
    ax2 = fig.add_subplot(gs[1])
    clean_ax(ax2, "y")
    rad = data["count_02"]["radial_profile"]
    x = np.arange(len(rad))
    wobas = np.array([r["woba"] for r in rad])
    ses = np.array([r["se"] for r in rad])
    shares = np.array([r["share_pct"] for r in rad])
    swings = np.array([r["swing_pct"] for r in rad])
    labels = ["한복판", "경계 안", "0–5cm", "5–10cm", "10–15cm", "15–20cm", "20–30cm", "30cm+"]

    # Subtle background bars for actual KBO pitch allocation share (%)
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["left"].set_visible(False)
    ax2_r.spines["right"].set_color("#CBD5E1")
    bar_cols = [LIGHT_GREY]*7 + ["#E5B5B1"]
    ax2_r.bar(x, shares, width=0.56, color=bar_cols, alpha=0.45, zorder=1)
    ax2_r.set_ylim(0, 60)
    ax2_r.set_yticks([0, 10, 20, 30])
    ax2_r.set_yticklabels(["0%", "10%", "20%", "30%"], fontsize=8.0, color="#94A3B8")
    ax2_r.set_ylabel("실제 KBO 0-2 투구 비중 (%)", fontsize=8.2, color="#94A3B8")

    ax2.set_zorder(ax2_r.get_zorder() + 1)
    ax2.patch.set_visible(False)

    ax2.fill_between(x, wobas - 1.96 * ses, wobas + 1.96 * ses, color=BLUE, alpha=0.14, zorder=2)
    ax2.plot(x, wobas, color=NAVY, lw=2.2, marker="o", ms=5.8, mfc="#FFFFFF", mec=NAVY, mew=1.6, zorder=4)
    # Highlight global minimum (0-5cm) & extreme waste (30cm+)
    ax2.scatter([2], [wobas[2]], s=86, color=BLUE, edgecolors="#FFFFFF", linewidths=1.2, zorder=5)
    ax2.scatter([7], [wobas[7]], s=86, color=BRICK, edgecolors="#FFFFFF", linewidths=1.2, zorder=5)
    ax2.scatter([0], [wobas[0]], s=68, color=BRICK, edgecolors="#FFFFFF", linewidths=1.0, zorder=5)

    ax2.annotate(f"최적점 .186\n(스윙 {swings[2]:.0f}%)", xy=(2, wobas[2]), xytext=(2.45, 0.163),
                 ha="center", fontsize=8.3, fontweight="bold", color=BLUE,
                 arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.9))
    ax2.annotate(f"과잉 낭비 .224\n(비중 23.4% · 스윙 9%)", xy=(7, wobas[7]), xytext=(5.55, 0.246),
                 ha="center", fontsize=8.2, fontweight="bold", color=BRICK,
                 arrowprops=dict(arrowstyle="-", color=BRICK, lw=0.9))
    ax2.text(0.12, wobas[0] + 0.008, ".256", fontsize=8.2, fontweight="bold", color=BRICK, ha="left")
    ax2.text(1.0, wobas[1] - 0.013, ".201", fontsize=8.0, color=NAVY, ha="center")

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.0, rotation=18, ha="right")
    ax2.set_ylim(0.155, 0.278)
    ax2.set_yticks([0.16, 0.18, 0.20, 0.22, 0.24, 0.26])
    ax2.set_yticklabels([".160", ".180", ".200", ".220", ".240", ".260"])
    ax2.set_ylabel("최종 타석 기대 wOBA (95% 신뢰구간)", fontsize=8.5, color=SLATE)
    ax2.set_title("(b) 존 경계 이탈 거리별 U자형 최적화 곡선과 투구 비중", loc="left", fontsize=10.3, fontweight="bold", pad=10)

    fig.suptitle("0-2 카운트의 역설: 0–5cm 섀도우존이 최적점(.186), 30cm+ 낭비구는 +39p 손해",
                 x=0.06, y=1.04, ha="left", fontsize=13.2, fontweight="bold", color="#111827")
    fig.text(0.06, 0.97, "KBO 투수는 0-2의 54.4%를 존 밖 10cm 초과(23.4%는 30cm 초과)로 빼지만, 투수 고정효과 통제 후에도 0–5cm 섀도우가 -36p 유리하다(p=0.000001).",
             ha="left", fontsize=8.9, color=SLATE)
    fig.text(0.06, -0.025, "자료: 2023–2026 KBO 0-2 카운트 55,832구. 좌측 등고선은 실제 투구 밀도(포수 시점 좌우 타자 대칭 변환: +바깥쪽, -몸쪽).",
             ha="left", fontsize=7.9, color="#94A3B8")
    save_fig(fig, "fig2_02_count_2d_optimal_surface")


# ==============================================================================
# FIG 3: Pitch-Type Stratification (Left) & Batter Game Theory at 0-0 / 3-0 (Right)
# ==============================================================================
def build_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.9), gridspec_kw={"wspace": 0.30, "width_ratios": [1.0, 1.12]})

    # (a) Confounder Check: 0-2 Shadow vs Waste Stratified by Pitch Type
    clean_ax(ax1, "x")
    pts = data["count_02"]["pitch_type_check"]
    y = np.arange(len(pts))[::-1]
    pt_names = ["패스트볼\n(포심·싱커·커터)", "브레이킹\n(슬라이더·커브)", "오프스피드\n(체인지·포크)"]

    for idx_r, r in enumerate(pts):
        yi = y[idx_r]
        w_sh, w_wa, w_ie, w_ht = r["shadow_woba"], r["waste_woba"], r["in_edge_woba"], r["heart_woba"]
        ax1.plot([min(w_sh, w_ie), w_ht], [yi, yi], color="#E2E8F0", lw=1.6, zorder=1)
        ax1.plot([w_sh, w_wa], [yi, yi], color="#DCA39E" if r["p_shadow_vs_waste"] < 0.05 else "#CBD5E1", lw=3.0, zorder=2)

        ax1.scatter(w_ie, yi, s=56, marker="s", color="#475569", edgecolors="#FFFFFF", linewidths=0.9,
                    label="존 경계 안" if idx_r == 0 else None, zorder=4)
        ax1.scatter(w_sh, yi, s=74, marker="o", color=BLUE, edgecolors="#FFFFFF", linewidths=1.0,
                    label="섀도우 (0–10cm)" if idx_r == 0 else None, zorder=5)
        ax1.scatter(w_wa, yi, s=74, marker="o", color=BRICK, edgecolors="#FFFFFF", linewidths=1.0,
                    label="낭비구 (>10cm)" if idx_r == 0 else None, zorder=5)
        ax1.scatter(w_ht, yi, s=50, marker="D", color=AMBER, edgecolors="#FFFFFF", linewidths=0.8,
                    label="한복판 (실투)" if idx_r == 0 else None, zorder=4)

        diff_p = int(round((w_wa - w_sh) * 1000))
        p_txt = "p<0.0001" if r["p_shadow_vs_waste"] < 0.0001 else f"p={r['p_shadow_vs_waste']:.2f}"
        ax1.text((w_sh + w_wa) / 2, yi + 0.22, f"{diff_p:+d}p ({p_txt})", ha="center", va="bottom",
                 fontsize=8.0, fontweight="bold" if r["p_shadow_vs_waste"] < 0.05 else "normal",
                 color=BRICK if r["p_shadow_vs_waste"] < 0.05 else SLATE)
        ax1.text(w_ht + 0.004, yi, f".{int(round(w_ht*1000)):03d}", va="center", ha="left", fontsize=7.8, color="#8A530D")
        ax1.text(min(w_sh, w_ie) - 0.004, yi, f".{int(round(min(w_sh, w_ie)*1000)):03d}", va="center", ha="right", fontsize=7.9, fontweight="bold", color=BLUE)

    ax1.set_yticks(y)
    ax1.set_yticklabels(pt_names, fontsize=8.6, fontweight="bold")
    ax1.set_xlim(0.168, 0.285)
    ax1.set_ylim(-0.55, 2.75)
    ax1.set_xticks([0.18, 0.20, 0.22, 0.24, 0.26, 0.28])
    ax1.set_xticklabels([".180", ".200", ".220", ".240", ".260", ".280"])
    ax1.set_xlabel("0-2 구종별 최종 기대 wOBA (낮을수록 투수 유리)", fontsize=8.4, color=SLATE)
    ax1.set_title("(a) 구종 통제 검증: 낭비구 손해는 패스트볼(+31p)에 집중", loc="left", fontsize=10.1, fontweight="bold", pad=16)
    ax1.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.02, 1.03), ncol=2, fontsize=7.7, handletextpad=0.3, columnspacing=0.8)

    # (b) Symmetric Batter Game Theory: Swing vs Take ΔwOBA across 0-0, 2-0, 3-1, 3-0
    clean_ax(ax2, "x")
    bgt = data["batter_game_theory"]
    cnt_order = ["0-0", "2-0", "3-1", "3-0"]
    y_c = np.arange(len(cnt_order))[::-1]
    bar_h = 0.24

    for idx_c, c_lbl in enumerate(cnt_order):
        yi = y_c[idx_c]
        rows = {r["loc"]: r for r in bgt[c_lbl]}
        d_ht = rows["1_한복판(Heart)"]["swing_minus_take"] * 1000
        d_ed = rows["2_존경계안(Edge)"]["swing_minus_take"] * 1000
        d_bl = rows["3_존밖(Ball)"]["swing_minus_take"] * 1000
        sw_ht = rows["1_한복판(Heart)"]["swing_pct"]

        ax2.barh(yi + bar_h, d_ht, height=bar_h * 0.88, color=BLUE, alpha=0.90,
                 label="한복판 스윙 이득" if idx_c == 0 else None, zorder=3)
        ax2.barh(yi, d_ed, height=bar_h * 0.88, color="#64748B", alpha=0.75,
                 label="존 경계 안 스윙" if idx_c == 0 else None, zorder=3)
        ax2.barh(yi - bar_h, d_bl, height=bar_h * 0.88, color=BRICK, alpha=0.88,
                 label="존 밖 볼 스윙 손해" if idx_c == 0 else None, zorder=3)

        ax2.text(d_ht + 6, yi + bar_h, f"+{int(round(d_ht))}p (스윙 {sw_ht:.0f}%)", va="center", ha="left", fontsize=7.8, fontweight="bold", color=BLUE)
        ax2.text(d_bl - 6, yi - bar_h, f"{int(round(d_bl)):+d}p", va="center", ha="right", fontsize=7.8, fontweight="bold", color=BRICK)

    ax2.axvline(0, color="#334155", lw=1.0, zorder=4)
    ax2.set_yticks(y_c)
    ax2.set_yticklabels([f"{c} 카운트" for c in cnt_order], fontsize=8.8, fontweight="bold")
    ax2.set_xlim(-385, 225)
    ax2.set_xticks([-300, -200, -100, 0, 100])
    ax2.set_xticklabels(["-300p", "-200p", "-100p", "0", "+100p"])
    ax2.set_xlabel("스윙 시 기대 wOBA − 지켜볼 시 기대 wOBA (×1000)", fontsize=8.4, color=SLATE)
    ax2.set_title("(b) 타자 게임이론: 0-0·2-0 한복판(+69p) 대 3-0 비대칭 함정", loc="left", fontsize=10.1, fontweight="bold", pad=16)
    ax2.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.03), ncol=3, fontsize=7.6, handletextpad=0.3, columnspacing=0.8)

    fig.suptitle("구종별 비대칭성과 타자 측 카운트 게임이론 (2023–2026)",
                 x=0.06, y=1.05, ha="left", fontsize=13.3, fontweight="bold", color="#111827")
    fig.text(0.06, 0.978, "0-2 낭비구 손해는 패스트볼(+31p)에서 극대화되며, 타자는 0-0·2-0 한복판 공략(+69p)과 3-0 볼 참기(-305p 방지)의 비대칭 균형에 놓인다.",
             ha="left", fontsize=8.9, color=SLATE)
    fig.text(0.06, -0.025, "자료: 2023–2026 KBO 0-0(223,645구), 2-0(31,601구), 3-1(20,439구), 3-0(10,592구). 브레이킹볼은 유인구 헛스윙이 높아 낭비 패널티가 미미함(p=0.68).",
             ha="left", fontsize=7.8, color="#94A3B8")
    save_fig(fig, "fig3_pitch_type_fe_and_batter_gametheory")


# ==============================================================================
# FIG 4: 10-Team 0-2 Execution (Left) & 123 Qualified Pitchers Scatter (Right)
# ==============================================================================
def build_fig4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.9), gridspec_kw={"wspace": 0.30, "width_ratios": [1.0, 1.15]})

    # (a) 10-Team ABS Era (2024-2026) 0-2 Waste% Ranked Bar + 0-2 wOBA Readout
    clean_ax(ax1, "x")
    teams = data["team_02_abs"][::-1]  # lowest waste at top -> wait: put lowest waste (best) at top!
    teams = data["team_02_abs"][::-1]
    y_t = np.arange(len(teams))
    waste_vals = [r["waste_pct"] for r in teams]
    cols_t = [BLUE if r["team"] in ("KT", "키움", "한화") else (BRICK if r["team"] == "삼성" else LIGHT_GREY) for r in teams]

    ax1.barh(y_t, waste_vals, height=0.62, color=cols_t, alpha=0.90, zorder=3)
    lg_mean = np.mean(waste_vals)
    ax1.axvline(lg_mean, color="#475569", ls="--", lw=1.0, zorder=2)
    ax1.text(lg_mean, 9.52, f"평균 {lg_mean:.1f}%", fontsize=7.8, color="#475569", ha="center", va="bottom")

    for i, r in enumerate(teams):
        is_hi = r["team"] in ("KT", "한화", "삼성")
        ax1.text(r["waste_pct"] + 0.45, i, f"{r['waste_pct']:.1f}% (wOBA .{int(round(r['woba_02']*1000)):03d})",
                 va="center", ha="left", fontsize=7.9,
                 fontweight="bold" if is_hi else "normal",
                 color=BRICK if r["team"] == "삼성" else (BLUE if r["team"] in ("KT", "한화") else SLATE),
                 bbox=dict(boxstyle="square,pad=0.06", fc="#FFFFFF", ec="none", alpha=0.85), zorder=5)
    ax1.set_ylim(-0.6, 9.95)

    ax1.set_yticks(y_t)
    ax1.set_yticklabels([r["team"] for r in teams], fontsize=8.8)
    for lbl in ax1.get_yticklabels():
        if lbl.get_text() in ("KT", "한화", "삼성"):
            lbl.set_fontweight("bold")
    ax1.set_xlim(42, 68.5)
    ax1.set_xticks([45, 50, 55, 60])
    ax1.set_xticklabels(["45%", "50%", "55%", "60%"])
    ax1.set_xlabel("0-2 존 밖 10cm 초과 낭비 유인구 비율 (낮을수록 공격적)", fontsize=8.3, color=SLATE)
    ax1.set_title("(a) ABS 시대(2024–26) 10구단 0-2 낭비구 비율", loc="left", fontsize=10.2, fontweight="bold", pad=10)

    # (b) 123 Qualified KBO Pitchers (>=120 0-2 pitches): Waste% vs 0-2 wOBA + Archetypes
    clean_ax(ax2, "both")
    pits = data["pitcher_02_abs"]["all_points"]
    px = np.array([r["waste_pct"] for r in pits])
    py = np.array([r["woba_02"] for r in pits])

    # Regression trendline (subtle)
    slope, intercept = np.polyfit(px, py, 1)
    x_line = np.linspace(40, 73, 100)
    ax2.plot(x_line, slope * x_line + intercept, color=SLATE, ls="--", lw=1.1, alpha=0.65, zorder=2)

    highlight_atk = {"에르난데스", "전영준", "쿠에바스"}
    highlight_wst = {"레예스", "이승민", "최원준", "박세웅"}
    bg_p = [r for r in pits if r["pitcher_name"] not in (highlight_atk | highlight_wst)]

    ax2.scatter([r["waste_pct"] for r in bg_p], [r["woba_02"] for r in bg_p],
                s=30, color=GREY, alpha=0.55, edgecolors="#FFFFFF", linewidths=0.5, zorder=3)

    pmap = {r["pitcher_name"]: r for r in pits}
    for nm in highlight_atk:
        r = pmap[nm]
        ax2.scatter(r["waste_pct"], r["woba_02"], s=68, color=BLUE, edgecolors="#FFFFFF", linewidths=1.1, zorder=5)
    for nm in highlight_wst:
        r = pmap[nm]
        ax2.scatter(r["waste_pct"], r["woba_02"], s=68, color=BRICK, edgecolors="#FFFFFF", linewidths=1.1, zorder=5)

    p_offsets = {
        "에르난데스": (0.8, -0.011, "left", BLUE, "에르난데스 (43% · .153)"),
        "전영준": (0.8, 0.008, "left", BLUE, "전영준 (42% · .162)"),
        "쿠에바스": (0.8, -0.011, "left", BLUE, "쿠에바스 (44% · .190)"),
        "이승민": (-0.8, 0.009, "right", BRICK, "이승민 (69% · .249)"),
        "최원준": (-0.9, -0.011, "right", BRICK, "최원준 (69% · .235)"),
        "레예스": (0.0, -0.016, "center", BRICK, "레예스 (71%)"),
        "박세웅": (-0.9, -0.011, "right", BRICK, "박세웅 (68% · .192)"),
    }
    for nm, (dx, dy, ha, col, txt) in p_offsets.items():
        if nm in pmap:
            r = pmap[nm]
            ax2.text(r["waste_pct"] + dx, r["woba_02"] + dy, txt, ha=ha, va="center", fontsize=7.9, fontweight="bold", color=col, zorder=6)

    # Understated repeatability note in upper-left empty corner
    ax2.text(41.2, 0.282, "투수별 0-2 낭비구 비율은 반복되는 습관 (YoY r=0.48)", fontsize=7.9, fontweight="bold", color=NAVY)
    ax2.text(41.2, 0.268, "반면 단일시즌 0-2 피wOBA는 표본 노이즈 (YoY r=0.00)", fontsize=7.7, color=SLATE)

    ax2.set_xlim(40, 74.5)
    ax2.set_ylim(0.125, 0.298)
    ax2.set_yticks([0.14, 0.18, 0.22, 0.26])
    ax2.set_yticklabels([".140", ".180", ".220", ".260"])
    ax2.set_xlabel("0-2 낭비 유인구(>10cm) 비율 (%)", fontsize=8.4, color=SLATE)
    ax2.set_ylabel("0-2 최종 피wOBA", fontsize=8.4, color=SLATE)
    ax2.set_title("(b) KBO 투수 123명(120구+): 0-2 낭비구 습관 대 실점", loc="left", fontsize=10.2, fontweight="bold", pad=10)

    fig.suptitle("구단·투수별 0-2 실행 효율과 반사실적 실점 절감 (2024–2026 ABS)",
                 x=0.06, y=1.045, ha="left", fontsize=13.3, fontweight="bold", color="#111827")
    fig.text(0.06, 0.975, "팀당 시즌 평균 326구에 달하는 30cm 초과 낭비구를 0–5cm 섀도우존으로 전환하면 시즌당 9.8실점(약 1.0승)을 무비용으로 아낄 수 있다.",
             ha="left", fontsize=9.0, color=SLATE)
    fig.text(0.06, -0.025, "자료: 2024–2026 ABS 시대 0-2 카운트 42,908구(10구단) 및 120구 이상 투수 123명. 반사실적 절감은 투수 고정효과 계수(-0.0356 wOBA) 기반.",
             ha="left", fontsize=7.8, color="#94A3B8")
    save_fig(fig, "fig4_kbo_teams_and_pitchers_02_efficiency")


if __name__ == "__main__":
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    print("All 4 KBO Count Game Theory Matplotlib figures generated!")
