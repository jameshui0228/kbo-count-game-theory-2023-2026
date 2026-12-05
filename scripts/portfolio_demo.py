#!/usr/bin/env python3
"""
Standalone verification demo for KBO Count Game Theory & Absorbing Markov Chain (2023-2026).
Reads outputs/data/kbo_count_gametheory_verified.json with zero proprietary raw-data dependencies.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "outputs" / "data" / "kbo_count_gametheory_verified.json"


def main() -> None:
    d = json.loads(DATA.read_text(encoding="utf-8"))
    print("=" * 78)
    print("KBO COUNT GAME THEORY & ABSORBING MARKOV CHAIN (2023-2026) — SUMMARY")
    print("=" * 78)
    m = d["meta"]
    mv = d["markov_validation"]
    print(f"Scope: {m['seasons']} KBO | {m['total_pitches']:,} pitches | {m['total_pas']:,} PAs | 0-2: {m['p02_total']:,} pitches")
    print(f"Markov (I-Q)^(-1)R max abs diff vs empirical wOBA: {mv['max_abs_diff']:.5f}")
    print(f"Expected pitches remaining: 0-0={mv['exp_pitches_00']:.2f} | 0-2={mv['exp_pitches_02']:.2f} | 3-2={mv['exp_pitches_32']:.2f}")
    print()

    print("[1] 0-2 COUNT RADIAL OPTIMIZATION PROFILE (N=55,832)")
    for r in d["count_02"]["radial_profile"]:
        print(f"  {r['bin']:<14} N={r['n']:5d} ({r['share_pct']:4.1f}%) | Swing={r['swing_pct']:4.1f}% | wOBA={r['woba']:.4f} | K={r['k_pct']:4.1f}% | BB={r['bb_pct']:4.2f}%")

    fe_ext = d["count_02"]["within_pitcher_fe_vs_ext30"]["is_tight_sh"]
    fe_sh = d["count_02"]["within_pitcher_fe"]["is_shadow"]
    print()
    print("[2] WITHIN-PITCHER + PITCH-TYPE + YEAR FIXED EFFECTS")
    print(f"  0-5cm Tight Shadow vs >30cm Extreme Waste: {fe_ext['coef']:+.4f} wOBA (t={fe_ext['t']}, p={fe_ext['p']:.6f})")
    print(f"  0-10cm Shadow vs >10cm Waste             : {fe_sh['coef']:+.4f} wOBA (t={fe_sh['t']}, p={fe_sh['p']:.6f})")
    for r in d["count_02"]["pitch_type_check"]:
        print(f"  Pitch-Type [{r['pt_group']}]: Shadow={r['shadow_woba']:.3f} vs Waste={r['waste_woba']:.3f} (p={r['p_shadow_vs_waste']:.5f})")

    print()
    print("[3] SYMMETRIC BATTER GAME THEORY (SWING vs TAKE ΔwOBA)")
    for cnt in ["0-0", "2-0", "3-1", "3-0"]:
        rows = {x["loc"]: x for x in d["batter_game_theory"][cnt]}
        print(f"  {cnt}: Heart {rows['1_한복판(Heart)']['swing_minus_take']:+.4f} (Swing {rows['1_한복판(Heart)']['swing_pct']}%) | "
              f"Edge {rows['2_존경계안(Edge)']['swing_minus_take']:+.4f} | Ball {rows['3_존밖(Ball)']['swing_minus_take']:+.4f}")

    cf = d["counterfactual"]
    yoy = d["pitcher_02_yoy"]
    print()
    print("[4] REPEATABILITY & COUNTERFACTUAL IMPACT")
    print(f"  Pitcher 0-2 YoY: Waste% r={yoy['waste_pct']['r']:.3f} (p={yoy['waste_pct']['p']:.5f}) vs 0-2 wOBA r={yoy['woba']['r']:.3f}")
    print(f"  Converting {cf['ext30_per_team_season']:.0f} >30cm waste pitches/team-season -> 0-5cm Shadow saves {cf['runs_saved_ext30_to_tight']:.1f} runs (~{cf['wins_saved_ext30_to_tight']:.2f} wins)")
    print("=" * 78)


if __name__ == "__main__":
    main()
