"""
主编排 —— 把流程图从头到尾跑一遍。

    python src/main.py

无参数即可运行。有 ANTHROPIC_API_KEY 则 AI 步骤走真 Claude,否则走 mock。
产出打印到终端,并保存 output/report.json。
"""
import json
import numpy as np

from config import SEED, HOLDOUT_FRAC, OUTPUT_DIR
import os
from data_gen import generate, TRUE_EFFECTS
from features import extract_features, select_modeling_set
from dml import DML, evaluate_holdout, sum_effect_check
from rules import translate_to_rules, generate_variants
from behavior import (build_behavior_matrix, ai_generate_hypotheses,
                      ui_to_behavior_map)
from converge import behavior_validation, experiment_validation
from ai import ai_mode_banner


def hr(title):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def main():
    report = {}
    print(ai_mode_banner())

    # ============ 第1步·原始数据 ============
    hr("第1步 · 原始数据(页面JSON + 背景X + 坐标流 + 转化标签)")
    data = generate()
    y = np.array([d["converted"] for d in data])
    X = np.array([[d["x"]["user_value"], d["x"]["is_returning"],
                   d["x"]["order_amount_z"], d["x"]["device_ios"]] for d in data])
    X_names = ["user_value", "is_returning", "order_amount_z", "device_ios"]
    print(f"样本数 {len(data)} | 转化率 {y.mean():.3f} | 背景 X 维度 {X.shape[1]}")

    # ============ 左线第2步·AI 算出特征 ============
    hr("左线·第2步 · AI 从页面JSON读出 T 候选特征,并筛选入模集")
    T_all, all_names = extract_features(data)
    T, T_names = select_modeling_set(T_all, all_names)
    print(f"T 候选池 {len(all_names)} 个: {all_names}")
    print(f"T 入模集 {len(T_names)} 个: {T_names}")

    # ---- 划分训练/留出 ----
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(data))
    n_hold = int(len(data) * HOLDOUT_FRAC)
    hold, train = idx[:n_hold], idx[n_hold:]

    # ============ 左线第3步·DML 建模 ============
    hr("左线·第3步 · DML 因果建模(统计把关,不用AI)")
    model = DML().fit(T[train], X[train], y[train], T_names)
    summary = model.summary()
    print("① 整体效应(每个特征往哪个方向影响转化):")
    for r in summary:
        star = " *显著*" if r["significant"] else ""
        true = TRUE_EFFECTS.get(r["feature"], float("nan"))
        print(f"   {r['feature']:<18} coef={r['coef']:+.3f} "
              f"CI[{r['ci95'][0]:+.2f},{r['ci95'][1]:+.2f}] {r['direction']}"
              f"{star}  (真值={true:+.2f})")

    print("\n② 分人群(谁对什么更敏感,按 user_value 二分):")
    het = model.heterogeneous(T[train], X[train], y[train], 0, "user_value")
    for grp, coefs in het.items():
        print(f"   {grp}: {coefs}")

    # 检查2:留出验证
    hold_res = evaluate_holdout(model, T[hold], X[hold], y[hold])
    print(f"\n检查2·留出验证: 方向命中={hold_res['direction_hit']} "
          f"lift={hold_res['lift']:+.4f} "
          f"(预测高转化组CR={hold_res['pred_high_group_cr']:.3f} vs "
          f"低组CR={hold_res['pred_low_group_cr']:.3f})")

    # 检查3:系数加总校验(拿低价值 vs 高价值两组当 A/B 代理)
    grp_lo = train[X[train, 0] <= np.median(X[train, 0])]
    grp_hi = train[X[train, 0] > np.median(X[train, 0])]
    sum_res = sum_effect_check(model, T[grp_lo], T[grp_hi])
    print(f"检查3·系数加总: 预测整包 logit 差={sum_res['predicted_logit_diff']:+.4f}")

    report["left_line"] = {"summary": summary, "heterogeneous": het,
                           "holdout": hold_res, "sum_check": sum_res}

    # ============ 左线第4步·翻译成设计规则 ============
    hr("左线·第4步 · AI 把系数翻译成设计规则 + 假设池")
    rules = translate_to_rules(summary)
    print("硬规则(有实验支撑):")
    for r in rules["hard_rules"]:
        print(f"   [{r['feature']}] {r['rule']}  ← {r['reason']}")
    print("假设池(留给新实验去测):")
    for h in rules["hypothesis_pool"]:
        print(f"   [{h['feature']}] {h['note']}")
    report["rules"] = rules

    # ============ 左线第5步·方案与页面 ============
    hr("左线·第5步 · AI 在规则约束下批量出改进方案(可接 A/B)")
    variants = generate_variants(rules["hard_rules"])
    for v in variants["variants"]:
        print(f"   {v['variant_id']}: {v['page_spec']}")
    report["variants"] = variants

    # ============ 右线·行为分析 ============
    hr("右线·第2步 · 坐标流翻译成行为指标")
    B, B_names = build_behavior_matrix(data)
    print(f"行为指标 {len(B_names)} 个: {B_names}")
    print(f"   均值: {dict(zip(B_names, np.round(B.mean(axis=0), 3)))}")

    hr("右线·第3步 · AI 归纳典型路径与卡点,生成假设")
    hyps = ai_generate_hypotheses(B_names, B, y)
    for h in hyps["hypotheses"]:
        print(f"   [{h['behavior']}] {h['hypothesis']} "
              f"(转化={h['converted_mean']} vs 流失={h['dropped_mean']})")
    report["behavior_hypotheses"] = hyps

    hr("右线·第4步 · 复用同一套 DML,产出 'UI → 行为' 效应地图")
    ui_beh = ui_to_behavior_map(T[train], T_names, X[train], B[train], B_names)
    for beh, effs in ui_beh.items():
        sig = {f: v["coef"] for f, v in effs.items() if v["significant"]}
        print(f"   {beh:<24} 显著UI效应: {sig}")
    report["ui_behavior_map"] = ui_beh

    # ============ 汇合点·两道验证 ============
    hr("汇合点 · AI 的解释必须过两道验证")
    bv = behavior_validation(summary, ui_beh)
    print(f"【行为验证】UI→转化 与 UI→行为 两地图对照: "
          f"{bv['passed']}/{bv['total']} 项显著自洽 "
          f"(含方向自洽 {bv['sign_passed']}/{bv['total']})")
    for c in bv["checks"]:
        mark = "✓" if c["consistent"] else "✗"
        print(f"   {mark} {c['explanation']} "
              f"(转化coef={c['conversion_coef']}, 犹豫coef={c['hesitation_behavior_coef']})")

    ev = experiment_validation(hold_res, sum_res)
    print(f"\n【实验验证】留出方向命中={ev['holdout_direction_hit']} "
          f"(lift={ev['holdout_lift']:+.4f}) | "
          f"A/B 预测 logit 差={ev['ab_predicted_logit_diff']:+.4f} "
          f"方向合理={ev['ab_direction_reasonable']}")

    both_pass = (bv["sign_passed"] == bv["total"] and bv["total"] > 0
                 and ev["holdout_direction_hit"])
    print(f"\n核心差异化:AI 的每步输出都被真实实验校准。"
          f"\n两道验证总判定: {'✅ 通过' if both_pass else '⚠️ 部分通过,需复核'}")
    report["converge"] = {"behavior_validation": bv,
                          "experiment_validation": ev, "both_pass": both_pass}

    # ---- 保存报告 ----
    path = os.path.join(OUTPUT_DIR, "report.json")
    with open(path, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n完整报告已保存: {path}")


if __name__ == "__main__":
    main()
