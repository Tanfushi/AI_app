"""
汇合点·AI 的解释必须过两道验证

行为验证:"UI→转化" 与 "UI→行为" 两张地图对照。
  AI 说"选项多让人犹豫",数据里就该看到:
  n_options ↓转化(左线) 且 n_options ↑options重复点击(右线)。两者一致才算过。

实验验证:留出实验的预测命中率 + 新页面 A/B 是否命中预测。

核心差异化:竞品是 AI 猜用户反应;我们是 AI 的每步输出都被真实实验校准。
"""


def behavior_validation(dml_conversion_summary, ui_behavior_map):
    """
    对照两张地图。对每个显著影响转化的特征,检查它对"犹豫类行为"
    (options_repeat_clicks / options_attention)的效应方向是否自洽。
    自洽标准:降转化的特征,应当增加犹豫行为(符号相反)。
    """
    conv = {r["feature"]: r for r in dml_conversion_summary}
    checks = []
    for feat, cr in conv.items():
        if not cr["significant"]:
            continue
        beh = ui_behavior_map.get("options_repeat_clicks", {}).get(feat)
        if beh is None:
            continue
        # 降转化(coef<0)预期增犹豫(behavior coef>0),符号应相反
        sign_ok = (cr["coef"] < 0 and beh["coef"] > 0) or \
                  (cr["coef"] > 0 and beh["coef"] < 0)
        consistent = sign_ok and beh["significant"]
        conv_dir = "降低转化" if cr["coef"] < 0 else "提升转化"
        beh_dir = "增加犹豫行为" if beh["coef"] > 0 else "减少犹豫行为"
        if consistent:
            expl = f"{feat} {conv_dir}且{beh_dir},符号自洽且显著,行为验证通过"
        elif sign_ok:
            expl = f"{feat} {conv_dir}且{beh_dir},符号自洽但行为效应未达显著,证据偏弱"
        else:
            expl = f"{feat} {conv_dir}却{beh_dir},两地图方向不自洽,需复核"
        checks.append({
            "feature": feat,
            "conversion_coef": round(cr["coef"], 3),
            "hesitation_behavior_coef": beh["coef"],
            "sign_consistent": bool(sign_ok),
            "consistent": bool(consistent),
            "explanation": expl,
        })
    passed = sum(c["consistent"] for c in checks)
    sign_passed = sum(c["sign_consistent"] for c in checks)
    return {"checks": checks, "passed": passed,
            "sign_passed": sign_passed, "total": len(checks)}


def experiment_validation(holdout_result, sum_check_result):
    """
    实验验证:留出集方向命中 + 系数加总能否解释整包差异。
    (A/B 用系数加总预测的 logit 差作为"是否命中预测"的代理。)
    """
    return {
        "holdout_direction_hit": holdout_result["direction_hit"],
        "holdout_lift": round(holdout_result["lift"], 4),
        "ab_predicted_logit_diff": round(sum_check_result["predicted_logit_diff"], 4),
        "ab_direction_reasonable": sum_check_result["predicted_logit_diff"] > 0,
    }
