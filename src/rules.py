"""
左线【第4步·翻译成设计规则】+【第5步·方案与页面】

第4步 —— AI 把带置信区间的系数翻译成产品/设计看得懂的语言:
  硬规则:有实验支撑的显著系数 → 如 "选项别超过 3 个"
  假设池:没支撑(置信区间跨0)的 → 留给新实验去测

第5步 —— AI 在规则约束下批量出改进方案:
  在硬规则约束下批量出候选方案 → 直接生成新页面 JSON → 可接 A/B
  为什么用 AI:多条规则互相牵制时人工找组合慢,AI 在约束内搜索成批出候选
"""
from ai import ai_json


def translate_to_rules(dml_summary):
    """第4步:系数 → 硬规则 + 假设池。"""
    def mock_fn():
        hard, hypo = [], []
        for r in dml_summary:
            if r["significant"]:
                hard.append(_coef_to_rule(r))
            else:
                hypo.append({"feature": r["feature"],
                             "note": "效应不显著,置信区间跨0,留给新实验验证",
                             "coef": round(r["coef"], 3)})
        return {"hard_rules": hard, "hypothesis_pool": hypo}

    system = ("你是资深产品设计负责人。下面是 DML 因果模型对各 UI 特征的系数估计"
              "(含95%置信区间和显著性)。请把它们翻译成:\n"
              "1) hard_rules: 有统计支撑(significant=true)的,转成可执行的设计规则文案;\n"
              "2) hypothesis_pool: 不显著的,作为待验证假设留给新实验。")
    user = ("DML 结果:\n" + str(dml_summary) +
            '\n\n返回 {"hard_rules":[{"feature","rule","reason"}],'
            '"hypothesis_pool":[{"feature","note","coef"}]}')
    return ai_json(system, user, mock_fn)


def _coef_to_rule(r):
    """把单条显著系数翻成人话规则(mock)。"""
    f, coef = r["feature"], r["coef"]
    lib = {
        "n_options": ("选项数量控制在 3 个以内" if coef < 0 else "可适当增加选项",
                      "选项过多显著拉低转化"),
        "info_density": ("精简信息展示、折叠次要信息" if coef < 0 else "补充关键信息",
                         "信息过载影响决策"),
        "promo_prominence": ("优惠信息放大、置顶展示" if coef > 0 else "弱化优惠",
                             "醒目优惠显著提升转化"),
        "default_guided": ("为主推项加默认引导/推荐标" if coef > 0 else "取消默认引导",
                           "默认引导降低决策成本"),
        "action_cost": ("减少支付前必填表单项" if coef < 0 else "维持现有表单",
                        "行动成本越低越易转化"),
    }
    rule, reason = lib.get(f, (f"调整 {f}", "有因果支撑"))
    return {"feature": f, "rule": rule, "reason": reason,
            "coef": round(coef, 3), "ci95": r["ci95"]}


def generate_variants(hard_rules, n_variants=3):
    """
    第5步:在硬规则约束下批量生成改进方案(新页面 JSON 的关键参数)。
    """
    def mock_fn():
        variants = []
        for i in range(n_variants):
            spec = {"n_options": 3, "info_density": 0.3,
                    "promo_prominence": 0.8, "default_guided": 1,
                    "action_cost": max(0.1, 0.4 - 0.1 * i)}
            variants.append({
                "variant_id": f"V{i+1}",
                "page_spec": spec,
                "applied_rules": [r["rule"] for r in hard_rules],
            })
        return {"variants": variants}

    system = ("你是页面生成引擎。请在下列硬规则约束下,生成 %d 个改进版页面方案。"
              "每个方案给出关键参数 page_spec(n_options, info_density, "
              "promo_prominence, default_guided, action_cost)。" % n_variants)
    user = ("硬规则:\n" + str(hard_rules) +
            '\n\n返回 {"variants":[{"variant_id","page_spec","applied_rules"}]}')
    return ai_json(system, user, mock_fn)
