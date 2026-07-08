"""
右线·用户行为 → 验证解释

【第2步·坐标翻译成行为指标】按页面分区对应"点了哪一块":
  犹豫类:来回切换、重复点击、决策时长(这里用 options 区点击次数近似)
  注意力类:滑动深度、各区停留占比
  顺滑类:到支付按钮的路径长短
【第3步·探索,生成假设(AI)】热力图 → AI 归纳典型路径和卡点
【第4步·检验假设(统计把关,不用AI)】行为指标当结果,复用左线同一套 DML
  产出 "UI → 行为" 效应地图。本次行为不进 X,也不用来切人群。
"""
import numpy as np
from ai import ai_json
from data_gen import zone_of
from config import PAGE_ZONES, PAGE_H


def coord_to_behavior(coord_stream):
    """第2步:一条坐标流 → 行为指标向量。"""
    clicks = [e for e in coord_stream if e["type"] == "click"]
    scrolls = [e for e in coord_stream if e["type"] == "scroll"]
    zone_clicks = {z: 0 for z in PAGE_ZONES}
    for c in clicks:
        zone_clicks[zone_of(c["y"])] += 1
    max_scroll_depth = max([s["y"] for s in scrolls], default=0) / PAGE_H
    total_clicks = max(len(clicks), 1)
    return {
        # 犹豫类:options 区重复点击(来回切换的近似)
        "options_repeat_clicks": zone_clicks["options"],
        # 注意力类:滑动深度 + options 区点击占比
        "scroll_depth": float(max_scroll_depth),
        "options_attention": zone_clicks["options"] / total_clicks,
        # 顺滑类:到 cta 的路径长短(总事件数,越短越顺)
        "path_len_to_cta": len(coord_stream),
    }


def build_behavior_matrix(data):
    """对所有订单产出行为指标矩阵。"""
    names = ["options_repeat_clicks", "scroll_depth",
             "options_attention", "path_len_to_cta"]
    rows = [[coord_to_behavior(d["coord_stream"])[n] for n in names] for d in data]
    return np.array(rows, dtype=float), names


def ai_generate_hypotheses(behavior_names, behavior_matrix, converted):
    """
    第3步:AI 从行为聚合(热力图的数值版)归纳典型路径与卡点,生成假设。
    为什么用 AI:几十万条点击序列人看不完,AI 能读出"顺序"和"模式"。
    """
    conv = np.array(converted, dtype=bool)
    agg = {}
    for j, n in enumerate(behavior_names):
        agg[n] = {"converted_mean": round(float(behavior_matrix[conv, j].mean()), 3),
                  "dropped_mean": round(float(behavior_matrix[~conv, j].mean()), 3)}

    def mock_fn():
        hyps = []
        # 规则:转化 vs 流失差异大的行为 → 卡点假设
        for n, v in agg.items():
            diff = v["dropped_mean"] - v["converted_mean"]
            if abs(diff) > 0.3:
                hyps.append({
                    "behavior": n,
                    "pattern": ("流失人群该指标更高" if diff > 0 else "流失人群该指标更低"),
                    "hypothesis": f"{n} 与转化相关,疑似卡点" if n.startswith("options")
                                  else f"{n} 影响流程顺滑度",
                    "converted_mean": v["converted_mean"],
                    "dropped_mean": v["dropped_mean"],
                })
        return {"hypotheses": hyps}

    system = ("你是用户行为分析师。下面是转化人群 vs 流失人群的行为指标均值对比"
              "(热力图的数值摘要)。请归纳典型路径和卡点,生成可验证假设。")
    user = ("行为指标对比:\n" + str(agg) +
            '\n\n返回 {"hypotheses":[{"behavior","pattern","hypothesis",'
            '"converted_mean","dropped_mean"}]}')
    return ai_json(system, user, mock_fn)


def ui_to_behavior_map(T, T_names, X, behavior_matrix, behavior_names):
    """
    第4步:复用左线同一套 DML,把行为指标当"结果 y",
    产出 "UI → 行为" 效应地图。行为不进 X,也不切人群。
    """
    from dml import DML
    effect_map = {}
    for j, bname in enumerate(behavior_names):
        y_behavior = behavior_matrix[:, j]
        m = DML().fit(T, X, y_behavior, T_names)
        effect_map[bname] = {r["feature"]: {
            "coef": round(r["coef"], 3), "significant": r["significant"]}
            for r in m.summary()}
    return effect_map
