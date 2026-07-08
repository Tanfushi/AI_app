"""
DML 因果引擎 —— 对应左线【第3步·DML 建模(统计把关,不用 AI)】
右线【第4步】也复用这同一套。

Double Machine Learning (Chernozhukov et al.) 的核心:
  想估计"UI 特征 T 对转化 y 的因果效应",但 T 和 y 都受背景 X 影响(混杂)。
  做法(partialling-out / 残差化):
    1) 用 X 预测 y,取残差 y~   (把 X 能解释的部分从 y 里剔掉)
    2) 用 X 预测每个 T,取残差 T~
    3) 用 cross-fitting(交叉拟合)避免过拟合偏差
    4) 在残差上做回归 y~ ~ T~,系数就是去混杂后的因果效应
  这就是"统计把关":规则/AI 提出的假设,必须在这里被去混杂地量化。

流程图三项检查:
  检查1: 渲染规则用到的信息都要在 X 里     —— 由调用方保证 X 完整
  检查2: 留出验证——拿没参与训练的实验测预测命中率 —— evaluate_holdout()
  检查3: 特征系数加总,要能对上实验的整包差异     —— sum_effect_check()
"""
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold
from config import SEED


class DML:
    def __init__(self, n_folds=5, seed=SEED):
        self.n_folds = n_folds
        self.seed = seed
        self.coef_ = None            # 整体因果系数(每个特征一个)
        self.se_ = None              # 标准误
        self.feature_names_ = None
        self._resid_y = None
        self._resid_T = None

    def _cross_fit_residuals(self, target, X):
        """用 X 预测 target,返回 cross-fitting 残差。"""
        resid = np.zeros(len(target))
        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.seed)
        for tr, te in kf.split(X):
            m = GradientBoostingRegressor(n_estimators=100, max_depth=3,
                                          random_state=self.seed)
            m.fit(X[tr], target[tr])
            resid[te] = target[te] - m.predict(X[te])
        return resid

    def fit(self, T, X, y, feature_names):
        """
        T: (n, k) UI 特征;X: (n, d) 背景混杂;y: (n,) 转化 0/1
        产出:每个特征去混杂后的因果系数 + 标准误。
        """
        self.feature_names_ = feature_names
        # 1) 残差化 y
        ry = self._cross_fit_residuals(y.astype(float), X)
        # 2) 残差化每个 T
        rT = np.column_stack([self._cross_fit_residuals(T[:, j], X)
                              for j in range(T.shape[1])])
        self._resid_y, self._resid_T = ry, rT
        # 3) 残差回归 ry ~ rT (无截距,OLS)
        beta, _, _, _ = np.linalg.lstsq(rT, ry, rcond=None)
        # 4) 标准误(经典 OLS 公式)
        pred = rT @ beta
        dof = max(len(ry) - rT.shape[1], 1)
        sigma2 = np.sum((ry - pred) ** 2) / dof
        XtX_inv = np.linalg.inv(rT.T @ rT)
        se = np.sqrt(np.diag(sigma2 * XtX_inv))
        self.coef_, self.se_ = beta, se
        return self

    def summary(self):
        """整体效应:每个特征往哪个方向影响转化 + 95% 置信区间。"""
        out = []
        for name, b, s in zip(self.feature_names_, self.coef_, self.se_):
            lo, hi = b - 1.96 * s, b + 1.96 * s
            out.append({
                "feature": name, "coef": float(b), "se": float(s),
                "ci95": [float(lo), float(hi)],
                "significant": bool(lo > 0 or hi < 0),   # 置信区间不跨 0
                "direction": "↑转化" if b > 0 else "↓转化",
            })
        return out

    def heterogeneous(self, T, X, y, subgroup_col, subgroup_name):
        """
        分人群:谁对什么更敏感。按某个背景变量二分,各自重跑 DML。
        对应"② 分人群:谁对什么更敏感"。
        """
        mask = X[:, subgroup_col] > np.median(X[:, subgroup_col])
        res = {}
        for label, m in [(f"{subgroup_name}_高", mask), (f"{subgroup_name}_低", ~mask)]:
            if m.sum() < 100:
                continue
            sub = DML(self.n_folds, self.seed).fit(
                T[m], X[m], y[m], self.feature_names_)
            res[label] = {r["feature"]: round(r["coef"], 3) for r in sub.summary()}
        return res

    def predict_delta_logit(self, T):
        """给定特征,预测相对基线的 logit 变化(用于留出验证的方向命中)。"""
        return T @ self.coef_


# ---------- 检查2:留出验证 ----------
def evaluate_holdout(model, T_hold, X_hold, y_hold):
    """
    在没参与训练的留出集上验证:模型预测的转化方向,命中率如何。
    这里用"特征效应预测的高/低分组"是否对上真实转化率来量化命中。
    """
    score = model.predict_delta_logit(T_hold)
    hi = score > np.median(score)
    cr_hi = y_hold[hi].mean()
    cr_lo = y_hold[~hi].mean()
    # 命中 = 预测更容易转化的那组,真实转化率确实更高
    hit = cr_hi > cr_lo
    return {
        "pred_high_group_cr": float(cr_hi),
        "pred_low_group_cr": float(cr_lo),
        "direction_hit": bool(hit),
        "lift": float(cr_hi - cr_lo),
    }


# ---------- 检查3:系数加总校验 ----------
def sum_effect_check(model, T_a, T_b):
    """
    特征系数加总,要能对上实验的整包差异。
    给两组页面(A/B)的特征均值,用系数加总预测 logit 差,
    看是否能解释两组的整体差异方向。
    """
    delta_feat = T_b.mean(axis=0) - T_a.mean(axis=0)
    predicted_logit_diff = float(delta_feat @ model.coef_)
    return {
        "feature_delta": dict(zip(model.feature_names_,
                                  [round(x, 3) for x in delta_feat])),
        "predicted_logit_diff": predicted_logit_diff,
    }
