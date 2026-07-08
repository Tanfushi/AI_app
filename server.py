"""
极薄 Web 后端 —— 把双线因果管线包成 HTTP 接口,喂给 index.html 前端。

    ./venv/bin/python server.py
    然后浏览器打开 http://127.0.0.1:5000

三个接口:
    GET /                                     -> 返回 index.html(前端全部)
    GET /api/report                           -> 默认参数跑一次(带缓存)
    GET /api/run?n_orders=&seed=&holdout=     -> 按参数重跑整条管线

不启动本服务时,index.html 也能双击打开看内置数据(见前端里的 EMBEDDED_REPORT)。
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from flask import Flask, jsonify, request, send_from_directory
from pipeline import run_pipeline

ROOT = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)

# 默认参数结果缓存,避免每次开页面都重算
_cache = {}


@app.route("/")
def index():
    return send_from_directory(ROOT, "index.html")


@app.route("/api/report")
def report():
    if "default" not in _cache:
        _cache["default"] = run_pipeline()
    return jsonify(_cache["default"])


@app.route("/api/run")
def run():
    # 参数带默认值 + 范围保护,防止前端传入极端值把机器拖垮
    try:
        n_orders = int(request.args.get("n_orders", 4000))
        seed = int(request.args.get("seed", 42))
        holdout = float(request.args.get("holdout", 0.25))
    except (TypeError, ValueError):
        return jsonify({"error": "参数必须是数字"}), 400

    n_orders = max(200, min(n_orders, 20000))
    holdout = min(max(holdout, 0.05), 0.5)

    try:
        rep = run_pipeline(n_orders=n_orders, seed=seed, holdout_frac=holdout)
    except Exception as e:  # 管线内部异常也回成 JSON,前端好显示
        return jsonify({"error": f"管线运行失败: {e}"}), 500
    return jsonify(rep)


if __name__ == "__main__":
    print("因果分析仪表盘: http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
