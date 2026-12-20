"""評估函式: MAE / RMSE / R^2,同時算原始美元尺度與 log1p 尺度。
用法:
    from evaluation import evaluate, report
    m = evaluate(y_true_price, y_pred_price)   # 兩者都是「美元價格」
"""
import numpy as np
import pandas as pd


def _metrics(y, p):
    err = y - p
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return mae, rmse, r2


def evaluate(y_true, y_pred):
    """y_true / y_pred: 美元價格。預測值若為負,先截為 0 (log1p 需要 >= 0)。"""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_pred, dtype=float), 0, None)
    assert y.shape == p.shape and len(y) > 0, "y_true 與 y_pred 長度須相同且非空"
    mae, rmse, r2 = _metrics(y, p)
    lmae, lrmse, lr2 = _metrics(np.log1p(y), np.log1p(p))
    return {"MAE": mae, "RMSE": rmse, "R2": r2,
            "log_MAE": lmae, "log_RMSE": lrmse, "log_R2": lr2}


def report(results: dict) -> pd.DataFrame:
    """results: {(模型, 子集): evaluate(...) 回傳的 dict} -> 整理成表格"""
    df = pd.DataFrame(results).T
    df.index.names = ["model", "split"]
    return df.round(3)
