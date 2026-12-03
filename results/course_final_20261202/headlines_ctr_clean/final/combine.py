"""Recompute final/predictions.csv from the member solutions' predictions.

Usage (from the output directory):  python final/combine.py
Only pandas is required. The members' prediction files are in final/members/*/predictions.csv; each
member's solution.py, run in a directory that contains the task data as ./data, writes that file again.
"""
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


import numpy as np


def vote(values, weights):
    acc, order = {}, {}
    for i, (v, w) in enumerate(zip(values, weights)):
        if v is None or (isinstance(v, float) and pd.isna(v)):
            continue
        v = str(v)
        acc[v] = acc.get(v, 0.0) + w
        order.setdefault(v, i)
    if not acc:
        return ""
    return max(acc, key=lambda k: (acc[k], -order[k]))


def align(frames, id_col):
    first = frames[0]
    out = [first.reset_index(drop=True)]
    for f in frames[1:]:
        aligned = None
        if id_col is not None and id_col in f.columns:
            stripped_id = f[id_col].astype(str).str.strip()
            if not stripped_id.duplicated().any():
                g = f.set_index(stripped_id)
                keys = first[id_col].astype(str).str.strip()
                if set(keys) <= set(g.index):
                    aligned = g.loc[keys.tolist()].reset_index(drop=True)
        if aligned is None:
            aligned = f.reset_index(drop=True).reindex(range(len(first)))
        out.append(aligned)
    return out


def combine(frames, weights, fmt):
    frames = align(frames, fmt["id_col"])
    if fmt.get("strategy") == "prob_argmax":
        prob_cols = list(fmt["prob_cols"])
        out = pd.DataFrame({fmt["id_col"]: frames[0][fmt["id_col"]].values})
        mat = None
        for f, w in zip(frames, weights):
            arr = f[prob_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
            row_sums = arr.sum(axis=1, keepdims=True)
            arr = arr / np.where(row_sums > 0, row_sums, 1.0)
            mat = arr * float(w) if mat is None else mat + arr * float(w)
        best_idx = mat.argmax(axis=1)
        out[fmt["pred_cols"][0]] = [prob_cols[int(i)] for i in best_idx]
        return out[fmt["columns"]]
    out = frames[0].copy()
    for c in fmt["pred_cols"]:
        cols = [f[c] if c in f.columns else pd.Series([None] * len(out)) for f in frames]
        if fmt["strategy"] == "average":
            nums = [pd.to_numeric(col, errors="coerce") for col in cols]
            total = sum(n.fillna(0) * w for n, w in zip(nums, weights))
            wsum = sum((~n.isna()).astype(float) * w for n, w in zip(nums, weights))
            out[c] = total / wsum.where(wsum > 0, 1.0)
        elif fmt["strategy"] == "tokenwise_vote":
            merged = []
            for i in range(len(out)):
                toks = [str(col.iloc[i]).split() if pd.notna(col.iloc[i]) else None for col in cols]
                ref = toks[0] or []
                merged.append(" ".join(vote([t[j] if t is not None and j < len(t) else None for t in toks], weights)
                                       for j in range(len(ref))))
            out[c] = merged
        else:
            out[c] = [vote([col.iloc[i] for col in cols], weights) for i in range(len(out))]
    if fmt["normalize"]:
        sub = out[fmt["pred_cols"]].astype(float)
        sums = sub.sum(axis=1)
        out[fmt["pred_cols"]] = sub.div(sums.where(sums != 0, 1.0), axis=0)
    return out[fmt["columns"]]


def main():
    with open(os.path.join(HERE, "source.json")) as fh:
        meta = json.load(fh)
    fmt = meta["format"]
    src_name = "test_probabilities.csv" if fmt.get("strategy") == "prob_argmax" else "predictions.csv"
    frames, ws = [], []
    for m in meta["members"]:
        path = os.path.join(HERE, "members", m["dir"], src_name)
        frames.append(pd.read_csv(path, dtype=str, keep_default_na=False))
        ws.append(m["weight"])
    if len(frames) == 1 and fmt.get("strategy") != "prob_argmax":
        res = frames[0]
    else:
        res = combine(frames, ws, fmt)
    res.to_csv(os.path.join(HERE, "predictions.csv"), index=False)


if __name__ == "__main__":
    main()
