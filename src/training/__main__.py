"""Configurable training entry point.  python -m src.training <command> ...

  list                                       the four frozen experiment specs
  check   --model M                          prove the spec equals the stored artifact's configuration and training population (no training)
  evaluate --model M [--out file.json]       development chronological CV + alert-budget threshold selection (no reserved-window access)
  train   --model M --run-name NAME          fit a CANDIDATE into candidates/M/NAME (refuses models/, refuses existing directories)
  search  --model M [--n-iter 20]            re-run the ORIGINAL hyper-parameter search on development folds (slow; prints the result)
  register --candidate DIR --model M --confirm [--tracking-uri URL]   explicit MLflow registration; never promotes, sets no alias
"""
from __future__ import annotations

import argparse
import json
import sys

from src.training import data as tdata
from src.training import evaluate as ev
from src.training.check import check_spec
from src.training.run import CANDIDATES_DIR, train_candidate
from src.training.specs import SPECS


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.training", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    for name in ("check", "evaluate", "train", "search"):
        p = sub.add_parser(name); p.add_argument("--model", required=True, choices=sorted(SPECS))
        if name == "evaluate": p.add_argument("--out")
        if name == "train": p.add_argument("--run-name", required=True); p.add_argument("--out-root", default=str(CANDIDATES_DIR)); p.add_argument("--no-cv", action="store_true")
        if name == "search": p.add_argument("--n-iter", type=int, default=20)
    r = sub.add_parser("register"); r.add_argument("--candidate", required=True); r.add_argument("--model", required=True, choices=sorted(SPECS))
    r.add_argument("--confirm", action="store_true"); r.add_argument("--tracking-uri", default="http://127.0.0.1:5050")
    a = ap.parse_args(argv)

    if a.cmd == "list":
        for k, s in SPECS.items():
            print(f"{k:26s} {s.task:15s} {s.estimator:14s} threshold={s.threshold} strategy={s.training_strategy} final_records={s.expected_final_records}  [{s.notebook}]")
    elif a.cmd == "check":
        print(json.dumps(check_spec(a.model), indent=2, default=str))
    elif a.cmd == "evaluate":
        spec = SPECS[a.model]
        if spec.task == "clustering":
            print("segmentation has no supervised validation; its stored stability metrics are in the sidecar"); return 0
        d = tdata.load_supervised(spec)
        cv = ev.cross_validate(spec, d)
        out = {"model": a.model, "mean": cv["mean"], "per_fold": cv["per_fold"].to_dict("records")}
        if spec.task == "classification":
            out["threshold_selection"] = ev.select_threshold(cv["oof"]["actual"], cv["oof"]["probability"], grid=spec.threshold_grid)
        text = json.dumps(out, indent=2, default=float)
        if a.out: open(a.out, "w").write(text)
        print(text)
    elif a.cmd == "train":
        path = train_candidate(a.model, a.run_name, out_root=a.out_root, run_cv=not a.no_cv)
        print("candidate written to", path, "(experimental; not registered; not promoted)")
    elif a.cmd == "search":
        spec = SPECS[a.model]
        s = ev.run_search(spec, tdata.load_supervised(spec), n_iter=a.n_iter)
        print("best params:", s.best_params_, "| best score:", s.best_score_)
    elif a.cmd == "register":
        from src.training.register import register_candidate
        res = register_candidate(a.candidate, a.model, tracking_uri=a.tracking_uri, confirm=a.confirm)
        print(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
