import argparse
import os

import mlflow
from mlflow import MlflowClient

p = argparse.ArgumentParser()
p.add_argument("--model", default="wine-classifier")
p.add_argument("--alias", default="champion")
p.add_argument("--metric", default="val_f1_macro")
p.add_argument("--tie-tol", type=float, default=0.01)
p.add_argument("--purpose", default="lab4-v6")
p.add_argument("--version", default=None, help="manual override")
a = p.parse_args()

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
c = MlflowClient()

if a.version:
    chosen = c.get_model_version(a.model, a.version)
else:
    versions = c.search_model_versions(f"name='{a.model}'")
    candidates = []
    for v in versions:
        run = c.get_run(v.run_id)
        if run.data.tags.get("purpose") != a.purpose:
            continue
        m = run.data.metrics
        if a.metric not in m:
            continue
        params = run.data.params
        algo = params.get("algorithm", "")
        if algo == "lr":
            complexity = (0, float(params.get("C", 1.0)))
        elif algo == "rf":
            complexity = (
                1,
                int(params.get("depth", 10**9)),
                int(params.get("trees", 10**9)),
            )
        else:
            complexity = (2, 10**9)
        candidates.append(
            (m[a.metric], m.get("val_accuracy", 0.0), complexity,
             int(v.version), v)
        )

    if not candidates:
        raise SystemExit("No registered versions with required metric/tag")

    best = max(x[0] for x in candidates)
    near = [x for x in candidates if best - x[0] <= a.tie_tol]
    near.sort(key=lambda x: (x[2], -x[0], -x[1], -x[3]))
    chosen = near[0][4]

c.set_registered_model_alias(a.model, a.alias, chosen.version)
print(f"{a.alias} -> version {chosen.version}, run {chosen.run_id}")