"""Offline checks. Does not import or train Ultralytics."""
from pathlib import Path
import ast,csv,hashlib,json
R=Path(__file__).resolve().parent
cfg=json.loads((R/"provenance/training_config_snapshot.json").read_text())
f=R/"input/results/yolov12_project/ultralytics/nn/modules/trfm.py"
assert hashlib.sha256(f.read_bytes()).hexdigest()==cfg["versions"]["trfm_sha256"]
assert len(cfg["training"]["train_plan"])==19
assert len(cfg["experiments"])==11
assert len(list((R/"configs/models").glob("*.yaml")))==11
for name,seed in cfg["training"]["train_plan"]:
    p=R/"reference_results/runs"/f"{name}_seed{seed}"/"results.csv"
    with p.open(newline="") as fh:
        rd=csv.DictReader(fh)
        assert "metrics/mAP50-95(B)" in [x.strip() for x in rd.fieldnames]
        assert sum(1 for _ in rd)>0
for split in ["val","test"]:
    with (R/f"reference_results/tables/main_results_{split}.csv").open() as fh:
        rows=[r for r in csv.DictReader(fh) if r["group"]=="new"]
    assert len(rows)==11
    assert sum(int(r["n_seeds"]) for r in rows)==19
    assert all(r["finished"]=="True" for r in rows)
for nb in [R/"RUN_REPRODUCTION.ipynb",*(R/"notebooks").glob("*.ipynb")]:
    for i,c in enumerate(json.loads(nb.read_text())["cells"]):
        if c["cell_type"]=="code":
            ast.parse("".join(c["source"]), filename=f"{nb.name}:cell{i}")
            assert c["execution_count"] is None and not c["outputs"]
print("PASS: TRFM fingerprint, 11 configurations, 19 archived training logs, both metric tables, and public notebook syntax.")
