"""exp10 orchestrator (core env): `python experiments/exp10_round_cap/run.py <stage> [--jobs N] [--datasets K ...]
[--arms A ...] [--split R F] [--retry-failed]`.

Plans the fits of a stage from the exp04 and exp09 plans (`sources` in config.yaml): the generator units, records and caches
are theirs, nothing is generated here; a chain whose generator record is not ok (failed, not applicable) is skipped and
counted as `no_generator`. A fit unit is the source fit unit with the stage's model parameters, so it gets its own hash; the
probe unit is `base` with the probe's CatBoost parameters added. Each fit is a child process under the limits of
config.yaml; records go to exp10 as stage "fit".
"""

import argparse
import copy
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import yaml

from afe.machine import machine_info
from afe.paths import ROOT
from afe.run import cli, limits, store
from afe.run.unit import code_hash, digest

HERE = Path(__file__).parent
CFG = yaml.safe_load((HERE / "config.yaml").read_text())
# exp04's fit code plus the wrapper: a change to either marks the records stale (tests/test_records.py)
CODE = code_hash(HERE / "worker_cap.py", *cli.FIT_CODE)
SLOW_FIRST = ("ag_tabprep", "openfe", "autofeat")  # the widest inputs: launched first so no slot idles at the end


def models(stage: str) -> dict:
    return CFG["stages"][stage].get("models", CFG["models"])


def plan(stage: str) -> list[tuple[str, dict, list[dict]]]:
    """[(source exp, source generator unit, [exp10 fit units])] for one stage."""
    st, ms = CFG["stages"][stage], models(stage)
    probe = CFG["probe"]
    out = []
    for path, arms in CFG["sources"].items():
        arms = [a for a in arms if a in st.get("arms", arms)]  # a stage may refit only some arms
        if not arms:
            continue
        src = copy.deepcopy(yaml.safe_load((ROOT / path).read_text()))
        src["stages"]["exp10"] = {"datasets": st["datasets"], "repeats": CFG["repeats"], "arms": arms}
        for g, fits in cli.plan(src, "exp10"):
            units = []
            for f in fits:
                if f["model"] not in ms:
                    continue
                params = [ms[f["model"]]]
                if st.get("probe") and (f["arm"], f["view"], f["model"]) == (probe["arm"], "default", probe["model"]):
                    params.append({**ms[f["model"]], **probe["params"]})
                units += [{"exp": CFG["name"], "source": src["name"], "dataset": g["dataset"], "repeat": g["repeat"],
                           "fold": g["fold"], "arm": f["arm"], "view": f["view"], "model": f["model"], "gen_hash": f["gen_hash"],
                           "model_params": p, "seed": f["seed"], "core_lock_hash": f["core_lock_hash"], "code_hash": CODE}
                          for p in params]
            if units:
                out.append((src["name"], g, units))
    return out


class Runner:
    def __init__(self, retry: set[str], jobs: int):
        self.retry, self.lim = retry, CFG["limits"]
        self.base = {"git_sha": cli.git_sha(), "machine": machine_info(), "jobs": jobs}
        self.counts: dict[str, int] = {}

    def chain(self, src: str, g: dict, units: list[dict]) -> None:
        gh = digest(g)
        gen = store.read(store.record_path(src, "gen", gh))
        if gen is None or gen["status"] != "ok" or not store.cache_complete(src, gh):
            self.counts["no_generator"] = self.counts.get("no_generator", 0) + len(units)
            return
        for u in units:
            h = digest(u)
            if store.is_done(store.read(store.record_path(CFG["name"], "fit", h)), self.retry):
                continue
            with tempfile.TemporaryDirectory() as tmp:
                out_path = Path(tmp) / "out.json"
                task = {"stage": "fit", "unit": u, "gen_unit": g, "gen": gen["result"], "permute_y": False,
                        "cache": str(store.cache_dir(src, gh)), "out": str(out_path)}
                (Path(tmp) / "task.json").write_text(json.dumps(task))
                cmd = ["uv", "run", "--frozen", "--project", str(ROOT / "envs" / "core"), "python",
                       str(HERE / "worker_cap.py"), str(Path(tmp) / "task.json")]
                env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"} | {"PYTHONHASHSEED": str(cli.PYTHONHASHSEED)}
                limits.wait_for_memory(self.lim["min_free_gb"])
                started = datetime.now(timezone.utc).isoformat()
                res = limits.run(cmd, self.lim["fit_timeout_s"], self.lim["mem_gb"], tmp, env)
                result = json.loads(out_path.read_text()) if res.status == "ok" and out_path.exists() else None
                if res.status == "ok" and result is None:
                    res.status, res.error = "failed", "child exited 0 without writing out.json"
            rec = {"hash": h, "stage": "fit", "unit": u, "status": res.status, "error": res.error, "wall_s": res.wall_s,
                   "peak_rss_mb": res.peak_rss_mb, "watchdog": res.kill, "limits": self.lim, "started": started,
                   "finished": datetime.now(timezone.utc).isoformat(), "result": result, **self.base}
            store.write_json(store.record_path(CFG["name"], "fit", h), rec)
            self.counts[res.status] = self.counts.get(res.status, 0) + 1
            best = (result or {}).get("best_iteration")
            print(f"fit {res.status:8} {u['dataset']:>22} {u['arm']:>18} {u['model']:>8} r{u['repeat']}f{u['fold']} "
                  f"best={best} wall={res.wall_s:.0f}s {h}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--jobs", type=int, help="default: RAM-budgeted as in exp04")
    ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--arms", nargs="+")
    ap.add_argument("--split", nargs=2, type=int, metavar=("REPEAT", "FOLD"))
    ap.add_argument("--retry-failed", action="store_true")
    a = ap.parse_args()
    jobs = cli.default_jobs(CFG["limits"]["mem_gb"])
    jobs = min(a.jobs, jobs) if a.jobs else jobs
    chains = [(s, g, u) for s, g, u in plan(a.stage) if (not a.datasets or g["dataset"] in a.datasets)
              and (not a.arms or g["arm"] in a.arms) and (not a.split or [g["repeat"], g["fold"]] == a.split)]
    chains.sort(key=lambda c: (c[1]["arm"] not in SLOW_FIRST, c[1]["dataset"] != "fps_benchmark"))  # stable otherwise
    runner = Runner(store.RETRY_FAILED if a.retry_failed else set(), jobs)
    print(f"{CFG['name']} {a.stage}: {sum(len(u) for *_, u in chains)} fit units in {len(chains)} chains, jobs={jobs}", flush=True)
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(lambda c: runner.chain(*c), chains))
    print("done:", runner.counts or "nothing to run", flush=True)


if __name__ == "__main__":
    main()
