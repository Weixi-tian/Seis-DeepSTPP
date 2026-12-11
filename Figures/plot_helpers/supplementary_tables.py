"""Build Supplementary Tables S1, S4, and S5 from archived experiment results.

Table S1 selects finite history lengths on validation likelihood and reports
the corresponding temporal and spatial test scores. Table S4 reports the
synthetic generating parameters and the fitted full-history ETAS parameters.
Table S5 reconstructs the original end-to-end runtimes from the run logs.
These functions do not retrain a model or write a file.
"""

import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ETAS_ARCHIVE = PROJECT_ROOT / "ETAS/results_for_reproduction"
NEXT_EVENT_MEANS = PROJECT_ROOT / "SeisDeepSTPP_next_event/results_for_reproduction/loglikelihood_mean"
BASELINE_MEANS = PROJECT_ROOT / "ST-NKF/results_for_reproduction/loglikelihood_mean"
RESULT_SET = "ghost_trigger_time_mag_new_reproduce"
HISTORY_LENGTHS = (20, 50, 100, 200, 300, 500, 1000)
BASELINE_SEED = 42
NEXT_EVENT_SEED = 1554
CATALOGS = {
    "ComCat": ("ComCat/25_1980", "ComCat_M25"),
    "SCEDC": ("SCEDC/25", "SCEDC_M25"),
    "SanJac": ("SanJac/10", "SanJac_M10"),
    "SaltonSea": ("SaltonSea/10", "SaltonSea_M10"),
    "WHITE": ("WHITE/06", "White_M06"),
}
NEXT_EVENT_RUNS = {
    "DeepSTPP": (RESULT_SET, "deepstpp", "exp_gaussian_no_bg"),
    "Seis-DeepSTPP*": ("no_ghost_reproduce", "deepstppmag2", "power_law_power_law_mu_kde_deep"),
    "Seis-DeepSTPP": (RESULT_SET, "deepstppmag2", "power_law_power_law_mu_kde_deep"),
}
BASELINES = ("ETAS-Truncated", "ST-NKF")
SEIS_RUNTIME_DIR = PROJECT_ROOT / "SeisDeepSTPP_next_event/results_for_reproduction/logs" / RESULT_SET
ETAS_RUNTIME_DIR = ETAS_ARCHIVE / "logs"

# Original, validation-selected Seis-DeepSTPP runs and the matching ETAS job logs.
# Preserve the log filenames, including the legacy Sanjac spelling and _zhan suffixes.
RUNTIME_LOGS = {
    "ComCat": ("ComCat_M25_1000", "ComCat25_1980", ""),
    "SCEDC": ("SCEDC_M25_1000", "SCEDC25", ""),
    "SanJac": ("Sanjac_M10_500", "Sanjac10", ""),
    "SaltonSea": ("SaltonSea_M10_500", "SaltonSea10", "_zhan"),
    "WHITE": ("White_M06_1000", "WHITE06", "_zhan"),
}


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _baseline_scores(catalog, model, length):
    path = BASELINE_MEANS / f"{catalog}_{model}_L{length}_seed{BASELINE_SEED}_mean.json"
    scores = _read_json(path)["scores"]
    return (
        scores["val"]["mean_total_ll"],
        scores["test"]["mean_temporal_ll"],
        scores["test"]["mean_spatial_ll"],
    )


def _next_event_scores(prefix, model, length):
    result_set, token, kernel = NEXT_EVENT_RUNS[model]
    path = NEXT_EVENT_MEANS / result_set / (
        f"{prefix}_{token}_ll_values_len{length}_{kernel}_{NEXT_EVENT_SEED}.json"
    )
    scores = {row["split"]: row for row in _read_json(path)}
    validation, test = scores["val"], scores["test"]
    return validation["tll"] + validation["sll"], test["tll"], test["sll"]


def _select_history_length(read_scores, *args):
    candidates = {length: read_scores(*args, length) for length in HISTORY_LENGTHS}
    length = max(candidates, key=lambda value: candidates[value][0])
    _, temporal, spatial = candidates[length]
    return length, temporal, spatial


def table_s1_scores():
    """Return the per-event test scores and the validation-selected history lengths."""
    models = ("ETAS", *BASELINES, *NEXT_EVENT_RUNS)
    columns = pd.MultiIndex.from_product(
        [CATALOGS, ("Time", "Space")], names=["Catalog", "Component"],
    )
    scores = pd.DataFrame(index=pd.Index(models, name="Model"), columns=columns, dtype=float)
    selected = pd.DataFrame(
        index=pd.Index(models[1:], name="Model"), columns=list(CATALOGS), dtype=int,
    )
    for catalog, (etas_run, prefix) in CATALOGS.items():
        etas = _read_json(ETAS_ARCHIVE / "outputs" / etas_run / "ll_scores.json")["ETAS"]
        scores.loc["ETAS", catalog] = [etas["tll"], etas["sll"]]
        for model in models[1:]:
            if model in BASELINES:
                length, temporal, spatial = _select_history_length(_baseline_scores, catalog, model)
            else:
                length, temporal, spatial = _select_history_length(_next_event_scores, prefix, model)
            scores.loc[model, catalog] = [temporal, spatial]
            selected.loc[model, catalog] = length
    return scores, selected.astype(int)


def table_s4_parameters():
    """Return the ETAS parameter table and the archived source path for each row."""
    sources = {
        "Synthetic": ETAS_ARCHIVE / "configs/Synthetic/simulate_catalog_config.json",
        **{
            catalog: ETAS_ARCHIVE / "outputs" / etas_run / "parameters_0.json"
            for catalog, (etas_run, _) in CATALOGS.items()
        },
    }
    rows = []
    for catalog, path in sources.items():
        payload = _read_json(path)
        if catalog == "Synthetic":
            reference_mag, params = payload["mc"], payload["parameters"]
        else:
            reference_mag, params = payload["m_ref"], payload["final_parameters"]

        # Integrating the spatial kernel subtracts rho * gamma from a.
        rows.append({
            "Catalog": catalog,
            "M_ref": reference_mag,
            "log10(mu)": params["log10_mu"],
            "log10(K0)": params["log10_k0"],
            "alpha": params["a"] - params["rho"] * params["gamma"],
            "log10(c)": params["log10_c"],
            "omega": params["omega"],
            "log10(tau)": params["log10_tau"],
            "log10(d)": params["log10_d"],
            "gamma": params["gamma"],
            "rho": params["rho"],
        })
    relative_sources = {catalog: path.relative_to(PROJECT_ROOT) for catalog, path in sources.items()}
    return pd.DataFrame(rows).set_index("Catalog"), relative_sources


def _seis_elapsed_seconds(path):
    text = path.read_text(encoding="utf-8")
    elapsed = re.findall(
        r"^[ \t]*Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):[ \t]*(\S+)[ \t]*$",
        text, flags=re.MULTILINE,
    )
    status = re.findall(r"^[ \t]*Exit status:[ \t]*(\d+)[ \t]*$", text, flags=re.MULTILINE)
    if len(elapsed) != 1 or status != ["0"]:
        raise ValueError(f"{path}: expected one completed GNU time record with exit status 0")
    parts = elapsed[0].split(":")
    if len(parts) not in (2, 3):
        raise ValueError(f"{path}: unexpected elapsed time {elapsed[0]!r}")
    return sum(float(value) * 60 ** i for i, value in enumerate(reversed(parts)))


def _etas_stage_times(path, stage, config):
    progress = re.findall(
        rf"^>>> {stage}_etas\.py {re.escape(config)} (started|finished) at (.+) (\S+) (\d{{4}})$",
        path.read_text(encoding="utf-8"), flags=re.MULTILINE,
    )
    if [event for event, *_ in progress] != ["started", "finished"]:
        raise ValueError(f"{path}: expected one completed ETAS {stage} run")
    return [(datetime.strptime(f"{stamp} {year}", "%a %b %d %H:%M:%S %Y"), zone)
            for _, stamp, zone, year in progress]


def table_s5_runtimes(*, seis_logs=SEIS_RUNTIME_DIR, etas_logs=ETAS_RUNTIME_DIR):
    """Return original end-to-end job times in seconds and the ETAS/Seis ratio."""
    sources = {
        catalog: (
            Path(seis_logs) / f"{seis}_{NEXT_EVENT_SEED}_power_power_kdedeep_mag2.out",
            Path(etas_logs) / catalog / f"{config}_invert{suffix}.out",
            Path(etas_logs) / catalog / f"{config}_predict{suffix}.out",
        )
        for catalog, (seis, config, suffix) in RUNTIME_LOGS.items()
    }
    missing = [path for paths in sources.values() for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing Table S5 runtime logs:\n" + "\n".join(map(str, missing)))

    rows = []
    for catalog, (seis_path, invert_path, predict_path) in sources.items():
        _, config, _ = RUNTIME_LOGS[catalog]
        seis_seconds = _seis_elapsed_seconds(seis_path)
        progress = _etas_stage_times(invert_path, "invert", config) + _etas_stage_times(predict_path, "predict", config)
        stamps, zones = zip(*progress)
        if len(set(zones)) != 1 or stamps != tuple(sorted(stamps)):
            raise ValueError(f"{catalog}: inconsistent ETAS timestamps across fitting and scoring")
        # Subtract same-zone timestamps to include the interval between the two commands.
        etas_seconds = (stamps[-1] - stamps[0]).total_seconds()
        if not (seis_seconds > 0 and etas_seconds > 0):
            raise ValueError(f"{catalog}: runtime must be positive")
        rows.append({
            "Catalog": catalog,
            "Seis-DeepSTPP": seis_seconds,
            "Full-history ETAS": etas_seconds,
            "Runtime ratio": etas_seconds / seis_seconds,
        })
    return pd.DataFrame(rows).set_index("Catalog")
