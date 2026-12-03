"""Where on the skin each actuator can be seen: a map, per actuator, of how well a tap at each candidate point would
estimate its deflection, with a linear fit and with one whose sensitivity changes with the flow.

    python -m src.ml.taps.actuator_map                          maps on the CFD data, the confirm sheet's taps drawn
    python -m src.ml.taps.actuator_map --data-dir <extracted>   (on Iridis: the scratch data dir)

actuator_observability scores the taps with a linear estimate: deflection = a * Cp + (flow and other deflections).
Behind a leading-edge flap the flap moves the vortex, so what a degree of deflection does to Cp there depends on alpha
(it can even change sign), and a linear fit over every run averages it towards nothing even where each run shows a
clear change. So each candidate point (cfd_taps.tap_problem, every 5 mm on both skins) is scored twice, as the
cross-validated R^2 of its deflection estimate from that one point's Cp, with the flow (flow_inputs) and the other
deflections known:
    linear      inputs: flow, other deflections, Cp
    flow_dep    the same plus Cp * alpha, Cp * alpha^2 and Cp * beta: a sensitivity that varies with the flow
A point that lights up only in flow_dep sees the actuator, but not linearly: a nonlinear estimator (the PA-AE / LSTM)
can use it, the linear observability score cannot. The flow is given here as one point cannot tell a flap from the
flow; in use the other taps carry it. Sensor noise (SENSOR_NOISE_CP) is added to the held-out Cp.

Saved in selections/<YYYYmmdd-HHMMSS>_actuator_map/:
    actuator_map.parquet   x, y, surface and r2_<model>_<actuator> per candidate
    summary.csv / .png     per actuator: the best R^2 anywhere on the skin and at the confirmed taps, both models
    map_<actuator>.png     the R^2 maps (rows: model, columns: skin) with the hinge line, confirmed and original taps
"""

import argparse
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
from torch import Tensor

from src.config import CONFIG
from src.cfd.geometry import GeometryConfig
from src.data.cfd import CFD_DATA_DIR
from src.ml.taps.actuator_observability import GEOMETRY_FILE, actuator_name, flow_inputs
from src.ml.taps.cfd_taps import DEFLECTIONS, FOLDS, LOWER, OUTPUT_DIR, SEED, UPPER, tap_problem
from src.ml.taps.confirmed_taps import CONFIRM_FILE, ORIGINAL_LAYOUT, read_confirmed
from src.ml.taps.tap_selection import SENSOR_NOISE_CP

MODELS: tuple[str, ...] = ("linear", "flow_dep")
RIDGE: float = 1e-3  # on standardised inputs: only keeps the solve well posed
NEAREST_M: float = 0.01  # a confirmed tap is scored at the nearest candidate on its skin, if within this


def _folds(n: int) -> list[Tensor]:
    order = torch.randperm(n, generator=torch.Generator().manual_seed(SEED))
    return [order[i::FOLDS] for i in range(FOLDS)]


def _inputs(cp: Tensor, known: Tensor, alpha: Tensor, beta: Tensor, model: str) -> Tensor:
    """(C, n, P) fit inputs per candidate: the known inputs (n, Pk) shared, then the candidate's Cp (C, n) terms."""
    terms = [cp] if model == "linear" else [cp, cp * alpha, cp * alpha.pow(2), cp * beta]
    return torch.cat([known.expand(cp.shape[0], -1, -1), torch.stack(terms, dim=2)], dim=2)


def point_r2(cp: Tensor, target: Tensor, known: Tensor, alpha: Tensor, beta: Tensor, model: str) -> Tensor:
    """(C,) pooled out-of-fold R^2 of `target` (N,) estimated from each candidate's Cp (cp: C x N) by least squares on
    `_inputs`, with sensor noise on the held-out Cp. alpha and beta are scaled to about unit size."""
    n = len(target)
    noise = torch.Generator().manual_seed(SEED + 1)
    predicted = torch.empty(cp.shape[0], n, dtype=torch.float64)
    for test in _folds(n):
        train = torch.ones(n, dtype=torch.bool)
        train[test] = False
        x = _inputs(cp[:, train], known[train], alpha[train], beta[train], model)
        mean, std = x.mean(dim=1, keepdim=True), x.std(dim=1, keepdim=True).clamp_min(1e-12)
        xs = (x - mean) / std
        y = target[train] - target[train].mean()
        gram = xs.transpose(1, 2) @ xs + RIDGE * len(y) * torch.eye(x.shape[2], dtype=torch.float64)
        beta_fit = torch.linalg.solve(gram, xs.transpose(1, 2) @ y[None, :, None])  # (C, P, 1)
        noisy = cp[:, test] + SENSOR_NOISE_CP * torch.randn(cp.shape[0], len(test), generator=noise,
                                                            dtype=torch.float64)
        xt = (_inputs(noisy, known[test], alpha[test], beta[test], model) - mean) / std
        predicted[:, test] = (xt @ beta_fit)[..., 0] + target[train].mean()
    return 1.0 - (predicted - target).pow(2).sum(dim=1) / (target - target.mean()).pow(2).sum()


def actuator_maps(data_dir: Path) -> tuple[pl.DataFrame, list[str]]:
    """Every candidate's x, y, surface and r2_<model>_<actuator>; and the actuator names."""
    problem = tap_problem(data_dir)
    runs = problem.runs
    deflections = [c for c in runs.select(pl.col(DEFLECTIONS)).columns if runs[c].n_unique() > 1]
    flow = flow_inputs(runs)
    alpha = runs["alpha_deg"].to_torch().to(torch.float64)
    beta = runs["beta_deg"].to_torch().to(torch.float64)
    alpha, beta = (alpha - alpha.mean()) / alpha.std(), beta / beta.abs().max().clamp_min(1e-12)
    cp = problem.cp.to(torch.float64).T.contiguous()  # (C, N)
    columns = {}
    for column in deflections:
        name = actuator_name(column)
        target = runs[column].to_torch().to(torch.float64)
        others = runs.select([c for c in deflections if c != column]).to_torch(dtype=pl.Float64)
        known = torch.cat([flow, others], dim=1)
        for model in MODELS:
            columns[f"r2_{model}_{name}"] = point_r2(cp, target, known, alpha, beta, model).numpy()
        print(f"{name}: best point R^2 {columns[f'r2_linear_{name}'].max():.2f} linear, "
              f"{columns[f'r2_flow_dep_{name}'].max():.2f} flow-dependent")
    print(f"{runs.height} runs, {problem.candidates.height} candidate points")
    return problem.candidates.select("x", "y", "surface").with_columns(
        pl.Series(k, v) for k, v in columns.items()), [actuator_name(c) for c in deflections]


def layout_positions(confirm_file: Path, original_file: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The confirm sheet's taps and the original layout's, as x, y, surface in CFD axes (planform only)."""
    confirmed = read_confirmed(confirm_file).select(
        x=pl.col("x_cad_mm") / 1e3 - CONFIG.rig.cad_origin_ahead_of_cfd_m, y=pl.col("y_mm") / 1e3, surface="surface")
    original = pl.read_parquet(original_file).select("x", "y", "surface")
    return confirmed, original


def at_taps(maps: pl.DataFrame, taps: pl.DataFrame, column: str) -> np.ndarray:
    """`column` of `maps` at each tap's nearest candidate on its own skin, NaN if none within NEAREST_M."""
    values = []
    for x, y, surface in taps.select("x", "y", "surface").iter_rows():
        skin = maps.filter(pl.col("surface") == surface)
        distance = np.hypot(skin["x"].to_numpy() - x, skin["y"].to_numpy() - y)
        i = int(distance.argmin())
        values.append(float(skin[column][i]) if distance[i] <= NEAREST_M else np.nan)
    return np.array(values)


def summary(maps: pl.DataFrame, names: list[str], confirmed: pl.DataFrame, original: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for name in names:
        row: dict[str, str | float] = {"actuator": name}
        for model in MODELS:
            column = f"r2_{model}_{name}"
            row[f"best_anywhere_{model}"] = float(maps[column].max())
            row[f"best_confirmed_{model}"] = float(np.nanmax(at_taps(maps, confirmed, column)))
            row[f"best_original_{model}"] = float(np.nanmax(at_taps(maps, original, column)))
        rows.append(row)
    return pl.DataFrame(rows)


def plot_summary(table: pl.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 5))
    x = np.arange(table.height)
    bars = [("best_anywhere_linear", "anywhere, linear", "0.75"), ("best_anywhere_flow_dep", "anywhere, flow-dep.", "0.45"),
            ("best_original_linear", "original taps, linear", "tab:orange"),
            ("best_original_flow_dep", "original taps, flow-dep.", "tab:red"),
            ("best_confirmed_linear", "confirmed taps, linear", "tab:cyan"),
            ("best_confirmed_flow_dep", "confirmed taps, flow-dep.", "tab:blue")]
    width = 0.8 / len(bars)
    for k, (column, label, colour) in enumerate(bars):
        ax.bar(x + (k - (len(bars) - 1) / 2) * width, table[column].clip(lower_bound=0).to_numpy(), width,
               label=label, color=colour)
    ax.set_xticks(x, table["actuator"].to_list(), rotation=30, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Best single-point R² of the deflection")
    ax.set_title("Best single tap for each actuator (flow and other deflections known, sensor noise): linear fit vs "
                 "a sensitivity that varies with alpha and beta")
    ax.legend(fontsize=7, ncols=3, loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_map(maps: pl.DataFrame, name: str, confirmed: pl.DataFrame, original: pl.DataFrame,
             geometry: GeometryConfig, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), squeeze=False)
    hinge = geometry.control_surface(name).hinge
    scale = geometry.scale_to_m
    points = None
    for row, model in enumerate(MODELS):
        column = f"r2_{model}_{name}"
        for col, (surface, skin_name) in enumerate([(UPPER, "upper"), (LOWER, "lower")]):
            ax = axes[row, col]
            skin = maps.filter(pl.col("surface") == surface)
            points = ax.scatter(skin["y"].to_numpy(), skin["x"].to_numpy(), c=skin[column].clip(0, 1).to_numpy(),
                                cmap="viridis", vmin=0, vmax=1, marker="s", s=14, linewidths=0)
            ax.plot([hinge.p1[1] * scale, hinge.p2[1] * scale], [hinge.p1[0] * scale, hinge.p2[0] * scale],
                    color="tab:red", lw=2)
            for taps, style in [(original, {"marker": "x", "c": "0.6", "s": 25, "linewidths": 1.0}),
                                (confirmed, {"marker": "o", "facecolors": "none", "edgecolors": "white", "s": 40,
                                             "linewidths": 1.2})]:
                on = taps.filter(pl.col("surface") == surface)
                ax.scatter(on["y"].to_numpy(), on["x"].to_numpy(), **style)
            best = float(skin[column].max())
            ax.set_title(f"{model}, {skin_name} skin: best point R² {best:.2f}", fontsize=9)
            ax.set_aspect("equal")
            ax.invert_yaxis()  # nose at the top
            ax.tick_params(labelsize=7)
    if points is not None:
        fig.colorbar(points, ax=axes, shrink=0.7, label="Single-point R² of the deflection")
    fig.suptitle(f"{name}: where a tap sees it. Red: hinge line; white circles: confirmed taps; grey x: original taps")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(data_dir: Path = CFD_DATA_DIR, confirm_file: Path = CONFIRM_FILE,
         original_file: Path = ORIGINAL_LAYOUT) -> Path:
    maps, names = actuator_maps(data_dir)
    confirmed, original = layout_positions(confirm_file, original_file)
    folder = OUTPUT_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_actuator_map"
    folder.mkdir(parents=True)
    maps.write_parquet(folder / "actuator_map.parquet")
    table = summary(maps, names, confirmed, original)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=2, tbl_width_chars=250):
        print(table)
    table.write_csv(folder / "summary.csv")
    plot_summary(table, folder / "summary.png")
    geometry = GeometryConfig.from_toml(GEOMETRY_FILE)
    for name in names:
        plot_map(maps, name, confirmed, original, geometry, folder / f"map_{name}.png")
    print(f"saved {folder}")
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Map, per actuator, how well a tap at each skin point would see it "
                                                 "(linear and flow-dependent fits).")
    parser.add_argument("--data-dir", type=Path, default=CFD_DATA_DIR,
                        help=f"extracted CFD data: runs.parquet and surface/ (default {CFD_DATA_DIR})")
    parser.add_argument("--confirm-file", type=Path, default=CONFIRM_FILE)
    parser.add_argument("--original", type=Path, default=ORIGINAL_LAYOUT)
    args = parser.parse_args()
    main(args.data_dir, args.confirm_file, args.original)
