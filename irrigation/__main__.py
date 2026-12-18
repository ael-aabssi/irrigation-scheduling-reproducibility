"""Entry point for a synthetic run and independent reproduction using authorised inputs."""

from argparse import ArgumentParser
from pathlib import Path
import json
import torch
from . import workflow as w, data, train


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument(
        "command",
        choices=[
            "demo",
            "inputs",
            "fit",
            "tune",
            "train",
            "station",
            "explore",
            "transfer",
            "report",
        ],
    )
    ap.add_argument(
        "--out", type=Path, required=True, help="Local output directory outside the repository"
    )
    ap.add_argument("--inputs", type=Path, help="Authorised directory outside the repository")
    ap.add_argument(
        "--daily", action="store_true", help="Keep daily decisions in the private output directory"
    )
    args = ap.parse_args()
    if not __debug__:
        ap.error("Use Python without -O. Numerical checks are required.")
    work = args.out.resolve()
    repo = Path(__file__).resolve().parents[1]
    if work.is_relative_to(repo):
        ap.error("Choose an output folder outside the checkout.")
    demo = args.command == "demo"
    if args.command in ("demo", "inputs"):
        if args.inputs:
            ap.error("Synthetic runs do not accept external data.")
        if work.exists():
            ap.error("Choose a new directory for the generated example.")
        if args.command == "inputs":
            data.synthetic(work)
            return
        src = work / "synthetic"
        data.synthetic(src)
    elif args.command == "report":
        from .report import report

        report(work)
        return
    else:
        if not args.inputs:
            ap.error("--inputs is required")
        src = args.inputs.resolve()
        if src.is_relative_to(repo) or src.is_relative_to(work) or work.is_relative_to(src):
            ap.error("Keep input, output and checkout folders separate.")
    torch.set_num_threads(1)
    check = work / "run.json"
    if not check.exists() and not demo and work.exists() and any(work.iterdir()):
        ap.error("Refusing to write into an unrelated directory.")
    work.mkdir(exist_ok=True, parents=True)
    files = [src / n for n in ("station.csv", "model.json", "training_grid.csv")]
    source = Path(__file__).resolve().parent
    settings = dict(
        demo=demo,
        daily=args.daily,
        files=w.pin(src, files),
        code=w.pin(source, sorted(source.glob("*.py"))),
    )
    if check.exists() and json.loads(check.read_text()) != settings:
        ap.error("Source, inputs or run type changed. Use a new output folder.")
    if not check.exists():
        w.write(check, settings)
    if demo:
        print("SYNTHETIC TEST ONLY. One fold, one budget, two short training jobs.", flush=True)
    d, cfg = data.station(src)
    if args.command in ("fit", "demo"):
        folds = w.fit_panel(work, d, cfg, demo)
        if not demo:
            return
    inputs = data.development(src, d, cfg)
    if args.command == "tune":
        train.select(inputs, inputs.weather, inputs.farm, work / "development")
        return
    if args.command in ("train", "demo"):
        selected = (
            {k: (0.0003, 0.0) for k in ("hybrid", "ppo")}
            if demo
            else json.loads((work / "development/selection.json").read_text())
        )
        expected = {k: [0.0003, 0.0] for k in ("hybrid", "ppo")}
        if not demo and selected != expected:
            raise ValueError("Development winner differs from the study setting")
        w.training(work, inputs, demo, selected)
        if not demo:
            return
    if not demo:
        if not (work / "fits/index.json").is_file():
            ap.error("Run fit first.")
        w.verify(work / "fits", json.loads((work / "fits/index.json").read_text()))
        folds = w.fit_panel(work, d, cfg, False)
    modes = ["station", "explore", "transfer"] if demo else [args.command]
    for mode in modes:
        if mode == "transfer":
            record = work / "weather.json"
            current = w.pin(
                src, [src / (site + ".csv") for site in data.SITES[:-1]] + [src / "paired_et0.csv"]
            )
            if record.exists() and json.loads(record.read_text()) != current:
                raise ValueError("Changed climate inputs")
            if not record.exists():
                w.write(record, current)
        w.evaluate(work, src, d, inputs, folds, mode, demo, args.daily)
    if demo:
        from .report import report

        report(work)


if __name__ == "__main__":
    main()
