"""Command line interface.

    pdmaint download          fetch and checksum the dataset
    pdmaint all               run everything and write reports/
    pdmaint brief --top 3     write briefs for the highest-scoring machines
    pdmaint predict ...       score one reading from the command line
    pdmaint serve             start the FastAPI service

Every subcommand takes the paths and the cost ratio as options, so a reviewer
can rerun the numbers under their own assumptions without editing code.
"""

from __future__ import annotations

import argparse
import json
import sys

from . import config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pdmaint",
        description="Hybrid ML + LLM predictive maintenance on the UCI AI4I 2020 dataset.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    download = sub.add_parser("download", help="download and verify the dataset")
    download.add_argument("--force", action="store_true", help="re-download even if cached")

    run = sub.add_parser("all", help="run the full pipeline and write reports")
    run.add_argument("--cost-ratio", type=float, default=config.COST_FALSE_NEGATIVE / config.COST_FALSE_POSITIVE)
    run.add_argument("--folds", type=int, default=config.N_SPLITS)
    run.add_argument("--inner-folds", type=int, default=config.INNER_SPLITS)
    run.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    run.add_argument("--briefs", type=int, default=5, help="how many example briefs to write")
    run.add_argument("--no-llm", action="store_true", help="force the template explainer")
    run.add_argument("--json", action="store_true", help="print the results dictionary")

    brief = sub.add_parser("brief", help="write briefs for flagged machines")
    brief.add_argument("--top", type=int, default=3)
    brief.add_argument("--cost-ratio", type=float, default=config.COST_FALSE_NEGATIVE / config.COST_FALSE_POSITIVE)
    brief.add_argument("--no-llm", action="store_true")

    predict = sub.add_parser("predict", help="score one reading")
    predict.add_argument("--air", type=float, required=True, help="air temperature, K")
    predict.add_argument("--process", type=float, required=True, help="process temperature, K")
    predict.add_argument("--rpm", type=float, required=True)
    predict.add_argument("--torque", type=float, required=True)
    predict.add_argument("--wear", type=float, required=True)
    predict.add_argument("--type", default="M", choices=list(config.PRODUCT_TYPES))
    predict.add_argument("--brief", action="store_true")

    serve = sub.add_parser("serve", help="run the FastAPI service")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true")
    return parser


def _run_all(args) -> int:
    from .pipeline import run_all

    results = run_all(
        seed=args.seed,
        n_splits=args.folds,
        inner_splits=args.inner_folds,
        cost_fn=args.cost_ratio,
        cost_fp=1.0,
        brief_count=args.briefs,
        prefer_llm=not args.no_llm,
    )
    if args.json:
        print(json.dumps(results, indent=2, default=str))
        return 0
    summary = results["cross_validation"]["final_gbm_physics"]
    print(f"final model, {args.folds}-fold CV, threshold fitted inside each fold")
    print(f"  PR-AUC      {summary['pr_auc_mean']:.3f} +/- {summary['pr_auc_std']:.3f}")
    print(f"  ROC-AUC     {summary['roc_auc_mean']:.3f} +/- {summary['roc_auc_std']:.3f}")
    print(f"  recall      {summary['recall_mean']:.3f}")
    print(f"  precision   {summary['precision_mean']:.3f}")
    print(f"  threshold   {summary['threshold_mean']:.3f}")
    print(f"  cost / 1000 {summary['cost_per_1000_mean']:.1f}")
    holdout = results["holdout"]["metrics"]
    print(f"time-ordered holdout: PR-AUC {holdout['pr_auc']:.3f}, recall {holdout['recall']:.3f}")
    print(f"reports written to {config.reports_dir()}")
    return 0


def _run_download(args) -> int:
    from .data import describe_dataset, download_dataset, load_verified

    path = download_dataset(force=args.force)
    df = load_verified(path)
    info = describe_dataset(df)
    print(f"{path} verified ({info['sha256'][:16]}...)")
    print(f"{info['rows']:,} rows, {info['failures']} failures, modes {info['modes']}")
    return 0


def _run_brief(args) -> int:
    from .pipeline import run_all

    results = run_all(
        cost_fn=args.cost_ratio,
        cost_fp=1.0,
        brief_count=args.top,
        prefer_llm=not args.no_llm,
    )
    for brief in results.get("briefs", []):
        print(f"\n===== {brief['machine_id']} (p={brief['probability']:.3f}, "
              f"actual failure={brief['actual_failure']}) =====")
        print(brief["markdown"])
    print(f"written under {config.reports_dir() / 'briefs'}")
    return 0


def _run_predict(args) -> int:
    from .service import Reading, score

    prediction = score(
        Reading(
            air_temperature_k=args.air,
            process_temperature_k=args.process,
            rotational_speed_rpm=args.rpm,
            torque_nm=args.torque,
            tool_wear_min=args.wear,
            product_type=args.type,
            include_brief=args.brief,
        )
    )
    print(prediction.model_dump_json(indent=2))
    return 0


def _run_serve(args) -> int:
    import uvicorn

    uvicorn.run("pdmaint.service:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "download": _run_download,
        "all": _run_all,
        "brief": _run_brief,
        "predict": _run_predict,
        "serve": _run_serve,
    }
    return handlers[args.command](args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
