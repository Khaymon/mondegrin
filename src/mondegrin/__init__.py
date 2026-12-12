import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

from dotenv import load_dotenv

from mondegrin.analysis import prepare_records
from mondegrin.aspects import ReferenceLength
from mondegrin.comparison import compare_partition
from mondegrin.config import load_aspects
from mondegrin.report import render


def main():
    parser = argparse.ArgumentParser(prog="mondegrin")
    commands = parser.add_subparsers(dest="command", required=True)
    analysis = commands.add_parser(
        "analyze",
        allow_abbrev=False,
        help="Compare word error rates across groups of recordings",
    )
    analysis.add_argument("dataset", type=Path)
    analysis.add_argument("-o", "--output", type=Path, default=Path("report.html"))
    selection = analysis.add_mutually_exclusive_group()
    selection.add_argument(
        "--config", type=Path, help="YAML file listing the aspects to analyze"
    )
    selection.add_argument(
        "--quantiles",
        type=float,
        nargs="+",
        default=[0.25],
        help="Reference length quantiles in increasing order",
    )
    analysis.add_argument("--min-group-size", type=int, default=10)
    args = parser.parse_args()
    load_dotenv(Path.cwd() / ".env", override=False)
    if args.min_group_size < 2:
        parser.error("--min-group-size must be at least 2")
    if (
        args.output.suffix.lower() != ".html"
        or args.output.resolve() == args.dataset.resolve()
    ):
        parser.error("choose a separate HTML file for the output")
    tmp = None
    try:
        if args.config and args.config.resolve() == args.output.resolve():
            parser.error("the output and config paths must be different")
        aspects = (
            load_aspects(args.config)
            if args.config
            else [ReferenceLength(quantiles=args.quantiles)]
        )
        requirements = {
            requirement for aspect in aspects for requirement in aspect.requirements
        }
        records, excluded = prepare_records(args.dataset, requirements=requirements)
        results = []
        for aspect in aspects:
            partition = aspect.group(records)
            partition.check_membership(records)
            result = compare_partition(partition, args.min_group_size)
            results.append((aspect.title, result))
        page = render(args.dataset.name, results, excluded, args.min_group_size)
        with NamedTemporaryFile(
            dir=args.output.parent, delete=False, mode="w", encoding="utf-8"
        ) as f:
            tmp = Path(f.name)
            f.write(page)
        tmp.replace(args.output)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    print(args.output)
