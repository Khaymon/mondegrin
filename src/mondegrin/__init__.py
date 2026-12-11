import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

from .analysis import compare, load
from .report import render


def main():
    parser = argparse.ArgumentParser(prog="mondegrin")
    commands = parser.add_subparsers(dest="command", required=True)
    analysis = commands.add_parser("analyze", help="Сравнить WER по длине реплик")
    analysis.add_argument("dataset", type=Path)
    analysis.add_argument("-o", "--output", type=Path, default=Path("report.html"))
    analysis.add_argument("--quantile", type=float, default=0.25)
    analysis.add_argument("--min-group-size", type=int, default=10)
    args = parser.parse_args()
    if not 0 < args.quantile < 1:
        parser.error("--quantile должен быть между 0 и 1")
    if args.min_group_size < 2:
        parser.error("--min-group-size должен быть не меньше 2")
    if args.output.suffix.lower() != ".html" or args.output.resolve() == args.dataset.resolve():
        parser.error("укажите отдельный выходной HTML-файл")
    tmp = None
    try:
        records, excluded = load(args.dataset)
        comparison = compare(records, args.quantile, args.min_group_size)
        page = render(args.dataset.name, comparison, excluded, args.quantile, args.min_group_size)
        with NamedTemporaryFile(dir=args.output.parent, delete=False, mode="w", encoding="utf-8") as f:
            tmp = Path(f.name)
            f.write(page)
        tmp.replace(args.output)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Ошибка: {exc}\n")
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    print(args.output)
