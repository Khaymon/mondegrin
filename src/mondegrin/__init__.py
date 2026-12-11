import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

from .analysis import load
from .aspects import ReferenceLength
from .comparison import compare_partition
from .config import load_aspects
from .report import render


def main():
    parser = argparse.ArgumentParser(prog="mondegrin")
    commands = parser.add_subparsers(dest="command", required=True)
    analysis = commands.add_parser("analyze", help="Сравнить WER групп реплик")
    analysis.add_argument("dataset", type=Path)
    analysis.add_argument("-o", "--output", type=Path, default=Path("report.html"))
    selection = analysis.add_mutually_exclusive_group()
    selection.add_argument("--config", type=Path, help="YAML со списком аспектов")
    selection.add_argument("--quantile", type=float, default=0.25, help="Квантиль длины эталона")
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
        if args.config and args.config.resolve() == args.output.resolve():
            parser.error("выходной файл совпадает с конфигом")
        aspects = load_aspects(args.config) if args.config else [ReferenceLength(quantile=args.quantile)]
        records, excluded = load(args.dataset)
        results = []
        for aspect in aspects:
            partition = aspect.group(records)
            partition.check_membership(records)
            result = compare_partition(partition, args.min_group_size)
            results.append((aspect.title, result))
        page = render(args.dataset.name, results, excluded, args.min_group_size)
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
