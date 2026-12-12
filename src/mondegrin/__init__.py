import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated

import typer
from dotenv import load_dotenv

from mondegrin.analysis import prepare_records
from mondegrin.aspects import ReferenceLength
from mondegrin.comparison import compare_partition
from mondegrin.config import load_aspects
from mondegrin.report import render

app = typer.Typer(
    name="mondegrin",
    add_completion=False,
    context_settings={"help_option_names": ["-h", "--help"]},
)


@app.callback()
def configure() -> None:
    load_dotenv(Path.cwd() / ".env", override=False)


@app.command()
def analyze(
    dataset: Path,
    output: Annotated[Path, typer.Option("-o", "--output")] = Path("report.html"),
    config: Annotated[
        Path | None, typer.Option(help="YAML file listing the aspects to analyze")
    ] = None,
    quantiles: Annotated[
        list[float] | None,
        typer.Option(
            help="Reference length quantiles in increasing order (default: 0.25)"
        ),
    ] = None,
    min_group_size: Annotated[int, typer.Option(min=2)] = 10,
) -> None:
    """Compare word error rates across groups of recordings."""
    if config is not None and quantiles:
        raise typer.BadParameter("--config and --quantiles are mutually exclusive")
    if output.suffix.lower() != ".html" or output.resolve() == dataset.resolve():
        raise typer.BadParameter("choose a separate HTML file for the output")
    if config and config.resolve() == output.resolve():
        raise typer.BadParameter("the output and config paths must be different")
    tmp = None
    try:
        aspects = (
            load_aspects(config)
            if config
            else [ReferenceLength(quantiles=quantiles or [0.25])]
        )
        requirements = {
            requirement for aspect in aspects for requirement in aspect.requirements
        }
        records, excluded = prepare_records(dataset, requirements=requirements)
        results = []
        for aspect in aspects:
            partition = aspect.group(records)
            partition.check_membership(records)
            result = compare_partition(partition, min_group_size)
            results.append((aspect.title, result))
        page = render(dataset.name, results, excluded, min_group_size)
        with NamedTemporaryFile(
            dir=output.parent, delete=False, mode="w", encoding="utf-8"
        ) as f:
            tmp = Path(f.name)
            f.write(page)
        tmp.replace(output)
    except (ValueError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    print(output)


def main() -> None:
    # Typer accepts repeated list options. Expand the existing space-separated syntax.
    args = sys.argv[1:].copy()
    index = 0
    while index < len(args):
        if args[index] == "--":
            break
        if args[index] == "--quantiles":
            index += 2
            while index < len(args) and not args[index].startswith("-"):
                args.insert(index, "--quantiles")
                index += 2
        else:
            index += 1
    try:
        app(args=args, prog_name="mondegrin")
    except SystemExit as exc:
        if exc.code != 0:
            raise
