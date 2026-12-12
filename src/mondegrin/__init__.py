from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated

import typer
from dotenv import load_dotenv

from mondegrin.analysis import prepare_records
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
    config: Annotated[
        Path, typer.Option(help="YAML file listing the aspects to analyze")
    ],
    report_path: Annotated[Path, typer.Option("-o", "--report-path")] = Path(
        "report.html"
    ),
    min_group_size: Annotated[int, typer.Option(min=2)] = 10,
) -> None:
    """Compare word error rates across groups of recordings."""
    if (
        report_path.suffix.lower() != ".html"
        or report_path.resolve() == dataset.resolve()
    ):
        raise typer.BadParameter("choose a separate HTML file for the output")
    if config.resolve() == report_path.resolve():
        raise typer.BadParameter("the output and config paths must be different")
    tmp = None
    try:
        aspects = load_aspects(config)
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
            dir=report_path.parent, delete=False, mode="w", encoding="utf-8"
        ) as f:
            tmp = Path(f.name)
            f.write(page)
        tmp.replace(report_path)
    except (ValueError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    print(report_path)
