from jinja2 import Environment, PackageLoader, StrictUndefined, select_autoescape


def render(data: dict) -> str:
    env = Environment(
        loader=PackageLoader("mondegrin", "templates"),
        autoescape=select_autoescape(("html",)),
        undefined=StrictUndefined,
    )
    env.policies["json.dumps_kwargs"] = {
        "ensure_ascii": False,
        "separators": (",", ":"),
    }
    return env.get_template("report.html").render(data=data)
