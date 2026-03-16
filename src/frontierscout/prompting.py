from __future__ import annotations

from jinja2 import Environment, PackageLoader, StrictUndefined


class PromptRenderer:
    def __init__(self) -> None:
        self._env = Environment(
            loader=PackageLoader("frontierscout", "prompts"),
            autoescape=False,
            undefined=StrictUndefined,
            trim_blocks=True,
            lstrip_blocks=True,
        )

    def render(self, template_name: str, **kwargs: object) -> str:
        template = self._env.get_template(template_name)
        return template.render(**kwargs)
