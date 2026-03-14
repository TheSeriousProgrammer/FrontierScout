from __future__ import annotations

from enum import Enum
import os
from pathlib import Path
from typing import Callable
from xml.dom import minidom
import xml.etree.ElementTree as ET

from pydantic import BaseModel, ConfigDict, Field
from pydantic import field_validator


class MetricDirection(Enum):
    maximize = "maximize"
    minimize = "minimize"


class MetricSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metric_name: str
    metric_description: str
    metric_direction: MetricDirection


class TrialStatus(str, Enum):
    PENDING = "pending"
    SUCCESS = "success"
    FAILED = "failed"


class TrialRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trial_id: str
    generation: int
    candidate_name: str
    candidate_file: str
    parent_names: list[str] = Field(default_factory=list)
    status: TrialStatus = TrialStatus.PENDING
    score: float | None = None
    metric_values: dict[str, float] | None = None
    error_summary: str | None = None
    retries: int = 0
    created_at: str
    completed_at: str | None = None

    def render(self, include_code: bool = True) -> str:
        root = ET.Element("trial")
        data = self.model_dump()
        for key, value in data.items():
            node = ET.SubElement(root, key)
            if isinstance(value, list):
                for item in value:
                    item_node = ET.SubElement(node, "item")
                    item_node.text = "" if item is None else str(item)
            else:
                node.text = "" if value is None else str(value)

        if include_code:
            code_node = ET.SubElement(root, "code")
            candidate_path = Path(self.candidate_file)
            if candidate_path.exists():
                code_node.text = candidate_path.read_text(encoding="utf-8")
            else:
                code_node.text = ""

        rough = ET.tostring(root, encoding="utf-8")
        return minidom.parseString(rough).toprettyxml(indent="  ")


class SummarizerOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    generation_summary: str
    lessons: list[str]
    avoid_next: list[str]
    promising_next: list[str]
    hypotheses: list[str]


class SearchResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    url: str
    snippet: str


class StudySettings(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    study_name: str
    seed_file: str
    evaluate_fn: Callable[[Path], float | dict[str, float]]
    metrics: list[MetricSpec]

    generations: int = 3
    candidates_per_generation: int = 3
    parent_pool_size: int = 6
    parent_sample_size: int = 2
    parent_temperature: float = 0.7
    repeat_eval: int = 1

    max_fix_retries: int = 1

    experiments_recent_entries: int = 8
    rolling_lessons_max_lines: int = 40
    verbose: bool = False

    research_model: str
    summarizer_model: str
    llm_base_url: str = "https://openrouter.ai/api/v1"
    llm_api_key: str | None = None

    @field_validator("metrics")
    @classmethod
    def _validate_metrics(cls, value: list[MetricSpec]) -> list[MetricSpec]:
        if not value:
            raise ValueError("metrics must contain at least one item")
        names = [m.metric_name for m in value]
        if len(set(names)) != len(names):
            raise ValueError("metrics must have unique metric_name values")
        return value

    @field_validator("repeat_eval")
    @classmethod
    def _validate_repeat_eval(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("repeat_eval must be greater than 0")
        return value

    @property
    def is_multi_metric(self) -> bool:
        return len(self.metrics) > 1

    @property
    def primary_metric(self) -> MetricSpec:
        return self.metrics[0]

    def resolved_llm_api_key(self) -> str | None:
        return self.llm_api_key or os.getenv("LLM_API_KEY")

    def resolved_llm_base_url(self) -> str:
        return os.getenv("LLM_BASE_URL") or self.llm_base_url
