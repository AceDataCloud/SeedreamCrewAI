"""Seedream input contracts and native CrewAI generation and query tools."""

from __future__ import annotations

import json
from typing import Any, Literal

from crewai.tools.tool_failure import ToolFailure
from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, model_validator

from ._base import RetrieveTaskInput, ServiceTool, https_urls


class StrictInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


SeedreamModel = Literal[
    "doubao-seedream-5-5-261028",
    "doubao-seedream-5-0-flash-260915",
    "doubao-seedream-5-0-pro-260628",
    "doubao-seedream-5-0-lite-260128",
    "doubao-seedream-4-5-251128",
    "doubao-seedream-4-0-250828",
]
_PRESET_SIZES = {
    "doubao-seedream-5-5-261028": {"1K", "1.5K", "2K"},
    "doubao-seedream-5-0-flash-260915": {"1K", "1.5K", "2K"},
    "doubao-seedream-5-0-pro-260628": {"1K", "1.5K", "2K"},
    "doubao-seedream-5-0-lite-260128": {"2K", "3K", "4K"},
    "doubao-seedream-4-5-251128": {"2K", "4K"},
    "doubao-seedream-4-0-250828": {"1K", "2K", "4K"},
}


class SeedreamInput(StrictInput):
    prompt: str = Field(
        min_length=1, description="Describe the image or the edit to apply."
    )
    model: SeedreamModel = "doubao-seedream-5-0-lite-260128"
    size: str | None = Field(
        default=None,
        pattern=r"^(1K|1\.5K|2K|3K|4K|[1-9][0-9]*x[1-9][0-9]*)$",
        description="A model-specific resolution tier or widthxheight in pixels.",
    )
    image_urls: list[AnyHttpUrl] | None = Field(
        default=None,
        min_length=1,
        max_length=10,
        description="Optional public source image URLs for a reference-based generation or edit.",
    )

    @model_validator(mode="after")
    def validate_size(self):
        if (
            self.size
            and self.size.endswith("K")
            and self.size not in _PRESET_SIZES[self.model]
        ):
            supported = ", ".join(sorted(_PRESET_SIZES[self.model]))
            raise ValueError(
                f"{self.model} supports these resolution tiers: {supported}"
            )
        return self


def _generation_payload(args: dict[str, Any]) -> dict[str, Any]:
    payload = {**args, "response_format": "url", "stream": False, "async": True}
    images = payload.pop("image_urls", None)
    if images:
        payload["image"] = images
    return payload


class _SeedreamTool(ServiceTool):
    service = "Seedream"
    task_path = "/seedream/tasks"

    def _media_urls(self, result: dict[str, Any]) -> list[str]:
        data = result.get("data")
        items = (
            [item for item in data if isinstance(item, dict)]
            if isinstance(data, list)
            else [result]
        )
        return https_urls([item.get("image_url") for item in items])


class SeedreamGenerateImageTool(_SeedreamTool):
    name: str = "Seedream by Ace Data Cloud - Generate Image"
    description: str = (
        "Submit one billable Seedream generation. Save the task_id and pass it to the retrieval tool. "
        "Inspect usage history before resubmitting an uncertain request."
    )
    args_schema: type[BaseModel] = SeedreamInput
    max_usage_count: int | None = 1

    def _run(self, **parameters: Any) -> str | ToolFailure:
        args = SeedreamInput.model_validate(parameters).model_dump(
            mode="json", exclude_none=True
        )
        body = self._request("/seedream/images", _generation_payload(args))
        result = self._normalize(body, "", retrieved=False)
        return result if isinstance(result, ToolFailure) else json.dumps(result)


class SeedreamRetrieveTaskTool(_SeedreamTool):
    name: str = "Seedream by Ace Data Cloud - Retrieve Task"
    description: str = "Read an existing Seedream task by its original ID, optionally waiting up to 240 seconds."
    args_schema: type[BaseModel] = RetrieveTaskInput

    def _run(self, task_id: str, wait_seconds: int = 0) -> str | ToolFailure:
        return self._retrieve(task_id, wait_seconds)
