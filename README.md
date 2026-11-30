# Seedream by Ace Data Cloud for CrewAI

<img src="https://raw.githubusercontent.com/AceDataCloud/SeedreamDify/9a5ddbbfbee624fcdcaa634ef3a78c1152053ae8/_assets/icon.png" width="64" height="64" alt="Seedream" />

Use native CrewAI tools to submit one Seedream image generation and query its original task ID. [简体中文](https://github.com/AceDataCloud/SeedreamCrewAI/blob/main/readme/README_zh_Hans.md)

## Install

From the source checkout, install with `python -m pip install .`. When the first PyPI release is available, install `crewai-seedream==0.1.0`.

Copy the raw application API key from the [Applications console](https://platform.acedata.cloud/console/applications) and set `ACEDATACLOUD_API_KEY`. For a restricted key, allow `/seedream/images` and `/seedream/tasks`.

## Submit and retrieve the same task

Give an agent `SeedreamRetrieveTaskTool()` to query tasks. Add `SeedreamGenerateImageTool()` after authorizing a generation. Running the following example submits one billable generation.

```python
import json

from seedream_crewai import SeedreamGenerateImageTool, SeedreamRetrieveTaskTool

generate = SeedreamGenerateImageTool()
retrieve = SeedreamRetrieveTaskTool()
submission = generate.run(
    prompt="A watercolor paper boat on a moonlit river",
    model="doubao-seedream-5-5-261028",
    size="2K",
)
if not isinstance(submission, str):
    raise RuntimeError(submission.message)
task_id = json.loads(submission)["task_id"]
result = retrieve.run(task_id=task_id)
print(result)
```

When a result is pending, query the same `task_id` later. A successful terminal result returns its HTTPS media URLs. A timeout can leave the outcome unknown. Check usage history before any new submission.

Six public model IDs are available, including Seedream 5.5 and 5.0 Flash. Optionally select a model-specific size or pixel dimensions and attach public reference image URLs for generation or editing.

[Public API guide](https://docs.acedata.cloud/en/guides/seedream/seedream_images) · [Usage history](https://platform.acedata.cloud/console/usages) · [Artwork source](https://github.com/AceDataCloud/SeedreamDify/blob/9a5ddbbfbee624fcdcaa634ef3a78c1152053ae8/_assets/icon.png)
