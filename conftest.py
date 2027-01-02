"""Use an isolated contract for tests. The app never selects this profile."""

import os
from pathlib import Path

os.environ["PIPELINE_CONFIG"] = str(Path(__file__).parent / "tests/fixtures/pipeline.json")
