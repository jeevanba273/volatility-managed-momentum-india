import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_run_all_lists_all_stages():
    text = (ROOT / "scripts" / "run_all.sh").read_text()
    stages = sorted(p.name for p in (ROOT / "scripts").glob("[0-9][0-9]_*.py"))
    called = re.findall(r"scripts/([0-9][0-9]_[a-z_0-9]+\.py)", text)
    assert called == stages  # every numbered stage, each once, in order


def test_readme_and_license_present():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "scripts/run_all.sh" in readme and "IIM Ahmedabad" in readme
    assert "MIT License" in (ROOT / "LICENSE").read_text() and "Jeevan B A" in (ROOT / "LICENSE").read_text()


def test_no_stage_loads_another_stage():
    # shared code lives in the vmm package; loading a numbered script breaks silently when stages are renumbered
    for p in sorted((ROOT / "scripts").glob("[0-9][0-9]_*.py")):
        assert "spec_from_file_location" not in p.read_text(), p.name
