from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

from pipeline.core.job_store import JobStore

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import migrate_kie_templates as migrate_script


def _preset_factory(
    *,
    system_prompt: str,
    extraction_keys: list[str],
    force_prompt: dict | None = None,
):
    def _build():
        return {
            "key_info": SimpleNamespace(
                system_prompt=system_prompt,
                extraction_keys=extraction_keys,
                validation_rules={"field": "required"},
                regex_patterns={"field": ".*"},
                regex_descriptions={"field": "any"},
                force_prompt=force_prompt,
            )
        }

    return _build


def test_migrate_kie_templates_supports_custom_db_path(tmp_path, monkeypatch):
    db_path = tmp_path / "templates.db"
    presets = {
        "invoice": _preset_factory(
            system_prompt="Extract invoice",
            extraction_keys=["invoice_number", "total"],
        ),
        "builder": _preset_factory(
            system_prompt="Extract builder",
            extraction_keys=["field"],
            force_prompt={
                "user_prompt_builder": lambda content: f"Use this: {content}",
            },
        ),
    }
    monkeypatch.setattr(migrate_script.ConfigLoader, "PRESET_MAP", presets)

    exit_code = migrate_script.main(["--db-path", str(db_path)])

    assert exit_code == 0

    store = JobStore(
        db_path=str(db_path),
        artifacts_root=str(tmp_path / "artifacts"),
    )
    templates = {row["name"]: row for row in store.list_kie_templates()}

    assert set(templates) == {"invoice", "builder"}
    assert templates["invoice"]["system_prompt"] == "Extract invoice"
    assert templates["invoice"]["extraction_keys"] == ["invoice_number", "total"]
    assert templates["builder"]["force_prompt"]["user_prompt_template"] == (
        "Use this: {document_content}"
    )
