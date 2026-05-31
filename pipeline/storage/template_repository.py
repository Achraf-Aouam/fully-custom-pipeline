from __future__ import annotations

from typing import Any, Dict, List, Optional

from pipeline.storage.utils import dumps_json, loads_json, utc_now_iso


class TemplateRepository:
    def save_kie_template(
        self,
        name: str,
        description: str = "",
        system_prompt: Optional[str] = None,
        extraction_keys: Optional[List[str]] = None,
        validation_rules: Optional[Dict[str, Any]] = None,
        regex_patterns: Optional[Dict[str, Any]] = None,
        regex_descriptions: Optional[Dict[str, Any]] = None,
        force_prompt: Optional[Dict[str, Any]] = None,
    ) -> None:
        now = utc_now_iso()
        with self._get_conn() as conn:
            existing = conn.execute(
                "SELECT created_at FROM kie_templates WHERE name = ?",
                (name,),
            ).fetchone()
            created_at = existing["created_at"] if existing else now
            conn.execute(
                """
                INSERT OR REPLACE INTO kie_templates(
                    name, description, system_prompt, extraction_keys,
                    validation_rules, regex_patterns, regex_descriptions,
                    force_prompt, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    name,
                    description,
                    system_prompt,
                    dumps_json(extraction_keys),
                    dumps_json(validation_rules),
                    dumps_json(regex_patterns),
                    dumps_json(regex_descriptions),
                    dumps_json(force_prompt),
                    created_at,
                    now,
                ),
            )

    def get_kie_template(self, name: str) -> Optional[Dict[str, Any]]:
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM kie_templates WHERE name = ?",
                (name,),
            ).fetchone()
        return self._template_row_to_dict(row) if row else None

    def list_kie_templates(self) -> List[Dict[str, Any]]:
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM kie_templates ORDER BY name ASC"
            ).fetchall()
        return [self._template_row_to_dict(row) for row in rows]

    def delete_kie_template(self, name: str) -> bool:
        with self._get_conn() as conn:
            deleted = conn.execute(
                "DELETE FROM kie_templates WHERE name = ?",
                (name,),
            ).rowcount
        return deleted > 0

    def _template_row_to_dict(self, row) -> Dict[str, Any]:
        return {
            "name": row["name"],
            "description": row["description"],
            "system_prompt": row["system_prompt"],
            "extraction_keys": loads_json(row["extraction_keys"]),
            "validation_rules": loads_json(row["validation_rules"]),
            "regex_patterns": loads_json(row["regex_patterns"]),
            "regex_descriptions": loads_json(row["regex_descriptions"]),
            "force_prompt": loads_json(row["force_prompt"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
