from __future__ import annotations

import sys
import unittest
from pathlib import Path


BLOCK1_ROOT = Path(__file__).resolve().parents[1]
if str(BLOCK1_ROOT) not in sys.path:
    sys.path.insert(0, str(BLOCK1_ROOT))

from step_pipeline.contracts import LoadedSample  # noqa: E402
from step_pipeline.step03_strict_matching import (  # noqa: E402
    search_date_candidates,
    search_numeric_candidates,
)
from step_pipeline.step05_pipeline import (  # noqa: E402
    lint_template_placeholders,
    process_document,
)


class Block1HardeningTests(unittest.TestCase):
    def test_date_candidates_allow_glued_le_prefix(self) -> None:
        text = "Casablanca,le03/01/2025"
        candidates = search_date_candidates(text, "03/01/2025", [])

        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].positions, [(13, 23)])
        self.assertEqual(candidates[0].matched_text, "03/01/2025")

    def test_numeric_candidates_prefer_longest_non_overlapping_spans(self) -> None:
        text = "TOTAL 162,00 DHS / GENERAL HT 162,00 DHS"
        candidates = search_numeric_candidates(text, 162.0, [])

        self.assertEqual(len(candidates), 1)
        candidate = candidates[0]
        self.assertEqual(
            candidate.positions,
            [(6, 16), (30, 40)],
        )
        self.assertGreater(candidate.diagnostics.get("overlap_pruned_count", 0), 0)

    def test_process_document_avoids_malformed_numeric_replacement_residue(self) -> None:
        sample = LoadedSample(
            doc_id="invoice_numeric",
            raw_path=Path("raw.md"),
            gt_path=Path("gt.json"),
            template_path=Path("template.md"),
            raw_text=(
                "<td>162,00 DHS</td>\n"
                "<td>GENERAL HT 162,00 DHS</td>\n"
                "<td>GENERAL TTC 194,40 DHS</td>\n"
            ),
            gt={"total_ht": 162.0, "total_ttc": 194.4},
            template_text=(
                "<td>{{total_ht}}</td>\n"
                "<td>GENERAL HT {{total_ht}}</td>\n"
                "<td>GENERAL TTC {{total_ttc}}</td>\n"
            ),
        )

        result = process_document(sample)

        self.assertNotIn("}}otal_ht}}", result["reconstructed_text"])
        self.assertNotIn("}}l_ttc}}", result["reconstructed_text"])
        self.assertEqual(
            result["diagnostics"]["malformed_placeholder_residue_count"],
            0,
        )
        self.assertGreater(result["diagnostics"]["overlap_pruned_count"], 0)

    def test_template_lint_detects_duplicated_suffix_pattern(self) -> None:
        lint = lint_template_placeholders("<td>{{total_ht}}otal_ht}}l_ht}}</td>")

        self.assertGreaterEqual(lint["malformed_placeholder_residue_count"], 1)
        self.assertTrue(lint["placeholder_residue_examples"])


if __name__ == "__main__":
    unittest.main()
