from pathlib import Path
import tempfile
import unittest

from app.benchmarks.ifcbench_csv_to_json import convert_ifcbench_csv


class IFCBenchCsvAdapterTests(unittest.TestCase):
    def test_convert_filters_project_and_preserves_free_text_ground_truth(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "ifc-bench-v2.csv"
            csv_path.write_text(
                "\n".join(
                    [
                        "question,ground_truth,ifc_model,project,category",
                        '"Question A","Answer A",arc,ac20,1',
                        '"Question B","Answer B",mep,other,2',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            records = convert_ifcbench_csv(csv_path, project="ac20")

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["qid"], "ifcbench-ac20-0001")
        self.assertEqual(records[0]["graph"], "ac20")
        self.assertEqual(records[0]["question"], "Question A")
        self.assertEqual(records[0]["answer"], "Answer A")
        self.assertEqual(records[0]["answer_kind"], "free_text")
        self.assertEqual(
            records[0]["from_template"],
            {
                "match_category": "ifcbench_category_1",
                "return_pattern_id": "ifcbench_free_text_ground_truth",
                "ifc_model": "arc",
                "project": "ac20",
                "source_row_number": 2,
            },
        )


if __name__ == "__main__":
    unittest.main()

