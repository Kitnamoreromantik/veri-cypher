import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))

import utils.logger as app_logger  # noqa: E402
from loguru import logger  # noqa: E402
from main import configure_case_logging  # noqa: E402
from run_experiments import (  # noqa: E402
    EXPERIMENT_LOG_DIR_ENV,
    case_log_directory,
    case_log_file_stem,
)


class ExperimentLoggingTests(unittest.TestCase):
    def tearDown(self):
        self._reset_stdout_tee()

    def _reset_stdout_tee(self):
        sys.stdout = sys.__stdout__
        if app_logger._active_tee is not None:
            app_logger._active_tee.close()
            app_logger._active_tee = None

    def test_case_log_paths_use_result_stem_identifier(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            previous = os.environ.get(EXPERIMENT_LOG_DIR_ENV)
            os.environ[EXPERIMENT_LOG_DIR_ENV] = temp_dir
            try:
                case = SimpleNamespace(
                    output_path=(
                        "experimental_results/CypherBench_parallel/company/"
                        "company_limit2_answers_veri_cypher_z-ai-glm-5.1.json"
                    )
                )

                log_stem = case_log_file_stem(case)
                log_dir = case_log_directory(case, 1)
            finally:
                if previous is None:
                    os.environ.pop(EXPERIMENT_LOG_DIR_ENV, None)
                else:
                    os.environ[EXPERIMENT_LOG_DIR_ENV] = previous

            self.assertEqual(
                log_stem,
                "company_limit2_answers_veri_cypher_z-ai-glm-5.1",
            )
            self.assertEqual(
                log_dir,
                Path(temp_dir)
                / "case_001_company_limit2_answers_veri_cypher_z-ai-glm-5.1",
            )

    def test_case_logging_honors_explicit_case_dir_when_env_is_set(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            env_dir = root / "shard_1"
            case_dir = (
                env_dir / "case_001_company_limit2_answers_veri_cypher_z-ai-glm-5.1"
            )
            log_stem = "company_limit2_answers_veri_cypher_z-ai-glm-5.1"
            previous = os.environ.get(EXPERIMENT_LOG_DIR_ENV)
            os.environ[EXPERIMENT_LOG_DIR_ENV] = str(env_dir)
            try:
                configure_case_logging(case_dir, log_stem=log_stem)
                logger.info("case-specific log marker")
                logger.complete()
            finally:
                if previous is None:
                    os.environ.pop(EXPERIMENT_LOG_DIR_ENV, None)
                else:
                    os.environ[EXPERIMENT_LOG_DIR_ENV] = previous
                self._reset_stdout_tee()

            self.assertTrue((case_dir / f"{log_stem}.log").is_file())
            self.assertTrue((case_dir / f"{log_stem}.txt").is_file())
            self.assertFalse((env_dir / f"{log_stem}.log").exists())
            self.assertFalse((env_dir / f"{log_stem}.txt").exists())


if __name__ == "__main__":
    unittest.main()
