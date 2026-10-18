"""Verify launch failures cannot silently enqueue duplicate or unchecked jobs."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from cluster import submit_training as launch


class SubmitTrainingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "outputs/training").mkdir(parents=True)
        (self.root / "training/configs").mkdir(parents=True)
        (self.root / "cluster").mkdir()
        (self.root / "cluster/train.sbatch").write_text("#!/bin/bash\n")
        for model in launch.MODELS:
            (self.root / "training/configs" / (model + ".json")).write_text("{}")
        self.calls = []
        self.addCleanup(patch.stopall)
        patch.object(launch, "preflight").start()
        patch.object(launch.os, "getuid", return_value=53978, create=True).start()
        patch.object(launch, "checked", side_effect=self.fake_checked).start()

    def fake_checked(self, args, root):
        self.calls.append(args)
        stdout = ""
        if args[0] == "sbatch" and "--test-only" not in args:
            stdout = "12345\n" if args[-2] == "query_token" else "12346\n"
        return subprocess.CompletedProcess(args, 0, stdout, "")

    def test_validate_both_before_submitting_and_persist_each_job(self):
        receipts = launch.submit(self.root, list(launch.MODELS))
        sbatch = [args for args in self.calls if args[0] == "sbatch"]
        self.assertEqual(["--test-only" in args for args in sbatch], [True, True, False, False])
        self.assertEqual([r["job_id"] for r in receipts], ["12345", "12346"])
        stored = [json.loads(line) for line in (self.root / "outputs/training/submissions.jsonl").read_text().splitlines()]
        self.assertEqual(stored, receipts)
        self.assertIn("--time=12:00:00", sbatch[2])
        self.assertIn("--time=06:00:00", sbatch[3])

    def test_active_job_blocks_all_submissions(self):
        def checked(args, root):
            result = self.fake_checked(args, root)
            if args[0] == "squeue":
                result.stdout = "as3_qtok|12345|RUNNING\n"
            return result
        with patch.object(launch, "checked", side_effect=checked):
            with self.assertRaisesRegex(RuntimeError, "already queued/running"):
                launch.submit(self.root, list(launch.MODELS))
        self.assertFalse(any(args[0] == "sbatch" for args in self.calls))

    def test_second_validation_failure_submits_neither_model(self):
        def checked(args, root):
            if args[0] == "sbatch" and "--test-only" in args and args[-2] == "film_conv":
                raise RuntimeError("partition/resource unavailable")
            return self.fake_checked(args, root)
        with patch.object(launch, "checked", side_effect=checked):
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                launch.submit(self.root, list(launch.MODELS))
        self.assertFalse(any(args[0] == "sbatch" and "--test-only" not in args for args in self.calls))

    def test_partial_submission_retains_first_receipt(self):
        def checked(args, root):
            if args[0] == "sbatch" and "--test-only" not in args and args[-2] == "film_conv":
                raise RuntimeError("second submission failed")
            return self.fake_checked(args, root)
        with patch.object(launch, "checked", side_effect=checked):
            with self.assertRaisesRegex(RuntimeError, "second submission"):
                launch.submit(self.root, list(launch.MODELS))
        lines = (self.root / "outputs/training/submissions.jsonl").read_text().splitlines()
        self.assertEqual(len(lines), 1)
        self.assertEqual(json.loads(lines[0])["model"], "query_token")

    def test_check_only_never_submits_or_writes_receipt(self):
        self.assertEqual(launch.submit(self.root, list(launch.MODELS), check_only=True), [])
        self.assertFalse(any(args[0] == "sbatch" and "--test-only" not in args for args in self.calls))
        self.assertFalse((self.root / "outputs/training/submissions.jsonl").exists())

    def test_resume_is_explicit_and_keeps_config_and_run_directory(self):
        start = launch.command(self.root, "query_token", False)
        resume = launch.command(self.root, "query_token", True)
        self.assertEqual(start[:-1], resume[:-1])
        self.assertEqual(start[-1], "start")
        self.assertEqual(resume[-1], "resume")

    def test_local_configs_and_sources_match_reviewed_profile(self):
        root = Path(__file__).resolve().parents[1]
        report = launch.read_json(root / "report/training_profile_result.reported.json")
        for name, checksum in report["source_sha256"].items():
            self.assertEqual(launch.sha256(root / name), checksum, name)
        for model in launch.MODELS:
            config = launch.read_json(root / "training/configs" / (model + ".json"))
            self.assertEqual(config, launch.TrainConfig(model=model).to_dict())
            self.assertEqual(config, report["models"][model]["proposed_config"])


if __name__ == "__main__":
    unittest.main()
