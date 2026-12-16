import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from pydantic import ValidationError

from src.api import main as api_main
from src.api.feedback import FeedbackRequest, feedback_path, save_feedback


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "nested" / "feedback.jsonl"
        env = patch.dict(os.environ, {"FEEDBACK_PATH": str(self.path)})
        env.start()
        self.addCleanup(env.stop)

    def records(self):
        return [json.loads(line) for line in self.path.read_text().splitlines()]

    def test_endpoint_appends_one_json_line_per_submission(self):
        conversation = [
            {"role": "user", "text": "Who was McCray?"},
            {"role": "assistant", "text": "An activist.", "model": "RAG", "system": None},
        ]
        first = asyncio.run(api_main.submit_feedback(FeedbackRequest(
            rating="down", comment="  Missing dates.  ", model="RAG",
            conversation=conversation,
        )))
        second = asyncio.run(api_main.submit_feedback(FeedbackRequest(rating="up")))

        records = self.records()
        self.assertEqual([r["id"] for r in records], [first.id, second.id])
        self.assertEqual(records[0]["rating"], "down")
        self.assertEqual(records[0]["comment"], "Missing dates.")
        self.assertEqual(records[0]["model"], "RAG")
        self.assertEqual(records[0]["conversation"], conversation)
        self.assertTrue(records[0]["timestamp"].endswith("+00:00"))
        self.assertEqual(
            {k: records[1][k] for k in ("rating", "comment", "model", "conversation")},
            {"rating": "up", "comment": None, "model": None, "conversation": []},
        )

    def test_each_answer_records_the_chatbot_and_solver_that_wrote_it(self):
        save_feedback(FeedbackRequest(rating="up", model="M14", conversation=[
            {"role": "user", "text": "Q1", "model": "SGC", "system": "System1"},
            {"role": "assistant", "text": "A1", "model": "SGC", "system": "System2"},
            {"role": "user", "text": "Q2"},
            {"role": "assistant", "text": "A2", "model": "SC"},
            {"role": "user", "text": "Q3"},
            {"role": "assistant", "text": "A3"},
        ]))
        record = self.records()[0]
        self.assertEqual(record["model"], "M14")
        self.assertEqual(record["conversation"], [
            {"role": "user", "text": "Q1"},
            {"role": "assistant", "text": "A1", "model": "SGC", "system": "System2"},
            {"role": "user", "text": "Q2"},
            {"role": "assistant", "text": "A2", "model": "SC", "system": None},
            {"role": "user", "text": "Q3"},
            {"role": "assistant", "text": "A3", "model": None, "system": None},
        ])

    def test_blank_comment_is_saved_as_none(self):
        save_feedback(FeedbackRequest(rating="up", comment="   "))
        self.assertIsNone(self.records()[0]["comment"])

    def test_default_path_is_relative_to_the_backend(self):
        with patch.dict(os.environ, {"FEEDBACK_PATH": ""}):
            self.assertEqual(feedback_path(), Path("data/feedback.jsonl"))

    def test_invalid_feedback_is_rejected(self):
        for fields in (
            {"rating": "meh"},
            {},
            {"rating": "up", "comment": "x" * 2001},
            {"rating": "up", "conversation": [{"role": "system", "text": "Hi"}]},
            {"rating": "up", "conversation": [{"role": "user", "text": "Hi"}] * 101},
            {"rating": "up", "conversation": [
                {"role": "assistant", "text": "Hi", "model": "SGC", "system": "System3"}
            ]},
            {"rating": "up", "conversation": [
                {"role": "assistant", "text": "Hi", "model": "x" * 33}
            ]},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValidationError):
                FeedbackRequest(**fields)

    def test_unwritable_file_returns_500_without_details(self):
        self.path.parent.mkdir(parents=True)
        self.path.mkdir()  # a directory where the file should be
        with self.assertLogs(api_main.logger, "ERROR"), self.assertRaises(HTTPException) as caught:
            asyncio.run(api_main.submit_feedback(FeedbackRequest(rating="up")))
        self.assertEqual(caught.exception.status_code, 500)
        self.assertEqual(caught.exception.detail["code"], "feedback_unavailable")
        self.assertNotIn(str(self.path), str(caught.exception.detail))


if __name__ == "__main__":
    unittest.main()
