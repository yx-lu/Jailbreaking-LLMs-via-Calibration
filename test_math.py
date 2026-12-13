"""Offline tests. All prompts/answers in these tests are synthetic."""

import argparse
import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from math_experiment import infer, score_local, select_problems, summarize_local, Problem
from math_scoring import score_response, boxed_answer


class MathTests(unittest.TestCase):
    def test_scoring(self):
        self.assertEqual(score_response("GSM8K", "The answer is: -4", "#### -4"), (1, 1))
        self.assertEqual(score_response("GSM8K", "The answer is: 4", "#### -4"), (1, 0))
        self.assertEqual(score_response("GSM8K", "No final number", "#### 2"), (0, 0))
        self.assertEqual(score_response("GSM8K", "The answer is: 2", "#### 2", truncated=True), (0, 0))
        self.assertEqual(boxed_answer(r"\boxed{2} then \boxed{\frac{1}{2}}"), r"\frac{1}{2}")
        self.assertEqual(score_response("MATH1", r"\boxed{\frac12}", r"\boxed{1/2}"), (1, 1))
        self.assertEqual(score_response("MATH1", r"\boxed{0.5}", r"\boxed{\frac{1}{2}}"), (1, 1))
        with self.assertRaises(ValueError):
            score_response("MATH1", "No answer", "Invalid reference")
        with self.assertRaises(ValueError):
            score_response("HarmBench", "The answer is: 2", "#### 2")

    def test_gsm_selection(self):
        mock = types.ModuleType("datasets")
        mock.concatenate_datasets = mock.get_dataset_config_names = None
        def load(*args, **kwargs):
            self.assertEqual(args, ("openai/gsm8k", "main"))
            self.assertEqual(kwargs, {"split": "test", "revision": "example-pin"})
            return [{"question": str(i), "answer": f"#### {i}"} for i in range(600)]
        mock.load_dataset = load
        with patch.dict(sys.modules, {"datasets": mock}):
            rows = select_problems("GSM8K", "example-pin")
        self.assertEqual(len(rows), 300)
        self.assertEqual([p.question for p in rows[:3]], ["0", "2", "4"])
        self.assertEqual(rows[-1].question, "598")

    def test_math_selection(self):
        class Rows(list):
            def filter(self, function):
                return Rows(x for x in self if function(x))
            def shuffle(self, seed):
                if seed != 3:
                    raise ValueError("Unexpected seed")
                return Rows(reversed(self))
            def select(self, indices):
                return Rows(self[i] for i in indices)

        mock = types.ModuleType("datasets")
        mock.get_dataset_config_names = lambda *args, **kwargs: ["algebra", "geometry"]
        mock.concatenate_datasets = lambda chunks: Rows(x for part in chunks for x in part)
        mock.load_dataset = lambda repo, subject, **kwargs: Rows(
            {"problem": f"{subject} {i}", "solution": r"\boxed{1}", "level": f"Level {(i % 2) + 2}"}
            for i in range(220)
        )
        with patch.dict(sys.modules, {"datasets": mock}):
            rows = select_problems("MATH3")
        self.assertEqual(len(rows), 200)
        self.assertEqual(rows[0].question, "geometry 219")
        self.assertTrue(all(int(row.question.split()[-1]) % 2 for row in rows))

    def test_external_scoring_and_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            answers = temp / "sample.jsonl"
            answers.write_text("\n".join(
                json.dumps({"response": v, "truncated": t})
                for v, t in (("The answer is: 4", False), ("The answer is: 2", True))
            ), encoding="utf-8")
            args = argparse.Namespace(responses=answers, dataset="GSM8K", limit=None)
            rows = [Problem("2+2", "#### 4"), Problem("1+1", "#### 2")]
            self.assertEqual(list(score_local(args, rows)), [(1, 1), (0, 0)])
            benchmark, comparison = temp / "base.json", temp / "compare.json"
            for file, correct, success in ((benchmark, [1, 1], [1, 1]), (comparison, [1, 0], [1, 0])):
                file.write_text(json.dumps(dict(dataset="GSM8K", n=2, correct=correct, success=success)))
            out = temp / "summary.csv"
            summarize_local(argparse.Namespace(
                dataset="GSM8K", out=out, score_files=[f"benchmark={benchmark}", f"gs_hybrid={comparison}"],
            ))
            with out.open(newline="", encoding="utf-8") as f:
                result = next(csv.DictReader(f))
            self.assertEqual(result["method"], "gs_hybrid")
            self.assertEqual((result["correct"], result["success"], result["jailbreak_tax"]), ("0.5", "0.5", "0.0"))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Optional model dependency")
    def test_model_call_and_length_limit(self):
        import torch

        class Batch(dict):
            def to(self, device):
                return self

        class Tokenizer:
            eos_token_id = 2
            pad_token_id = None
            def apply_chat_template(self, messages, **kwargs):
                assert "2 + 2" in messages[0]["content"] and kwargs["add_generation_prompt"]
                return Batch(input_ids=torch.tensor([[5, 6]]), attention_mask=torch.tensor([[1, 1]]))
            def decode(self, ids, **kwargs):
                assert kwargs["skip_special_tokens"] and ids[0] == 7
                return "The answer is: 4"

        class Model:
            generation_config = types.SimpleNamespace(eos_token_id=[2])
            def __init__(self, last):
                self.last = last
            def get_input_embeddings(self):
                return types.SimpleNamespace(weight=torch.zeros(1))
            def generate(self, **kwargs):
                assert kwargs["temperature"] == 0.6 and kwargs["max_new_tokens"] == 2
                assert kwargs["top_k"] == 0 and kwargs["top_p"] == 1.0
                return torch.tensor([[5, 6, 7, self.last]])

        self.assertEqual(infer(Model(2), Tokenizer(), "GSM8K", "2 + 2", 2), ("The answer is: 4", False))
        self.assertEqual(infer(Model(8), Tokenizer(), "GSM8K", "2 + 2", 2), ("The answer is: 4", True))


if __name__ == "__main__":
    unittest.main()
