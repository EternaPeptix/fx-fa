import copy
import hashlib
import importlib.util
import json
import pathlib
import sys
import tempfile
import unittest


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
TRAINING_DIR = REPO_ROOT / "deploy/training"
sys.path.insert(0, str(TRAINING_DIR))


def load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CONTRACT = load_module("dflash2_contract", TRAINING_DIR / "dflash2_contract.py")
SELECT = load_module("select_dflash2_prompts", TRAINING_DIR / "select-dflash2-prompts.py")
VALIDATE = load_module("validate_dflash2_data", TRAINING_DIR / "validate-dflash2-data.py")


class DFlash2ContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.contract_path = REPO_ROOT / "training/apodex-dflash2-v1.json"
        self.contract = CONTRACT.load_contract(self.contract_path)

    def regenerated_row(self, sample_id: str, split: str, prompt: str, response: str) -> dict:
        dataset = self.contract["dataset"]
        return {
            "schema": CONTRACT.DATASET_SCHEMA,
            "sample_id": sample_id,
            "group_id": sample_id,
            "split": split,
            "secret_free": True,
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": response},
            ],
            "prompt": {
                "sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "source": {
                    "dataset": dataset["prompt_source"],
                    "revision": dataset["prompt_source_revision"],
                    "license": dataset["prompt_source_license"],
                    "file": dataset["prompt_source_file"],
                    "file_sha256": dataset["prompt_source_file_sha256"],
                    "row": 1,
                },
            },
            "target_generation": {
                "model_id": self.contract["target"]["model_id"],
                "served_model_id": self.contract["target"]["served_model_id"],
                "revision": self.contract["target"]["revision"],
                "thinking": False,
                "generated_by_target": True,
                "temperature": 0.0,
                "response_sha256": hashlib.sha256(response.encode()).hexdigest(),
            },
        }

    def test_contract_pins_distinct_mask_and_fast_draft_shape(self) -> None:
        draft = self.contract["draft"]
        tokens = self.contract["target"]["token_ids"]
        self.assertEqual(248070, draft["mask_token_id"])
        self.assertNotIn(draft["mask_token_id"], [tokens["pad"], *tokens["eos"]])
        self.assertEqual([1, 10, 19, 28, 37], draft["target_layer_ids"])
        self.assertEqual(4096, draft["intermediate_size"])
        self.assertEqual("DFlash2", self.contract["implementation"]["algorithm"])
        self.assertEqual(
            "06d223e493c9e3822c7862ae0705c1a0e4705fd21385276917fc8348e7ce7b0f",
            self.contract["dataset"]["prompt_source_file_sha256"],
        )

        corrupted = copy.deepcopy(self.contract)
        corrupted["draft"]["mask_token_id"] = tokens["pad"]
        with self.assertRaises(SystemExit):
            CONTRACT.validate_contract(corrupted)

    def test_prompt_selector_ignores_source_assistant_response(self) -> None:
        row = {
            "conversations": [
                {"from": "human", "value": "  Keep this prompt.  "},
                {"from": "gpt", "value": "Never train this source answer."},
            ]
        }
        self.assertEqual("Keep this prompt.", SELECT.first_user_prompt(row))
        self.assertEqual(
            SELECT.selection_key(62583, 7, "Keep this prompt."),
            SELECT.selection_key(62583, 7, "Keep this prompt."),
        )

    def test_dataset_validator_rejects_cross_split_prompt_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_value:
            temporary = pathlib.Path(temporary_value)
            train_path = temporary / "train.jsonl"
            validation_path = temporary / "validation.jsonl"
            prompt = "Explain deterministic speculative decoding."
            train_path.write_text(
                json.dumps(self.regenerated_row("train-1", "train", prompt, "Training response.")) + "\n",
                encoding="utf-8",
            )
            validation_path.write_text(
                json.dumps(self.regenerated_row("validation-1", "validation", prompt, "Validation response."))
                + "\n",
                encoding="utf-8",
            )
            prompt_hashes: set[str] = set()
            summary = VALIDATE.validate_split(train_path, "train", self.contract, prompt_hashes)
            self.assertEqual(1, summary["rows"])
            with self.assertRaises(SystemExit):
                VALIDATE.validate_split(validation_path, "validation", self.contract, prompt_hashes)

    def test_adapter_records_narrow_upstream_workaround(self) -> None:
        adapter = (TRAINING_DIR / "apodex_dflash2_recipe.py").read_text(encoding="utf-8")
        self.assertIn("dataclasses.replace(spec, build_draft_config=None)", adapter)
        self.assertIn("draft_intermediate_size", adapter)
        self.assertIn("Qwen3DFlash2DraftModel", adapter)
        self.assertNotIn("KimiK3DFlashDraftModel", adapter)


if __name__ == "__main__":
    unittest.main()
