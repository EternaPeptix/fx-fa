import copy
import hashlib
import importlib.util
import json
import pathlib
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock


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
RUNNER = load_module("run_dflash2_rank", TRAINING_DIR / "run-dflash2-rank.py")
LAUNCHER = load_module("launch_dflash2_rank", TRAINING_DIR / "launch-dflash2-rank.py")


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
                "tokenization": {
                    "mode": "enable_thinking_false_template_prefix",
                    "original_sha256": "1" * 64,
                    "effective_sha256": "2" * 64,
                    "probe_sha256": "3" * 64,
                    "prompt_tokens": 32,
                    "maximum_prompt_tokens": 1520,
                },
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
                "max_tokens": 512,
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
        self.assertEqual(337487104, draft["parameter_count"])
        self.assertEqual(81, draft["state_key_count"])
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
            (temporary / "train-errors.jsonl").write_text("", encoding="utf-8")
            (temporary / "validation-errors.jsonl").write_text("", encoding="utf-8")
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
        self.assertIn("use_local_synchronization=True", adapter)
        self.assertIn("checkpoint.save_consolidated=final", adapter)
        self.assertIn("force_non_thinking_chat_template", adapter)
        self.assertIn("ApodexTokenizerFactory", adapter)
        self.assertIn("_apodex_original_chat_template", adapter)
        self.assertNotIn("KimiK3DFlashDraftModel", adapter)

    def test_dataset_manifest_is_path_portable_but_recounts_rows(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_value:
            temporary = pathlib.Path(temporary_value)
            train_path = temporary / "train.jsonl"
            validation_path = temporary / "validation.jsonl"
            train_path.write_text(
                json.dumps(self.regenerated_row("train-1", "train", "Train prompt.", "Train response."))
                + "\n",
                encoding="utf-8",
            )
            validation_path.write_text(
                json.dumps(
                    self.regenerated_row(
                        "validation-1",
                        "validation",
                        "Validation prompt.",
                        "Validation response.",
                    )
                )
                + "\n",
                encoding="utf-8",
            )
            (temporary / "train-errors.jsonl").write_text("", encoding="utf-8")
            (temporary / "validation-errors.jsonl").write_text("", encoding="utf-8")
            prompt_hashes: set[str] = set()
            train = VALIDATE.validate_split(train_path, "train", self.contract, prompt_hashes)
            validation = VALIDATE.validate_split(
                validation_path, "validation", self.contract, prompt_hashes
            )
            dataset = self.contract["dataset"]
            manifest = {
                "schema_version": 1,
                "schema": CONTRACT.DATASET_MANIFEST_SCHEMA,
                "contract": {
                    "id": self.contract["id"],
                    "path": "/different/node/path/apodex-dflash2-v1.json",
                    "sha256": CONTRACT.sha256_file(self.contract_path),
                },
                "target": {
                    "model_id": self.contract["target"]["model_id"],
                    "revision": self.contract["target"]["revision"],
                },
                "tokenizer": {
                    "mode": "enable_thinking_false_template_prefix",
                    "original_sha256": "1" * 64,
                    "effective_sha256": "2" * 64,
                    "probe_sha256": "3" * 64,
                },
                "prompt_source": {
                    "dataset": dataset["prompt_source"],
                    "revision": dataset["prompt_source_revision"],
                    "license": dataset["prompt_source_license"],
                    "file": dataset["prompt_source_file"],
                    "file_sha256": dataset["prompt_source_file_sha256"],
                },
                "splits": {"train": train, "validation": validation},
                "generation_errors": {
                    "train": {
                        "file": "train-errors.jsonl",
                        "sha256": CONTRACT.sha256_file(temporary / "train-errors.jsonl"),
                        "rows": 0,
                    },
                    "validation": {
                        "file": "validation-errors.jsonl",
                        "sha256": CONTRACT.sha256_file(temporary / "validation-errors.jsonl"),
                        "rows": 0,
                    },
                },
                "unique_prompt_count": 2,
            }
            for split in manifest["splits"].values():
                split["token_audit"] = {
                    "rows": split["rows"],
                    "sequence_tokens": {"minimum": 16, "median": 16, "p95": 16, "maximum": 16},
                    "supervised_tokens": {"minimum": 4, "median": 4, "maximum": 4},
                    "truncated_rows": 0,
                    "rows_without_valid_anchor": 0,
                }
            manifest["content_sha256"] = CONTRACT.canonical_json_sha256(manifest)
            manifest_path = temporary / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            CONTRACT.validate_dataset_manifest(
                manifest_path,
                self.contract_path,
                train_path,
                validation_path,
                require_production_size=False,
            )

            manifest["splits"]["train"]["rows"] = 2
            manifest["unique_prompt_count"] = 3
            manifest.pop("content_sha256")
            manifest["content_sha256"] = CONTRACT.canonical_json_sha256(manifest)
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(SystemExit):
                CONTRACT.validate_dataset_manifest(
                    manifest_path,
                    self.contract_path,
                    train_path,
                    validation_path,
                    require_production_size=False,
                )

    def test_launchers_bind_image_node_data_and_maintenance_window(self) -> None:
        launcher = (TRAINING_DIR / "launch-dflash2-rank.py").read_text(encoding="utf-8")
        runner = (TRAINING_DIR / "run-dflash2-rank.py").read_text(encoding="utf-8")
        for fragment in (
            "validate_runtime_receipt",
            "validate_dataset_manifest",
            "validate_collective_receipt",
            "expected_node_id",
            "APODEX_LIVE_WORKERS_VERIFIED_STOPPED",
            "require_idle_gpu",
        ):
            self.assertIn(fragment, launcher)
        for fragment in (
            "docker",
            "image",
            "inspect",
            "validate_runtime_image",
            "--runtime-artifact",
            "--network",
            "host",
            "--gpus",
            "all",
            "no-new-privileges",
            "USER=",
            "LOGNAME=",
        ):
            self.assertIn(fragment, runner)
        probe = (TRAINING_DIR / "probe-dflash2-runtime.py").read_text(encoding="utf-8")
        for fragment in (
            "run_qwen35_automodel_target_kernel_smoke",
            "Qwen3_5MoeForCausalLM",
            'experts="torch_mm"',
            'dispatcher="torch"',
            "local_torch_dtype",
        ):
            self.assertIn(fragment, probe)
        self.assertEqual(probe.count("torch.manual_seed(KERNEL_SMOKE_SEED)"), 3)
        self.assertIn("produced a zero embedding gradient", probe)
        self.assertLess(
            probe.index('cuda["qwen35_automodel_target_smoke"]'),
            probe.index('cuda["qwen35_target_smoke"]'),
        )
        validator = (TRAINING_DIR / "dflash2_contract.py").read_text(encoding="utf-8")
        self.assertIn('cuda.get("qwen35_automodel_target_smoke")', validator)
        self.assertIn("native AutoModel target CUDA smoke drift", validator)

    def test_host_identity_is_propagated_without_container_passwd_entry(self) -> None:
        with mock.patch.object(
            RUNNER.pwd,
            "getpwuid",
            return_value=types.SimpleNamespace(pw_name="jeweled"),
        ):
            self.assertEqual("jeweled", RUNNER.host_username(1001))
        self.assertEqual(
            "jeweled",
            LAUNCHER.require_user_environment(
                {"USER": "jeweled", "LOGNAME": "jeweled"}
            ),
        )
        with self.assertRaises(SystemExit):
            LAUNCHER.require_user_environment(
                {"USER": "jeweled", "LOGNAME": "different"}
            )

    def test_packaged_harness_validates_every_runtime_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_value:
            root = pathlib.Path(temporary_value)
            revision = "a" * 40
            files = {}
            for relative in CONTRACT.HARNESS_BUNDLE_FILES:
                source = REPO_ROOT / relative
                destination = root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
                files[relative] = CONTRACT.sha256_file(destination)
            (root / "APODEX_HARNESS_REVISION").write_text(revision + "\n", encoding="utf-8")
            manifest = {
                "schema_version": 1,
                "schema": CONTRACT.HARNESS_BUNDLE_SCHEMA,
                "harness_revision": revision,
                "contract_sha256": files["training/apodex-dflash2-v1.json"],
                "files": files,
            }
            manifest["content_sha256"] = CONTRACT.canonical_json_sha256(manifest)
            (root / "APODEX_DFLASH2_BUNDLE.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            CONTRACT.validate_harness_bundle(root, revision)
            (root / "deploy/training/dflash2_tokenization.py").write_text("drift\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                CONTRACT.validate_harness_bundle(root, revision)

    def test_runtime_build_accepts_only_validated_git_or_packaged_harness(self) -> None:
        build = (TRAINING_DIR / "build-dflash2-runtime.sh").read_text(encoding="utf-8")
        self.assertIn('[[ -d "${repo_root}/.git" ]]', build)
        self.assertIn("APODEX_HARNESS_REVISION_FILE", build)
        self.assertIn("validate_harness_bundle", build)
        self.assertIn('harness=${harness_revision}', build)
        self.assertNotIn('ai.apodex.harness.revision=$(git', build)

    def test_runtime_artifact_identity_survives_engine_local_id_changes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_value:
            temporary = pathlib.Path(temporary_value)
            archive = temporary / "runtime.tar.zst"
            archive.write_bytes(b"portable-runtime-archive")
            harness_revision = "a" * 40
            build_revision = "b" * 40
            image = {
                "Id": "sha256:" + "1" * 64,
                "Architecture": "arm64",
                "Os": "linux",
                "Created": "2026-08-26T20:49:35Z",
                "Config": {
                    "Cmd": ["/bin/bash"],
                    "Env": ["PATH=/usr/bin"],
                    "Labels": {
                        "ai.apodex.nemo-automodel.revision": CONTRACT.NEMO_AUTOMODEL_REVISION,
                        "ai.apodex.base-image.id": self.contract["runtime"]["base_image_id"],
                        "ai.apodex.harness.revision": build_revision,
                    },
                    "WorkingDir": "/workspace",
                },
                "RootFS": {"Type": "layers", "Layers": ["sha256:" + "2" * 64]},
            }
            content = CONTRACT.image_content_descriptor(image)
            artifact = {
                "schema_version": 1,
                "schema": CONTRACT.RUNTIME_ARTIFACT_SCHEMA,
                "contract": {
                    "id": self.contract["id"],
                    "sha256": CONTRACT.sha256_file(self.contract_path),
                },
                "harness_revision": harness_revision,
                "build_harness_revision": build_revision,
                "image": {
                    "tag": self.contract["runtime"]["image_tag"],
                    "source_engine_image_id": image["Id"],
                    "archive_config_sha256": "4" * 64,
                    "content": content,
                    "content_sha256": CONTRACT.canonical_json_sha256(content),
                },
                "archive": {
                    "file": archive.name,
                    "bytes": archive.stat().st_size,
                    "sha256": CONTRACT.sha256_file(archive),
                },
            }
            artifact["content_sha256"] = CONTRACT.canonical_json_sha256(artifact)
            manifest = temporary / "runtime-artifact.json"
            manifest.write_text(json.dumps(artifact), encoding="utf-8")
            loaded = CONTRACT.validate_runtime_artifact(
                manifest,
                self.contract_path,
                harness_revision,
                archive_path=archive,
            )
            containerd_image = copy.deepcopy(image)
            containerd_image["Id"] = "sha256:" + "3" * 64
            containerd_image["Descriptor"] = {"digest": containerd_image["Id"]}
            self.assertNotEqual(image["Id"], containerd_image["Id"])
            self.assertEqual(
                CONTRACT.image_content_descriptor(image),
                CONTRACT.image_content_descriptor(containerd_image),
            )
            self.assertEqual(
                containerd_image["Id"],
                CONTRACT.validate_runtime_image(containerd_image, loaded, self.contract),
            )


if __name__ == "__main__":
    unittest.main()
