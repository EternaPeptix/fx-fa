import importlib.util
import json
import pathlib
import struct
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


CONTRACT = load_module("mtp_contract", TRAINING_DIR / "mtp_contract.py")
PREPARE = load_module("prepare_native_mtp_data", TRAINING_DIR / "prepare-native-mtp-data.py")
TRAINER = load_module("train_native_mtp", TRAINING_DIR / "train-native-mtp.py")
TRAINING_CLUSTER = load_module("training_cluster", TRAINING_DIR / "training_cluster.py")


class FakeTokenizer:
    ROLE_IDS = {"system": 10, "user": 11, "assistant": 12, "tool": 13}

    def apply_chat_template(self, messages, **kwargs):
        self.kwargs = kwargs
        tokens = [1]
        for message in messages:
            tokens.append(self.ROLE_IDS[message["role"]])
            tokens.extend(ord(character) % 97 + 20 for character in (message.get("content") or ""))
            tokens.append(2)
        return tokens


class FakeMappingTokenizer(FakeTokenizer):
    def apply_chat_template(self, messages, **kwargs):
        return {"input_ids": super().apply_chat_template(messages, **kwargs), "attention_mask": [1]}


def write_safetensors(path: pathlib.Path, names: list[str]) -> dict:
    header = {}
    offset = 0
    for name in names:
        header[name] = {"dtype": "BF16", "shape": [1], "data_offsets": [offset, offset + 2]}
        offset += 2
    header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(offset))
    return {name: {"dtype": "BF16", "shape": [1]} for name in names}


class MTPTrainingContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.contract_path = REPO_ROOT / "training/apodex-native-mtp-v1.json"
        self.contract = CONTRACT.load_json(self.contract_path, "training contract")
        CONTRACT.validate_contract(self.contract)

    def test_incremental_chat_mask_marks_only_assistant_delta(self) -> None:
        tokenizer = FakeTokenizer()
        ids, mask = PREPARE.tokenize_with_assistant_mask(
            tokenizer,
            [
                {"role": "system", "content": "s"},
                {"role": "user", "content": "u"},
                {"role": "assistant", "content": "answer"},
            ],
            None,
        )
        self.assertEqual(len(ids), len(mask))
        assistant_start = ids.index(FakeTokenizer.ROLE_IDS["assistant"])
        self.assertEqual([0] * assistant_start, mask[:assistant_start])
        self.assertTrue(all(mask[assistant_start:]))
        self.assertFalse(tokenizer.kwargs["enable_thinking"])
        mapped_ids, mapped_mask = PREPARE.tokenize_with_assistant_mask(
            FakeMappingTokenizer(),
            [{"role": "user", "content": "u"}, {"role": "assistant", "content": "answer"}],
            None,
        )
        self.assertEqual(len(mapped_ids), len(mapped_mask))

    def test_dataset_validation_rejects_cross_split_group_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_value:
            temporary = pathlib.Path(temporary_value)
            files = []
            totals = {"rows": 0, "tokens": 0, "supervised_tokens": 0}
            for split, group in (("train", "a" * 64), ("validation", "a" * 64)):
                input_ids = [1, 2, 3, 4, 5]
                row = {
                    "schema_version": 1,
                    "schema": CONTRACT.DATASET_SCHEMA,
                    "split": split,
                    "sample_digest": ("b" if split == "train" else "c") * 64,
                    "group_digest": group,
                    "source_row_sha256": "d" * 64,
                    "token_sequence_sha256": CONTRACT.canonical_digest(input_ids),
                    "input_ids": input_ids,
                    "loss_mask": [0, 0, 1, 1, 1],
                    "token_count": 5,
                    "supervised_token_count": 3,
                }
                path = temporary / f"{split}.jsonl"
                path.write_bytes(CONTRACT.canonical_bytes(row) + b"\n")
                files.append(
                    {
                        "split": split,
                        "path": path.name,
                        "sha256": CONTRACT.sha256_file(path),
                        "bytes": path.stat().st_size,
                        "rows": 1,
                        "tokens": 5,
                        "supervised_tokens": 3,
                        "minimum_tokens": 5,
                        "maximum_tokens": 5,
                    }
                )
                totals["rows"] += 1
                totals["tokens"] += 5
                totals["supervised_tokens"] += 3
            manifest = {
                "schema_version": 1,
                "schema": CONTRACT.DATASET_SCHEMA,
                "contract_id": CONTRACT.CONTRACT_ID,
                "contract_sha256": CONTRACT.sha256_file(self.contract_path),
                "target": {
                    "model_id": CONTRACT.MODEL_ID,
                    "revision": CONTRACT.REVISION,
                    "thinking": False,
                    "responses_regenerated_by_target": True,
                },
                "tokenizer_files": self.contract["target"]["tokenizer_files"],
                "max_length": self.contract["dataset"]["maximum_sequence_tokens"],
                "sources": [
                    {
                        "split": split,
                        "sha256": ("e" if split == "train" else "f") * 64,
                        "bytes": 1,
                    }
                    for split in ("train", "validation")
                ],
                "files": files,
                "totals": totals,
            }
            manifest_path = temporary / "APODEX_MTP_DATASET.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(SystemExit):
                CONTRACT.validate_dataset_files(manifest_path, manifest, self.contract, self.contract_path)

    def test_overlay_accepts_exact_mtp_surface_and_rejects_frozen_tensor(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_value:
            temporary = pathlib.Path(temporary_value)
            model_dir = temporary / "model"
            candidate_dir = temporary / "candidate"
            model_dir.mkdir()
            candidate_dir.mkdir()
            mtp_names = [f"mtp.tensor.{index:03d}" for index in range(CONTRACT.MTP_TENSOR_COUNT)]
            base_schema = write_safetensors(model_dir / "model-00015-of-00015.safetensors", mtp_names)
            weight_map = {
                **{name: "model-00015-of-00015.safetensors" for name in mtp_names},
                **{
                    f"model.frozen.{index:04d}": "model-00001-of-00015.safetensors"
                    for index in range(1811 - CONTRACT.MTP_TENSOR_COUNT)
                },
            }
            (model_dir / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}), encoding="utf-8"
            )
            artifact = candidate_dir / "candidate.safetensors"
            write_safetensors(artifact, mtp_names)
            metrics_path = candidate_dir / "training-metrics.jsonl"
            metrics_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "optimizer_step": 1,
                        "micro_steps": 4,
                        "epoch": 0,
                        "loss": 1.25,
                        "grad_norm": 0.5,
                        "world_size": 5,
                        "gradient_accumulation": 4,
                        "elapsed_seconds": 2.0,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            collective_path = candidate_dir / "collective-receipt.json"
            collective_receipt = {
                "schema_version": 1,
                "schema": TRAINING_CLUSTER.COLLECTIVE_SCHEMA,
                "status": "pass_functional_measured",
                "target": {"model_id": CONTRACT.MODEL_ID, "revision": CONTRACT.REVISION},
                "harness_revision": "3" * 40,
                "world_size": 5,
                "topology_sha256": "4" * 64,
                "network_profile": "rail-a",
            }
            collective_path.write_text(json.dumps(collective_receipt), encoding="utf-8")
            manifest = {
                "schema_version": 1,
                "schema": CONTRACT.OVERLAY_SCHEMA,
                "contract_id": CONTRACT.CONTRACT_ID,
                "contract_sha256": CONTRACT.sha256_file(self.contract_path),
                "target": {"model_id": CONTRACT.MODEL_ID, "revision": CONTRACT.REVISION},
                "trainable_prefixes": [CONTRACT.MTP_PREFIX],
                "tensor_count": CONTRACT.MTP_TENSOR_COUNT,
                "tensor_schema_sha256": CONTRACT.canonical_digest(base_schema),
                "training": {
                    "mode": "production_five_spark",
                    "dataset_manifest_sha256": "1" * 64,
                    "trainer_sha256": "2" * 64,
                    "harness_revision": "3" * 40,
                    "optimizer_steps": 1,
                    "epochs_completed": 0,
                    "seed": 62583,
                    "learning_rate": 1e-4,
                    "world_size": 5,
                    "gradient_accumulation": 16,
                    "collective": {
                        "path": collective_path.name,
                        "sha256": CONTRACT.sha256_file(collective_path),
                        "bytes": collective_path.stat().st_size,
                        "topology_sha256": "4" * 64,
                        "network_profile": "rail-a",
                    },
                    "metrics": {
                        "path": metrics_path.name,
                        "sha256": CONTRACT.sha256_file(metrics_path),
                        "bytes": metrics_path.stat().st_size,
                    },
                },
                "artifacts": [
                    {
                        "path": artifact.name,
                        "sha256": CONTRACT.sha256_file(artifact),
                        "bytes": artifact.stat().st_size,
                    }
                ],
            }
            manifest_path = candidate_dir / "APODEX_MTP_OVERLAY.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            _, schema, _, _ = CONTRACT.validate_overlay(
                self.contract_path, self.contract, model_dir, candidate_dir
            )
            self.assertEqual(CONTRACT.MTP_TENSOR_COUNT, len(schema))

            frozen_artifact = candidate_dir / "candidate-frozen.safetensors"
            write_safetensors(frozen_artifact, mtp_names + ["model.frozen.weight"])
            manifest["artifacts"] = [
                {
                    "path": frozen_artifact.name,
                    "sha256": CONTRACT.sha256_file(frozen_artifact),
                    "bytes": frozen_artifact.stat().st_size,
                }
            ]
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(SystemExit):
                CONTRACT.validate_overlay(self.contract_path, self.contract, model_dir, candidate_dir)

    def test_training_topology_sanitizes_and_binds_collective_receipt(self) -> None:
        topology_path = TRAINING_DIR / "native-mtp-topology-v1.json"
        topology = TRAINING_CLUSTER.load_topology(topology_path)
        environment = TRAINING_CLUSTER.sanitized_environment(
            {
                "PATH": "/bin",
                "NCCL_IB_DISABLE": "0",
                "NCCL_DEBUG": "INFO",
                "TORCH_NCCL_BLOCKING_WAIT": "1",
            },
            topology,
            "dual-rail",
        )
        TRAINING_CLUSTER.validate_network_environment(environment, topology, "dual-rail")
        self.assertEqual("1", environment["NCCL_IB_DISABLE"])
        self.assertEqual(
            "=enp1s0f0np0,enP2p1s0f0np0", environment["NCCL_SOCKET_IFNAME"]
        )
        self.assertNotIn("NCCL_DEBUG", environment)
        with tempfile.TemporaryDirectory() as temporary_value:
            receipt_path = pathlib.Path(temporary_value) / "receipt.json"
            profile = TRAINING_CLUSTER.profile_for_name(topology, "dual-rail")
            receipt = {
                "schema_version": 1,
                "schema": TRAINING_CLUSTER.COLLECTIVE_SCHEMA,
                "status": "pass_functional_measured",
                "target": {
                    "model_id": CONTRACT.MODEL_ID,
                    "revision": CONTRACT.REVISION,
                },
                "harness_revision": "a" * 40,
                "topology_sha256": CONTRACT.sha256_file(topology_path),
                "network_profile": "dual-rail",
                "world_size": 5,
                "ranks": [
                    {
                        "rank": node["rank"],
                        "node_id": node["node_id"],
                        "interfaces": {
                            interface: node["interfaces"][interface]
                            for interface in profile["interfaces"]
                        },
                        "hostname": node["node_id"],
                    }
                    for node in topology["nodes"]
                ],
                "measurements": [
                    {
                        "message_bytes": size,
                        "iterations": topology["collective_benchmark"][
                            "minimum_iterations"
                        ],
                        "correct": True,
                        "median_max_rank_seconds": 0.1,
                        "algorithmic_bandwidth_gbps": 1.0,
                        "bus_bandwidth_gbps": 1.6,
                    }
                    for size in topology["collective_benchmark"][
                        "required_message_bytes"
                    ]
                ],
            }
            receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
            TRAINING_CLUSTER.validate_collective_receipt(
                receipt_path,
                topology_path,
                topology,
                "dual-rail",
                "a" * 40,
            )

    def test_rsynced_harness_revision_receipt_is_exact(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_value:
            deployment = pathlib.Path(temporary_value)
            receipt = deployment / "revision.txt"
            receipt.write_text("b" * 40 + "\n", encoding="utf-8")
            observed = TRAINING_CLUSTER.resolve_harness_revision(
                deployment, {"APODEX_HARNESS_REVISION_FILE": str(receipt)}
            )
            self.assertEqual("b" * 40, observed)
            receipt.write_text("main\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                TRAINING_CLUSTER.resolve_harness_revision(
                    deployment, {"APODEX_HARNESS_REVISION_FILE": str(receipt)}
                )

    def test_target_checkpoint_mapping_drops_vision_and_mtp(self) -> None:
        self.assertEqual(
            "model.layers.0.input_layernorm.weight",
            TRAINER.map_target_checkpoint_name("model.language_model.layers.0.input_layernorm.weight"),
        )
        self.assertEqual("lm_head.weight", TRAINER.map_target_checkpoint_name("lm_head.weight"))
        self.assertIsNone(TRAINER.map_target_checkpoint_name("model.visual.blocks.0.weight"))
        self.assertIsNone(TRAINER.map_target_checkpoint_name("mtp.fc.weight"))
        self.assertEqual("fc.weight", TRAINER.map_mtp_checkpoint_name("mtp.fc.weight"))
        self.assertEqual(
            "layers.0.mlp.experts.gate_up_proj",
            TRAINER.map_mtp_checkpoint_name("mtp.layers.0.mlp.experts.7.up_proj.weight"),
        )


if __name__ == "__main__":
    unittest.main()
