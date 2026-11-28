"""Sample: Run unit tests for teacher batch, dataset loss masking, SFT/GGUF configs, and Durai/Laya flows."""
import json
import unittest
from pathlib import Path

from clairic.build_dataset import build_chat_example, mask_assistant_labels, split_train_val
from clairic.durai_schemas import DURAI_DOMAINS, envelope_schema_for, validate_three_candidates
from clairic.export_gguf import build_quantize_plan
from clairic.serve_local import select_with_laya
from clairic.teacher_batch import build_anthropic_batch_request, build_local_teacher_request, filter_teacher_results
from clairic.train_sft import SftConfig, messages_to_prompt_completion, resolve_model_loader_spec, validate_model_limit


class TestTeacherBatch(unittest.TestCase):
    def test_request_parameters(self):
        # Sample: Build 1 batch request. Expect model claude-opus-5-5, effort medium, and no temperature/top_p/top_k.
        req = build_anthropic_batch_request("Invoice 4471 from Acme Ltd", {"type": "object", "properties": {"vendor": {"type": "string"}}})
        params = req["params"]
        self.assertEqual(params["model"], "claude-opus-5-5")
        self.assertEqual(params["output_config"]["effort"], "medium")
        for forbidden in ("temperature", "top_p", "top_k"):
            self.assertNotIn(forbidden, params)

    def test_refusal_dropped(self):
        # Sample: Pass 1 refusal result and 1 valid end_turn result. Expect 1 kept row and 1 rejected row with REFUSAL.
        results = [
            {"custom_id": "c1", "result": {"type": "succeeded", "message": {"stop_reason": "refusal", "content": []}}},
            {"custom_id": "c2", "result": {"type": "succeeded", "message": {"stop_reason": "end_turn", "content": [{"text": "{\"fields\": {}}"}]}}},
        ]
        kept, rejected = filter_teacher_results(results)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["custom_id"], "c2")
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0]["reason"], "REFUSAL")

    def test_local_option_b_request(self):
        # Sample: Build Option B local OpenAI-compatible teacher request with json_schema and temperature 0.
        req = build_local_teacher_request("Invoice 4471", {"type": "object", "properties": {}}, model="nuextract3")
        self.assertEqual(req["temperature"], 0)
        self.assertEqual(req["response_format"]["type"], "json_schema")


class TestBuildDataset(unittest.TestCase):
    def test_loss_mask_assistant_only(self):
        # Sample: Mask tokens [10, 11, 12, 13] where assistant starts at index 2. Expect [-100, -100, 12, 13].
        labels = mask_assistant_labels([10, 11, 12, 13], assistant_start_index=2)
        self.assertEqual(labels, [-100, -100, 12, 13])

    def test_split_and_chat_example(self):
        # Sample: Split 20 items at 0.95 train ratio and check single chat turn keys.
        ex = build_chat_example("text", {"type": "object"}, {"fields": {}})
        self.assertEqual([m["role"] for m in ex["messages"]], ["system", "user", "assistant"])
        train_rows, val_rows = split_train_val([{"id": i} for i in range(20)], val_ratio=0.05)
        self.assertEqual(len(train_rows), 19)
        self.assertEqual(len(val_rows), 1)


class TestTrainAndExport(unittest.TestCase):
    def test_qlora_config_limits_12b(self):
        # Sample: Enforce 12B weight limit on 2x RTX 3060 and reject 27B parameter size.
        validate_model_limit(9.0)
        validate_model_limit(12.0)
        with self.assertRaisesRegex(ValueError, r"MODEL_TOO_LARGE"):
            validate_model_limit(27.0)
        cfg = SftConfig(base_model="google/gemma-4-12B-it")
        self.assertEqual(cfg.lora_r, 64)
        self.assertEqual(cfg.lora_alpha, 128)
        split = messages_to_prompt_completion({"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]})
        self.assertEqual(len(split["prompt"]), 2)
        self.assertEqual(split["completion"][0]["content"], "a")
        loader, mods = resolve_model_loader_spec(["Qwen3_5ForConditionalGeneration"])
        self.assertEqual(loader, "AutoModelForImageTextToText")
        self.assertIn("language_model", mods)

    def test_quantize_commands_built(self):
        # Sample: Plan BF16 GGUF conversion plus Q8_0 and Q4_K_M quantize commands.
        plan = build_quantize_plan(Path("D:/models/merged-bf16"), Path("D:/models/clairic-open"))
        self.assertIn("convert_hf_to_gguf.py", " ".join(plan["convert_cmd"]))
        self.assertIn("Q8_0", plan["q8_cmd"])
        self.assertIn("Q4_K_M", plan["q4_cmd"])


class TestDuraiAndLaya(unittest.TestCase):
    def test_durai_six_domains_and_laya_select(self):
        # Sample: Validate 6 Durai S2 domains, envelope schema, 3-candidate envelope, and mocked Laya selection index 1.
        self.assertEqual(len(DURAI_DOMAINS), 6)
        env_schema = envelope_schema_for({"vendor": {"type": ["string", "null"]}})
        self.assertIn("fields", env_schema["properties"])

        candidates = [
            {"fields": {"strategy": {"value": "SINGLE", "evidence": "budget low"}}},
            {"fields": {"strategy": {"value": "SUBAGENTS", "evidence": "loose modules"}}},
            {"fields": {"strategy": {"value": "TEAM", "evidence": "role split"}}},
        ]
        self.assertTrue(validate_three_candidates(candidates))

        def fake_post(payload, url):
            # Sample: Return candidate index 1 JSON from Laya endpoint mock.
            return {"choices": [{"message": {"content": json.dumps({"selected_index": 1, "reason": "Best match"})}}]}

        picked = select_with_laya("Build reservation API", {"ontology": ["idempotency"]}, candidates, requester=fake_post)
        self.assertEqual(picked["selected_index"], 1)
        self.assertEqual(picked["candidate"]["fields"]["strategy"]["value"], "SUBAGENTS")


if __name__ == "__main__":
    unittest.main()
