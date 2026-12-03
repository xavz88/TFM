from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from pydantic import SecretStr, ValidationError

from hotel_assistant.config import Settings
from hotel_assistant.core.mode import RuntimeComponents
from hotel_assistant.models.runtime import LlamaCppRunner
from hotel_assistant.reservations.extras import ItemMatch


class ModelRuntimeTests(unittest.TestCase):
    def test_inference_configuration_loads_from_dotenv(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            dotenv = Path(temp_dir) / ".env"
            dotenv.write_text(
                "LLM_HF_REPO_ID=example/model\n"
                "LLM_HF_FILENAME=model.gguf\n"
                "LLM_HF_CACHE_DIR=\n"
                "LLM_GPU_LAYERS=-1\n"
                "LLM_MAX_TOKENS=512\n"
                "LLM_TEMPERATURE=0\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                settings = Settings(_env_file=dotenv)

        self.assertEqual(settings.llm_hf_repo_id, "example/model")
        self.assertEqual(settings.llm_hf_filename, "model.gguf")
        self.assertIsNone(settings.llm_hf_cache_dir)
        self.assertEqual(settings.llm_gpu_layers, -1)
        self.assertEqual(settings.llm_max_tokens, 512)
        self.assertEqual(settings.llm_temperature, 0)

    def test_device_selects_gpu_layers(self) -> None:
        self.assertEqual(Settings(_env_file=None).effective_gpu_layers, 0)
        self.assertEqual(Settings(_env_file=None, llm_device="gpu").effective_gpu_layers, -1)
        self.assertEqual(
            Settings(_env_file=None, llm_device="gpu", llm_gpu_layers=20).effective_gpu_layers, 20
        )
        self.assertEqual(
            Settings(_env_file=None, llm_device="cpu", llm_gpu_layers=20).effective_gpu_layers, 0
        )

    def test_inference_settings_are_forwarded_to_llama(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "model.gguf"
            model_path.touch()
            settings = Settings(
                _env_file=None,
                llm_context_size=2048,
                llm_device="gpu",
                llm_gpu_layers=-1,
                llm_batch_size=256,
                llm_verbose=True,
                llm_f16_kv=False,
                llm_temperature=0,
                llm_max_tokens=512,
                llm_repeat_penalty=1.1,
                llm_top_p=0.9,
            )
            client = MagicMock()
            client.create_chat_completion.return_value = {
                "choices": [{"message": {"content": "Answer"}}]
            }
            llama = MagicMock(return_value=client)
            module = types.ModuleType("llama_cpp")
            module.Llama = llama
            module.GGML_TYPE_F16 = 1
            module.GGML_TYPE_F32 = 0
            with patch.dict(sys.modules, {"llama_cpp": module}):
                runner = LlamaCppRunner(model_path, settings)
                self.assertEqual(runner.complete("Question", json_mode=True), "Answer")

            llama.assert_called_once_with(
                model_path=str(model_path),
                n_ctx=2048,
                n_gpu_layers=-1,
                n_batch=256,
                verbose=True,
                type_k=0,
                type_v=0,
            )
            client.create_chat_completion.assert_called_once_with(
                messages=[{"role": "user", "content": "Question"}],
                temperature=0,
                response_format={"type": "json_object"},
                max_tokens=512,
                repeat_penalty=1.1,
                top_p=0.9,
            )

    def test_structured_inference_forwards_json_schema(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "model.gguf"
            model_path.touch()
            client = MagicMock()
            client.create_chat_completion.return_value = {
                "choices": [{"message": {"content": '{"name": null}'}}]
            }
            module = types.ModuleType("llama_cpp")
            module.Llama = MagicMock(return_value=client)
            module.GGML_TYPE_F16 = 1
            module.GGML_TYPE_F32 = 0
            schema = {
                "type": "object",
                "properties": {"name": {"type": ["string", "null"]}},
                "required": ["name"],
            }
            with patch.dict(sys.modules, {"llama_cpp": module}):
                runner = LlamaCppRunner(model_path, Settings(_env_file=None))
                self.assertEqual(runner.complete_with_schema("Question", schema), '{"name": null}')
            self.assertEqual(
                client.create_chat_completion.call_args.kwargs["response_format"],
                {"type": "json_object", "schema": schema},
            )

    def test_complete_with_schema_constrains_decoding(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "model.gguf"
            model_path.touch()
            client = MagicMock()
            client.create_chat_completion.return_value = {
                "choices": [{"message": {"content": '{"final": "Hi"}'}}]
            }
            module = types.ModuleType("llama_cpp")
            module.Llama = MagicMock(return_value=client)
            module.GGML_TYPE_F16 = 1
            module.GGML_TYPE_F32 = 0
            schema = {"anyOf": [{"type": "object", "properties": {"final": {"type": "string"}}}]}
            with patch.dict(sys.modules, {"llama_cpp": module}):
                runner = LlamaCppRunner(model_path, Settings(_env_file=None))
                runner.complete("Question", json_mode=True, schema=schema)
            self.assertEqual(
                client.create_chat_completion.call_args.kwargs["response_format"],
                {"type": "json_object", "schema": schema},
            )

    def test_finetuned_mode_keeps_document_search_tool(self) -> None:
        settings = Settings(
            _env_file=None,
            use_rag=False,
            finetuned_model_path=Path("model.gguf"),
            embedding_model_path=Path("embeddings.gguf"),
        )
        with (
            patch("hotel_assistant.core.mode.LlamaCppRunner"),
            patch("hotel_assistant.core.mode.LlamaCppEmbedder") as embedder_class,
            patch("hotel_assistant.core.mode.RagIndexer") as indexer_class,
            patch("hotel_assistant.core.mode.RagRetriever") as retriever_class,
            patch("hotel_assistant.core.mode.build_tools") as build_tools,
            patch("hotel_assistant.core.mode.AgentGraph"),
        ):
            components = RuntimeComponents(settings, MagicMock(), MagicMock())
            components.create_agent("session", "+34000000000", "request")
        embedder_class.assert_called_once_with(Path("embeddings.gguf"))
        self.assertIs(components.indexer, indexer_class.return_value)
        self.assertIs(
            build_tools.call_args.kwargs["retriever"], retriever_class.return_value
        )

    def test_runtime_supplies_matcher_with_item_match_schema(self) -> None:
        settings = Settings(_env_file=None, use_rag=False, finetuned_model_path=Path("model.gguf"))
        with (
            patch("hotel_assistant.core.mode.LlamaCppRunner") as runner_class,
            patch("hotel_assistant.core.mode.build_tools") as build_tools,
            patch("hotel_assistant.core.mode.AgentGraph"),
        ):
            components = RuntimeComponents(settings, MagicMock(), MagicMock())
            components.create_agent("session", "+34000000000", "request")
            matcher = build_tools.call_args.kwargs["item_matcher"]
            matcher("catalog prompt")
            runner_class.return_value.complete_with_schema.assert_called_once_with(
                "catalog prompt", ItemMatch.model_json_schema()
            )

    def test_download_is_opt_in_and_does_not_send_credentials(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "model.gguf"
            model_path.touch()
            settings = Settings(
                _env_file=None,
                use_rag=True,
                base_model_path=Path(temp_dir) / "ignored.gguf",
                llm_hf_repo_id="example/model",
                llm_hf_filename="model.gguf",
                llm_hf_cache_dir=temp_dir,
            )
            download = MagicMock(return_value=str(model_path))
            hub = types.ModuleType("huggingface_hub")
            hub.hf_hub_download = download
            with (
                patch.dict(sys.modules, {"huggingface_hub": hub}),
                patch("hotel_assistant.core.mode.LlamaCppRunner") as runner,
            ):
                RuntimeComponents(settings, MagicMock(), MagicMock())

            download.assert_called_once_with(
                repo_id="example/model",
                filename="model.gguf",
                cache_dir=temp_dir,
                token=False,
            )
            runner.assert_called_once_with(model_path, settings)

    def test_finetuned_mode_ignores_the_base_model_download(self) -> None:
        settings = Settings(
            _env_file=None,
            use_rag=False,
            finetuned_model_path=Path("finetuned.gguf"),
            llm_hf_repo_id="example/base-model",
            llm_hf_filename="base.gguf",
        )
        hub = types.ModuleType("huggingface_hub")
        hub.hf_hub_download = MagicMock()
        with (
            patch.dict(sys.modules, {"huggingface_hub": hub}),
            patch("hotel_assistant.core.mode.LlamaCppRunner") as runner,
        ):
            RuntimeComponents(settings, MagicMock(), MagicMock())
        hub.hf_hub_download.assert_not_called()
        runner.assert_called_once_with(Path("finetuned.gguf"), settings)

    def test_local_model_path_is_used_without_download(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "model.gguf"
            model_path.touch()
            settings = Settings(
                _env_file=None, use_rag=False, finetuned_model_path=model_path
            )
            with patch("hotel_assistant.core.mode.LlamaCppRunner") as runner:
                RuntimeComponents(settings, MagicMock(), MagicMock())
            runner.assert_called_once_with(model_path, settings)

    def test_download_failure_does_not_silently_use_local_model(self) -> None:
        settings = Settings(
            _env_file=None,
            use_rag=True,
            base_model_path=Path("unused.gguf"),
            llm_hf_repo_id="example/model",
            llm_hf_filename="model.gguf",
        )
        hub = types.ModuleType("huggingface_hub")
        hub.hf_hub_download = MagicMock(side_effect=OSError("download failed"))
        with (
            patch.dict(sys.modules, {"huggingface_hub": hub}),
            patch("hotel_assistant.core.mode.LlamaCppRunner") as runner,
            self.assertRaisesRegex(OSError, "download failed"),
        ):
            RuntimeComponents(settings, MagicMock(), MagicMock())
        runner.assert_not_called()

    def test_invalid_settings_and_incomplete_download_are_rejected(self) -> None:
        for values in (
            {"llm_hf_repo_id": "example/model"},
            {"llm_hf_filename": "model.gguf"},
            {"llm_context_size": 0},
            {"llm_gpu_layers": -2},
            {"llm_batch_size": 0},
            {"llm_max_tokens": -1},
            {"llm_temperature": float("nan")},
            {"llm_repeat_penalty": 0},
            {"llm_top_p": 1.1},
        ):
            with self.subTest(values=values), self.assertRaises(ValidationError):
                Settings(_env_file=None, **values)

    def test_service_validation_accepts_download_without_local_model(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            embedding_path = temp_path / "embedding.gguf"
            source_path = temp_path / "official_hotel_info.md"
            embedding_path.touch()
            source_path.write_text("# Hotel information", encoding="utf-8")
            settings = Settings(
                _env_file=None,
                use_rag=True,
                official_source_path=source_path,
                embedding_model_path=embedding_path,
                llm_hf_repo_id="example/model",
                llm_hf_filename="model.gguf",
                twilio_account_sid="sid",
                twilio_auth_token=SecretStr("token"),
                twilio_whatsapp_from="whatsapp:+10000000000",
                front_desk_contact="front desk",
            )
            settings.validate_for_service()
            # The download is the base model: fine-tuned mode still needs its own file.
            with self.assertRaisesRegex(ValueError, "fine-tuned model file does not exist"):
                settings.model_copy(update={"use_rag": False}).validate_for_service()


if __name__ == "__main__":
    unittest.main()
