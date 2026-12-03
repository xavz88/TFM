from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from pydantic import SecretStr

from hotel_assistant.cli import _status
from hotel_assistant.config import Settings
from hotel_assistant.persistence.database import Database


class CliTests(unittest.TestCase):
    def test_status_does_not_report_ready_without_required_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            settings = Settings(
                _env_file=None,
                use_rag=False,
                database_path=Path(temp_dir) / "assistant.sqlite3",
                finetuned_model_path=Path(temp_dir) / "missing.gguf",
            )
            status = _status(settings)

        self.assertEqual(status["status"], "configuration_incomplete")
        self.assertFalse(status["checks"]["model_file"])
        self.assertFalse(status["checks"]["cloudbeds"])

    def test_status_accepts_cloudbeds_api_key_without_token_or_property(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            settings = Settings(
                _env_file=None,
                use_rag=False,
                database_path=Path(temp_dir) / "assistant.sqlite3",
                cloudbeds_api_key=SecretStr("api-key"),
            )
            status = _status(settings)

        self.assertTrue(status["checks"]["cloudbeds"])

    def test_status_accepts_configured_download_without_local_model(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            # Document search is available in both modes, so either mode needs
            # the embedding model and a current index of the official document.
            source = Path(temp_dir) / "hotel.md"
            source.write_text("# Hotel\n\nBreakfast from 09:00.\n", encoding="utf-8")
            embedding_model = Path(temp_dir) / "embeddings.gguf"
            embedding_model.touch()
            database_path = Path(temp_dir) / "assistant.sqlite3"
            Database(database_path).replace_rag_chunks(
                hashlib.sha256(source.read_bytes()).hexdigest(),
                [
                    {
                        "chunk_id": "chunk-1",
                        "heading_path": "Hotel",
                        "content": "Breakfast from 09:00.",
                        "embedding": [1.0],
                    }
                ],
                "test",
            )
            settings = Settings(
                _env_file=None,
                use_rag=True,
                database_path=database_path,
                official_source_path=source,
                embedding_model_path=embedding_model,
                llm_hf_repo_id="example/model",
                llm_hf_filename="model.gguf",
                twilio_account_sid="sid",
                twilio_auth_token=SecretStr("token"),
                twilio_whatsapp_from="whatsapp:+10000000000",
                cloudbeds_api_key=SecretStr("api-key"),
                front_desk_contact="front desk",
            )
            status = _status(settings)

        self.assertEqual(status["status"], "configuration_ready")
        self.assertFalse(status["checks"]["model_file"])
        self.assertTrue(status["model_download_configured"])


if __name__ == "__main__":
    unittest.main()
