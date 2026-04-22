from __future__ import annotations

from typing import Iterable

import httpx

from ..config import Settings
from .vector_store import SearchHit


class LLMService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def answer(self, question: str, contexts: Iterable[SearchHit]) -> str:
        context_list = list(contexts)
        if not context_list:
            return (
                "I could not find relevant information in the knowledge base for that question."
            )

        if self.settings.llm_provider == "stub":
            return self._stub_answer(context_list)
        if self.settings.llm_provider == "gemini":
            return self._gemini_answer(question, context_list)
        if self.settings.llm_provider == "groq":
            return self._groq_answer(question, context_list)
        raise ValueError(f"Unsupported LLM provider: {self.settings.llm_provider}")

    def _build_context_block(self, contexts: list[SearchHit]) -> str:
        blocks = []
        for index, hit in enumerate(contexts, start=1):
            blocks.append(
                "\n".join(
                    [
                        f"[Source {index}] {hit.title_path}",
                        hit.text,
                    ]
                )
            )
        return "\n\n".join(blocks)

    def _system_prompt(self) -> str:
        return (
            "You are the HKBK College Assistant. "
            "Answer only from the provided knowledge base context. "
            "If the context is missing, incomplete, or conflicting, say that clearly. "
            "Keep answers concise and factual. "
            "Do not fabricate policies, deadlines, or fees."
        )

    def _user_prompt(self, question: str, contexts: list[SearchHit]) -> str:
        return (
            f"Question:\n{question}\n\n"
            f"Knowledge Base Context:\n{self._build_context_block(contexts)}\n\n"
            "Answer using only the context above."
        )

    def _stub_answer(self, contexts: list[SearchHit]) -> str:
        top_hit = contexts[0]
        excerpt = " ".join(top_hit.text.split())
        excerpt = excerpt[:400].rstrip()
        return (
            f"Stub mode is enabled, so this answer is generated directly from retrieval. "
            f"The most relevant source is '{top_hit.title_path}'. "
            f"Excerpt: {excerpt}"
        )

    def _gemini_answer(self, question: str, contexts: list[SearchHit]) -> str:
        if not self.settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured.")

        endpoint = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.settings.gemini_model}:generateContent"
        )
        payload = {
            "system_instruction": {
                "parts": [{"text": self._system_prompt()}],
            },
            "contents": [
                {
                    "parts": [
                        {"text": self._user_prompt(question, contexts)},
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.2,
            },
        }

        with httpx.Client(timeout=self.settings.request_timeout_seconds) as client:
            response = client.post(
                endpoint,
                headers={
                    "x-goog-api-key": self.settings.gemini_api_key,
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            response.raise_for_status()

        data = response.json()
        candidates = data.get("candidates", [])
        if not candidates:
            raise RuntimeError("Gemini returned no candidates.")

        parts = candidates[0].get("content", {}).get("parts", [])
        text_parts = [part.get("text", "") for part in parts if part.get("text")]
        return "\n".join(text_parts).strip()

    def _groq_answer(self, question: str, contexts: list[SearchHit]) -> str:
        if not self.settings.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is not configured.")

        payload = {
            "model": self.settings.groq_model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": self._system_prompt()},
                {"role": "user", "content": self._user_prompt(question, contexts)},
            ],
        }

        with httpx.Client(timeout=self.settings.request_timeout_seconds) as client:
            response = client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.settings.groq_api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            response.raise_for_status()

        data = response.json()
        choices = data.get("choices", [])
        if not choices:
            raise RuntimeError("Groq returned no choices.")

        return choices[0]["message"]["content"].strip()
