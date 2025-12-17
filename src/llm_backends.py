from __future__ import annotations

import time
from typing import Tuple, Dict, Any, Optional

import requests

# HuggingFace
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

# OpenAI
from openai import OpenAI


UsageDict = Dict[str, Any]


# -------------------------------------------------
# HuggingFace Client (CPU)
# -------------------------------------------------
class HFClient:
    backend = "hf"

    def __init__(self, cfg):
        self.model_name = cfg.hf_model_name
        self.max_new_tokens = cfg.max_new_tokens

        tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            low_cpu_mem_usage=True,
        )

        self.tokenizer = tokenizer
        self.pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            device=-1,  # CPU
        )

    def health(self) -> dict:
        start = time.perf_counter()
        try:
            _ = self.pipe(
                "ping",
                max_new_tokens=16,
                do_sample=False,
                return_full_text=False,
                truncation=True,
            )
            latency = time.perf_counter() - start
            return {
                "status": "ok",
                "backend": self.backend,
                "model": self.model_name,
                "latency_sec": round(latency, 3),
            }
        except Exception as e:
            return {
                "status": "error",
                "backend": self.backend,
                "model": self.model_name,
                "error": str(e),
            }

    def generate(self, prompt: str) -> str:
        text, _ = self.generate_with_usage(prompt)
        return text

    def generate_with_usage(self, prompt: str) -> Tuple[str, UsageDict]:
        start = time.perf_counter()

        prompt_tokens = None
        try:
            prompt_tokens = len(self.tokenizer.encode(prompt))
        except Exception:
            pass

        result = self.pipe(
            prompt,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            temperature=0.0,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            return_full_text=False,
            truncation=True,
        )

        latency = time.perf_counter() - start
        text = (result[0].get("generated_text") or "").strip()

        completion_tokens = None
        try:
            completion_tokens = len(self.tokenizer.encode(text))
        except Exception:
            pass

        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": (prompt_tokens + completion_tokens)
            if isinstance(prompt_tokens, int) and isinstance(completion_tokens, int)
            else None,
            "latency_sec": round(latency, 3),
        }

        return text, usage


# -------------------------------------------------
# Ollama Client
# -------------------------------------------------
class OllamaClient:
    backend = "ollama"

    def __init__(self, cfg):
        self.model_name = cfg.ollama_model
        self.base_url = cfg.ollama_url.rstrip("/")
        self.generate_url = f"{self.base_url}/api/generate"
        self.timeout = 180

    def health(self) -> dict:
        start = time.perf_counter()
        try:
            _text, usage = self.generate_with_usage('{"ping":"pong"}', json_mode=False)
            latency = time.perf_counter() - start
            return {
                "status": "ok",
                "backend": self.backend,
                "model": self.model_name,
                "latency_sec": round(latency, 3),
                "usage": usage,
            }
        except Exception as e:
            return {
                "status": "error",
                "backend": self.backend,
                "model": self.model_name,
                "error": str(e),
            }

    def generate(self, prompt: str, json_mode: bool = True) -> str:
        text, _ = self.generate_with_usage(prompt, json_mode=json_mode)
        return text

    def generate_with_usage(self, prompt: str, json_mode: bool = True) -> Tuple[str, UsageDict]:
        start = time.perf_counter()

        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0},
        }

        # Ollama JSON mode (if supported). If not supported, we retry without it.
        if json_mode:
            payload["format"] = "json"

        try:
            r = requests.post(self.generate_url, json=payload, timeout=self.timeout)
            r.raise_for_status()
            data = r.json()
        except requests.HTTPError as e:
            if json_mode:
                payload.pop("format", None)
                r2 = requests.post(self.generate_url, json=payload, timeout=self.timeout)
                r2.raise_for_status()
                data = r2.json()
            else:
                raise e

        latency = time.perf_counter() - start

        text = (data.get("response") or "").strip()

        prompt_tokens = data.get("prompt_eval_count")
        completion_tokens = data.get("eval_count")

        usage = {
            "prompt_tokens": prompt_tokens if isinstance(prompt_tokens, int) else None,
            "completion_tokens": completion_tokens if isinstance(completion_tokens, int) else None,
            "total_tokens": (
                (prompt_tokens + completion_tokens)
                if isinstance(prompt_tokens, int) and isinstance(completion_tokens, int)
                else None
            ),
            "prompt_eval_count": prompt_tokens,
            "eval_count": completion_tokens,
            "latency_sec": round(latency, 3),
        }

        return text, usage


# -------------------------------------------------
# OpenAI Client (Chat Completions JSON mode)
# -------------------------------------------------
class OpenAIClient:
    backend = "openai"

    def __init__(self, cfg):
        if not cfg.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not set")

        self.client = OpenAI(api_key=cfg.openai_api_key)
        self.model_name = cfg.openai_model
        self.max_new_tokens = cfg.max_new_tokens

    def health(self) -> dict:
        start = time.perf_counter()
        try:
            _ = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=16,  # OpenAI minimum
                temperature=0,
            )
            latency = time.perf_counter() - start
            return {
                "status": "ok",
                "backend": self.backend,
                "model": self.model_name,
                "latency_sec": round(latency, 3),
            }
        except Exception as e:
            return {
                "status": "error",
                "backend": self.backend,
                "model": self.model_name,
                "error": str(e),
            }

    def generate(self, prompt: str) -> str:
        text, _ = self.generate_with_usage(prompt)
        return text

    def generate_with_usage(self, prompt: str) -> Tuple[str, UsageDict]:
        start = time.perf_counter()

        resp = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": "Return ONLY valid JSON. No extra text."},
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},  # JSON mode
            temperature=0,
            max_tokens=max(16, int(self.max_new_tokens)),
        )

        latency = time.perf_counter() - start

        text = (resp.choices[0].message.content or "").strip()

        usage = {
            "prompt_tokens": getattr(resp.usage, "prompt_tokens", None),
            "completion_tokens": getattr(resp.usage, "completion_tokens", None),
            "total_tokens": getattr(resp.usage, "total_tokens", None),
            "latency_sec": round(latency, 3),
        }

        return text, usage
