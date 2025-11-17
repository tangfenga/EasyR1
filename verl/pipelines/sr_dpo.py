# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Self-Rewarded DPO data pipeline."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Iterable, List, Optional

import torch
from datasets import Dataset, DatasetDict, load_dataset
from transformers import AutoModelForCausalLM, PreTrainedModel, PreTrainedTokenizerBase

from ..trainer.config import SRDPOConfig

PERCEPTION_PROMPT = (
    "Please describe the image in detail explicitly to help answer the following question: {question}"
)
BLIND_INFERENCE_PROMPT = (
    "Based on the following visual description: {perception}\nAnswer the question: {question}."
)


@dataclass
class SRDPOExample:
    prompt: str
    question: str
    answer: str
    image_ref: Optional[str]


class SRDPOPipeline:
    """Generate SR-DPO preference data from raw (image, question, answer) datasets."""

    def __init__(
        self,
        model_name_or_path: str,
        tokenizer: PreTrainedTokenizerBase,
        sr_config: SRDPOConfig,
        torch_dtype: torch.dtype | None = torch.bfloat16,
        device_map: str | None = "auto",
    ) -> None:
        self.config = sr_config
        self.tokenizer = tokenizer
        self.model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=torch_dtype,
            device_map=device_map,
        )
        self.model.eval()

    def run(self, source_spec: str, output_path: Optional[str] = None) -> str:
        dataset = self._load_source_dataset(source_spec)
        output_path = output_path or self._default_output_path(source_spec)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as writer:
            for example in dataset:
                sr_example = self._to_srdpo_example(example)
                if sr_example is None:
                    continue
                record = self._process_single_example(sr_example)
                if record is None:
                    continue
                writer.write(json.dumps(record, ensure_ascii=False) + "\n")

        return output_path

    # ---------------------------------------------------------------------
    # Dataset helpers
    # ---------------------------------------------------------------------
    def _load_source_dataset(self, data_path: str) -> Iterable[dict[str, Any]]:
        if "@" in data_path:
            data_path, split = data_path.split("@", maxsplit=1)
        else:
            split = "train"

        if os.path.isdir(data_path):
            visible_files = [f for f in os.listdir(data_path) if not f.startswith(".")]
            if not visible_files:
                raise RuntimeError(f"Directory {data_path} is empty.")
            sample_ext = os.path.splitext(visible_files[0])[-1].lstrip(".")
            dataset = load_dataset(sample_ext or "json", data_dir=data_path, split=split)
        elif os.path.isfile(data_path):
            sample_ext = os.path.splitext(data_path)[-1].lstrip(".")
            dataset = load_dataset(sample_ext or "json", data_files=data_path, split=split)
        else:
            dataset = load_dataset(data_path, split=split)

        if isinstance(dataset, DatasetDict):
            dataset = dataset[split]
        return dataset

    def _default_output_path(self, source_spec: str) -> str:
        base = os.path.basename(source_spec.rstrip("/")) or "sr_dpo_dataset"
        filename = f"{base}_sr_dpo.jsonl"
        return os.path.abspath(os.path.join("./outputs", filename))

    # ---------------------------------------------------------------------
    # SR-DPO core logic
    # ---------------------------------------------------------------------
    def _to_srdpo_example(self, sample: dict[str, Any]) -> Optional[SRDPOExample]:
        question = sample.get("question") or sample.get("prompt") or ""
        answer = sample.get("answer") or sample.get("ground_truth") or sample.get("label")
        image_ref = sample.get("image") or sample.get("images")
        if not question or answer is None:
            return None
        prompt = f"Question: {question}\nAnswer with reasoning."
        return SRDPOExample(prompt=prompt, question=question, answer=str(answer).strip(), image_ref=image_ref)

    def _process_single_example(self, example: SRDPOExample) -> Optional[dict[str, Any]]:
        candidates = self._generate_perceptions(example)
        if len(candidates) < 2:
            return None

        scored_candidates = [self._score_candidate(c, example) for c in candidates]
        scored_candidates = [c for c in scored_candidates if c is not None]
        if len(scored_candidates) < 2:
            return None

        ranked = self._rank_candidates(scored_candidates)
        chosen, rejected = ranked[0], ranked[-1]
        prompt = self._build_prompt(example)
        return {
            "prompt": prompt,
            "chosen": chosen["perception"],
            "rejected": rejected["perception"],
            "meta": {
                "question": example.question,
                "answer": example.answer,
                "image_ref": example.image_ref,
            },
        }

    def _generate_perceptions(self, example: SRDPOExample) -> List[dict[str, Any]]:
        prompt = PERCEPTION_PROMPT.format(question=example.question)
        generations = self._generate_text(prompt, num_return_sequences=self.config.num_candidates)
        return [
            {
                "perception": gen["text"].strip(),
                "confidence": gen["confidence"],
            }
            for gen in generations
        ]

    def _score_candidate(self, candidate: dict[str, Any], example: SRDPOExample) -> Optional[dict[str, Any]]:
        blind_prompt = BLIND_INFERENCE_PROMPT.format(perception=candidate["perception"], question=example.question)
        answer_sample = self._generate_text(blind_prompt, num_return_sequences=1)[0]
        pred = answer_sample["text"].strip()
        is_correct = self._normalize(pred) == self._normalize(example.answer)
        candidate.update(
            {
                "pred_answer": pred,
                "is_correct": is_correct,
                "blind_confidence": answer_sample["confidence"],
            }
        )
        return candidate

    def _rank_candidates(self, candidates: List[dict[str, Any]]) -> List[dict[str, Any]]:
        if self.config.reward_metric == "accuracy":
            key_fn = lambda c: (
                c["is_correct"],
                max(c["confidence"], c["blind_confidence"]),
                len(c["perception"]),
            )
        else:
            key_fn = lambda c: (
                max(c["confidence"], c["blind_confidence"]),
                c["is_correct"],
                len(c["perception"]),
            )
        return sorted(candidates, key=key_fn, reverse=True)

    def _build_prompt(self, example: SRDPOExample) -> str:
        image_hint = f"Image reference: {example.image_ref}\n" if example.image_ref else ""
        return f"{image_hint}Question: {example.question}".strip()

    # ------------------------------------------------------------------
    # Generation helpers
    # ------------------------------------------------------------------
    def _generate_text(self, prompt: str, num_return_sequences: int) -> List[dict[str, Any]]:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                do_sample=True,
                num_return_sequences=num_return_sequences,
                temperature=self.config.temperature,
                max_new_tokens=256,
                return_dict_in_generate=True,
                output_scores=True,
            )
        decoded = self.tokenizer.batch_decode(outputs.sequences, skip_special_tokens=True)
        confidences = self._estimate_confidence(outputs)
        return [
            {"text": text, "confidence": conf}
            for text, conf in zip(decoded, confidences)
        ]

    def _estimate_confidence(self, outputs) -> List[float]:
        if not outputs.scores:
            return [1.0] * outputs.sequences.size(0)
        scores = torch.stack(outputs.scores)  # (seq_len, batch, vocab)
        probs = torch.log_softmax(scores, dim=-1)
        seq = outputs.sequences[:, -scores.size(0):]
        token_logprobs = probs.gather(2, seq.unsqueeze(-1)).squeeze(-1)
        logprob_sum = token_logprobs.sum(dim=0)
        return torch.exp(logprob_sum / token_logprobs.size(0)).tolist()

    @staticmethod
    def _normalize(text: str) -> str:
        return text.strip().lower().replace(" ", "")
