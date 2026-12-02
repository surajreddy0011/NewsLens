"""
qa_reader.py  (Owner: Preetham)
-------------------------------
A self-contained extractive question-answering reader built directly on
AutoModelForQuestionAnswering (recent Transformers releases removed the
"question-answering" pipeline, so we implement the decoding ourselves).

Algorithm
  1. Tokenize (question, context) pairs; long contexts are split into
     overlapping windows of 384 tokens with a stride of 128 so no answer is cut.
  2. The model outputs a start logit and an end logit for every token.
  3. For each window we consider the 20 best start and 20 best end positions,
     keep only spans that lie inside the context, have end >= start and are at
     most 30 tokens long, and score each span as start_logit + end_logit.
  4. The best-scoring span over all windows is mapped back to characters in
     the original context through the tokenizer's offset mapping.
"""
import numpy as np
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer


class ExtractiveQA:
    def __init__(self, model_id, device, max_len=384, stride=128, max_answer_tokens=30, n_best=20):
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_id).to(device).eval()
        self.device, self.max_len, self.stride = device, max_len, stride
        self.max_ans, self.n_best = max_answer_tokens, n_best

    @property
    def n_params(self):
        return sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def __call__(self, questions, contexts, batch_size=16):
        single = isinstance(questions, str)
        if single:
            questions, contexts = [questions], [contexts]
        results = []
        for i in range(0, len(questions), batch_size):
            results.extend(self._batch(questions[i:i + batch_size], contexts[i:i + batch_size]))
        return results[0] if single else results

    def _batch(self, questions, contexts):
        pad_right = self.tok.padding_side == "right"
        enc = self.tok([q.lstrip() for q in questions], contexts, truncation="only_second",
                       max_length=self.max_len, stride=self.stride, return_overflowing_tokens=True,
                       return_offsets_mapping=True, padding="longest", return_tensors="pt")
        sample_map = enc.pop("overflow_to_sample_mapping").tolist()
        offsets = enc.pop("offset_mapping").tolist()
        inputs = {k: v.to(self.device) for k, v in enc.items() if k in ("input_ids", "attention_mask", "token_type_ids")}
        out = self.model(**inputs)
        starts, ends = out.start_logits.float().cpu().numpy(), out.end_logits.float().cpu().numpy()
        probs_s = _softmax(starts); probs_e = _softmax(ends)

        best = [{"answer": "", "score": -1e9, "prob": 0.0} for _ in questions]
        for w, ex in enumerate(sample_map):
            seq_ids = enc.sequence_ids(w)
            ctx_idx = 1 if pad_right else 0
            for s in np.argsort(starts[w])[::-1][:self.n_best]:
                for e in np.argsort(ends[w])[::-1][:self.n_best]:
                    if seq_ids[s] != ctx_idx or seq_ids[e] != ctx_idx or e < s or e - s + 1 > self.max_ans:
                        continue
                    score = starts[w][s] + ends[w][e]
                    if score > best[ex]["score"]:
                        a, b = offsets[w][s][0], offsets[w][e][1]
                        best[ex] = {"answer": contexts[ex][a:b], "score": float(score),
                                    "prob": float(probs_s[w][s] * probs_e[w][e])}
        return [{"answer": b["answer"], "score": round(b["prob"], 4)} for b in best]


def _softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)
