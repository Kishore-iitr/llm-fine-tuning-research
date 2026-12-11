"""A scripted backend for tests and debugging: a Python ``policy`` decides what the
"model" writes next, given the assistant text so far.  Stop strings, the token
budget and EOS behave as in the real backends."""
from __future__ import annotations

from offload.runtime.engine import GenOutput, GenRequest

ASSISTANT_HEADERS = ["<|im_start|>assistant\n", "<|start_header_id|>assistant<|end_header_id|>\n\n"]


class ScriptedBackend:
    def __init__(self, tokenizer, policy):
        self.tokenizer = tokenizer
        self.policy = policy
        self.requests: list[GenRequest] = []

    def _assistant_so_far(self, ids: list[int]) -> str:
        text = self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        for h in ASSISTANT_HEADERS:
            i = text.find(h)
            if i >= 0:
                return text[i + len(h) :]
        raise ValueError("no assistant header in prompt")

    def generate(self, reqs: list[GenRequest]) -> list[GenOutput]:
        outs = []
        for r in reqs:
            self.requests.append(r)
            asst = self._assistant_so_far(r.prompt_ids)
            cont = self.policy(asst, r)
            for b in r.banned_strings:
                if b in cont:
                    raise AssertionError(f"scripted model wrote banned string {b!r}")
            finish, stop = "eos", None
            best = None
            for s in r.stop:
                i = cont.find(s)
                if i >= 0 and (best is None or i + len(s) < best[0]):
                    best = (i + len(s), s)
            if best is not None:
                cont, finish, stop = cont[: best[0]], "stop", best[1]
            ids = self.tokenizer(cont, add_special_tokens=False)["input_ids"]
            if len(ids) > r.max_new_tokens:
                ids = ids[: r.max_new_tokens]
                cont = self.tokenizer.decode(ids, clean_up_tokenization_spaces=False)
                finish, stop = "length", None
            outs.append(GenOutput(cont, ids, finish, stop))
        return outs


def gold_policy(tokenizer, problems: list[dict]):
    """An oracle for the calculator protocol that writes each problem's gold trace.

    * A ban on ``<calc`` (D4): writes the A-format trace.
    * After ``</calc>`` with no result in the context (D2, D3): writes the gold
      ``<result>`` block itself, then the next model segment.
    * Otherwise (D1, D5): writes the next gold model segment, which uses the gold
      value even when the runtime returned a corrupted one (a silent override).

    Problems without a rewritten trace get just their answer line.  Used by the
    smoke script to check that the evaluator scores a perfect model as perfect.
    """
    from offload.formats import answer_line, render_problem

    by_q = sorted(problems, key=lambda p: -len(p["question"]))

    def find(req) -> dict:
        text = tokenizer.decode(req.prompt_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        for p in by_q:
            if p["question"] in text:
                return p
        raise KeyError("prompt matches no problem")

    def policy(asst: str, req) -> str:
        p = find(req)
        if not p.get("segments"):
            return answer_line(p["answer"])
        if req.banned_strings:
            return render_problem(p, "A").text
        tr = render_problem(p, "B")
        cuts = [0] + [x for s, e in tr.runtime_spans for x in (s, e)] + [len(tr.text)]
        model_segs = [tr.text[cuts[2 * i] : cuts[2 * i + 1]] for i in range(len(tr.runtime_spans) + 1)]
        runtime_segs = [tr.text[s:e] for s, e in tr.runtime_spans]
        k = asst.count("</calc>")
        if asst.endswith("</calc>"):
            return runtime_segs[k - 1] + model_segs[k]
        return model_segs[k]

    return policy
