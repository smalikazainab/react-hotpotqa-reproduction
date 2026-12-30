"""Small-scale reproduction of ReAct (Yao et al.) on HotpotQA with a local open model.

Four methods are run on the same random sample of HotpotQA validation questions:
standard prompting, chain-of-thought (CoT), Act-only and ReAct. The two agent methods use a
Wikipedia tool (Search, Lookup, Finish) built on the MediaWiki API.

Every answer is appended to results/<method>.jsonl as soon as it is produced, so a run that
is interrupted can be started again and resumes where it stopped.

Usage (needs a GPU with ~8 GB memory and internet access):
    pip install -r requirements.txt
    python src/run_experiment.py --n-questions 100 --seed 42 --out-dir results
"""

import argparse
import collections
import json
import os
import random
import re
import string
import time

import requests
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

HEADERS = {"User-Agent": "react-hotpotqa-reproduction/0.1 (student project)"}
WIKI_API = "https://en.wikipedia.org/w/api.php"
wiki_failures = 0
tok = None
model = None

# --------------------------------------------------------------------------- data and metrics


def load_hotpot():
    attempts = [
        ("parquet branch", dict(revision="refs/convert/parquet")),
        ("default loader", dict()),
        ("default loader + trust_remote_code", dict(trust_remote_code=True)),
    ]
    for name, kwargs in attempts:
        try:
            ds = load_dataset("hotpotqa/hotpot_qa", "fullwiki", split="validation", **kwargs)
            print("Loaded HotpotQA with:", name)
            return ds
        except Exception as e:
            print(f"{name} failed: {str(e)[:150]}")
    raise RuntimeError("Could not load HotpotQA.")


def sample_questions(n, seed):
    ds = load_hotpot()
    rng = random.Random(seed)
    idx = rng.sample(range(len(ds)), n)
    return [
        {"id": ds[i]["id"], "question": ds[i]["question"], "answer": ds[i]["answer"], "type": ds[i].get("type", "")}
        for i in idx
    ]


def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred, gold):
    return float(normalize_answer(pred) == normalize_answer(gold))


def f1_score(pred, gold):
    p, g = normalize_answer(pred), normalize_answer(gold)
    special = {"yes", "no", "noanswer"}
    if (p in special or g in special) and p != g:
        return 0.0
    pt, gt = p.split(), g.split()
    common = collections.Counter(pt) & collections.Counter(gt)
    n = sum(common.values())
    if n == 0:
        return 0.0
    precision, recall = n / len(pt), n / len(gt)
    return 2 * precision * recall / (precision + recall)


# --------------------------------------------------------------------------- model


def load_model(model_id):
    global tok, model
    tok = AutoTokenizer.from_pretrained(model_id)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map={"": 0})
    model.eval()
    print(f"Model memory: {model.get_memory_footprint() / 1024**3:.2f} GB")


@torch.no_grad()
def generate(prompt, max_new_tokens=150, stop=None):
    messages = [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    kwargs = dict(max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
    if stop:
        kwargs["stop_strings"] = stop
        kwargs["tokenizer"] = tok
    out = model.generate(**inputs, **kwargs)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


@torch.no_grad()
def generate_prefill(user_text, prefill, max_new_tokens=200, stop=None):
    messages = [{"role": "user", "content": user_text}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + prefill
    inputs = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    kwargs = dict(max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
    if stop:
        kwargs["stop_strings"] = stop
        kwargs["tokenizer"] = tok
    out = model.generate(**inputs, **kwargs)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


# --------------------------------------------------------------------------- Wikipedia tool


def wiki_get(params, retries=5):
    global wiki_failures
    for i in range(retries):
        try:
            r = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=20)
            if r.status_code == 200:
                return r.json()
            retry_after = r.headers.get("Retry-After", "")
            time.sleep(min(int(retry_after) if retry_after.isdigit() else 3 * (i + 1), 30))
        except Exception:
            time.sleep(3 * (i + 1))
    wiki_failures += 1
    return None


def split_sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", text.replace("\n", " ").strip()) if s]


class WikiEnv:
    """Search returns the first sentences of a page (exact title, redirects followed) or suggestions."""

    def __init__(self):
        self.sentences, self.keyword, self.hits, self.hit_index = [], None, [], 0

    def search(self, entity):
        data = wiki_get({"action": "query", "format": "json", "prop": "extracts",
                         "explaintext": 1, "redirects": 1, "titles": entity})
        if data is None:
            return "Wikipedia request failed."
        pages = data.get("query", {}).get("pages", {})
        page = next(iter(pages.values()), {})
        text = page.get("extract", "")
        if text and "missing" not in page:
            self.sentences = split_sentences(text[:300000])
            self.keyword, self.hits, self.hit_index = None, [], 0
            return " ".join(self.sentences[:5])[:1000]
        data = wiki_get({"action": "query", "format": "json", "list": "search",
                         "srsearch": entity, "srlimit": 5})
        if data is None:
            return "Wikipedia request failed."
        titles = [x["title"] for x in data.get("query", {}).get("search", [])]
        self.sentences = []
        return f"Could not find [{entity}]. Similar: {titles}"

    def lookup(self, keyword):
        if keyword != self.keyword:
            self.keyword = keyword
            self.hits = [s for s in self.sentences if keyword.lower() in s.lower()]
            self.hit_index = 0
        if self.hit_index >= len(self.hits):
            return "No more results."
        sentence = self.hits[self.hit_index]
        self.hit_index += 1
        return f"(Result {self.hit_index} / {len(self.hits)}) {sentence}"


# --------------------------------------------------------------------------- prompts

STANDARD_INSTRUCTION = (
    "Answer the question. Reply with exactly one line in the form 'Answer: <short answer>'. "
    "The short answer is an entity, a date, a number, or yes/no. Do not explain.\n"
)
STANDARD_EXAMPLES = """Question: Which river flows through the capital of France?
Answer: Seine

Question: Who directed the film that won the Academy Award for Best Picture at the 67th Academy Awards?
Answer: Robert Zemeckis

Question: Were Albert Einstein and Isaac Newton born in the same country?
Answer: no
"""

COT_INSTRUCTION = (
    "Answer the question. First write one 'Thought:' line with your step-by-step reasoning, "
    "then a final line in the form 'Answer: <short answer>'. "
    "The short answer is an entity, a date, a number, or yes/no.\n"
)
COT_EXAMPLES = """Question: Which river flows through the capital of France?
Thought: The capital of France is Paris. The river that flows through Paris is the Seine.
Answer: Seine

Question: Who directed the film that won the Academy Award for Best Picture at the 67th Academy Awards?
Thought: The film that won Best Picture at the 67th Academy Awards was Forrest Gump. Forrest Gump was directed by Robert Zemeckis.
Answer: Robert Zemeckis

Question: Were Albert Einstein and Isaac Newton born in the same country?
Thought: Einstein was born in Germany. Newton was born in England. These are different countries.
Answer: no
"""

REACT_INSTRUCTION = """Solve a question answering task with interleaving Thought, Action, Observation steps. Thought can reason about the current situation, and Action can be three types:
(1) Search[entity], which returns the first sentences of the Wikipedia page for the entity if it exists, or suggests similar entities.
(2) Lookup[keyword], which returns the next sentence containing the keyword in the last passage found by Search.
(3) Finish[answer], which returns the answer and finishes the task.
Here are some examples.

"""

REACT_EXAMPLES = """Question: Which river flows through the capital of France?
Thought 1: I need to find the capital of France.
Action 1: Search[France]
Observation 1: France is a country located primarily in Western Europe. Its capital and largest city is Paris.
Thought 2: The capital of France is Paris. Now I need to find the river that flows through Paris.
Action 2: Search[Paris]
Observation 2: Paris is the capital and most populous city of France. It is situated on the river Seine, in the north of the country.
Thought 3: The river that flows through Paris is the Seine.
Action 3: Finish[Seine]

Question: Who directed the film that won the Academy Award for Best Picture at the 67th Academy Awards?
Thought 1: I need to find which film won Best Picture at the 67th Academy Awards.
Action 1: Search[67th Academy Awards]
Observation 1: The 67th Academy Awards honored the best films of 1994 and took place in March 1995. Forrest Gump won Best Picture.
Thought 2: Forrest Gump won Best Picture. Now I need to find who directed Forrest Gump.
Action 2: Search[Forrest Gump]
Observation 2: Forrest Gump is a 1994 American comedy-drama film directed by Robert Zemeckis.
Thought 3: Forrest Gump was directed by Robert Zemeckis.
Action 3: Finish[Robert Zemeckis]

Question: Were Albert Einstein and Isaac Newton born in the same country?
Thought 1: I need to find where Albert Einstein was born.
Action 1: Search[Albert Einstein]
Observation 1: Albert Einstein was a German-born theoretical physicist. He was born in Ulm, in the Kingdom of Württemberg in the German Empire.
Thought 2: Einstein was born in Germany. Now I need to find where Isaac Newton was born.
Action 2: Search[Isaac Newton]
Observation 2: Sir Isaac Newton was an English polymath. He was born at Woolsthorpe Manor in Lincolnshire, England.
Thought 3: Newton was born in England and Einstein in Germany, so they were born in different countries.
Action 3: Finish[no]

Question: In what year was the Eiffel Tower completed?
Thought 1: I need to search the Eiffel Tower and find when it was completed.
Action 1: Search[Eiffel Tower]
Observation 1: The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It is named after the engineer Gustave Eiffel, whose company designed and built the tower. It is a global cultural icon of France.
Thought 2: The passage does not say when it was built. I will look up the keyword "constructed".
Action 2: Lookup[constructed]
Observation 2: (Result 1 / 1) Constructed from 1887 to 1889 as the entrance arch for the 1889 World's Fair, it was initially criticised by some of France's leading artists and intellectuals.
Thought 3: The tower was constructed from 1887 to 1889, so it was completed in 1889.
Action 3: Finish[1889]
"""
ACT_EXAMPLES = re.sub(r"Thought \d+:.*\n", "", REACT_EXAMPLES)

ACTION_RE = re.compile(r"(Search|Lookup|Finish)\[(.*?)\]", re.IGNORECASE)

# --------------------------------------------------------------------------- agent loop


def clean_step(gen):
    """Keep only the first Thought and the first Action of a generation."""
    gen = gen.split("\nObservation")[0]
    thought_lines, action = [], None
    for line in [l for l in gen.split("\n") if l.strip()]:
        if re.match(r"\s*Action\s*\d*:", line):
            action = re.sub(r"^\s*Action\s*\d*:\s*", "", line).strip()
            break
        thought_lines.append(line.strip())
    return " ".join(thought_lines).strip(), action


def run_agent(question, use_thought=True, max_steps=7):
    env = WikiEnv()
    examples = REACT_EXAMPLES if use_thought else ACT_EXAMPLES
    head = REACT_INSTRUCTION + examples + f"\nQuestion: {question}\n"
    trajectory = ""
    for i in range(1, max_steps + 1):
        if use_thought:
            gen = generate_prefill(head + trajectory, f"Thought {i}:", stop=["\nObservation"])
            thought, action = clean_step(gen)
            if action is None:  # a thought without an action: ask for the action line only
                extra = generate_prefill(head + trajectory, f"Thought {i}: {thought}\nAction {i}:",
                                         max_new_tokens=60, stop=["\n"])
                action = extra.split("\n")[0].strip()
            step_text = f"Thought {i}: {thought}\nAction {i}: {action}"
        else:
            gen = generate_prefill(head + trajectory, f"Action {i}:", max_new_tokens=60, stop=["\n"])
            action = gen.split("\n")[0].strip()
            step_text = f"Action {i}: {action}"
        parsed = ACTION_RE.search(action)
        if parsed is None:
            observation = "Invalid action. Valid actions are Search[entity], Lookup[keyword] and Finish[answer]."
        else:
            kind, arg = parsed.group(1).lower(), parsed.group(2).strip()
            if kind == "finish":
                trajectory += step_text + "\n"
                return {"answer": arg, "finished": True, "steps": i, "trajectory": trajectory}
            observation = env.search(arg) if kind == "search" else env.lookup(arg)
        trajectory += step_text + f"\nObservation {i}: {observation[:1000]}\n"
    return {"answer": "", "finished": False, "steps": max_steps, "trajectory": trajectory}


# --------------------------------------------------------------------------- runners


def extract_answer(text):
    found = re.findall(r"Answer:\s*(.+)", text)
    if found:
        return found[-1].strip()
    lines = [l for l in text.strip().split("\n") if l.strip()]
    return lines[-1].strip() if lines else ""


def finished_ids(path):
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {json.loads(line)["id"] for line in f if line.strip()}


def run_local(name, questions, instruction, examples, path, max_new_tokens):
    done = finished_ids(path)
    print(f"{name}: {len(done)} already done, {len(questions) - len(done)} to go")
    with open(path, "a") as f:
        for i, q in enumerate(questions):
            if q["id"] in done:
                continue
            prompt = f"{instruction}\n{examples}\nQuestion: {q['question']}\n"
            output = generate(prompt, max_new_tokens=max_new_tokens, stop=["\nQuestion:"])
            pred = extract_answer(output)
            row = {
                "method": name, "id": q["id"], "type": q["type"], "question": q["question"],
                "gold": q["answer"], "pred": pred,
                "em": exact_match(pred, q["answer"]), "f1": f1_score(pred, q["answer"]),
                "raw_output": output,
            }
            f.write(json.dumps(row) + "\n")
            f.flush()
            if (i + 1) % 20 == 0:
                print(f"{name}: {i + 1}/{len(questions)}")


def run_agent_method(name, questions, use_thought, path):
    done = finished_ids(path)
    print(f"{name}: {len(done)} already done, {len(questions) - len(done)} to go")
    start = time.time()
    with open(path, "a") as f:
        for i, q in enumerate(questions):
            if q["id"] in done:
                continue
            failures_before = wiki_failures
            result = run_agent(q["question"], use_thought=use_thought)
            pred = result["answer"]
            row = {
                "method": name, "id": q["id"], "type": q["type"], "question": q["question"],
                "gold": q["answer"], "pred": pred,
                "em": exact_match(pred, q["answer"]), "f1": f1_score(pred, q["answer"]),
                "finished": result["finished"], "steps": result["steps"],
                "wiki_failures_in_question": wiki_failures - failures_before,
                "trajectory": result["trajectory"],
            }
            f.write(json.dumps(row) + "\n")
            f.flush()
            if (i + 1) % 5 == 0:
                print(f"{name}: {i + 1}/{len(questions)} | {(time.time() - start) / 60:.0f} min | wiki failures so far: {wiki_failures}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-questions", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    questions = sample_questions(args.n_questions, args.seed)
    with open(os.path.join(args.out_dir, "questions.json"), "w") as f:
        json.dump(questions, f, indent=1)
    load_model(args.model_id)

    out = lambda m: os.path.join(args.out_dir, f"{m}.jsonl")
    run_local("standard", questions, STANDARD_INSTRUCTION, STANDARD_EXAMPLES, out("standard"), 40)
    run_local("cot", questions, COT_INSTRUCTION, COT_EXAMPLES, out("cot"), 200)
    run_agent_method("react", questions, True, out("react"))
    run_agent_method("act", questions, False, out("act"))
    print("Done. Wikipedia request failures:", wiki_failures)


if __name__ == "__main__":
    main()
