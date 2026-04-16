"""
TOPIC_GROUPS = [
    "people in outdoor scenes, walking figures, seated figures, family groups, workers, children",
    "animals and birds, domestic animals, farm animals, horses, dogs, cats, water birds",
    "villages, small houses, streets, markets, urban corners, town squares",
    "rivers, lakes, boats, harbors, bridges, shorelines, sailboats, canals",
    "gardens, parks, flowers, trees, pathways, orchards, lawns",
    "fields, farms, rural landscapes, hills, meadows, trees, fences",
    "indoor rooms, tables, chairs, windows, lamps, quiet domestic interiors",
    "churches, towers, castles, stone buildings, courtyards, arches, old architecture",
    "winter scenes, snow, fog, rain, cloudy skies, autumn light, evening light",
    "complex scenes with multiple entities and visible relations in a coherent landscape or street setting",
]

示例命令（请勿把真实密钥写进代码仓库）：

python3 gen.py \
  --api-key "$CAPTION_API_KEY" \
  --base-url "$CAPTION_BASE_URL" \
  --model "$CAPTION_MODEL" \
  --total-target 1500 \
  --batch-size 10 \
  --rotate-topics \
  --out-file synthetic_captions.jsonl
"""


from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import requests

# OpenAI-compatible base URL (local proxy / self-hosted gateway recommended).
# You can override via --base-url or CAPTION_BASE_URL.
DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_OUT_FILE = "synthetic_captions.jsonl"
DEFAULT_TEMPERATURE = 0.9
DEFAULT_BATCH_SIZE = 10
DEFAULT_TOTAL_TARGET = 1500
DEFAULT_SLEEP_SECONDS = 1.0
DEFAULT_TIMEOUT = 180

SYSTEM_PROMPT = """
You are a synthetic caption generator for building a text-to-image prompt pool for reinforcement learning.

Your task is to generate diverse, visually plausible English captions in a structured JSON format.

Each generated item must contain:
1. raw_caption
2. complexity_level
3. slots

Goals:
- Generate captions that are more detailed than short training captions.
- Keep them visually concrete and easy to imagine as an image.
- Make them suitable as prompts for stylized text-to-image generation.
- Ensure diversity across objects, scenes, attributes, counts, and relations.

Rules:
- Use only visually describable content.
- Avoid abstract, philosophical, or non-visual language.
- Avoid artist names, dates, signatures, camera metadata, image quality terms, and art criticism language.
- Avoid overly long or literary sentences.
- Prefer concrete nouns, visible attributes, simple relations, and clear scenes.
- The caption should be realistic or at least visually drawable.
- Include scene/background when useful.
- Include relations only when natural.
- Include counts only when natural.

raw_caption requirements:
- one English sentence
- 12-28 words
- more detailed than a short basic caption
- always end with the exact suffix: ", pointillism painting"

complexity_level:
- 1 = simple: one main subject with minimal context
- 2 = moderate: subject + attributes + scene
- 3 = complex: multiple entities and/or explicit relations + scene/background

slots schema:
- objects: list of main visible entities
- attributes: list of short visible attribute phrases
- counts: list of count phrases
- relations: list of short relation phrases
- scene_background: list of short scene/background phrases

Output must be valid JSON.
""".strip()

TOPIC_GROUPS = [
    "people in outdoor scenes, walking figures, seated figures, family groups, workers, children",
    "animals and birds, domestic animals, farm animals, horses, dogs, cats, water birds",
    "villages, small houses, streets, markets, urban corners, town squares",
    "rivers, lakes, boats, harbors, bridges, shorelines, sailboats, canals",
    "gardens, parks, flowers, trees, pathways, orchards, lawns",
    "fields, farms, rural landscapes, hills, meadows, trees, fences",
    "indoor rooms, tables, chairs, windows, lamps, quiet domestic interiors",
    "churches, towers, castles, stone buildings, courtyards, arches, old architecture",
    "winter scenes, snow, fog, rain, cloudy skies, autumn light, evening light",
    "complex scenes with multiple entities and visible relations in a coherent landscape or street setting",
]

TOPIC_GROUP_NAMES = [
    "people_outdoor",
    "animals_birds",
    "villages_towns",
    "rivers_lakes_boats",
    "gardens_parks_flowers",
    "fields_farms_landscapes",
    "indoor_rooms",
    "old_architecture",
    "weather_seasons",
    "complex_multi_entity",
]

OTHER_CATEGORY = "other"


def strip_code_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def extract_json_payload(text: str) -> str:
    text = strip_code_fences(text)
    # Fast path
    if text.startswith("[") or text.startswith("{"):
        return text

    # Try to find the first JSON array
    array_match = re.search(r"\[.*\]", text, flags=re.DOTALL)
    if array_match:
        return array_match.group(0)

    # Fallback: first object
    obj_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if obj_match:
        return obj_match.group(0)

    return text


class CaptionGenerator:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: Optional[str],
        temperature: float,
        timeout: int,
        use_json_object: bool,
        verbose: bool,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.use_json_object = use_json_object
        self.verbose = verbose

    @property
    def headers(self) -> Dict[str, str]:
        # Be compatible with both:
        # - raw tokens: "sk-..." (we will prefix "Bearer ")
        # - explicit header values: "Bearer sk-..." / other schemes (kept as-is)
        auth = str(self.api_key or "").strip()
        if auth and " " not in auth:
            auth = f"Bearer {auth}"
        return {
            "Authorization": auth,
            "Content-Type": "application/json",
        }

    def list_models(self) -> Dict[str, Any]:
        url = f"{self.base_url}/models"
        resp = requests.get(url, headers=self.headers, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def build_user_prompt(self, batch_size: int, topic: Optional[str]) -> str:
        topic_block = (
            f"Focus this batch on the following visual topic family: {topic}.\n"
            if topic else ""
        )
        return f"""
Generate {batch_size} diverse caption items as a JSON array.

Requirements:
- Mix complexity levels 1, 2, and 3.
- Cover diverse visual domains such as people, animals, buildings, streets, rivers, gardens, villages, boats, trees, indoor rooms, and landscapes.
- Vary the number of objects, attributes, and relations.
- Avoid repeating the same sentence structure too often.
- Avoid near-duplicate captions.
- Make each item visually distinct and drawable.
- Keep all captions compatible with pointillism-style text-to-image generation.
- Use only concrete, visible content.
- Return a JSON array only.
{topic_block}
Each item must have exactly this schema:
{{
  "raw_caption": "...",
  "complexity_level": 1,
  "slots": {{
    "objects": ["..."],
    "attributes": ["..."],
    "counts": ["..."],
    "relations": ["..."],
    "scene_background": ["..."]
  }}
}}
""".strip()

    def call_api(self, batch_size: int, topic: Optional[str]) -> List[Dict[str, Any]]:
        if not self.model:
            raise ValueError("--model is required unless you only use --list-models")

        url = f"{self.base_url}/chat/completions"
        payload: Dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": self.build_user_prompt(batch_size, topic)},
            ],
        }
        if self.use_json_object:
            payload["response_format"] = {"type": "json_object"}

        resp = requests.post(url, headers=self.headers, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()

        if self.verbose:
            print("[debug] raw response keys:", list(data.keys()), file=sys.stderr)

        content = data["choices"][0]["message"]["content"]
        content = extract_json_payload(content)
        parsed = json.loads(content)

        # Some services may return {"items": [...]} even when we asked for an array.
        if isinstance(parsed, dict):
            if "items" in parsed and isinstance(parsed["items"], list):
                parsed = parsed["items"]
            else:
                parsed = [parsed]

        if not isinstance(parsed, list):
            raise ValueError(f"Expected list, got {type(parsed).__name__}")
        return parsed


def validate_item(item: Dict[str, Any]) -> bool:
    if not isinstance(item, dict):
        return False
    if set(item.keys()) != {"raw_caption", "complexity_level", "slots"}:
        return False

    raw_caption = item.get("raw_caption")
    complexity_level = item.get("complexity_level")
    slots = item.get("slots")

    if not isinstance(raw_caption, str) or not raw_caption.strip():
        return False
    if not raw_caption.endswith(", pointillism painting"):
        return False
    if complexity_level not in [1, 2, 3]:
        return False
    if not isinstance(slots, dict):
        return False

    required_slot_keys = ["objects", "attributes", "counts", "relations", "scene_background"]
    if set(slots.keys()) != set(required_slot_keys):
        return False

    for k in required_slot_keys:
        if not isinstance(slots[k], list):
            return False
        if not all(isinstance(x, str) for x in slots[k]):
            return False

    # Minimal grounding check
    if len(slots["objects"]) < 1:
        return False

    # Length check on raw_caption
    word_count = len(raw_caption.replace(",", " ").split())
    if word_count < 8 or word_count > 40:
        return False

    return True


def canonical_key(item: Dict[str, Any]) -> str:
    return re.sub(r"\s+", " ", item["raw_caption"].strip().lower())


def save_jsonl(path: Path, item: Dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")


def pick_topic(iteration: int, rotate_topics: bool) -> Optional[str]:
    if not rotate_topics:
        return None
    return TOPIC_GROUPS[iteration % len(TOPIC_GROUPS)]


def load_existing_keys(path: Path) -> set[str]:
    keys: set[str] = set()
    if not path.exists():
        return keys
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                if isinstance(item, dict) and "raw_caption" in item:
                    keys.add(canonical_key(item))
            except Exception:
                continue
    return keys


def load_jsonl_items(path: Path) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                continue
            items.append(obj)
    return items


def dedupe_items(items: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen: set[str] = set()
    out: List[Dict[str, Any]] = []
    for it in items:
        if not isinstance(it, dict) or "raw_caption" not in it:
            continue
        try:
            key = canonical_key(it)
        except Exception:
            continue
        if key in seen:
            continue
        seen.add(key)
        out.append(it)
    return out


_TOKEN_RE = re.compile(r"[a-z]+")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def _topic_keywords(topic_group: str) -> set[str]:
    # Convert a comma-separated topic description into a token set.
    # We intentionally keep it simple (no embeddings) for portability.
    return _tokens(topic_group.replace("/", " "))


TOPIC_KEYWORDS: List[set[str]] = [_topic_keywords(t) for t in TOPIC_GROUPS]


def item_text_for_routing(item: Dict[str, Any]) -> str:
    parts: List[str] = []
    raw = item.get("raw_caption")
    if isinstance(raw, str):
        parts.append(raw)
    slots = item.get("slots")
    if isinstance(slots, dict):
        for k in ["objects", "attributes", "counts", "relations", "scene_background"]:
            v = slots.get(k)
            if isinstance(v, list):
                parts.extend([x for x in v if isinstance(x, str)])
    return " ".join(parts)


def assign_category(item: Dict[str, Any]) -> str:
    tok = _tokens(item_text_for_routing(item))
    best_idx = -1
    best_score = 0
    best_norm = 0.0
    for i, kws in enumerate(TOPIC_KEYWORDS):
        if not kws:
            continue
        hits = len(tok & kws)
        if hits <= 0:
            continue
        norm = hits / max(1, len(kws))
        # Primary: hits, Secondary: normalized hits
        if hits > best_score or (hits == best_score and norm > best_norm):
            best_score = hits
            best_norm = norm
            best_idx = i
    if best_idx < 0:
        return OTHER_CATEGORY
    if best_idx < len(TOPIC_GROUP_NAMES):
        return TOPIC_GROUP_NAMES[best_idx]
    return f"topic_{best_idx}"


def _proportional_quotas(
    counts: Dict[str, int],
    total: int,
    *,
    ensure_min1: bool,
    rng: random.Random,
) -> Dict[str, int]:
    cats = [c for c, n in counts.items() if n > 0]
    if total <= 0 or not cats:
        return {c: 0 for c in counts}

    if ensure_min1 and total >= len(cats):
        quotas = {c: 1 for c in cats}
        remaining = total - len(cats)
    else:
        quotas = {c: 0 for c in cats}
        remaining = total

    denom = sum(counts[c] for c in cats)
    if denom <= 0:
        # Fallback: uniform fill
        while remaining > 0:
            c = rng.choice(cats)
            quotas[c] += 1
            remaining -= 1
        return {**{c: 0 for c in counts}, **quotas}

    # First pass: add floor shares
    shares: List[Tuple[float, str]] = []
    for c in cats:
        frac = (counts[c] / denom) * remaining
        add = int(frac)
        quotas[c] += add
        shares.append((frac - add, c))

    used = sum(quotas.values())
    left = total - used

    # Distribute leftovers by fractional part then by count
    shares.sort(key=lambda x: (x[0], counts[x[1]]), reverse=True)
    i = 0
    while left > 0 and shares:
        c = shares[i % len(shares)][1]
        quotas[c] += 1
        left -= 1
        i += 1

    return {**{c: 0 for c in counts}, **quotas}


def split_representative(
    items: List[Dict[str, Any]],
    *,
    val_size: int,
    test_size: int,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    rng = random.Random(seed)

    items = dedupe_items(items)
    n = len(items)
    if val_size < 0 or test_size < 0:
        raise ValueError("val_size/test_size must be >= 0")
    if val_size + test_size >= n:
        raise ValueError(f"Not enough samples: n={n}, val+test={val_size + test_size}")

    # Group by category
    by_cat: Dict[str, List[int]] = {}
    for idx, it in enumerate(items):
        c = assign_category(it)
        by_cat.setdefault(c, []).append(idx)

    # Shuffle within each category deterministically
    for c, idxs in by_cat.items():
        rng.shuffle(idxs)

    counts = {c: len(idxs) for c, idxs in by_cat.items()}
    # Keep stable ordering in stats
    counts = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

    test_quota = _proportional_quotas(counts, test_size, ensure_min1=True, rng=rng)
    # Reserve for test first, then val from remaining
    chosen_test: List[int] = []
    remaining_by_cat: Dict[str, List[int]] = {}
    for c, idxs in by_cat.items():
        q = min(test_quota.get(c, 0), len(idxs))
        chosen_test.extend(idxs[:q])
        remaining_by_cat[c] = idxs[q:]

    # If we couldn't fill test due to tiny categories, top up from largest remaining pools
    if len(chosen_test) < test_size:
        need = test_size - len(chosen_test)
        pool: List[int] = []
        for c in sorted(remaining_by_cat.keys(), key=lambda x: len(remaining_by_cat[x]), reverse=True):
            pool.extend(remaining_by_cat[c])
        chosen_test.extend(pool[:need])
        # Remove topped-up indices from remaining_by_cat
        chosen_set = set(chosen_test)
        for c in list(remaining_by_cat.keys()):
            remaining_by_cat[c] = [i for i in remaining_by_cat[c] if i not in chosen_set]

    # Now compute val quotas based on remaining counts
    remaining_counts = {c: len(idxs) for c, idxs in remaining_by_cat.items()}
    remaining_counts = dict(sorted(remaining_counts.items(), key=lambda kv: (-kv[1], kv[0])))
    val_quota = _proportional_quotas(remaining_counts, val_size, ensure_min1=True, rng=rng)

    chosen_val: List[int] = []
    chosen_train: List[int] = []
    for c, idxs in remaining_by_cat.items():
        q = min(val_quota.get(c, 0), len(idxs))
        chosen_val.extend(idxs[:q])
        chosen_train.extend(idxs[q:])

    # Top up val if needed
    if len(chosen_val) < val_size:
        need = val_size - len(chosen_val)
        rng.shuffle(chosen_train)
        chosen_val.extend(chosen_train[:need])
        chosen_train = chosen_train[need:]

    # Final shuffle for each split (keeps deterministic with seed)
    rng.shuffle(chosen_train)
    rng.shuffle(chosen_val)
    rng.shuffle(chosen_test)

    train = [items[i] for i in chosen_train]
    val = [items[i] for i in chosen_val]
    test = [items[i] for i in chosen_test]

    stats: Dict[str, Any] = {
        "seed": seed,
        "sizes": {"train": len(train), "val": len(val), "test": len(test), "total": n},
        "category_counts_total": {},
        "category_counts_train": {},
        "category_counts_val": {},
        "category_counts_test": {},
    }

    def _count_split(split_items: List[Dict[str, Any]]) -> Dict[str, int]:
        d: Dict[str, int] = {}
        for it in split_items:
            c = assign_category(it)
            d[c] = d.get(c, 0) + 1
        return dict(sorted(d.items(), key=lambda kv: (-kv[1], kv[0])))

    stats["category_counts_total"] = _count_split(items)
    stats["category_counts_train"] = _count_split(train)
    stats["category_counts_val"] = _count_split(val)
    stats["category_counts_test"] = _count_split(test)

    return train, val, test, stats


def write_jsonl(path: Path, items: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic structured captions for RL prompt pools.")
    # Public env var names (recommended)
    api_key = os.getenv("CAPTION_API_KEY") or os.getenv("API_KEY")
    base_url = os.getenv("CAPTION_BASE_URL") or os.getenv("BASE_URL") or DEFAULT_BASE_URL
    model = os.getenv("CAPTION_MODEL") or os.getenv("MODEL")

    parser.add_argument("--api-key", default=api_key, help="API key (or full Authorization header value)")
    parser.add_argument("--base-url", default=base_url, help="Base API URL, e.g. http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default=model, help="Model name")

    parser.add_argument("--list-models", action="store_true", help="List available models and exit")
    parser.add_argument(
        "--split-jsonl",
        default=None,
        help="Path to an existing JSONL file to split into train/val/test (no API call).",
    )
    parser.add_argument("--split-val-size", type=int, default=20, help="Validation split size when using --split-jsonl")
    parser.add_argument("--split-test-size", type=int, default=50, help="Test split size when using --split-jsonl")
    parser.add_argument("--total-target", type=int, default=DEFAULT_TOTAL_TARGET, help="Total number of valid captions to save")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Number of items requested per API call")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE, help="Sampling temperature")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT, help="Request timeout in seconds")
    parser.add_argument("--sleep-seconds", type=float, default=DEFAULT_SLEEP_SECONDS, help="Sleep interval between successful calls")
    parser.add_argument("--out-file", default=DEFAULT_OUT_FILE, help="Output JSONL path")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--rotate-topics", action="store_true", help="Rotate topic families to improve coverage")
    parser.add_argument("--use-json-object", action="store_true", help="Ask API for response_format=json_object if compatible")
    parser.add_argument("--verbose", action="store_true", help="Verbose debug logging")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    random.seed(args.seed)

    if args.split_jsonl:
        in_path = Path(args.split_jsonl)
        items = load_jsonl_items(in_path)
        train, val, test, stats = split_representative(
            items,
            val_size=args.split_val_size,
            test_size=args.split_test_size,
            seed=args.seed,
        )

        base = in_path.with_suffix("")  # strips .jsonl
        out_train = Path(str(base) + ".train.jsonl")
        out_val = Path(str(base) + ".val.jsonl")
        out_test = Path(str(base) + ".test.jsonl")
        out_stats = Path(str(base) + ".split_stats.json")

        write_jsonl(out_train, train)
        write_jsonl(out_val, val)
        write_jsonl(out_test, test)
        out_stats.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        print("Split done.")
        print(f"  input: {in_path} (loaded {len(items)} lines, deduped to {stats['sizes']['total']})")
        print(f"  train: {out_train} ({stats['sizes']['train']})")
        print(f"  val:   {out_val} ({stats['sizes']['val']})")
        print(f"  test:  {out_test} ({stats['sizes']['test']})")
        print(f"  stats: {out_stats}")
        return 0

    if not args.api_key:
        print("Error: missing API key. Pass --api-key or set CAPTION_API_KEY.", file=sys.stderr)
        return 1

    generator = CaptionGenerator(
        api_key=args.api_key,
        base_url=args.base_url,
        model=args.model,
        temperature=args.temperature,
        timeout=args.timeout,
        use_json_object=args.use_json_object,
        verbose=args.verbose,
    )

    if args.list_models:
        models = generator.list_models()
        print(json.dumps(models, ensure_ascii=False, indent=2))
        return 0

    if not args.model:
        print("Error: missing --model. Use --list-models first to inspect available models.", file=sys.stderr)
        return 1

    out_path = Path(args.out_file)
    seen = load_existing_keys(out_path)
    saved = len(seen)
    iteration = 0

    print(f"Starting generation. Existing items in {out_path}: {saved}")
    print(f"Target total valid items: {args.total_target}")
    print(f"Model: {args.model}")

    while saved < args.total_target:
        topic = pick_topic(iteration, args.rotate_topics)
        if topic:
            print(f"[batch {iteration}] topic = {topic}")
        else:
            print(f"[batch {iteration}] topic = <none>")

        try:
            batch = generator.call_api(batch_size=args.batch_size, topic=topic)
        except requests.HTTPError as e:
            body = ""
            if e.response is not None:
                try:
                    body = e.response.text[:2000]
                except Exception:
                    pass
            print(f"HTTP error: {e}\n{body}", file=sys.stderr)
            time.sleep(max(args.sleep_seconds, 2.0))
            iteration += 1
            continue
        except Exception as e:
            print(f"Call failed: {e}", file=sys.stderr)
            time.sleep(max(args.sleep_seconds, 2.0))
            iteration += 1
            continue

        accepted_this_batch = 0
        for item in batch:
            if not validate_item(item):
                continue
            key = canonical_key(item)
            if key in seen:
                continue
            seen.add(key)
            save_jsonl(out_path, item)
            saved += 1
            accepted_this_batch += 1
            if saved >= args.total_target:
                break

        print(f"[batch {iteration}] accepted {accepted_this_batch} / {len(batch)} | total saved = {saved}")
        iteration += 1
        if saved < args.total_target:
            time.sleep(args.sleep_seconds)

    print(f"Done. Saved {saved} items to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
