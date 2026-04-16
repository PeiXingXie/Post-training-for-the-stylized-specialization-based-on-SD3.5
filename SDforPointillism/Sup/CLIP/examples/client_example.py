from __future__ import annotations

import json
import sys
import urllib.request


def post_json(url: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    if len(sys.argv) < 4:
        print("Usage: python3 client_example.py <base_url> <image_path> <text>")
        print('Example: python3 client_example.py "http://127.0.0.1:18080" "/abs/a.jpg" "a cat"')
        return 2

    base_url, image_path, text = sys.argv[1], sys.argv[2], sys.argv[3]

    out = post_json(
        f"{base_url}/v1/clip/score_pairs",
        {"pairs": [{"image_path": image_path, "text": text}]},
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

