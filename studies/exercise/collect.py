"""Optional, paid replication. No endpoint data. Never retry an issued request."""

import concurrent.futures
import hashlib
import json
import os
import random
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib import error, request

from round_rules import CAP, COUNT, ROOT, TIMEOUT, parse


def now():
    return datetime.now(UTC).isoformat()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def run(folder):
    out = Path(folder).resolve()
    if out.is_relative_to(ROOT.parents[1]):
        raise ValueError("use a private directory outside the checkout")
    if not (out / "private").is_dir():
        (out / "private").mkdir(parents=True, mode=0o700)
    if (out / "sealed.json").exists():
        raise ValueError("run sealed")
    prompt = (ROOT / "prompt.txt").read_text()
    roster = json.loads((ROOT / "roster.json").read_text())
    key = (
        os.environ.get("AI_GATEWAY_API_KEY")
        or Path(os.environ["GATEWAY_KEY_PATH"]).read_text().strip()
    )
    if not key.startswith("vck_"):
        raise ValueError("Gateway key required")
    if len(roster) != 36 or len({r["id"] for r in roster}) != 36:
        raise ValueError("roster")
    estimate = COUNT * sum(
        float(m["pricing"]["input"]) * (len(prompt.encode()) + 128)
        + float(m["pricing"]["output"]) * CAP
        for m in roster
    )
    if estimate > 5:
        raise ValueError("price estimate")

    def single(task):
        i, k = task
        m = roster[i]
        name = m["id"]
        fn = out / "private" / f"{i:02d}-{k}.json"
        if fn.exists():
            return
        body = {
            "model": name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": CAP,
        }
        if m["reasoning_effort"]:
            body["reasoning_effort"] = m["reasoning_effort"]
        req = request.Request(
            "https://ai-gateway.vercel.sh/v1/chat/completions",
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + key,
            },
            data=json.dumps(body).encode(),
        )
        a = {
            "model": name,
            "round": k,
            "start": now(),
            "prompt": sha(prompt.encode()),
            "status": "interrupted",
        }
        with fn.open("x") as f:
            json.dump(a, f)
        begin = time.monotonic()
        try:
            with request.urlopen(req, timeout=TIMEOUT) as r:
                response = json.load(r)
            ch = response["choices"][0]
            usage = response.get("usage", {})
            msg = ch["message"]
            stop = ch.get("finish_reason")
            a.update(
                receipt=response.get("id"),
                returned=response.get("model"),
                finish=stop,
                usage={
                    j: usage.get(j)
                    for j in ("prompt_tokens", "completion_tokens", "cost")
                },
            )
            if a["returned"] != name:
                a["status"] = "model mismatch"
            elif stop in ("content_filter", "refusal") or msg.get("refusal"):
                a["status"] = "filtered"
            elif stop != "stop":
                a["status"] = "limit" if stop == "length" else "unfinished"
            else:
                try:
                    a["weights"] = parse(msg["content"])
                    a["status"] = "valid"
                except (ValueError, TypeError, AttributeError, RecursionError):
                    a["status"] = "format"
        except error.HTTPError as exc:
            a["status"] = f"HTTP {exc.code}"
        except (
            OSError,
            KeyError,
            TypeError,
            IndexError,
            ValueError,
            AttributeError,
        ) as exc:
            a["status"] = type(exc).__name__
        a.update(end=now(), seconds=round(time.monotonic() - begin, 3))
        if key in json.dumps(a):
            raise ValueError("credential in response")
        fn.with_suffix(".tmp").write_text(json.dumps(a))
        fn.with_suffix(".tmp").replace(fn)
        print(k, name, a["status"], a["seconds"], flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=9) as pool:
        order = []
        for k in range(1, COUNT + 1):
            tasks = [(i, k) for i in range(len(roster))]
            random.Random(617 + k).shuffle(tasks)
            order.extend(tasks)
        list(pool.map(single, order))
    records = []
    paths = sorted((out / "private").glob("*.json"))
    if len(paths) != len(order):
        raise ValueError("inventory")
    for file in paths:
        r = json.loads(file.read_text())
        if r.pop("receipt", None):
            r["recordHash"] = sha(file.read_bytes())
        records.append(r)
    with (out / "sealed.json").open("x") as f:
        json.dump(records, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--paid":
        raise SystemExit("Usage: collect.py --paid NEW_PRIVATE_FOLDER")
    os.umask(0o077)
    run(sys.argv[2])
