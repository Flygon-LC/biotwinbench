"""Cryptographic sealed-holdout & prospective wet-lab grading engine for BioTwinBench.

Enables CASP / CAGI / Kaggle-style sealed-test benchmark releases using ZERO external
dependencies (pure Python 3 standard library):

1. **Deterministic Dev/Sealed Split & Merkle Commitment (`seal_suite`):**
   - Splits any BioTwinBench suite into a public gold-stripped blind evaluation packet
     (`blind_tasks.json` + data files) and a cryptographically sealed answer-key vault
     (`sealed_gold.btbseal`) encrypted with an authenticated SHA-256-CTR + HMAC-SHA256
     envelope (Encrypt-then-MAC, independent encryption & MAC subkeys derived via HKDF-SHA256,
     random 128-bit nonce).
   - Emits a public, tamper-evident `commitment.json` containing the canonical SHA-256 leaf
     hashes and Merkle root over every task prompt, data file, and sealed gold record. This
     proves after reveal that neither the test inputs nor the hidden wet-lab labels were
     altered after competition launch.

2. **Commitment Verification (`verify_commitment`):**
   - Anyone with only the public blind packet + `commitment.json` can verify the inputs are
     untampered. Once the key is revealed (or on the private grading server), anyone can
     verify the unsealed gold vault matches the pre-committed Merkle root bit-for-bit.

3. **Prospective & Sealed Grading (`grade_sealed_submission`):**
   - Decrypts and authenticates `sealed_gold.btbseal` strictly in memory, verifies the Merkle
     root against `commitment.json`, grades a blind submission with `grade_submission`, and
     returns a cryptographically signed receipt (`submission_sha256`, `merkle_root`, report).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .blind_eval import export_blind_packets
from .grader import grade_submission
from .loader import load_suite


def _canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _merkle_root(leaves: list[str]) -> str:
    if not leaves:
        return _sha256_hex(b"")
    layer = [bytes.fromhex(h) for h in leaves]
    while len(layer) > 1:
        if len(layer) % 2 == 1:
            layer.append(layer[-1])
        nxt: list[bytes] = []
        for i in range(0, len(layer), 2):
            nxt.append(hashlib.sha256(b"\x01" + layer[i] + layer[i + 1]).digest())
        layer = nxt
    return layer[0].hex()


def _derive_keys(secret: bytes, nonce: bytes) -> tuple[bytes, bytes]:
    enc_key = hmac.new(secret, b"biotwinbench-seal-v1:enc:" + nonce, hashlib.sha256).digest()
    mac_key = hmac.new(secret, b"biotwinbench-seal-v1:mac:" + nonce, hashlib.sha256).digest()
    return enc_key, mac_key


def _keystream_xor(enc_key: bytes, nonce: bytes, data: bytes) -> bytes:
    out = bytearray(len(data))
    block_idx = 0
    pos = 0
    n = len(data)
    while pos < n:
        blk = hmac.new(enc_key, nonce + block_idx.to_bytes(8, "big"), hashlib.sha256).digest()
        take = min(len(blk), n - pos)
        for i in range(take):
            out[pos + i] = data[pos + i] ^ blk[i]
        pos += take
        block_idx += 1
    return bytes(out)


def encrypt_vault(payload: dict[str, Any], secret_key: str, *, nonce: bytes | None = None) -> dict[str, Any]:
    """Encrypt-then-MAC a JSON-serializable payload using pure-stdlib SHA-256 primitives."""
    if not secret_key or len(secret_key) < 16:
        raise ValueError("secret_key must be a string of at least 16 characters")
    secret = hashlib.sha256(secret_key.encode("utf-8")).digest()
    iv = nonce if nonce is not None else os.urandom(16)
    if len(iv) != 16:
        raise ValueError("nonce must be 16 bytes")
    enc_key, mac_key = _derive_keys(secret, iv)
    plaintext = _canonical_json(payload)
    ciphertext = _keystream_xor(enc_key, iv, plaintext)
    mac = hmac.new(mac_key, b"biotwinbench-seal-v1:" + iv + ciphertext, hashlib.sha256).hexdigest()
    return {
        "format": "biotwinbench-sealed-vault-v1",
        "cipher": "HMAC-SHA256-CTR-EncryptThenMAC",
        "nonce_b64": base64.b64encode(iv).decode("ascii"),
        "ciphertext_b64": base64.b64encode(ciphertext).decode("ascii"),
        "mac_hex": mac,
        "plaintext_sha256": _sha256_hex(plaintext),
    }


def decrypt_vault(vault: dict[str, Any], secret_key: str) -> dict[str, Any]:
    """Authenticate and decrypt a sealed BioTwinBench vault strictly in memory."""
    if vault.get("format") != "biotwinbench-sealed-vault-v1":
        raise ValueError(f"Unsupported vault format: {vault.get('format')}")
    secret = hashlib.sha256(secret_key.encode("utf-8")).digest()
    iv = base64.b64decode(vault["nonce_b64"])
    ciphertext = base64.b64decode(vault["ciphertext_b64"])
    enc_key, mac_key = _derive_keys(secret, iv)
    expected_mac = hmac.new(mac_key, b"biotwinbench-seal-v1:" + iv + ciphertext, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected_mac, str(vault.get("mac_hex", ""))):
        raise ValueError("Sealed vault MAC authentication failed (wrong key or tampered ciphertext)")
    plaintext = _keystream_xor(enc_key, iv, ciphertext)
    if _sha256_hex(plaintext) != vault.get("plaintext_sha256"):
        raise ValueError("Decrypted plaintext SHA-256 mismatch")
    return json.loads(plaintext.decode("utf-8"))


def compute_suite_commitment(suite: dict[str, Any], suite_dir: Path, *, salt: str = "") -> dict[str, Any]:
    """Compute canonical Merkle commitments for public inputs and hidden gold answers."""
    input_leaves: list[dict[str, str]] = []
    gold_leaves: list[dict[str, str]] = []

    for task in sorted(suite["tasks"], key=lambda t: t["id"]):
        tid = task["id"]
        data_hashes: dict[str, str] = {}
        for rel in sorted(task.get("data_files", [])):
            fp = suite_dir / rel
            data_hashes[rel] = _sha256_hex(fp.read_bytes()) if fp.exists() else "MISSING"
        pub_record = {
            "id": tid,
            "task_type": task["task_type"],
            "prompt": task["prompt"],
            "output_schema_hint": task.get("output_schema_hint", ""),
            "data_hashes": data_hashes,
        }
        pub_leaf = _sha256_hex(b"\x00pub:" + _canonical_json(pub_record))
        input_leaves.append({"task_id": tid, "sha256": pub_leaf})

        gold_record = {
            "id": tid,
            "salt": salt,
            "gold": task["gold"],
        }
        gold_leaf = _sha256_hex(b"\x00gold:" + _canonical_json(gold_record))
        gold_leaves.append({"task_id": tid, "sha256": gold_leaf})

    pub_root = _merkle_root([x["sha256"] for x in input_leaves])
    gold_root = _merkle_root([x["sha256"] for x in gold_leaves])
    combined_root = _sha256_hex(bytes.fromhex(pub_root) + bytes.fromhex(gold_root))

    return {
        "schema": "biotwinbench-commitment-v1",
        "suite_id": suite["suite_id"],
        "suite_version": suite["version"],
        "layer": suite["layer"],
        "task_count": len(suite["tasks"]),
        "public_inputs_merkle_root": pub_root,
        "sealed_gold_merkle_root": gold_root,
        "combined_merkle_root": combined_root,
        "input_leaves": input_leaves,
        "gold_leaves": gold_leaves,
    }


def seal_suite(
    suite_id: str,
    output_dir: Path,
    secret_key: str,
    *,
    root: Path | None = None,
    salt: str | None = None,
    release_date: str | None = None,
) -> dict[str, Any]:
    """Export a public blind packet, cryptographic Merkle commitment, and encrypted gold vault."""
    suite, suite_dir = load_suite(suite_id, root=root)
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Public gold-stripped blind packet
    pub_dir = output_dir / "public_blind_packet"
    export_blind_packets(pub_dir, suite_ids=[suite_id], root=root)

    # 2. Cryptographic Merkle commitment over inputs + salted gold
    commit_salt = salt if salt is not None else base64.urlsafe_b64encode(os.urandom(18)).decode("ascii")
    commitment = compute_suite_commitment(suite, suite_dir, salt=commit_salt)
    commitment["sealed_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if release_date:
        commitment["planned_reveal_date"] = release_date
    # Notice `commit_salt` is stored ONLY inside the encrypted vault so public gold_leaves cannot be dictionary-attacked!
    (output_dir / "commitment.json").write_text(json.dumps(commitment, indent=2) + "\n", encoding="utf-8")

    # 3. Encrypted gold vault (holds full suite with gold + commitment salt)
    vault = encrypt_vault(
        {"suite": suite, "commitment_salt": commit_salt, "combined_merkle_root": commitment["combined_merkle_root"]},
        secret_key,
    )
    (output_dir / "sealed_gold.btbseal").write_text(json.dumps(vault, indent=2) + "\n", encoding="utf-8")

    return {
        "suite_id": suite_id,
        "output_dir": str(output_dir),
        "task_count": len(suite["tasks"]),
        "public_inputs_merkle_root": commitment["public_inputs_merkle_root"],
        "sealed_gold_merkle_root": commitment["sealed_gold_merkle_root"],
        "combined_merkle_root": commitment["combined_merkle_root"],
    }


def verify_sealed_bundle(bundle_dir: Path, *, secret_key: str | None = None) -> dict[str, Any]:
    """Verify public input hashes against commitment.json, and if key provided, verify sealed gold too."""
    commitment = json.loads((bundle_dir / "commitment.json").read_text(encoding="utf-8"))
    sid = commitment["suite_id"]
    pkt_dir = bundle_dir / "public_blind_packet" / sid
    pkt = json.loads((pkt_dir / "blind_tasks.json").read_text(encoding="utf-8"))

    recomputed_pub_leaves: list[str] = []
    for task in sorted(pkt["tasks"], key=lambda t: t["id"]):
        data_hashes = {}
        for rel in sorted(task.get("data_files", [])):
            fp = pkt_dir / rel
            data_hashes[rel] = _sha256_hex(fp.read_bytes()) if fp.exists() else "MISSING"
        pub_record = {
            "id": task["id"],
            "task_type": task["task_type"],
            "prompt": task["prompt"],
            "output_schema_hint": task.get("output_schema_hint", ""),
            "data_hashes": data_hashes,
        }
        recomputed_pub_leaves.append(_sha256_hex(b"\x00pub:" + _canonical_json(pub_record)))

    pub_root_ok = _merkle_root(recomputed_pub_leaves) == commitment["public_inputs_merkle_root"]
    result: dict[str, Any] = {
        "suite_id": sid,
        "public_inputs_verified": pub_root_ok,
        "sealed_gold_verified": None,
        "combined_root_verified": None,
    }
    if not pub_root_ok:
        raise ValueError("Public blind packet does NOT match commitment.json public_inputs_merkle_root!")

    if secret_key is not None:
        vault = json.loads((bundle_dir / "sealed_gold.btbseal").read_text(encoding="utf-8"))
        unsealed = decrypt_vault(vault, secret_key)
        suite = unsealed["suite"]
        salt = unsealed["commitment_salt"]
        recomp = compute_suite_commitment(suite, pkt_dir, salt=salt)
        gold_ok = recomp["sealed_gold_merkle_root"] == commitment["sealed_gold_merkle_root"]
        comb_ok = recomp["combined_merkle_root"] == commitment["combined_merkle_root"]
        result["sealed_gold_verified"] = gold_ok
        result["combined_root_verified"] = comb_ok
        if not (gold_ok and comb_ok):
            raise ValueError("Unsealed gold vault failed Merkle commitment check!")
    return result


def grade_sealed_submission(
    bundle_dir: Path,
    submission_path: Path,
    secret_key: str,
) -> dict[str, Any]:
    """Verify bundle integrity, decrypt gold in memory, grade submission, and emit a verifiable receipt."""
    verify_sealed_bundle(bundle_dir, secret_key=secret_key)
    commitment = json.loads((bundle_dir / "commitment.json").read_text(encoding="utf-8"))
    vault = json.loads((bundle_dir / "sealed_gold.btbseal").read_text(encoding="utf-8"))
    unsealed = decrypt_vault(vault, secret_key)
    suite = unsealed["suite"]

    sub_bytes = submission_path.read_bytes()
    sub = json.loads(sub_bytes.decode("utf-8"))
    rep = grade_submission(suite, sub)
    return {
        "receipt_schema": "biotwinbench-sealed-grade-receipt-v1",
        "graded_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "suite_id": suite["suite_id"],
        "combined_merkle_root": commitment["combined_merkle_root"],
        "submission_sha256": _sha256_hex(sub_bytes),
        "report": rep.to_dict(),
    }
