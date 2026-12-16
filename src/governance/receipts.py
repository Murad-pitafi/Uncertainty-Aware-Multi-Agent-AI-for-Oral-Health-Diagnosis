"""
Governance receipts: a signed, hash-chained record of every decision.

  payload  = (seq, receipt_id, timestamp, nonce, prev_hash, action, governance refs, judgments, outcome)
  agent    signs canonical(payload)                       (Ed25519)
  service  countersigns canonical(payload) || agent_sig   (Ed25519)
  hash     = SHA-256(canonical(payload) || agent_sig || service_sig), and the next receipt stores it
             as prev_hash, so editing, deleting, reordering or replaying a receipt breaks the chain.

The service also signs a checkpoint (seq, hash) of the chain head; verifying against it detects
truncation of the tail, which the chain alone cannot.
"""
import base64
import hashlib
import os
import time
import uuid
from dataclasses import asdict

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from .core import canonical

GENESIS = "0" * 64
b64 = lambda b: base64.b64encode(b).decode()  # noqa: E731
unb64 = base64.b64decode


def new_key():
    return Ed25519PrivateKey.generate()


class ReceiptLedger:
    def __init__(self, service_key: Ed25519PrivateKey):
        self.service_key = service_key
        self.receipts = []

    @property
    def head(self):
        return self.receipts[-1]["hash"] if self.receipts else GENESIS

    def append(self, action, decision, governance_refs, agent_key: Ed25519PrivateKey, agent_id):
        payload = {
            "seq": len(self.receipts), "receipt_id": str(uuid.uuid4()), "timestamp": time.time(),
            "nonce": b64(os.urandom(16)), "prev_hash": self.head, "agent_id": agent_id,
            "action": asdict(action), "governance": governance_refs,
            "judgments": [j.as_dict() for j in decision.judgments],
            "outcome": {"verdict": decision.verdict.name, "obligations": decision.obligations},
        }
        body = canonical(payload)
        agent_sig = agent_key.sign(body)
        service_sig = self.service_key.sign(body + agent_sig)
        r = {"payload": payload, "agent_sig": b64(agent_sig), "service_sig": b64(service_sig),
             "hash": hashlib.sha256(body + agent_sig + service_sig).hexdigest()}
        self.receipts.append(r)
        return r

    def checkpoint(self):
        body = canonical({"seq": len(self.receipts) - 1, "hash": self.head})
        return {"seq": len(self.receipts) - 1, "hash": self.head, "sig": b64(self.service_key.sign(body))}


def verify_chain(receipts, agent_pubs: dict, service_pub: Ed25519PublicKey, artifacts: dict, checkpoint=None):
    """Return (ok, index_of_first_problem, reason). artifacts: authority -> set of known policy hashes."""
    prev, nonces = GENESIS, set()
    for i, r in enumerate(receipts):
        p = r["payload"]
        try:
            body = canonical(p)
            a_sig, s_sig = unb64(r["agent_sig"]), unb64(r["service_sig"])
            pub = agent_pubs.get(p["agent_id"])
            if pub is None:
                return False, i, "unknown agent"
            pub.verify(a_sig, body)
            service_pub.verify(s_sig, body + a_sig)
        except (InvalidSignature, ValueError, KeyError, TypeError):
            return False, i, "bad signature"
        if hashlib.sha256(body + a_sig + s_sig).hexdigest() != r["hash"]:
            return False, i, "hash mismatch"
        if p["seq"] != i or p["prev_hash"] != prev:
            return False, i, "broken chain"
        if p["nonce"] in nonces:
            return False, i, "replayed nonce"
        for auth, ref in p["governance"].items():
            if ref["sha256"] not in artifacts.get(auth, ()):
                return False, i, f"unknown {auth} artifact"
        nonces.add(p["nonce"])
        prev = r["hash"]
    if checkpoint is not None:
        try:
            service_pub.verify(unb64(checkpoint["sig"]),
                               canonical({"seq": checkpoint["seq"], "hash": checkpoint["hash"]}))
        except InvalidSignature:
            return False, len(receipts), "bad checkpoint"
        if checkpoint["seq"] != len(receipts) - 1 or checkpoint["hash"] != prev:
            return False, len(receipts), "chain does not reach checkpoint"
    return True, None, "ok"
