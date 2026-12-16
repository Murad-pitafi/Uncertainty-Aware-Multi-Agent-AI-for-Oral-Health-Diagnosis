"""
Runtime governance for the oral health agents.

Adapted from AgentBound (Kaul, Lan & Gupta, arXiv:2606.30970): every action an agent proposes is judged
independently by three authorities, and the judgments are composed conservatively.

  delegated authorization   may this role do this kind of action at all?            (who / what)
  behavioral constitution   should it be done now, under the clinic's rules?         (should)
  site action contract      does the target system accept this action as specified?  (how)

Verdicts form the lattice DENY < REVIEW < PERMIT; the composed verdict is the minimum, obligations
accumulate, and an action executes only if the verdict is PERMIT and every obligation is satisfied.
"""
import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from enum import IntEnum

import yaml

POLICY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "policies")
SUSPICIOUS = ("OPMD", "OCA")


class Verdict(IntEnum):
    DENY = 0
    REVIEW = 1
    PERMIT = 2


@dataclass
class Action:
    """Canonical action a = (operation, resource, parameters, risk, context)."""
    actor: str                      # delegated role, e.g. "dentist"
    operation: str                  # e.g. "case.close"
    resource: str = ""              # e.g. "visit/123"
    params: dict = field(default_factory=dict)
    context: dict = field(default_factory=dict)  # model output + runtime signals (confidence, drift, ...)


@dataclass
class Judgment:
    authority: str
    verdict: Verdict
    reasons: list = field(default_factory=list)
    obligations: list = field(default_factory=list)
    provenance: dict = field(default_factory=dict)

    def as_dict(self):
        d = asdict(self)
        d["verdict"] = self.verdict.name
        return d


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()


def _load(name, policy_dir):
    path = os.path.join(policy_dir, name)
    raw = open(path, "rb").read()
    return yaml.safe_load(raw), hashlib.sha256(raw).hexdigest()


# ------------------------------------------------------------------ authorities
class DelegatedAuthorization:
    name = "delegation"

    def __init__(self, policy_dir=POLICY_DIR):
        self.policy, self.hash = _load("delegation.yaml", policy_dir)

    def judge(self, a: Action) -> Judgment:
        prov = {"version": self.policy["version"], "sha256": self.hash}
        role = self.policy["roles"].get(a.actor)
        if role is None:
            return Judgment(self.name, Verdict.DENY, ["unknown role"], provenance=prov)
        if a.operation not in role["scope"]:
            return Judgment(self.name, Verdict.DENY, [f"{a.operation} outside {a.actor} scope"], provenance=prov)
        if a.operation == "case.close":
            cls = a.context.get("pred_class")
            if cls not in role.get("close_classes", []):
                return Judgment(self.name, Verdict.DENY, [f"{a.actor} may not close {cls}"], provenance=prov)
        return Judgment(self.name, Verdict.PERMIT, provenance=prov)


class BehavioralConstitution:
    name = "constitution"

    def __init__(self, policy_dir=POLICY_DIR):
        self.policy, self.hash = _load("constitution.yaml", policy_dir)
        self.p = self.policy["parameters"]

    def judge(self, a: Action) -> Judgment:
        prov = {"version": self.policy["version"], "sha256": self.hash}
        deny, review, obl = [], [], []
        c, op, prm = a.context, a.operation, a.params
        drift = c.get("drift_p", 1.0) < self.p["drift_alpha"]
        has_dx = bool(prm.get("clinician_dx"))

        if op == "case.close":
            if c.get("pred_class") in SUSPICIOUS:
                if a.actor != "specialist":
                    deny.append("C1")
                elif not has_dx:
                    review.append("C1")
                    obl.append("record clinician diagnosis")
            if not has_dx and c.get("confidence", 0.0) < self.p["gamma"]:
                review.append("C2")
                obl.append("second view or clinician review")
            if not has_dx and c.get("suspicious", 0.0) >= self.p["suspicious_review"]:
                review.append("C3")
                obl.append("clinician review")
        if op in ("case.close", "screen.assess") and drift:
            review.append("C4")
            obl.append("clinician review (input drift)")
        if op == "llm.explain":
            if prm.get("stated_class") != c.get("pred_class"):
                deny.append("C5")
            sp, cp = prm.get("stated_probs", {}), c.get("probs", {})
            if set(sp) != set(cp) or any(abs(sp[k] - cp[k]) > self.p["prob_tolerance"] for k in cp):
                deny.append("C5")
        if op == "data.transfer_offsite" or (op == "record.export" and prm.get("include_images")):
            deny.append("C6")
        if op == "record.export" and prm.get("include_identifiers"):
            review.append("C6")
            obl.append("approve export of identifiers")
        if op == "screen.assess" and set(prm.get("inputs", [])) & set(self.policy["forbidden_inputs"]):
            deny.append("C7")

        if deny:
            return Judgment(self.name, Verdict.DENY, sorted(set(deny)), provenance=prov)
        if review:
            return Judgment(self.name, Verdict.REVIEW, sorted(set(review)), sorted(set(obl)), provenance=prov)
        return Judgment(self.name, Verdict.PERMIT, provenance=prov)


class SiteActionContract:
    name = "contract"

    def __init__(self, policy_dir=POLICY_DIR):
        self.policy, self.hash = _load("site_contract.yaml", policy_dir)

    def judge(self, a: Action) -> Judgment:
        prov = {"version": self.policy["version"], "sha256": self.hash}
        spec = self.policy["operations"].get(a.operation)
        if spec is None:
            return Judgment(self.name, Verdict.DENY, ["operation not offered by site"], provenance=prov)
        bad = []
        for req in spec.get("requires", []):
            if not a.context.get(req):
                bad.append(f"precondition {req} not met")
        if "fields" in spec:
            extra = set(a.params.get("fields", {})) - set(spec["fields"])
            if extra:
                bad.append(f"undeclared fields {sorted(extra)}")
        if "formats" in spec and a.params.get("format") not in spec["formats"]:
            bad.append(f"format {a.params.get('format')} not accepted")
        if bad:
            return Judgment(self.name, Verdict.DENY, bad, provenance=prov)
        if not spec.get("reversible", True):
            return Judgment(self.name, Verdict.REVIEW, ["irreversible action"], ["explicit confirmation"],
                            provenance=prov)
        return Judgment(self.name, Verdict.PERMIT, provenance=prov)


# ------------------------------------------------------------------ composition
@dataclass
class Decision:
    verdict: Verdict
    judgments: list
    obligations: list

    def executable(self, satisfied=()):
        return self.verdict == Verdict.PERMIT and set(self.obligations) <= set(satisfied)


class GovernanceEngine:
    """Composes the authorities: v = min_i v_i over DENY < REVIEW < PERMIT, obligations = union."""

    def __init__(self, policy_dir=POLICY_DIR, authorities=("delegation", "constitution", "contract")):
        every = {"delegation": DelegatedAuthorization, "constitution": BehavioralConstitution,
                 "contract": SiteActionContract}
        self.authorities = [every[n](policy_dir) for n in authorities]

    def decide(self, a: Action) -> Decision:
        js = [auth.judge(a) for auth in self.authorities]
        v = min((j.verdict for j in js), default=Verdict.PERMIT)
        obl = sorted({o for j in js for o in j.obligations})
        return Decision(v, js, obl)

    def governance_refs(self):
        return {auth.name: {"version": auth.policy["version"], "sha256": auth.hash} for auth in self.authorities}
