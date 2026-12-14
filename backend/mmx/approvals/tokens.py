"""Approval tokens bound to exact parameters + run + dataset version + user + expiry.

If anything changes after approval (params edited, data changed, time passed,
different user), the token no longer verifies and the fix cannot run.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone

from mmx.contracts.approvals import ApprovalToken, Proposal
from mmx.core.config import get_settings
from mmx.core.errors import AppError, ErrorCode
from mmx.core.hashing import hash_obj


def _secret() -> bytes:
    s = get_settings()
    if s.secret_key:
        return s.secret_key.encode()
    p = s.data_dir / ".secret"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(secrets.token_hex(32))
    return p.read_text().strip().encode()


def _message(p: Proposal, run_id: str, dataset_version: str, user: str, expires_at: str) -> bytes:
    return "|".join([p.proposal_id, p.fix_code, hash_obj(p.params), run_id, dataset_version, user, expires_at]).encode()


def issue_token(p: Proposal, run_id: str, dataset_version: str, user: str) -> ApprovalToken:
    exp = (datetime.now(timezone.utc) + timedelta(minutes=get_settings().approval_ttl_minutes)).isoformat(timespec="seconds")
    sig = hmac.new(_secret(), _message(p, run_id, dataset_version, user, exp), hashlib.sha256).hexdigest()
    return ApprovalToken(token=sig, proposal_id=p.proposal_id, user=user, expires_at=exp)


def verify_token(tok: ApprovalToken, p: Proposal, run_id: str, dataset_version: str) -> None:
    if datetime.fromisoformat(tok.expires_at) < datetime.now(timezone.utc):
        raise AppError(ErrorCode.APPROVAL_INVALID, "Approval has expired", fix="Approve the proposal again.")
    expected = hmac.new(_secret(), _message(p, run_id, dataset_version, tok.user, tok.expires_at), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, tok.token):
        raise AppError(ErrorCode.APPROVAL_INVALID, "Approval does not match the current proposal or dataset",
                       fix="The parameters or data changed after approval. Review and approve again.")
