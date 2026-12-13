# Planned reason codes (no producer yet)

These Trust & Safety reason codes are **not in the active `ReasonCode` taxonomy** — nothing
in the service emits them today. They are recorded here so the taxonomy stays honest ("keep
only codes something actually emits") and so the intent isn't lost. They activate with
**Phase 5 (enforcement / risk-escalation)**, which adds the account/transaction/repeat-offense
signals that would produce them.

| Code | Category | Intended producer (Phase 5) |
|---|---|---|
| `ACCOUNT_FAKE` | account | fake/throwaway account detection |
| `ACCOUNT_IMPERSONATION` | account | impersonation detection |
| `ACCOUNT_IDENTITY_FRAUD` | account | KYC / identity-fraud signals |
| `ACCOUNT_MANIPULATION` | account | review/rating/engagement manipulation |
| `ACCOUNT_CIRCUMVENTION` | account | ban-evasion / multi-account linkage |
| `ACCOUNT_BOT_ABUSE` | account | automation/bot abuse |
| `PAYMENT_FRAUD` | transaction | payment-fraud signals |
| `TRANSACTION_ABUSE` | transaction | transaction-abuse patterns |
| `DELIVERY_FRAUD` | transaction | delivery/escrow fraud |
| `TRANSACTION_CIRCUMVENTION` | transaction | fee/escrow circumvention |
| `REPEATED_VIOLATION` | general | needs a cross-content violation ledger (history) |

## Policy-engine note
The decision engine's **account/transaction → `SUSPEND`** branch (`_base_decision` in
`app/pipeline/policy.py`) is intentionally **kept but dormant**: `Category.ACCOUNT` and
`Category.TRANSACTION` remain defined, but with no reason code mapping to them the branch is
currently unreachable. Re-adding any code above (with a real producer) to `ReasonCode` +
`REASON_CATEGORIES` reactivates it — no policy change required. The irreversible-action
safeguard (SUSPEND requires non-AI backing) still applies.

## Codes that look orphan but are NOT
`MESSAGE_HARASSMENT`, `MESSAGE_THREAT`, `MESSAGE_SPAM`, `MESSAGE_ILLEGAL_TRANSACTION`,
`MESSAGE_PROHIBITED_CONTENT`, and `IMAGE_MISLEADING` are **kept** in the active taxonomy: the
LLM text provider is allowed to emit the `MESSAGE_*` ones, so they have a (model) producer.
