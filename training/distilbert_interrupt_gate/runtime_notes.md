# Runtime Integration Notes

The DistilBERT gate should sit between transcript commit and Cerebras.

## Serving Order

1. Fast rules:
   - `stop`
   - `wake`
   - explicit direct address
2. If the fast rules do not fire, build a short transcript window.
3. Run the DistilBERT interrupt gate.
4. If the gate predicts `interrupt` with threshold confidence, call Cerebras.
5. After any semantic interruption, enforce a `1500ms` cooldown.

## Cooldown

Serving should not repeatedly interrupt every transcript chunk. Suggested state:

- `last_interrupt_at_ms`
- `last_interrupt_reason`
- `cooldown_until_ms`

Do not call the gate again for semantic interruption while `now < cooldown_until_ms`.

## Scope Boundaries

The gate decides:

- `interrupt`
- `noop`
- optional reason category

The gate does not decide:

- stop/wake behavior
- persona voice
- exact spoken wording
- audio cancel semantics

## Recommended Thresholds

- semantic gate check only on newly committed transcript chunks
- semantic cooldown after trigger: `1500ms`
- keep VAD and direct-address handling independent from the gate
