# ADR 0031: Stop prompt iteration and diagnose fixed-target signal

Accepted for development, 2026-11-07.

The repaired GLM cohort completed operationally but did not outperform uniform probabilities. Preserve existing protocol, predictions and execution reports. Add a CPU-only immutable-output signal audit with training maturity boundaries, fixed price models, training-prior comparison, probability margins and explicit argmax tie reporting. Do not change historical BUY/HOLD/SELL decisions retroactively.

The sole recorded BUY is tied with HOLD; action counts alone conceal this. Exact ties must be disclosed in future diagnostics. A prospective execution tie policy must be frozen before any new cohort, separately from historical scoring.

The task is a seven-session, three-class, long-only adaptation, not identical to Trading-R1's five-class multi-horizon long-short objective. Price-only probe failures do not prove all evidence is unpredictable. Expand temporal/issuer diagnostics and test incremental evidence before renewed SFT. Reused dates and validation remain development data.

Details: [signal audit](../research/2026-11-07-signal-audit.md).
