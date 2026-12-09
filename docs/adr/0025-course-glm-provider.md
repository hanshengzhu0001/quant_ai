# ADR-0025: Penn course GLM inference and bounded research strategy

- Date: 2026-11-04
- Status: Implemented; direct JSON connection verified in course VM; quota/full workflow unverified

The supplied course handoff identifies the Anthropic-compatible endpoint
`https://litellm.parcc.upenn.edu` and authorized alias `parcc/GLM`.
It does not establish unlimited requests, pricing, underlying GLM version,
context length, native structured outputs, or research-use eligibility beyond
the course account's terms. Do not substitute the previously unauthorized
`parcc/GLM-5.2` alias.

The new entry notebook is `00_course_glm.ipynb`; it runs on CPU in Colab or in
the course VM. Reuse the VM credential only if its configured endpoint/model
match; otherwise accept COURSE_API_KEY from the environment or a hidden prompt.
Never copy Claude settings or persist keys in Drive, notebook outputs or manifests.
The application calls `/v1/messages` directly. It does not invoke Claude Code,
grant shell tools to the model, or change the user's Claude configuration.

Transport requests disabled thinking, temperature zero, a 4096-token output cap,
120-second timeout, and zero automatic retries. JSON schema is included in the
prompt, with local Pydantic validation and existing citation/protocol checks.
Native constrained decoding is not assumed. Stop on truncated/invalid responses,
missing metering, authentication failures or rate limits; preserve checkpoints.
Live verification on 2026-11-04 returned `{"answer":4}` with alias `parcc/GLM`,
31 input / 47 output tokens, and `end_turn`. It also returned a thinking block
despite the disabled request. Final text alone is validated; thinking text is
not persisted and reported output usage is not double-counted. Disabled thinking
is a request, not a verified backend guarantee. No underlying model version is inferred.
The corrected client passed a second JSON verification (99 input / 56 output tokens).
An authenticated read of `/key/info` returned HTTP 403; quota metadata therefore
remains unavailable. This is not an inference authorization failure: the messages
endpoint succeeded with the same key. These were connection tests, not trading runs.
The 128-token connection check validates a small JSON response before a user
enables the one-date, 12-request workflow. No outcomes are opened by that notebook.

Course results use a separate provider/model/endpoint/transport/protocol/input-hash
directory. Cache identity includes all of these values. Existing Gemini artifacts
and legacy notebooks retain their semantics. Course batch manifests record dollar
cost as null (unknown), with request counts and returned token usage retained.
Batch report provider filtering prevents mixing Gemini and GLM observations.
An integration resume test also exposed over-redaction of numeric token counters.
Persistence now allows only explicitly named numeric token metrics; credential
fields and string values remain redacted. Previously redacted historical usage
cannot be reconstructed and is not silently replaced with zero.
The optional upstream config remains market-only with the pinned-revision guard;
a successful connection does not certify upstream graph/tool compatibility.

## Research sequence

1. Verify connection and schema, then one explicitly selected development date.
2. Prioritize the identified ECE, benchmark-date, drawdown and portfolio-accounting
   fixes. New provider access does not make current backtest metrics reliable.
3. Freeze evidence, dates, protocol and execution rules. Compare deterministic
   baselines, one GLM agent and the GLM multi-agent workflow on the same inputs.
   Existing Gemini runs are a separately identified reference, not a pooled sample.
4. Expand only within verified quota/rate limits; keep checkpoints and request caps.
   Use any cost advantage for controlled ablations, not test-driven prompt selection.
5. Defer more 7B SFT until inference baselines show useful out-of-time signal.
   Generated explanations are not automatically validated reasoning supervision.

No A100, dataset relabelling, cleanup of old Drive artifacts, or full batch is
required for this provider migration.

References: https://docs.litellm.ai/api-reference and
https://platform.claude.com/docs/en/api/messages/create.
