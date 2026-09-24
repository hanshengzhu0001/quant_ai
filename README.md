# quant_ai

**Next classifier diagnostic:** `notebooks/24_controlled_lr_diagnosis.ipynb`.
It numerically verifies Trainer gradients/updates on CPU, then compares 2e-4 and
2e-5 on the same 25 training examples from one saved initialization on A100.
Both arms use explicit classification CE and non-reentrant checkpointing.
Successful memorization is a fitting check, not evidence of trading performance.

## Research tracks and upstream parity

Classifier follow-up: run `22_cached_head_controls.ipynb` on CPU, then
`23_live_gradient_audit.ipynb` on one A100 to measure head/LoRA gradients,
optimizer membership, actual updates and save/reload logit parity. Notebook 23
uses five training examples and five optimizer steps on a disposable adapter copy.
It does not establish a fix for failed memorization; its saved report identifies
whether the live training and serialization mechanics work before another full run.

`baseline.py` runs the pinned TradingAgents v0.3.1 graph. Our compact-evidence
Gemini workflow is a separate extension; the Qwen decision-only SFT classifier is
another experiment, not upstream TradingAgents training. The upstream five-tier
ratings also differ from our forward-return training labels.

The [source-level gap audit](docs/adr/0022-upstream-gap-audit.md) compares v0.3.1
and current v0.5.0. Opt-in grounded protocol 5 now passes bull arguments to bear,
earlier risk arguments to later speakers, and analyst reports to trader/risk.
Existing protocols and notebooks keep their prior behavior. Historical sentiment,
adaptive memory and portfolio-aware execution remain gaps. No paid runs are needed
for these changes; notebook 22 remains the next CPU classifier diagnostic.

## Colab-only workflow (current)

Use **notebooks/01_colab_gemini.ipynb** as the main entry point. Add
`GOOGLE_API_KEY` to Colab Secrets and grant notebook access. Set the Git URL
in the notebook, or place this project's source under
`MyDrive/quant_ai/source` (omit vendor if copying without Git metadata;
bootstrap will clone the pinned upstream). No local GPU or server is required.

The notebook mounts Drive, installs the package, runs offline tests, checks
Gemini model access, records installed package versions, and runs an analysis.
Results and configuration-specific checkpoints live under `MyDrive/quant_ai`.
The initial profile uses `gemini-3.1-pro-preview` for both model roles; change
the quick model in the notebook if desired. The final analysis cell incurs API
charges. Runtime environment versions are recorded, but are not yet a tested
Colab dependency lock.

Use `notebooks/02_build_evidence.ipynb` for the CPU-only evidence stage. It
collects cutoff-filtered SEC filings, prior-day ALFRED/FRED vintages, and an
explicitly timestamped list of official company/regulatory documents. Raw
responses are cached under `MyDrive/quant_ai/data/raw`; normalized bundles are
written under `MyDrive/quant_ai/artifacts/evidence`. This stage makes no Gemini
calls. The notebook then writes `evidence_compact.json`, containing deterministic
Apple annual metrics, compact macro trends, document excerpts, and citations to
the raw evidence IDs. Decision-only SFT baselines have been run; full cited-reasoning
SFT and GRPO remain pending.

`notebooks/05_walkforward_study.ipynb` builds the free evaluation substrate:
weekly decision dates, next-open/7-session labels, 15-session purge/embargo,
four deterministic baselines, and aggregate classification/calibration/trading
metrics. It discovers successful grounded artifacts in Drive and never reruns
them. Pending dates are recorded but not sent to Gemini automatically.

`notebooks/archive/06_replay_evidence.ipynb` takes at most six dates from one test fold
and builds/audits their evidence without an LLM. The paid workflow now refuses
to run unless deterministic coverage and staleness checks pass. Annual Apple
fundamental fact IDs are period-aware rather than hard-coded to FY2024. Folds
1–3 are complete. Fold 3 is now a frozen failure result, not tuning data for
another paid rerun.

Protocol v3 is an explicitly labeled research extension, not a claim of exact
TradingAgents reproduction. It adds an auditable deterministic trend prior,
three-class probabilities, evidence-age context, and normalized modality
contributions while preserving protocol-v2 artifacts and defaults.
`notebooks/archive/09_protocol_offline_preflight.ipynb` displays those deterministic
inputs for every eligible active-fold replay date and makes no Gemini requests. It
does not display realized labels, preserving the prospective evaluation gate.

`notebooks/archive/10_protocol_v3_single_date.ipynb` preregisters `2024-12-13`, the
first eligible unseen fold-2 date, and runs at most one protocol-v3 prediction.
Its paid cell is capped at 12 requests and $1 estimated cost; v3 artifacts do
not overwrite protocol v2. The prediction was correct, but its incomplete
modality-attribution list is retained as a protocol defect and excluded by the
strengthened formal audit; protocol v4 requires all six modality entries.

`notebooks/archive/11_protocol_v4_single_date.ipynb` preregisters the next fold-2 date,
`2024-12-20`, and holds every other method choice fixed while enforcing the
complete six-modality attribution contract. Its paid cell retains the same
12-request and $1 estimated-cost limits.

`notebooks/archive/12_complete_protocol_v4_fold.ipynb` runs the four remaining dates
under the frozen v4 protocol, with 48-request/$4 whole-batch caps. Its report
adds multiclass Brier/log-loss and separates classification dates from
non-overlapping trading windows; the known-outcome v3 date is explicitly
excluded rather than rerun.

`notebooks/archive/13_protocol_v4_fold3.ipynb` runs all six preregistered dates in the
untouched third fold under the unchanged v4 protocol. It uses 72-request/$6
whole-batch hard limits and produces a fold-local classification/calibration
report plus non-overlapping trading metrics. The completed fold scored 0/6;
the Gemini decision agreed with the free deterministic anchor on all six
dates, so additional paid folds are paused pending an offline incremental-value
audit. The final report cell now emits that anchor comparison without making
Gemini requests.

**Current next step: `notebooks/22_cached_head_controls.ipynb` on CPU or the existing
runtime.** It reuses notebook 21's frozen embeddings, checks a 25-example FP32 head
with measured gradients/parameter changes, and compares fixed weighted/unweighted
linear probes. No new Qwen download or full fine-tuning is required. See
[ADR-0021](docs/adr/0021-cached-head-controls.md) for the interpretation and next gate.

Notebook 20 removed the generative-label scoring asymmetry and predicts
multiple classes, but still failed its validation promotion gate. Notebook 21 first
audits manual versus returned cross-entropy, gradient-accumulation logging and the
exact pooling token; it then evaluates the saved best checkpoint on train and
validation, runs a 25-example memorization check, and compares market-only and frozen
Qwen embedding probes. It does not automatically retrain or open the consumed test
split. The reused validation split is development data, not independent evidence.

`notebooks/14_repair_evidence_and_labels.ipynb` repairs the original AAPL evidence.
Enter GitHub/SEC/FRED credentials, rebuild fold 3 as a data diagnostic, and inspect
FY2025 quarterly facts and event coverage blockers. No Gemini key is needed.
The independent final cell builds five-class forward targets for AAPL/MSFT/NVDA/SPY,
with frozen per-ticker training quantiles, under `artifacts/labels/`. Old protocol
scores and artifacts remain intact. This is a documented prospective adaptation
of Trading-R1, not executable P&L; see [ADR-0013](docs/adr/0013-quarterly-evidence-and-forward-labels.md).

For a local price CSV with `ticker,date,close` columns:

```bash
quant-ai-trading-r1-labels --prices prices.csv --train-end 2024-10-30 --output labels.json
```

`notebooks/15_training_readiness.ipynb` joins the
latest labels with exact-date v3.1 evidence, writes an immutable JSONL/manifest,
and generates a balanced collection queue for the missing 1,000 train, 120
validation and 120 test pairs. It makes no external data or Gemini calls after
the repository setup cell. The queue currently admits AAPL only; other label
tickers remain explicitly unsupported until issuer/ETF evidence profiles exist.
Notebook 17 subsequently materialized enough evidence for all three gates to pass.

The completed research path through protocol v4 was `01 → 02 → 05 → 06 → 09 → 10 → 11 → 12 → 13`. Completed
one-off prediction/evaluation and protocol-v2 notebooks are retained under
`notebooks/archive/` for audit and ablation work; they are not part of the
current execution path. Their cell outputs are intentionally cleared because
the canonical results live in versioned Drive artifacts.

When VS Code is connected to a Colab kernel, `/content/...` paths belong to the
remote VM. Do not click them as local VS Code file links. Inspect persisted
results through Google Drive (`MyDrive/quant_ai/artifacts`) or with Python in a
notebook cell.

The canonical repository is `https://github.com/hanshengzhu0001/quant_ai`.
It is initially private; cloning it in a fresh Colab session requires GitHub
authentication or a copy at `MyDrive/quant_ai/source`. For automatic private
cloning, add a fine-grained read-only GitHub token to Colab Secrets as
`GITHUB_TOKEN` and grant notebook access. The token is sent as a temporary Git
HTTP header and is not stored in the cloned remote URL.

TradingAgents v0.3.1 的可审计复现与无泄漏量化研究框架。完整研究路线见 [PLAN.md](PLAN.md)。
关键架构、研究创新、实现状态与停止条件见 [docs/adr](docs/adr/README.md)。

## 为什么采用 Python package + 薄 notebook

notebook 适合取得 Colab A100、挂载 Drive 和观察训练过程，但不适合承担核心代码：cell 可乱序执行、隐藏状态难以复现、diff 很难审阅。本项目因此采用：

- `src/quant_ai/`：数据、训练、回测和实验逻辑的唯一真源；
- `configs/`：实验参数；
- `scripts/`：可自动运行的入口；
- `notebooks/`：只做 Colab 环境和命令编排；
- `artifacts/`：每次运行的 manifest 和结果，不提交 Git；
- `vendor/TradingAgents`：固定到 v0.3.1 的 submodule。

## 本地安装

```bash
git submodule update --init --recursive
bash scripts/bootstrap.sh
cp .env.example .env
pytest
```

不要把 API key 写入 YAML、notebook 或 Git。编辑本地 `.env`，或者在 Colab 的 Secrets 面板中创建密钥。

## 运行第一个基线

先在 `configs/baseline.yaml` 中选择你实际可用的 provider 和准确模型 ID，然后：

```bash
quant-ai-baseline --ticker AAPL --date 2025-01-10 --config configs/baseline.yaml
```

输出保存在 `artifacts/baseline/<date>_<ticker>_<UTC timestamp>/manifest.json`。即使上游/API 运行失败，也会写出失败状态与错误类型，方便恢复和审计。

这个阶段使用上游默认的 `yfinance` 数据，只用于工程 smoke test，不应被当作严格的历史回测结果。历史研究必须等 point-in-time 数据层完成。

## Colab

打开 `notebooks/01_colab_gemini.ipynb`：

1. 在 Colab Secrets 中设置 provider key，例如 `OPENAI_API_KEY`；
2. 把 `REPO_URL` 改成你推送后的 Git URL；
3. 依次运行 cells；
4. 可选挂载 Drive，将 artifact/checkpoint 同步到持久存储。

Baseline 主要调用远程 LLM，A100 并不会明显加速。A100 应留给后续本地模型 QLoRA/GRPO；因此日常开发和数据测试应在本地 CPU 完成，只有 GPU 工作负载才开启昂贵 runtime。

## 构建历史证据

在 CPU runtime 中运行 `notebooks/02_build_evidence.ipynb`。需要提供带联系
邮箱的 `SEC_USER_AGENT`；若提供 `FRED_API_KEY`，宏观序列会使用决策日前一日
的 ALFRED vintage。缺少 FRED key 时系统会显式记录 rejected source，SEC 和
官方文档仍会继续生成。

命令行等价入口：

```bash
SEC_USER_AGENT='quant-ai you@example.com' \
FRED_API_KEY='...' \
quant-ai-build-evidence \
  --config configs/evidence_aapl_2025-01-10.yaml \
  --storage .
```

## 当前里程碑

- [x] 独立 Git 仓库
- [x] TradingAgents v0.3.1 精确固定
- [x] 统一且严格的 YAML 配置
- [x] 无交互 baseline runner
- [x] provenance、失败 artifact 与密钥脱敏
- [x] Colab baseline notebook
- [x] 使用 Gemini 完成真实 baseline smoke test
- [x] point-in-time evidence bundle 与真实网络 smoke test
- [x] filing/macro/document 的结构化 compact evidence 提取
- [x] TradingAgents 指标口径的 market evidence
- [x] citation-constrained TradingAgents-style workflow
- [x] 在 Colab 运行 grounded Gemini smoke test
- [x] 下一交易日开盘、固定 7 日 horizon 的单次历史评分
- [x] walk-forward 日期、标签、purge/embargo、基线与缓存索引
- [x] period-aware annual SEC facts 与付费前 evidence coverage gate
- [x] AAPL/MSFT/NVDA 六日期 issuer evidence pilot（6/6 eligible）
- [x] 可恢复、共享 SEC/FRED/market cache 的批量 evidence materializer
- [x] decision-only SFT readiness gate（train/validation/test = 1000/120/120）
- [x] decision-only SFT v1 与 balanced sequence-classifier v2 失败基线
- [ ] notebook 21 loss/pooling、memorization 与 learnability audit
- [ ] walk-forward 无泄漏回测
