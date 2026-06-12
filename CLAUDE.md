# OFI Mean-Reversion Trading System

## WHY
Short-horizon OFI-based mean-reversion on Bybit BTCUSDT/ETHUSDT linear perps.
Goal is **process validation**, not income. $2-4k capital is tuition.
Prior failures were caused by unmodeled costs. Fix that first; optimize signal second.

## WHAT
Six-phase build: env → data collection → cost-realistic backtester → signal research → demo → live micro.
Port to CME Micro futures (MES/MNQ) in Phase 6 if live crypto achieves breakeven+.

## HARD RULES (always enforce)
- Never commit secrets (.env, API keys). All keys load from env/.env via pydantic-settings.
- All fill logic must have unit tests. Costs always modeled.
- Log every trial to SQLite. DSR requires honest trial count.
- Phase 3 gate before any live capital: CPCV median Sharpe ≥1.5, DSR >0.95.

## PINNED VERSIONS
| Library | Version |
|---------|---------|
| Python | 3.11 |
| hftbacktest | 2.4.4 |
| nautilus_trader | 1.226.x |
| numba | ≥0.59 |
| polars | ≥0.20 |
| tardis-dev | v3 API |

## REPO MAP
```
data/
  collectors/   # async WebSocket → daily Parquet (exchange/symbol/date/)
  loaders/      # fuse book + trades → hftbacktest npz
research/
  features.py   # top-of-book imbalance, CKS OFI, multi-level integrated OFI (numba/polars)
  validation.py # PurgedKFold, CombinatorialPurgedKFold, deflated_sharpe(), trial logger
backtest/
  engine.py     # hftbacktest wrapper: power_prob_queue_model(3), intp_order_latency, fee model
strategy/       # NautilusTrader Strategy subclasses (live)
execution/      # order management, post-only + taker fallback
risk/           # kill switch, position limits, daily loss limit
monitoring/     # Telegram alerts, daily reconciliation, heartbeat
tests/          # unit + integration tests
configs/        # per-environment YAML configs
scripts/        # download_tardis.py, latency probe, etc.
```

## ESSENTIAL COMMANDS
```bash
make install-dev   # install + pre-commit hooks
make test          # pytest
make lint          # ruff + black check
make collect       # start Bybit WebSocket collector
make backtest      # run latest backtest
```

## KEY COST NUMBERS (verify at build time)
- Bybit non-VIP: 0.055% taker / 0.02% maker
- Round-trip taker ≈ 0.11% notional
- hftbacktest fee model: `trading_value_fee_model(-0.000025, 0.00055)`
- Latency offset for Tardis Bybit data: `latency_offset(-30_000_000)` (ns)

## PHASE CHECKLIST
- [x] Phase 0: Env + repo setup
- [x] Phase 1: Data collection (WebSocket collector + Tardis downloader)
- [x] Phase 2: Cost-realistic backtester (reconciliation harness must pass)
- [ ] Phase 3: Signal research (CPCV + DSR gates must pass)
- [ ] Phase 4: Demo trading (NautilusTrader, BybitEnvironment=DEMO)
- [ ] Phase 5: Live micro-size (ETHUSDT, 1-2x leverage, kill switch armed)
- [ ] Phase 6: CME Micros port (MES/MNQ via Databento + Rithmic)
