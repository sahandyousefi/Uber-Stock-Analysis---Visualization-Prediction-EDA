# Data

Daily OHLCV bars used by the project. Both files share the same 1,169 trading days, from 10 May 2019 (UBER's first day of trading) to 29 December 2023.

| File | Columns | Notes |
|:--|:--|:--|
| `raw/UBER.csv` | Date, Open, High, Low, Close, Adj Close, Volume | No dividends or splits in the window, so Adj Close equals Close |
| `raw/QQQ.csv` | Date, Open, High, Low, Close, Dividends, Volume | Unadjusted prices with cash dividends on ex-dates; total returns are computed in code |

Prices are in US dollars and volume is in shares. To refresh or extend the sample:

```bash
uber-forecast download --start 2019-05-10 --end 2024-06-28
```

Then update `data.end` in `configs/default.yaml`.
