# Production data

Put your real data here as CSV files. Git ignores everything in this folder except this README,
so the data stays on your computer and is never pushed to GitHub.

The files and columns are exactly the same as in `data/test` (see `data/test/README.md`):
`items.csv`, `locations.csv`, `inventory_snapshot.csv`, `in_transit.csv`, `sales_history.csv`,
`forecast.csv`, `safety_stock.csv`, and optionally `repl_plan_order.csv`, `repl_plan_projection.csv`,
`validity_items.csv` and `item_validity.csv`.

To use this folder, set `type: production` under `data_source` in `config/default.yaml`, or run once with:

```
python main.py --set data_source.type=production
```

The three data folders:

| Folder | What it holds | In git? | Setting |
|---|---|---|---|
| `data/synthetic` | Made-up data the tool builds (and rebuilds) itself | No | `type: synthetic` |
| `data/test` | Templates and your test sets with known problems | Yes | `type: csv` |
| `data/production` | Your real data | No (only this README) | `type: production` |
