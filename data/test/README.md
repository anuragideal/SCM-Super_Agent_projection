# Your own test data

Put your test data in this folder. The app reads it when `config/default.yaml` has:

```yaml
data_source:
  type: csv          # was: synthetic
  csv:
    path: data/test  # this folder, relative to where you run python main.py
```

Run `python main.py` from the repo root so the relative path resolves.

## Files

You need all 7 files, saved as **CSV** (Excel: File > Save As > CSV UTF-8). Excel `.xlsx` files are not read.
Each file here holds one example row so you can see the format. Replace the files with your own data.

| File | Columns (exact names) |
|---|---|
| `items.csv` | item_id, item_name, category, vendor_lead_time_days |
| `locations.csv` | location_id, location_type (`store` or `dc`), parent_dc_id (blank for DCs), region |
| `inventory_snapshot.csv` | snapshot_date, item_id, location_id, on_hand, allocated, on_order |
| `in_transit.csv` | shipment_id, item_id, origin_id, destination_id, qty, ship_date, expected_arrival_date, status (`in_transit` or `delivered`) |
| `sales_history.csv` | date, item_id, location_id, units |
| `forecast.csv` | date, item_id, location_id, forecast_units |
| `safety_stock.csv` | item_id, location_id, service_level (0-1), safety_stock_units, lead_time_days, lead_time_std_days |

## Rules

- Dates are `YYYY-MM-DD`. The latest `snapshot_date` is the "as of" date.
- IDs are read as text, so `953` and `0953` are different IDs.
- `location_id` covers both stores and DCs. Item/store and item/DC rows go in the same files.
- Extra columns are ignored. A missing column stops the app with an error that names it.
- A missing file stops the app with an error that names it.
