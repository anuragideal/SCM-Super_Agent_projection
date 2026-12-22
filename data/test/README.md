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

You need the first 7 files below; the replenishment plan and validity files are optional. Save them as **CSV** (Excel: File > Save As > CSV UTF-8). Excel `.xlsx` files are not read.
Each file here holds an example row or two so you can see the format. Replace the files with your own data.

| File | Columns (exact names) |
|---|---|
| `items.csv` | item_id, item_name, category, vendor_lead_time_days, **department** (optional, number), **chamber** (optional, e.g. Ambient, Chilled, Frozen), **repl_group_id** (optional), **vendor_id** (optional) |
| `locations.csv` | location_id, location_type (`store` or `dc`), parent_dc_id (blank for DCs), region, **location_name**, **latitude**, **longitude** (last three optional) |
| `inventory_snapshot.csv` | snapshot_date, item_id, location_id, on_hand, allocated, on_order |
| `in_transit.csv` | shipment_id, item_id, destination_id, qty, ship_date, expected_arrival_date, status (`in_transit` or `delivered`); **origin_id** optional (see below) |
| `sales_history.csv` | date, item_id, location_id, units |
| `forecast.csv` | date, item_id, location_id, forecast_units |
| `safety_stock.csv` | item_id, location_id, **date** (optional), service_level (0-1), safety_stock_units, lead_time_days, lead_time_std_days |
| `repl_plan_order.csv` (optional file) | plan_order_id, item_id, location_id, order_date, arrival_date, qty; **source_id**, **status** (optional) |
| `repl_plan_projection.csv` (optional file) | date, item_id, location_id, projected_on_hand; **planned_receipts**, **planned_demand** (optional) |
| `validity_items.csv` (optional file) | item_id |
| `item_validity.csv` (optional file) | date, item_id, is_valid; **location_id**, **sourcing_active**, **source_id** (optional) |

## Item validity and sourcing (optional files)

- `validity_items.csv` is the start file: the items to watch, one per row. It rarely changes. Without it,
  every item is watched.
- `item_validity.csv` is the daily status: one row per item, location and day. `is_valid` and
  `sourcing_active` take Y/N, 1/0, true/false, valid/invalid or active/inactive. Only the last 15 days
  are read (`metrics.validity_lookback_days`).
- `location_id` is the DC or store. Leave it blank (or leave the column out) when the status is the same everywhere.
- A row for every day works, and so does a row only on the days the status changes
  (then set `metrics.validity_carry_days`, for example to 365, so an older last change is found). If your daily file leaves
  an item out when it is not valid, set `metrics.validity_missing_day: lost`.
- See section 14 of `docs/how-it-works.md`.

## Replenishment plan (optional files)

- `repl_plan_order.csv`: one row per planned order into a store or DC. `order_date` is the day the plan
  places it, `arrival_date` the day it should land. Rows with `status` = `cancelled` are ignored.
- `repl_plan_projection.csv`: the plan's own projected end-of-day stock per item, location and day.
- With them, a projected stockout says whether the plan already covers it (then it drops to medium and
  names the planned order to release), and two more checks run: the plan itself projecting zero stock,
  and the plan showing stock on a day we run out. Leave the files out and those checks are skipped.
- See section 13 of `docs/how-it-works.md`.

## Map columns (optional in `locations.csv`)

- `location_name` is shown on the map and in the tables, e.g. "Chicago DC".
- `latitude` and `longitude` place the DC or store on the USA map, in decimal degrees (Chicago is
  41.88, -87.63; longitude is negative in the US).
- Without coordinates, a location is still shown, near the middle of its region, with a dashed outline.
  This works when `region` is North, South, East, West, Central, Northeast, Southeast, Southwest,
  Northwest or Midwest. Other region names still get a filter button, but those locations are only
  listed beside the map, not drawn on it.

## Shipment source (optional `origin_id` in `in_transit.csv`)

You don't need a source column. The tool takes it from `locations.csv`: a shipment to a store comes from
that store's `parent_dc_id`, and a shipment to a DC comes from a vendor (left blank). If you do add
`origin_id`, any value you fill in is used as it is, and blank cells are filled from the location file.

## Department (optional column in `items.csv`)

`department` is the department number of the item. Ask "out of stock in department 30" or
"stock for dept 30 at store 1" and the tool looks at every item in that department. It is read as text
like the ids, so `012` and `12` are different departments. The department is also shown in the
"Current position" table.

## Repl group and vendor (optional columns in `items.csv`)

When several WMT items share one repl group (for example premium, organic and regular bananas from
different vendors), give each WMT item its `repl_group_id`, and optionally its `vendor_id`.

- Sales: per WMT item. Shipments: per WMT item. DC rows (stock, safety stock): per WMT item.
- Store rows of `inventory_snapshot.csv`, `forecast.csv` and `safety_stock.csv`: put the repl group
  number in `item_id`. WMT item numbers also work and are added up to their group, but don't give both
  for the same group or it is counted twice.
- A store is out of stock when the whole repl group is at zero. DCs are checked per WMT item.
- Leave `repl_group_id` blank for items that are not in a group.

See section 12 of `docs/how-it-works.md` for the full rules.

## Chamber (optional column in `items.csv`)

`chamber` is the storage chamber the item is kept in, such as Ambient, Chilled or Frozen. Any text works.
When it is there, the chamber appears as the first column of the "Current position" table when you ask
about specific items. Leave the column out and everything works as before.

## Safety stock by day (optional `date` column)

If your plan sets safety stock per day (for example every day for the next 52 weeks from the planning day), add a `date` column and give one row per item, location and day:

- **Today's checks** (below safety stock, too low / too high vs recommended, the current position) use the row dated on the as-of date. If there's no row for that day, the latest earlier row within 31 days is used (`metrics.safety_stock_lookback_days`). If the plan starts after the as-of date, its first day is used.
- **The 14-day projection** uses each day's own value, so a planned step-up (for example before a promotion) shows up as the day stock falls below safety stock.
- Missing days carry the previous day's value forward.
- Without a `date` column, one row per item and location applies to every day, as before.

## Rules

- Dates are best as `YYYY-MM-DD`. Day/month/year as Excel saves it (`17/12/26`, `17/12/2026`,
  `17-12-2026`, `17.12.2026`) also works. Each column is read in one order: day first, unless a value
  like `12/17/26` shows it is month first. A column that mixes both orders, or a value that is not a
  date, stops the app with an error naming the file, column and value. Two-digit years mean 20xx.
- The latest `snapshot_date` is the "as of" date. Sales are read for the 28 days (56 for safety stock)
  before it and forecasts after it, so keep those dates in that window or demand shows as zero.
- IDs are read as text, so `953` and `0953` are different IDs.
- `location_id` covers both stores and DCs. Item/store and item/DC rows go in the same files.
- Extra columns are ignored. A missing column stops the app with an error that names it.
- A missing file stops the app with an error that names it.
