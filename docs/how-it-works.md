# How the SCM super agent works, in plain English

This guide explains every piece of logic in the system without code. Each threshold quoted here is the default from `config/default.yaml`, and every one of them can be changed there.

---

## 1. The big picture

Think of the system as a small team of specialists with a manager:

* **The super agent (the manager)** reads your question, decides which specialists need to look at it, asks them at the same time, and writes one combined answer.
* **The Inventory agent** looks at stock on hand and stock on the way.
* **The Safety Stock agent** checks whether the safety buffers are set correctly.
* **The Forecast agent** checks whether the forecast matches what customers actually bought.
* **The Sourcing agent** checks whether items can be ordered at all (validity and sourcing), and finds out-of-stocks caused by short drops. See section 14.

Every specialist follows the same five steps:

1. **Fetch** - pull the numbers it needs from the data server (the MCP server). Agents never query the database directly, so switching from test data to BigQuery doesn't change any agent.
2. **Detect** - apply simple, transparent rules ("on hand is below zero", "stock will run out in 2 days"). The rules, not the AI, decide what counts as a problem, so the numbers are repeatable and auditable.
3. **Consult peers** - if it found certain problems, ask the other specialists about the same items and stores. For example, when the Inventory agent finds a stockout, it asks the Safety Stock agent "was the buffer too small here?" and the Forecast agent "did we under-forecast here?". These conversations happen over the A2A (agent-to-agent) protocol, so the specialists can run as separate services.
4. **Reason** - send the problems, their numbers and the peers' findings to the AI model, which explains the most likely root cause, recommends an action and gives a confidence score. If the AI is switched off or unavailable, each rule supplies a standard explanation instead, so the agent still produces a usable answer.
5. **Report** - return the list of problems, sorted most severe first, with a short summary.

### Levels

Every agent can look at the data at three levels:

| Level | One row is... | Example question |
|---|---|---|
| Item | one product across the whole network | "Which products are at risk overall?" |
| Item × store | one product in one store | "Is item 1012 OK at store 3?" |
| Item × DC | one product in one distribution center | "Is DC 902 holding too much of item 1007?" |

Two conventions matter:

* A DC's **demand** is the total sales of the stores it serves.
* If you name a DC while asking about stores, the agent looks at **the stores served by that DC**.
* When the item file links WMT items to a **repl group**, stores are looked at per repl group and DCs per WMT item. See section 12.

### How a question is read

Item, store and DC ids are plain numbers stored as text (for example item `1003`, store `1`, DC `901`), the same as in BigQuery. The super agent picks them out of your wording:

| You type | It reads |
|---|---|
| "stock level of item 1003 at store 1" | item 1003, store 1 |
| "items 1001, 1002 and 1003 at stores 4 & 5" | items 1001, 1002, 1003; stores 4, 5 |
| "stores served by DC 901" | DC 901 (and looks at its stores) |
| "warehouse #903", "sku 1004", "store no. 2" | DC 903, item 1004, store 2 |
| "out of stock in department 30", "dept 30 and 31 at store 1" | every item in departments 30 (and 31); store 1 |
| "is repl group 500 out of stock at store 1", "WMT item 689796875 at DC 901" | repl group 500, store 1; WMT item 689796875, DC 901 |

A number only counts as an id when it follows a word like item, sku, product, store, shop, DC, warehouse, department or dept. "Top 10 items" doesn't make 10 an item. These patterns are in the `orchestrator` section of `config/default.yaml`, so they can be changed without touching code.

Which specialists answer depends on keywords: "stock level", "on hand", "out of stock" or "shipment" go to the Inventory agent, "safety stock" or "service level" to the Safety Stock agent, and "forecast", "bias" or "demand" to the Forecast agent. "Validity", "sourcing" or "intermittent" go to the Sourcing agent, which also joins questions about "out of stock". When no keyword matches, all of them answer.

Then two checks happen before any analysis:

1. **Does the id exist?** Each agent looks the ids up in the item and location lists. If an id isn't there, the answer says so at the top ("Item 953 is not in the data"). If none of the requested items exist, nothing else is analysed, so you never get a scan of everything by mistake. Ids must match exactly.
2. **Current position.** When a question names specific items or locations (up to 25 item-location rows), each agent also returns the current numbers. The Inventory agent returns on hand, allocated, in transit, overdue, on order, safety stock, average daily demand, days of supply and the projected stockout date. The Safety Stock agent returns safety stock, the recommended level, service level, lead time and coverage. The Forecast agent returns the next 28 days' forecast, recent sales against forecast, the error (WAPE) and the bias. In the web page these numbers appear as a "Current position" table above the findings.

---

## 2. The basic numbers

These are calculated once and shared by all agents.

| Number | How it is calculated |
|---|---|
| On hand | Units physically at the location in the latest inventory snapshot. |
| Allocated | Units already reserved for orders, so they are not available to sell. |
| In transit | Units in shipments that have left the origin but have not been received. |
| Overdue in transit | In-transit units whose expected arrival date is more than **2 days** (the grace period) in the past. |
| Average daily demand | Units sold in the last **28 days** divided by 28. For a DC, this is the sum over its stores. |
| Earlier demand baseline | The average daily sales before those 28 days. Used to spot items that suddenly stopped selling. |
| Days of supply | On hand divided by average daily demand. "We have 12 days of stock at today's selling rate." |
| Days since last sale | Days since the last day with at least one unit sold (stores only). |
| Safety stock | The buffer configured for this item and location. |

---

## 3. Inventory agent rules

| Rule | Flags an item-location when... | Default severity | Typical cause |
|---|---|---|---|
| Negative on hand | On hand is below zero. Physically impossible, so it signals a data or process error. | Critical | Sales posted before the receipt, or an adjustment or shrink posting mistake. |
| Stockout with stock on the way | On hand is zero or less **and** something is in transit. | High | The replenishment was triggered too late, or the shipment is late. |
| Stockout | On hand is zero or less, **nothing** is in transit, and the item normally sells at least **0.5 units a day**. | Critical | No order was generated, the DC was short, or reorder settings are wrong. |
| Overdue shipment | Units are in transit at least **3 days** past their expected arrival date. | Medium | Carrier delay, or the goods arrived but the receipt was never posted. |
| Overstock | More than **120 days** of supply and at least **20 units** on hand. | Medium | Over-ordering, or a forecast that was too high. |
| Phantom inventory | Store has at least **5 units** on hand, used to sell at least **1 unit a day**, but has had **no sales for 7+ days**. | High | The system shows stock that isn't on the shelf (shrink, damage, misplaced). |
| DC heavy, stores starving | DC has at least **45 days** of supply while **half or more** of its stores are below safety stock. | High | Allocation or deployment is holding stock at the DC. |
| Low days of supply | Fewer than **3 days** of supply on an item selling at least 0.5 units a day. This rule is pure configuration, with no code behind it. | Low | Early warning. |
| **Projected stockout** | See the next section. | High, or Critical when urgent | |

To avoid double counting, a stockout is not reported again when the same item-location is already flagged as negative on hand. Low days of supply is not reported when a stockout or projected stockout already covers it.

---

## 4. Projected stockout, step by step

**The question it answers:** "This item is in stock today. If nobody does anything new, will it run out, and when?"

**What counts as supply:** only what is already committed.

* Stock available today = on hand minus allocated (never below zero).
* Shipments already on the way, added on the day they are due to arrive.
* A shipment that is already late is assumed to arrive **2 days** from today.
* Orders that have not been placed yet are **not** counted. That is deliberate: the projection shows what happens unless someone acts.

**What counts as demand:** the forecast for each of the next **14 days** (the horizon). If an item-location has no forecast, the recent average daily demand is used instead.

**The day-by-day walk:** starting from today's available stock, for each day 1 to 14:

1. Add any shipment arriving that day.
2. Subtract that day's forecast demand.
3. If the stock can't cover the day's demand, any demand left over is counted as **units short**. The first day this happens is the **projected stockout day**.
4. Stock never goes below zero. A later shipment brings it back up, and the walk continues.
5. The first day stock falls below safety stock is also recorded.

**Worked example (from the test data).** Item 1003 at store 1 has 4 units available, nothing on the way, a forecast of 2.95, 2.15 and 3.12 units for the next three days, and a 4-day replenishment lead time.

* Day 1: 4 minus 2.95 leaves 1.05.
* Day 2: 2.15 is needed but only 1.05 is left, so 1.1 units are short. The projected stockout is on **day 2**.
* Days 3 to 14: everything is short, so units short reach about 39 over the 14 days (43 units of forecast demand minus the 4 on hand).
* The stockout (day 2) comes before an order placed today could arrive (day 4), so the alert is **critical** and the action is to transfer stock now.

**When it becomes an alert:** an item-location is flagged when all of these are true:

* it is in stock today,
* the projected stockout day falls within **lead time + 2 days** (the review buffer), and
* at least **1 unit** would be short.

Anything later than that can still be fixed by the normal ordering process, so it isn't flagged yet.

**How urgent:**

* **Critical** - the stockout comes **before** a normal order placed today could arrive (stockout day ≤ lead time). Ordering alone won't help. The recommended action is to expedite the open shipment or transfer stock from the DC or a nearby store.
* **High** - the stockout comes just after the lead time. An order placed today lands in time, so the recommended action is to place the order now.

When a projected stockout is found, the Inventory agent also asks the Safety Stock and Forecast agents about those items and stores. That way the explanation can say whether the buffer was too small or demand was under-forecast.

---

## 5. Safety Stock agent rules

**Recommended safety stock** uses the standard formula. It combines:

* **z**, the service level factor (for example, 95% gives a z of about 1.65),
* the variability of daily demand over the last **56 days**,
* the average daily demand, and
* the lead time and how much the lead time varies.

In words: "enough extra stock to cover normal ups and downs in demand and delivery time, at the chosen service level."

| Rule | Flags when... | Default severity |
|---|---|---|
| Below safety stock | On hand plus in transit is below the configured safety stock. | High |
| Safety stock too low | Configured safety stock is more than **30% below** the recommended level. | Medium |
| Safety stock too high | Configured safety stock is more than **50% above** recommended **and** at least **5 units** above it. | Low |

Safety stock rules only run at store and DC level. A network-wide sum of safety stocks isn't a meaningful number.

**Safety stock that changes by day.** Many planning systems set safety stock for every day ahead, for example one value per day for the next 52 weeks from the planning day. Add a `date` column to the safety stock data to use it, with one row per item, location and day.

* Every check about **today** uses today's row. That covers below safety stock, too low or too high against the recommended level, and the numbers in the current position. If today has no row, the latest earlier row within 31 days is used. If the plan only starts later, its first day is used.
* The **14-day projection** compares the projected stock on each day with that day's safety stock. A planned increase, for example ahead of a promotion, is caught on the day it starts. The projection also reports the highest safety stock in the 14 days.
* Days with no row keep the previous day's value.
* Without a `date` column, the single value applies to every day.

For BigQuery, set `data_source.bigquery.optional_columns: {safety_stock: [date]}`. Only the days needed are then read: 31 days back for today's value, and 14 days ahead for the projection.

---

## 6. Forecast agent rules

All three rules use the last **28 days** of actual sales against the forecast for the same days.

| Rule | Flags when... | Default severity |
|---|---|---|
| Forecast bias | Total forecast differs from total actual sales by more than **35%** in one direction, on items that sold at least **40 units**. Positive bias means over-forecast, negative means under-forecast. | Medium |
| Forecast error | The day-level absolute error adds up to more than **100%** of actual sales (WAPE > 1.0), on items that sold at least 40 units. | Medium |
| Demand spike | Average daily sales over the last **7 days** are at least **2 times** the average of the 28 days before, with at least **10 units** sold. | High |

---

## 7. What the AI does, and doesn't do

**The AI does:**

* Explain the most likely root cause of each flagged problem, using only the numbers it's given.
* Recommend a concrete action.
* State a confidence.
* Write summaries.
* For the super agent: decide which specialists to ask, then write the combined answer.

**The AI doesn't:**

* Decide what counts as a problem. The rules do that.
* Calculate any number.

**Batching and fallback:**

* Problems are sent to the AI in batches of **25**, most severe first, up to **50** per run, to keep cost predictable.
* If the AI call fails, the agent keeps the rule's standard explanation and notes the error.
* Each explanation is tagged with who wrote it (`llm:<model>` or `rule`), so readers always know.

The model, provider, endpoint and batch sizes are all in the `llm` section of the config.

**Using an open-weight model on your own machine.** The AI's job here is narrow: the rules have already found the problems, and the model only has to explain each one and fill in a fixed form (cause, explanation, action, confidence). A good mid-size open model can do this, and it can run on your own computer so no data leaves it. `config/local-llm.yaml` is set up for this, with smaller batches (10 problems per call) because smaller models do better with less at once. Expect the explanations to be plainer than a large hosted model's, and compare a sample before relying on them. The rules, numbers and severities don't change, because the AI never decides those.

---

## 8. Leadership view

`scm-agents leadership-report` runs:

* the Inventory agent at store and DC level,
* the Safety Stock agent at store level, and
* the Forecast agent at store level.

It then rolls the results up as follows.

| Tile / table | Definition |
|---|---|
| Store in-stock rate | Share of item-store combinations with available stock (on hand minus allocated) above zero. |
| Out of stock now | Item-store combinations with no available stock that normally sell. "Have stock on the way" counts those flagged *stockout with stock on the way*. |
| Projected stockouts | Count of *projected stockout* alerts (section 4). "Need action today" counts the critical ones. |
| Projected units short | Total units short over the horizon across all projected stockouts. |
| Units in overdue shipments | Units in shipments flagged as overdue. |
| Excess units above 60 days | For overstocked positions: units above 60 days of supply. |
| "If nobody acts" chart | For item-stores in stock today, how many would run out on each of the next 14 days, counting only committed supply. Unlike the alert count, it isn't limited to the lead-time window, so it shows the size of the upcoming problem. |
| DC scorecard | The same measures grouped by the DC that serves each store. Status: on target at 97% in-stock or better, watch from 93% to 97%, below target under 93%. |
| Top actions | The most severe problems, ranked by severity and then projected units short, with at most 3 of the same kind so the list stays varied. |
| Executive summary | Written by the AI from the snapshot when it is enabled. Otherwise it is a fixed template that fills in the same numbers. |

**Click to see the items.** Every blue number on the dashboard is a link. Clicking a tile, or a number in the DC scorecard, opens the list of item-locations behind it: item, store or DC, its name, its DC and the figures that explain it. A scorecard number shows only that DC's rows. "Download CSV" saves the list. Clicking an item id opens the Chat tab and asks for that item's stock level at that location. Each list keeps up to 1,000 rows.

The system finds out-of-stocks and projected stockouts but does not put a money value on them. No price or cost data is read, and the item master does not need a cost column. Every figure on the dashboard is a count of item-locations or a number of units.

---

## 9. Test data

The synthetic data generator builds:

* 40 items (ids 1001 to 1040), 4 DCs (901 to 904, one each in North, South, East and West) and 24 stores (1 to 24, six per DC), each with a city name and map position,
* 120 days of sales with weekly seasonality,
* forecasts, safety stock settings, today's inventory and shipments on the way.

The id numbering is set in `data_source.synthetic` (`item_id_start`, `store_id_start`, `dc_id_start`). If you change any generator setting, the test data is rebuilt automatically the next time the tool starts.

So that every rule has something to find, it also injects problems into the data: negative stock, stockouts, late shipments, overstock, phantom inventory, starving stores next to a full DC, wrong safety stock, forecast bias, demand spikes projected stockouts and replenishment plan problems (section 13). How often is set in `anomaly_rates`, and 0 turns a kind off. Only the business tables are saved. The list of what was injected is kept in memory for the automated tests and is not written to the data folder, so the agents work only from the data, exactly as they will with BigQuery.

**Using your own test data.** If you prepare a test set where you already know the problems and when they happen, save it as the seven CSV files (`items`, `locations`, `sales_history`, `forecast`, `inventory_snapshot`, `in_transit`, `safety_stock`) with the same columns, in one folder, and start with:

```
python main.py --set data_source.type=csv --set data_source.csv.path=data/my_test
```

The tool reads that folder as it is and never changes or regenerates it. Then compare what the agents report with the problems you planned.

**Using your real data.** Save the same seven CSV files in `data/production` and start with `python main.py --set data_source.type=production` (or set `type: production` in `config/default.yaml`). Git ignores the files in that folder, so real data is never pushed to GitHub. The web page shows "Data source: production" so you can tell which data you are looking at.

Things to check in your own files:

* **Dates.** `YYYY-MM-DD` is safest. If Excel saved them as day/month/year (for example `17/12/26`), that works too. The tool looks at the whole column once and reads every row the same way: day first, unless a value such as `12/17/26` can only be month first. If a column mixes both orders, or a cell is not a date, the tool stops and names the file, column and value.
* **Dates in the right window.** The latest `snapshot_date` is "today". Sales are read for the 28 days before it (`metrics.demand_lookback_days`) and forecasts for the days after it. Sales from an older period are ignored, so the item looks like it has no demand.
* **Column names** must match exactly, including case. A wrong or missing column stops the tool with a message listing the columns it expected and the ones it found.
* **Shipment source.** `in_transit.csv` doesn't need an `origin_id` column. The source is read from the location file: a store's shipments come from its parent DC, and a DC's come from a vendor.
* **Department.** `items.csv` can have an optional `department` column (a number, kept as text like the ids, so `012` and `12` are different). Asking about "department 30" analyses every item in that department. A department with no items is reported as not in the data. With BigQuery, list it under `optional_columns` as `items: [department, chamber]`.
* **Chamber.** `items.csv` can have an optional `chamber` column (for example Ambient, Chilled, Frozen). When it is there, the chamber is shown with each item in the "Current position" table. With BigQuery, list it under `data_source.bigquery.optional_columns` as `items: [chamber]`.
* **Repl group and vendor.** `items.csv` can have optional `repl_group_id` and `vendor_id` columns. See section 12. With BigQuery, list them under `optional_columns` as `items: [repl_group_id, vendor_id]`.
* **Gaps are fine.** An item with no sales, no forecast, no shipments or no safety stock row is still shown, with zeros or blanks where data is missing.

---

## 10. Stock map

The **Stock map** tab in the web page shows every DC on a map of the USA.

* **Geography buttons** (All, East, North, South, West, ...) come from the `region` column of the location file. Picking one zooms to that region.
* **Colours.** For every item at a location the tool runs the same day-by-day projection as the Inventory agent (stock on hand + shipments on the way - forecast demand):
  * **Red**: some item is out of stock now (nothing available and it sells there), or will run out before a new order could arrive (within its lead time).
  * **Amber**: some item will run out within its lead time + 2 days (the `review_buffer_days` of the projected stockout rule).
  * **Green**: nothing is running out.
* **Drill in.** Click a DC to zoom in on it and its stores. Each store gets the same colours, and the panel on the right lists the stores and the items running out at the DC. Click a store to see its items. "All DCs" goes back.
* **Where things go.** The map uses `latitude` and `longitude` from the location file. If they are missing, the location is put near the middle of its region and drawn with a dashed outline.
* The map data is refreshed every 5 minutes (`web.dashboard_cache_seconds`), or when you press Refresh.

The USA outline is bundled with the tool (US Census Bureau boundaries, via the us-atlas project), so the map works without internet access.

## 11. Starting it all with one command

`python main.py` starts a small "supervisor" program. It does this:

1. Builds the test data once (when using synthetic data).
2. Starts the data server (MCP) and waits until it answers.
3. Starts the Inventory, Safety Stock, Forecast and Sourcing agents, each in its own process, and waits until each one answers.
4. Starts the super agent, which sends questions to the right agents.
5. Starts the web page (http://127.0.0.1:8080) and opens it in your browser.
6. Every 5 seconds it checks that each service still answers.

If a service crashes, it is started again after 1 second. If it crashes again, the wait doubles (2, 4, 8 seconds, up to 60). A service that is running but stops answering 3 checks in a row is also restarted. If one service needs more than 10 restarts in 5 minutes, something is badly wrong, so it is left stopped and shown as FAILED instead of restarting forever.

The agents fetch data from the data server with a fresh connection for every request, so restarting the data server doesn't break the agents.

With `-i` you get a prompt where you can type questions for the super agent. `status` shows every service, `logs NAME` shows the end of a service's log, and `quit` (or Ctrl+C) stops everything. All of these numbers are in the `supervisor` section of `config/default.yaml`.

### The web page

The web page has two tabs.

* **Chat.** Type a question the way you would ask a planner, for example "Why are stores served by DC 901 out of stock?". The super agent decides which agents to ask (see the routing rules above), and the answer shows which agents answered, how many problems they found at each severity, a short summary, and a table of every finding. Click a row to see the likely cause, the suggested action and the numbers behind it. You can filter the table and download it as a spreadsheet (CSV). The "AI explanations" switch decides whether the AI model writes the explanations or the fixed rule text is used.
* **Leadership dashboard.** The same view described in section 8, built from live data. It is kept for 5 minutes, and Refresh rebuilds it straight away.

There is no login, because the page only listens on your own computer (127.0.0.1). If it is ever put on a shared server, it needs a login in front of it first.

---

## 12. Repl group and WMT item (item cross-reference)

Many products are bought from more than one vendor. Bananas, for example, come as premium, organic and regular bananas. Each has its own **WMT item number**, but all three belong to one **repl group number**. The tool follows the same rules the business does:

| What | Kept at | Why |
|---|---|---|
| Store sales | WMT item | The till records the WMT item that was sold |
| Forecast | repl group | Sales of all WMT items in the group are added up and forecast together |
| Store stock, store safety stock | repl group | The store shelf holds "bananas", whichever vendor they came from |
| Store out of stock | repl group | A store is out of bananas only when the whole group is at zero, not when one vendor's bananas run out |
| DC stock, DC safety stock | WMT item | The DC plans and ships each vendor's item separately |
| Shipments (DC to store, vendor to DC) | WMT item | Orders are placed and limited per WMT item |

**How to give it the link.** Add a `repl_group_id` column to `items.csv`: one row per WMT item, with the repl group it belongs to. An optional `vendor_id` column says who supplies each WMT item. Items with a blank repl group are treated on their own, as before.

**What the files can hold.** In the store rows of `inventory_snapshot.csv`, `forecast.csv` and `safety_stock.csv` the `item_id` column can hold either the repl group number or the WMT item numbers. WMT item numbers are added up to their repl group, so use one or the other for a group, not both, or the stock is counted twice. Sales and shipments use WMT item numbers. DC rows use WMT item numbers.

**What each level shows.**

* **Item × store:** one row per repl group per store. Stock is the group's stock, demand is the sales of all its WMT items added together, and shipments on the way are all its WMT items' shipments added together. Out of stock and projected stockout are judged on these group numbers.
* **Item × DC:** one row per WMT item per DC. Demand is the sales of that WMT item at the stores the DC serves. The store columns (stores below safety stock, store stock) show the item's whole repl group, because that is what the stores hold.
* **Item (network):** one row per repl group, with stores and DCs added together.

**When will a DC run out of each WMT item?** The forecast is made per repl group, but the DC holds each WMT item separately, so it needs a daily demand per WMT item. The tool works it out from actual store sales:

1. Add up the repl group's forecast over the stores this DC serves. That is the group's demand on the DC, day by day.
2. Look at what those stores actually sold over the last 28 days, per WMT item (`metrics.dc_split_lookback_days`).
3. Each WMT item's sales % = its units sold divided by the units sold of the whole group at those stores.
4. Each WMT item's daily demand on the DC = the group's daily demand × that item's sales %.
5. Walk day by day as in section 4: start from the DC's stock of that WMT item, add its shipments on the day they arrive, take away its daily demand. The first day stock can't cover demand is the run-out day.

*Worked example.* DC 901 serves stores whose banana repl group forecast adds up to 800 a week. Over the last 28 days those stores actually sold 2,800 regular, 800 organic and 400 premium bananas, so 4,000 in all:

| WMT item | Sold (28 days) | Sales % | Demand on DC 901 | DC stock | First day short |
|---|---|---|---|---|---|
| Regular | 2,800 | 70% | 560 a week (80 a day) | 1,200 | day 16 (stock lasts exactly 15 days) |
| Organic | 800 | 20% | 160 a week (about 23 a day) | 300 | day 14 |
| Premium | 400 | 10% | 80 a week (about 11 a day) | 200 | day 18 |

If a shipment of premium bananas lands before then, the run-out day moves out by as many days as the shipment covers. The result shows the sales % used (`demand_share`) and where it came from (`demand_share_basis`).

Special cases:

* A WMT item that sold nothing at this DC's stores gets 0%, so no demand. That fits a new or delisted vendor item.
* If the whole group sold nothing at this DC's stores (for example a new DC), the % comes from the group's sales across all stores (basis `network`).
* If the group sold nothing anywhere, the demand is split equally (basis `equal`). Setting `metrics.dc_forecast_split: equal` always splits equally.
* If the group has no forecast, each WMT item's own recent sales rate is used, the same fallback as section 4.

The DC's "days of supply" and the stockout checks that don't look ahead also use the WMT item's own actual sales at the stores the DC serves.

**Forecast accuracy** is measured per repl group at every level, because that is where forecasting happens.

**Asking about them.** You can name either number: "repl group 500 at store 1" or "WMT item 689796875 at DC 901". At a store, a WMT item is answered with its repl group's numbers. At a DC, a repl group is answered with one row for each of its WMT items. The "Current position" table shows the repl group, and at the DC the vendor, beside each row. Findings say "repl group 500 at store 1" or "WMT item 689796875 at DC 901" so it is clear which one is meant.

**Switching it off.** Set `metrics.store_item_grain: item` to ignore the repl group column and treat every item on its own.


---

## 13. Replenishment plan orders and plan projection

The projection in section 4 counts only committed supply, so it answers "will we run out unless someone acts?". Two optional tables add the replenishment plan, so the alert can also say whether the plan already acts in time.

| Table (file) | One row is... | Columns |
|---|---|---|
| `repl_plan_order` | one planned order into a store or DC | plan_order_id, item_id, location_id (receiving), order_date (day the plan places it), arrival_date (day it should land), qty; optional source_id, status |
| `repl_plan_projection` | the plan's projected end-of-day stock for one item, location and day | date, item_id, location_id, projected_on_hand; optional planned_receipts, planned_demand |

Both are optional. Leave a file out (or, with BigQuery, leave the table out of `data_source.bigquery.tables`) and the checks that need it are skipped; everything else works as before. Rows with status `cancelled` are ignored. Store rows may use the WMT item or the repl group number in `item_id`, the same as the other store tables (section 12); DC rows are per WMT item.

**Second walk, with plan orders.** The day-by-day walk from section 4 runs again, now also adding each planned order on its arrival date. A planned order whose arrival date has already passed is treated like a late shipment and assumed to land in 2 days. This gives:

* `with_plan_stockout_day` / `with_plan_stockout_date`: the first day stock still can't cover demand, planned orders included.
* `plan_covers_stockout`: committed supply runs out, but with the plan orders it doesn't.
* The first planned order in the horizon: id, order date, arrival day, quantity.

**The plan's own projection.** From `repl_plan_projection`: the first day the plan shows zero stock (`plan_projection_stockout_day`), its lowest stock over the horizon, and what it shows on the day our walk (with plan orders) runs out (`plan_projection_at_our_stockout`).

**How the alerts change.**

| Rule | Fires when... | Severity | Action |
|---|---|---|---|
| Projected stockout, plan covers it | The projected stockout from section 4, but the plan's orders land in time | Medium (`plan_covered_severity`) | Make sure the named planned order is released on its order date. Set `report_when_plan_covers: false` to hide these. |
| Projected stockout, plan doesn't cover it | Even with plan orders it runs out | High, or Critical before lead time, as in section 4 | The message names the planned order that is too late or too small; pull it in or increase it, or transfer stock. |
| Plan projected stockout (`plan_projected_stockout`) | In stock today, and the plan's own projection reaches zero within lead time + 2 days | High | The plan itself expects an empty shelf (missing, late or capped orders). Pull in or increase the order, or transfer stock. |
| Plan projection mismatch (`plan_projection_mismatch`) | Our walk (with plan orders) runs out on a day the plan still shows at least 5 units and at least 1 day of demand | Medium | The plan was built on different inputs (stale on hand, lower forecast, shipments it expects that aren't moving). Re-run the plan with today's stock. |

*Worked example.* Item 1001 at store 1 has 4 units, sells 3 a day and has a 4-day lead time, so committed supply runs out on day 2 (critical without a plan). The plan has order PO-1 for 40 units arriving day 1, so the second walk never runs out: the alert drops to medium and says "make sure PO-1 is released". If PO-1 arrived on day 8 instead, the second walk still runs out on day 2, the alert stays critical and says the plan doesn't cover it. If the plan's projection showed 24 units on day 2, the mismatch rule also fires: the plan thinks there are about 30 units on hand when there are 4.

**Synthetic data.** The generator builds a simple plan for every item-location (an order lands whenever the next day would end below safety stock, refilling to safety stock + 7 days of demand) and its daily projection. It also injects two plan problems: `plan_gap` (the plan has no order until after lead time + 2 days) and `plan_projection_mismatch` (the plan was built on 10 days of stock while the real on hand covers 1.5 days). Their rates are in `anomaly_rates`.

---

## 14. Validity and sourcing drops

**The problem.** Some items lose their validity and get it back 2 to 3 days later. While the item is not valid, no order can be placed. The orders missed on those days would have arrived one lead time later, so the shelf runs empty after the status already looks fine again. Sourcing can switch off and on in the same way.

### The files

| Table (file) | One row is... | Columns |
|---|---|---|
| `validity_items` (the start file) | one item to watch; the list rarely changes | item_id |
| `item_validity` | the status of one item on one day | date, item_id, is_valid; optional location_id, sourcing_active, source_id |

Both are optional. Without `item_validity`, the Sourcing agent says that validity was not checked and everything else works as before. Without the start file, every item is watched. An item that is not on the list is still answered when you ask for it by number.

* **An item can be ordered** on a day when it is valid **and** its sourcing is active. If there is no `sourcing_active` column, validity alone decides.
* **Location.** A location's own status comes first. If it has none, the status without a location is used. If there is none of those either, a store uses the status at its DC. In that last case the store is only at risk when the DC's own stock can't cover it, because the DC can still ship what it has.
* **Several sources.** With one row per vendor and day, one vendor that works is enough.
* **Days without a row** keep the last known status, so a file that only lists changes works too. For such a file, set `metrics.validity_carry_days` (for example 365) so that a last change older than 15 days is still found. If your daily file simply leaves out items that are not valid, set `metrics.validity_missing_day: lost`.
* **Repl groups** (section 12). A store row can be ordered while at least one WMT item of the group can. A DC row is per WMT item and names the group's other items that can still be ordered.

### The status

A **drop** is a run of days on which the item can't be ordered. Only the last **15 days** are read. That covers the longest lead time (10 days from the vendor, 2 to 3 from DC to store) plus a 3-day drop, which is as far back as a drop can still explain an empty shelf today. If a lead time is longer than about 11 days, raise `metrics.validity_lookback_days`. Drops more than two weeks apart are not seen together, so they do not count as intermittent.

| Status | Meaning |
|---|---|
| Active | Can be ordered today, no recent drop |
| Lost | Can't be ordered today |
| Regained | Can be ordered today and came back within the last 14 days |
| Intermittent (in addition) | 2 or more drops in the 15 days |

Validity and sourcing each get their own status, and `supply_status` combines them.

### When can new stock arrive?

* A drop of up to **3 days** is expected to come back after the item's usual drop length (the middle value of its earlier drops, or 3 days if it has none).
* A longer drop is not assumed to come back.
* **Recovery day** = the day it can be ordered again + the lead time. Stock has to last until then.

### The rules

| Rule | Flags when... | Severity |
|---|---|---|
| Stockout after validity drop | Out of stock now, sells at least 0.5 a day, and the item is lost now or came back no longer ago than its lead time + 2 days | Critical |
| Validity drop stockout risk | In stock now, but it runs out on or before the recovery day | Critical within the lead time, otherwise High. One step lower at a DC when another item of the repl group can be ordered |
| Intermittent sourcing | 2 or more drops in 15 days | Medium |
| Sourcing lost | Can't be ordered today, and neither stockout rule applies | Low for a short drop, Medium for a longer one |

The first rule also says whether the drop **caused** the out-of-stock. If the drop started at least one lead time ago, the missing deliveries explain it. If it is more recent, the shelf was probably running empty for another reason and the drop only delays the refill.

**Planned orders** (section 13) that should be placed while the item is lost are not counted, in this agent and in the Inventory agent, so a plan that can't be carried out no longer makes an alert look covered. Orders with status `released` still count. `metrics.validity_blocks_plan_orders: false` turns this off.

**Did earlier drops really cause out-of-stocks?** If `inventory_snapshot` keeps past days, the intermittent alert says how many of the drops were followed by an empty shelf.

*Worked example.* Item 2 at store 1 has 13 units, sells 3 a day and has a 4-day lead time. It lost validity yesterday, so today is day 2 of the drop. A usual drop lasts 3 days, so it can be ordered again on day 2 from now and new stock lands on day 6. The 13 units run out on day 5, so it is flagged. With 100 units it would only be listed as lost, with low severity.

All the day counts are in the `metrics` section of `config/default.yaml` (names starting with `validity_`). With BigQuery, add both tables under `data_source.bigquery.tables` and list the optional columns, for example `optional_columns: {item_validity: [location_id, sourcing_active]}`.
