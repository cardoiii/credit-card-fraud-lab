# SQL Layer — Credit-Card Transaction Architecture (3NF)

This directory holds the **operational, normalized (3NF) SQL Server schema** that stands
behind the flat-file ML pipeline in this repo. The ML side consumes one anonymized CSV
(`data/raw/creditcard.csv` → engineered features → cross-validated models in
`src/credit_card_fraud_lab/`); this schema models the *world those columns came from*:
issuing banks, cardholders, cards, merchants, terminals, transaction types, and the
fraud-investigation workflow.

## Files

| File | Purpose |
| --- | --- |
| `CreditCardTransactionArchitecture.sql` | DDL for the 11-table, 5-level 3NF schema (T-SQL / SQL Server). |

Analytical queries are not included yet; add them as `.sql` files in this directory when
available. The DDL has **not been executed** against a live SQL Server instance as part of
this repo's tooling.

## Normalization rationale

The DDL is organized into **five dependency levels** — the order in which a 3NF design is
built up, from pure reference data to the transactional grain to downstream systems.

### Level 1 — Independent entities (no foreign keys)

`ISSUING_BANKS`, `MCC_CATEGORIES`, `ZIP_CODES`, `TRANSACTION_TYPES`, `RESOLUTION_STATUSES`

Reference/lookup dimensions. Every non-key attribute depends on the primary key alone, and
there are no transitive dependencies inside them: a bank's region is stored once per bank,
an MCC's risk tier once per category — never repeated on holder or transaction rows.

### Level 2 — Single-dependency entities

`CREDIT_CARDHOLDERS` → `ISSUING_BANKS`, `MERCHANTS` → `MCC_CATEGORIES`

Each entity gains exactly one dimensional FK. Descriptive attributes (bank name, category
name + risk tier) live here, so they are stored exactly once per entity.

### Level 3 — Multi-dependency entities

`CREDIT_CARDS` → `CREDIT_CARDHOLDERS`, `TERMINAL_LOCATIONS` → `MERCHANTS` + `ZIP_CODES`

`CREDIT_CARDS` binds a card to its holder; `TERMINAL_LOCATIONS` binds a physical terminal
to both a merchant and a geography. Two FKs, still no transitive dependencies: a terminal's
city comes from `ZIP_CODES`, never stored inline on the terminal row.

### Level 4 — Central fact table

`HISTORICAL_TRANSACTION_LOGS`

The transactional grain: one row per transaction, joining **card × terminal × type** with
`Transaction_Time`, `Amount`, and the `Is_Fraud` label. All context (bank, merchant
category, risk tier, city) is reachable through joins — nothing is denormalized onto fact
rows. This is the table the ML feature pipeline mirrors.

### Level 5 — Downstream systems

`FRAUD_CASES` → `HISTORICAL_TRANSACTION_LOGS` + `RESOLUTION_STATUSES`

The investigation workflow hangs off flagged transactions: case status, optional
investigator, resolution date. Case metadata lives here rather than on the fact table, so
transaction history stays immutable.

**3NF check:** in every table, each non-key attribute depends on the key, the whole key,
and nothing but the key. Names, categories, and cities are stored exactly once per entity;
transactions carry only identifiers plus measurements.

## Primary / foreign key map

11 primary keys, 10 foreign keys (all FK columns are `NOT NULL`, so every child row
resolves to exactly one parent).

| Table | Primary key | Foreign keys |
| --- | --- | --- |
| `ISSUING_BANKS` | `Bank_ID` | — |
| `MCC_CATEGORIES` | `MCC_Code` | — |
| `ZIP_CODES` | `Zip_Code` | — |
| `TRANSACTION_TYPES` | `Type_ID` | — |
| `RESOLUTION_STATUSES` | `Status_ID` | — |
| `CREDIT_CARDHOLDERS` | `Cardholder_ID` | `Bank_ID` → `ISSUING_BANKS` |
| `MERCHANTS` | `Merchant_ID` | `MCC_Code` → `MCC_CATEGORIES` |
| `CREDIT_CARDS` | `Card_ID` | `Cardholder_ID` → `CREDIT_CARDHOLDERS` |
| `TERMINAL_LOCATIONS` | `Terminal_ID` | `Merchant_ID` → `MERCHANTS`; `Zip_Code` → `ZIP_CODES` |
| `HISTORICAL_TRANSACTION_LOGS` | `Transaction_ID` | `Card_ID` → `CREDIT_CARDS`; `Terminal_ID` → `TERMINAL_LOCATIONS`; `Type_ID` → `TRANSACTION_TYPES` |
| `FRAUD_CASES` | `Case_ID` | `Transaction_ID` → `HISTORICAL_TRANSACTION_LOGS`; `Status_ID` → `RESOLUTION_STATUSES` |

`FRAUD_CASES.Investigator_ID` is nullable and intentionally carries no FK (there is no
investigators table in this schema — see the design notes below).

## Entity-relationship diagram

Derived directly from the DDL's FK clauses. `||--o{` = each child references exactly one
parent; a parent may have zero or more children.

```mermaid
erDiagram
    ISSUING_BANKS ||--o{ CREDIT_CARDHOLDERS : "Bank_ID"
    MCC_CATEGORIES ||--o{ MERCHANTS : "MCC_Code"
    ZIP_CODES ||--o{ TERMINAL_LOCATIONS : "Zip_Code"
    TRANSACTION_TYPES ||--o{ HISTORICAL_TRANSACTION_LOGS : "Type_ID"
    RESOLUTION_STATUSES ||--o{ FRAUD_CASES : "Status_ID"
    CREDIT_CARDHOLDERS ||--o{ CREDIT_CARDS : "Cardholder_ID"
    MERCHANTS ||--o{ TERMINAL_LOCATIONS : "Merchant_ID"
    CREDIT_CARDS ||--o{ HISTORICAL_TRANSACTION_LOGS : "Card_ID"
    TERMINAL_LOCATIONS ||--o{ HISTORICAL_TRANSACTION_LOGS : "Terminal_ID"
    HISTORICAL_TRANSACTION_LOGS ||--o{ FRAUD_CASES : "Transaction_ID"
```

## Security & design notes (flagged — DDL left unmodified)

This DDL is a **conceptual 3NF schema** built for learning and portfolio purposes, not a
production-ready design. The script is valid T-SQL and was intentionally **not rewritten**.
The flags below describe what would change for a real deployment; none affect the schema's
correctness as a teaching artifact.

1. **`CREDIT_CARDS.CVV_Code` is a placeholder, not production guidance.** Under PCI DSS,
   CVV/CVC counts as sensitive authentication data that must not be retained after
   authorization — even encrypted — so a real deployment would treat post-authorization
   CVV storage as unsafe and drop the column. It exists here only to illustrate the full
   card entity.
2. **`CREDIT_CARDS.Card_Number` is a plaintext PAN.** Full card numbers in `VARCHAR(20)`
   are not safe to store unencrypted under PCI DSS; production systems would tokenize,
   encrypt, or truncate the PAN (typically keeping at most the last four digits for
   display).
3. **No re-run guards.** There are no `DROP`/`IF OBJECT_ID` guards, so a second execution
   fails with "there is already an object named ...". Drop tables in reverse-dependency
   order (`FRAUD_CASES` first, `ISSUING_BANKS` last) or wrap in an idempotent script
   before re-running.
4. **`FRAUD_CASES.Investigator_ID` is dangling.** Nullable `INT` with no FK or table.
   Either add an `INVESTIGATORS` dimension or document it as an external HR reference.
5. **No indexes on FK columns.** SQL Server does not auto-index FK columns; join-heavy
   queries (fact → card → cardholder → bank) will table-scan. Nonclustered indexes on
   `Card_ID`, `Terminal_ID`, `Type_ID`, `Bank_ID`, `MCC_Code`, `Zip_Code`, `Status_ID`,
   and `FRAUD_CASES.Transaction_ID` would help.
6. **No CHECK constraints.** E.g. `Amount > 0`, ZIP/CVV length bounds — optional
   hardening.
7. **`CREDIT_CARDHOLDERS.Account_Status`** is free-text `VARCHAR(20)`; a candidate for its
   own lookup table if the value set grows.

## How this complements the ML pipeline

The two layers answer different questions from the same domain:

| Concern | ML pipeline (`src/`, `notebooks/`) | SQL layer (`sql/`) |
| --- | --- | --- |
| Transaction record | One anonymized CSV row: `Time`, `V1`–`V28`, `Amount`, `Class` | One fact row joined to card / terminal / type context |
| Time | `TimeOfDay = Time % 86400` + cyclical sin/cos encodings | Absolute `Transaction_Time DATETIME2` |
| Fraud label | `Class` ∈ {0, 1} — 473 of 283,726 clean rows (~0.17%) | `Is_Fraud BIT` plus the `FRAUD_CASES` workflow |
| Identity & context | PCA-anonymized; original dimensions unrecoverable | Explicit entities: holder, card, merchant, MCC risk tier, bank region, terminal city |
| Decisions | Threshold/cost simulator (false-alert review cost vs missed-fraud cost) | `FRAUD_CASES` + `RESOLUTION_STATUSES` — where those reviews actually land |

Concretely, the relational layer:

- **Explains the features.** The CSV's `V1`–`V28` are PCA anonymizations of exactly the
  kinds of dimensions this schema names — merchant category and risk tier, issuing-bank
  region, card age, terminal geography. The DDL shows what those anonymized columns were
  derived from.
- **Enables enrichment joins.** Fraud rate by `Risk_Tier`, region, or card age is a
  multi-join over the fact table — segment analysis the ML side cannot do on anonymized
  features.
- **Closes the operational loop.** The notebook's cost simulator prices false alerts;
  `FRAUD_CASES` is the system of record for those alerts (status, investigator, resolution
  date), connecting threshold decisions to real reviewer workload.
- **Provides a reproducible source-of-truth shape.** Anyone can rebuild the normalized
  schema from this DDL and reload the CSV's `Time` / `Amount` / `Class` into the fact
  table for demonstration.

## Running the DDL

For anyone with a SQL Server instance (not part of this repo's automated tooling):

```sql
-- SSMS: open the file and execute, or:
sqlcmd -S localhost -d FraudLab -i sql/CreditCardTransactionArchitecture.sql
```

Remember design note #3: re-running requires dropping tables in reverse-dependency order
first.