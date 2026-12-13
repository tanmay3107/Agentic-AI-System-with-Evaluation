# src/ingest_and_transform.py
from pathlib import Path
import duckdb


def build_warehouse(db_path: str = "data/uk_warehouse.duckdb") -> duckdb.DuckDBPyConnection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(db_path)

    con.execute("""
        CREATE OR REPLACE TABLE raw_nhs_referrals (
            trust_code VARCHAR,
            trust_name VARCHAR,
            region VARCHAR,
            month_str VARCHAR,
            referrals_received INTEGER,
            treatments_started INTEGER
        );

        INSERT INTO raw_nhs_referrals VALUES
            ('RR8', 'Leeds Teaching Hospitals NHS Trust', 'Yorkshire and the Humber', '2026-08', 18400, 14900),
            ('RR8', 'Leeds Teaching Hospitals NHS Trust', 'Yorkshire and the Humber', '2026-09', 19100, 15200),
            ('RGT', 'Cambridge University Hospitals NHS Foundation Trust', 'East of England', '2026-08', 12200, 10450),
            ('RGT', 'Cambridge University Hospitals NHS Foundation Trust', 'East of England', '2026-09', 12650, 10600),
            ('RJ1', 'Guy''s and St Thomas'' NHS Foundation Trust', 'London', '2026-08', 22500, 17800),
            ('RJ1', 'Guy''s and St Thomas'' NHS Foundation Trust', 'London', '2026-09', 23100, 18150);

        CREATE OR REPLACE VIEW mart_trust_performance AS
        WITH monthly AS (
            SELECT
                trust_code,
                trust_name,
                region,
                month_str,
                referrals_received,
                treatments_started,
                ROUND(100.0 * treatments_started / NULLIF(referrals_received, 0), 2) AS treatment_rate_pct,
                referrals_received - treatments_started AS net_backlog_delta
            FROM raw_nhs_referrals
        )
        SELECT
            *,
            LAG(treatment_rate_pct) OVER (PARTITION BY trust_code ORDER BY month_str) AS prev_month_rate_pct,
            ROUND(
                treatment_rate_pct - LAG(treatment_rate_pct) OVER (PARTITION BY trust_code ORDER BY month_str),
                2
            ) AS mom_rate_change_pp
        FROM monthly;
    """)
    return con


if __name__ == "__main__":
    conn = build_warehouse()
    print(conn.execute("SELECT * FROM mart_trust_performance ORDER BY month_str, trust_code").fetchdf())