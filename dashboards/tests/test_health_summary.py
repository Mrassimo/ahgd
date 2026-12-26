"""Regression coverage for uncached dashboard summary queries."""

from inspect import unwrap
from unittest.mock import Mock

import duckdb
import pytest

pytest.importorskip("streamlit")


@pytest.mark.parametrize("empty", [True, False])
def test_health_summary_reads_each_table_once(empty):
    from dashboards.utils.database import DuckDBConnection

    with duckdb.connect() as db:
        db.execute(
            """CREATE TABLE master_health_record (
                sa2_code VARCHAR, mortality_rate DOUBLE,
                utilisation_rate DOUBLE, total_population INTEGER
            )"""
        )
        db.execute("CREATE TABLE derived_health_indicators (composite_health_index DOUBLE)")
        if not empty:
            db.execute(
                """INSERT INTO master_health_record VALUES
                    ('A', 1, NULL, 10), ('A', 3, 4, 20), ('B', NULL, 6, NULL)"""
            )
            db.execute("INSERT INTO derived_health_indicators VALUES (7), (9)")

        dashboard = Mock(spec=DuckDBConnection)
        connection = dashboard.get_connection.return_value
        connection.execute.side_effect = db.execute
        # Exercise a cache miss without relying on Streamlit's global cache.
        result = unwrap(DuckDBConnection.get_health_summary)(dashboard)

        assert connection.execute.call_count == 2
        assert result == {
            "total_sa2": 0 if empty else 2,
            "avg_mortality_rate": None if empty else 2,
            "avg_utilisation_rate": None if empty else 5,
            "total_population": None if empty else 30,
            "avg_composite_index": None if empty else 8,
        }
