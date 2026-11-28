r"""add_sample_columns.py  -  adds the 10 landmark columns to dataset_samples.

Run from E:\Projects\hamkalaam_backend with the venv, ONLY after a fresh pg_dump:
    venv\Scripts\python.exe add_sample_columns.py --dry-run     (shows the SQL, changes nothing)
    venv\Scripts\python.exe add_sample_columns.py               (adds the missing columns)
    venv\Scripts\python.exe add_sample_columns.py --rollback    (removes exactly these columns)

* Uses DATABASE_URL (from .env, or from the environment if it is already set there).
  The connection details are never printed.
* Only ADDs optional columns without a default value: no row is changed, nothing
  is dropped or renamed. On PostgreSQL this takes a moment and does not rewrite the table.
* One transaction: either all missing columns are added, or none.
* Safe to run twice: columns that already exist are skipped.
"""
import argparse
import os
import sys

from dotenv import load_dotenv
from sqlalchemy import create_engine, inspect, text

TABLE = "dataset_samples"
# name -> SQL type (same as app/models/user.py)
COLUMNS = [
    ("landmarks_path", "VARCHAR(255)"),
    ("frame_count", "INTEGER"),
    ("hand_frames", "INTEGER"),
    ("sign_ms", "INTEGER"),
    ("sign_frames", "INTEGER"),
    ("fps", "DOUBLE PRECISION"),
    ("dropped_frames", "INTEGER"),
    ("analysis_rate", "DOUBLE PRECISION"),
    ("flags", "TEXT"),
    ("detector", "VARCHAR(100)"),
]


def columns(conn):
    return [c["name"] for c in inspect(conn).get_columns(TABLE)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry-run", action="store_true", help="only show the SQL")
    g.add_argument("--rollback", action="store_true", help="remove the 10 columns again")
    args = ap.parse_args(argv)

    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
    url = os.environ.get("DATABASE_URL")
    if not url:
        sys.exit("DATABASE_URL is not set")
    engine = create_engine(url)
    try:
        return _run(engine, args)
    finally:
        engine.dispose()        # close all connections (also releases a SQLite file)


def _run(engine, args):
    dialect = engine.dialect.name
    print(f"database: {dialect}, name '{engine.url.database}'")

    with engine.begin() as conn:            # one transaction
        if not inspect(conn).has_table(TABLE):
            sys.exit(f"table {TABLE} not found - nothing done")
        before = columns(conn)
        rows_before = conn.execute(text(f"SELECT count(*) FROM {TABLE}")).scalar()
        print(f"before: {len(before)} columns, {rows_before} rows: {', '.join(before)}")

        if args.rollback:
            todo = [name for name, _ in COLUMNS if name in before]
            sql = [f"ALTER TABLE {TABLE} DROP COLUMN {name}" for name in todo]
        else:
            todo = [(name, typ) for name, typ in COLUMNS if name not in before]
            ine = "IF NOT EXISTS " if dialect == "postgresql" else ""
            sql = [f"ALTER TABLE {TABLE} ADD COLUMN {ine}{name} {typ}" for name, typ in todo]

        if not sql:
            print("nothing to do (already " + ("removed" if args.rollback else "added") + ")")
            return 0
        for s in sql:
            print("  " + s)
        if args.dry_run:
            print("dry run: nothing changed")   # only SELECTs were run
            return 0
        for s in sql:
            conn.execute(text(s))

        after = columns(conn)
        rows_after = conn.execute(text(f"SELECT count(*) FROM {TABLE}")).scalar()
        print(f"after:  {len(after)} columns, {rows_after} rows")
        if rows_after != rows_before:
            raise SystemExit("row count changed - transaction rolled back")
        expected = (set(before) - {n for n, _ in COLUMNS}) if args.rollback else set(before) | {n for n, _ in COLUMNS}
        if set(after) != expected:
            raise SystemExit("columns are not as expected - transaction rolled back")
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
