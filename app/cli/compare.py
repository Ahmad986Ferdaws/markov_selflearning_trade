"""Phase 2 comparison CLI."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError

from app.config import get_settings, settings_error_text
from app.db import get_session_factory, init_db
from app.services.comparison import BenchmarkUnavailableError, format_report, run_comparison


def _first_line(exc: Exception) -> str:
    return (str(exc).splitlines() or [type(exc).__name__])[0]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="compare-cli",
        description="Compare baseline vs agent on run snapshots",
        allow_abbrev=False,
    )
    parser.add_argument("run_id", type=int, help="Run ID with stored snapshots")
    args = parser.parse_args(argv)
    # SQLite's INTEGER key is signed 64-bit; the driver raises OverflowError past it
    if not -(2**63) <= args.run_id <= 2**63 - 1:
        parser.error(f"run_id {args.run_id} is outside the signed 64-bit range of a run id")
    # before init_db(), which reads the settings too
    try:
        settings = get_settings()
    except ValidationError as error:
        parser.error(f"invalid setting in the environment: {settings_error_text(error)}")
    try:
        init_db()
        db = get_session_factory()()
    except SQLAlchemyError as exc:
        # first line only: the later lines of a DBAPI error carry the SQL and
        # its parameters. The URL itself (it can hold a password) is never printed
        print(f"cannot open the database (DATABASE_URL): {_first_line(exc)}", file=sys.stderr)
        raise SystemExit(1) from exc
    try:
        try:
            report = run_comparison(db, args.run_id, settings)
        except BenchmarkUnavailableError as exc:
            # the benchmark download failed: a runtime failure (exit 1),
            # not a usage error
            print(str(exc), file=sys.stderr)
            raise SystemExit(1) from exc
        except SQLAlchemyError as exc:
            print(f"cannot read the database (DATABASE_URL): {_first_line(exc)}", file=sys.stderr)
            raise SystemExit(1) from exc
        except ValueError as exc:
            # an unknown run id is a usage error (exit 2, message on stderr),
            # not a traceback
            parser.error(str(exc))
        print(format_report(report))
    finally:
        db.close()


if __name__ == "__main__":
    main()
