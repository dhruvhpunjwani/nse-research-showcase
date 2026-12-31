from datetime import date, datetime, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

import exchange_calendars as xc
import pandas as pd


MARKET_TIMEZONE = ZoneInfo("Asia/Kolkata")

# BSE calendar used as a provisional foundation
# for the NSE cash-market calendar.
BASE_CALENDAR = "XBOM"

# Manually reconciled historical exceptions.
SPECIAL_SESSIONS = {
    date(2022, 10, 24): "Muhurat trading",
    date(2024, 1, 20): "Special Saturday trading",
    date(2024, 11, 1): "Muhurat trading",
    date(2025, 2, 1): "Union Budget trading",
    date(2025, 10, 21): "Muhurat trading",
}

EXCLUDED_SESSIONS = {
    date(2026, 1, 15): "Exchange holiday",
}


# Official NSE Capital Market trading calendar for 2027.
# Circular NSE/CMTR/78111, dated 22 December 2026.
# https://nsearchives.nseindia.com/content/circulars/CMTR78111.pdf

NSE_2027_REGULAR_HOLIDAYS = {
    date(2027, 1, 26),
    date(2027, 3, 10),
    date(2027, 3, 22),
    date(2027, 3, 26),
    date(2027, 4, 14),
    date(2027, 4, 15),
    date(2027, 4, 19),
    date(2027, 5, 17),
    date(2027, 6, 16),
    date(2027, 10, 29),
}

# Muhurat trading confirmed; session timings pending.
NSE_2027_SPECIAL_SESSIONS = {
    date(2027, 10, 29),
}

LAST_VERIFIED_CALENDAR_YEAR = 2027


def normalize_date(value) -> date:

    return pd.Timestamp(value).date()


@lru_cache(maxsize=16)
def get_base_calendar(start_year, end_year):

    return xc.get_calendar(
        BASE_CALENDAR,
        start=f"{start_year}-01-01",
        end=f"{end_year}-12-31"
    )


def get_trading_sessions(start, end) -> list[date]:

    start = normalize_date(start)
    end = normalize_date(end)

    if start > end:
        raise ValueError(
            "Start date must precede end date."
        )

    # Reject future dates outside verified calendar coverage.
    if end.year > LAST_VERIFIED_CALENDAR_YEAR:
        raise ValueError(
            f"Trading calendar coverage unavailable for {start} to {end}. "
            "Update and verify the exchange calendar before generating forecasts."
        )

    # Preserve historical calendar logic through 2026.
    # Use official NSE reference dates for 2027.
    if end.year == 2027:

        historical_end = date(2026, 12, 31)

        sessions = (
            get_trading_sessions(start, historical_end)
            if start <= historical_end
            else []
        )

        current = max(start, date(2027, 1, 1))

        while current <= end:

            regular_session = (
                current.weekday() < 5
                and current not in NSE_2027_REGULAR_HOLIDAYS
            )

            if regular_session or current in NSE_2027_SPECIAL_SESSIONS:
                sessions.append(current)

            current += timedelta(days=1)

        return sorted(set(sessions))

    try:

        calendar = get_base_calendar(
            start.year,
            end.year
        )

    except ValueError as exc:

        raise ValueError(
            f"Trading calendar coverage unavailable "
            f"for {start} to {end}. "
            "Update and verify the exchange calendar "
            "before generating forecasts."
        ) from exc

    lower = max(
        pd.Timestamp(start),
        calendar.first_session
    )

    upper = min(
        pd.Timestamp(end),
        calendar.last_session
    )

    sessions = set()

    if lower <= upper:

        sessions = set(
            calendar.sessions_in_range(
                lower,
                upper
            ).date
        )

    sessions.update(
        day for day in SPECIAL_SESSIONS
        if start <= day <= end
    )

    sessions.difference_update(EXCLUDED_SESSIONS)

    return sorted(sessions)


def is_trading_session(value) -> bool:

    day = normalize_date(value)

    return day in get_trading_sessions(day, day)


def next_trading_session(value) -> date:

    day = normalize_date(value)

    # Search incrementally to avoid requesting
    # unsupported future calendar years unnecessarily.
    for offset in range(1, 31):

        candidate = day + timedelta(days=offset)

        if is_trading_session(candidate):
            return candidate

    raise ValueError(
        "No upcoming trading session found."
    )


def previous_trading_session(value) -> date:

    day = normalize_date(value)

    # Search incrementally to avoid requesting
    # unsupported calendar years unnecessarily.
    for offset in range(1, 31):

        candidate = day - timedelta(days=offset)

        if is_trading_session(candidate):
            return candidate

    raise ValueError(
        "No previous trading session found."
    )


def latest_prior_trading_session() -> date:

    today = datetime.now(MARKET_TIMEZONE).date()

    # Conservative policy: only sessions strictly
    # before today's date are considered here.
    return previous_trading_session(today)


def main():

    print("\nTRADING CALENDAR VALIDATION")
    print("=" * 65)

    test_cases = {
        "2022-10-24": True,
        "2024-01-20": True,
        "2024-11-01": True,
        "2025-02-01": True,
        "2025-10-21": True,
        "2026-01-15": False,
        "2026-01-16": True,
        "2026-12-18": True,
        "2026-12-19": False,
        "2026-12-20": False,
        "2026-12-21": True,
        "2026-12-31": True,
        "2027-01-01": True,
        "2027-01-02": False,
        "2027-01-04": True,
        "2027-01-26": False,
        "2027-03-10": False,
        "2027-03-22": False,
        "2027-03-26": False,
        "2027-04-14": False,
        "2027-04-15": False,
        "2027-04-19": False,
        "2027-05-17": False,
        "2027-06-16": False,
        "2027-10-29": True,
        "2027-12-25": False,
    }

    for value, expected in test_cases.items():

        actual = is_trading_session(value)

        status = (
            "TRADING SESSION" if actual
            else "CLOSED"
        )

        print(f"{value}: {status}")

        if actual != expected:

            raise ValueError(
                f"Calendar test failed for {value}"
            )

    sessions = get_trading_sessions(
        "2021-12-20",
        "2026-12-18"
    )

    print("\nHistorical calendar summary")
    print("=" * 65)

    print("First session:", sessions[0])
    print("Last session:", sessions[-1])
    print("Total sessions:", len(sessions))

    if len(sessions) != 1236:

        raise ValueError(
            f"Expected 1236 historical sessions, "
            f"but found {len(sessions)}."
        )

    next_session = next_trading_session(
        "2026-12-18"
    )

    previous_session = previous_trading_session(
        "2026-12-21"
    )

    print(
        "\nNext session after 2026-12-18:",
        next_session
    )

    print(
        "Previous session before 2026-12-21:",
        previous_session
    )

    if next_session != date(2026, 12, 21):

        raise ValueError(
            "Next trading session validation failed."
        )

    if previous_session != date(2026, 12, 18):

        raise ValueError(
            "Previous trading session validation failed."
        )

    print(
        "Latest prior trading session:",
        latest_prior_trading_session()
    )

    print("\nCalendar validation: PASSED")


if __name__ == "__main__":
    main()