"""Local NSE research dashboard. Reads verified forecasts; never generates trades."""
from __future__ import annotations

import argparse
import math
import os
import queue
import threading
import tempfile
import traceback
import webbrowser
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
import tkinter as tk

FIELDS = ("open", "high", "low", "close")
DIRECTIONS = ("bearish", "sideways", "bullish")
BG = "#101820"
PANEL = "#17232f"
INPUT = "#202f3e"
TEXT = "#f0f4f8"
MUTED = "#a9bac9"
ACCENT = "#5ac8bc"
AMBER = "#f0c674"
LINE = "#304354"
IST = timezone(timedelta(hours=5, minutes=30))
NSE_ACTIONS_URL = "https://www.nseindia.com/companies-listing/corporate-filings-actions"

ONBOARDING_ROUTES = {
    "historical_data_acquisition_required",
    "onboarding_review_required",
    "expanded_forecast_stale",
    "expanded_historical_demo_available",
}

STATUS_LABELS = {
    "archived_shadow_available": "Prospective archive",
    "expanded_historical_demo_available": "Historical demo",
    "historical_data_acquisition_required": "History required",
    "historical_feature_and_model_review_required": "Model review required",
    "onboarding_review_required": "Onboarding incomplete",
    "expanded_forecast_stale": "Expanded data stale",
    "market_data_stale": "Market data stale",
    "unsupported_security_class": "Unsupported instrument",
    "reference_readiness_review_required": "Reference review",
    "security_identity_review_required": "Identity review",
    "not_in_current_catalogue": "Not in catalogue",
    "saved_provider_mapping_changed": "Mapping changed",
    "forecast_integrity_review_required": "Integrity review",
    "ticker_not_in_shadow_archive": "Not in forecast archive",
}


def enabled(value):
    return str(value).strip().lower() == "true"


def price(value):
    try:
        number = float(value)
        return f"{number:,.2f}" if math.isfinite(number) else "—"
    except (TypeError, ValueError):
        return "—"


def label_status(status):
    return STATUS_LABELS.get(status, str(status).replace("_", " ").capitalize())


def available(row):
    """Fail closed even if an unexpected backend response reaches the UI."""
    classification = row.get("forecast_classification")
    status = row.get("forecast_status")
    prospective = enabled(row.get("prospective_forecast"))
    approved = enabled(row.get("production_forecast_eligible"))
    live = enabled(row.get("live_forecasting_enabled"))
    allowed = (
        status == "archived_shadow_available"
        and classification == "prospective_shadow"
        and prospective
    ) or (
        status == "expanded_historical_demo_available"
        and classification == "experimental_historical_demonstration"
        and not prospective
    )
    return enabled(row.get("forecast_available")) and allowed and not approved and not live


def table_values(row):
    ok = available(row)
    status = label_status(row.get("forecast_status", "unavailable"))
    if enabled(row.get("forecast_available")) and not ok:
        status = "Classification review"
    return (
        str(row["symbol"]), status,
        price(row.get("reference_close")) if ok else "—",
        price(row.get("benchmark_open")) if ok else "—",
        price(row.get("benchmark_high")) if ok else "—",
        price(row.get("benchmark_low")) if ok else "—",
        price(row.get("benchmark_close")) if ok else "—",
        str(row.get("forecast_session", "")) if ok else "—",
    )


def market_update_outcome(code):
    """User-facing classification of the daily runner's exact exit code."""
    if code == 0:
        return "Update complete", "Core and watchlist maintenance completed.", "info"
    if code == 3:
        return ("Core update complete; stock review required",
                "Verified core data is available. One or more watchlist stocks "
                "require additional evidence. Unavailable forecasts remain hidden.", "warning")
    if code == 2:
        return ("Waiting for market data",
                "Required market sessions are missing. Any successfully imported local files "
                "are retained. Import the missing session files, then retry.", "warning")
    return ("Update failed", "The daily pipeline did not complete. Forecasts are "
            "hidden until verification succeeds. Review the execution log before retrying.", "error")


def build_bulk_request(source, retrieved, count, confirmed):
    """Explicit screen-count and scope attestation; no file timestamp inference."""
    if not source or Path(source).suffix.lower() != ".csv":
        raise ValueError("Select an original NSE CSV file.")
    parsed = date.fromisoformat(retrieved.strip())
    if parsed.isoformat() != retrieved.strip():
        raise ValueError("Use YYYY-MM-DD for the actual download date.")
    if parsed > datetime.now(IST).date():
        raise ValueError("Download date cannot be in the future.")
    raw_count = count.strip()
    if not raw_count or not raw_count.isascii() or not raw_count.isdecimal():
        raise ValueError("Enter the total records shown by NSE, including zero if confirmed.")
    if confirmed is not True:
        raise ValueError("Confirm the unfiltered export, date range, download date and full row count.")
    return {"source": str(source), "retrieved_on": parsed,
            "expected_rows": int(raw_count), "confirm_scope": True}


def resolve_snapshot_date(requested=None, controller=None):
    """Select the latest complete local reference; full validation is still required."""
    if requested is not None:
        return requested
    if controller is None:
        from src.ingestion import daily_update as controller
    current_time, _, _ = controller.get_current_schedule()
    as_of = current_time.date()
    snapshot = controller.inspect_reference_snapshot(as_of)
    if snapshot is None or snapshot > as_of:
        raise RuntimeError("No complete eligible local security reference snapshot available.")
    return snapshot


def bulk_download_guidance(expected=None):
    suggested = ("Choose a custom range ending on the latest completed market session."
                 if expected is None else
                 f"Suggested rolling range: {(expected - timedelta(days=6)):%d-%m-%Y}"
                 f" to {expected:%d-%m-%Y} (seven calendar days).")
    return (
        "1. On the NSE Corporate Actions page, choose Equity.\n"
        "2. Leave the company/symbol and purpose filters blank. Choose Custom.\n"
        f"3. {suggested}\n"
        "   If a stock is further behind, start on or before its last verified session. "
        "New stocks may need separate historical evidence.\n"
        "4. Click GO; note the total record count (not just the current page). "
        "Download the original CSV without renaming or editing it.\n"
        "5. Select that CSV here, check the actual download date and enter "
        "the NSE total record count. Confirm scope only after checking it.\n\n"
        "Open the NSE website in your default browser?"
    )


class Services:
    """All persistent operations pass through the existing project APIs."""

    def __init__(self, snapshot_date=None, preview=None):
        self.auto_snapshot = snapshot_date is None
        self.snapshot_date = snapshot_date
        self.preview = preview

    def refresh(self):
        from src.ingestion import watchlist_manager as manager
        from src.ingestion import forecast_readiness as readiness
        from src.forecasting import watchlist_forecasts as dispatcher

        self.snapshot_date = resolve_snapshot_date(None if self.auto_snapshot else self.snapshot_date)
        catalogue, version = manager.load_current_catalogue()
        if self.preview is None:
            # Initialization is explicit only if the local database is missing.
            if not manager.DATABASE_PATH.is_file():
                manager.initialize_database(manager.DATABASE_PATH)
            forecasts = dispatcher.dispatch_watchlist(
                self.snapshot_date, use_watchlist=True
            )
        else:
            forecasts = dispatcher.dispatch_watchlist(
                self.snapshot_date, symbols=self.preview
            )
        market = readiness.inspect_market_history()
        latest = str(market["latest_market_date"])
        expected = str(market["expected_market_date"])
        rows = forecasts.to_dict("records")
        # A refresh that crosses a market-version change must not show stale values.
        if any(
            available(r) and (str(r["data_as_of"]) != latest or latest != expected)
            for r in rows
        ):
            raise RuntimeError("Market readiness changed during refresh. Please refresh again.")
        return catalogue, version, rows, latest, expected

    def import_and_update(self, paths, action_request=None):
        """Validate evidence, import local archives, then run the daily controller."""
        if self.preview is not None:
            raise RuntimeError("Preview cannot import market data or run daily updates.")
        if not paths and action_request is None:
            raise ValueError("Select market ZIP files, a corporate action CSV, or both.")
        from src.ingestion import (market_zip_import, corporate_action_import,
                                   daily_update, daily_update_runner)

        result = {"import": None, "corporate_import": None, "exit_code": None,
                  "payload": None, "error": None, "logs_dir": str(daily_update_runner.LOG_DIR)}
        # Check the selected CSV before archiving any market ZIP. An invalid
        # selected CSV is never silently treated as if the user omitted it.
        if action_request is not None:
            _, _, planned = corporate_action_import.import_csv(**action_request, execute=False)
        if paths:
            imported = market_zip_import.import_market_zips(paths, execute=True)
            if imported["status"] not in {"imported", "already_imported"}:
                raise RuntimeError("Market ZIP import did not publish or verify an archive.")
            result["import"] = imported

        if action_request is not None:
            try:
                # Serialize the GUI CSV publication with market updates.
                daily_update.acquire_lock()
                try:
                    # Freeze the validated bytes under the original basename
                    # so a changed local selection cannot be published.
                    raw = corporate_action_import.read_payload(action_request["source"])
                    if corporate_action_import.sha(raw) != planned["identity"]["sha256"]:
                        raise RuntimeError("Selected corporate action CSV changed during import.")
                    with tempfile.TemporaryDirectory(prefix="bulk_gui_import_") as temp:
                        staged = Path(temp) / Path(action_request["source"]).name
                        staged.write_bytes(raw)
                        status, destination, manifest = corporate_action_import.import_csv(
                            **{**action_request, "source": staged}, execute=True)
                    if status not in {"imported", "already_imported"} or manifest != planned:
                        raise RuntimeError("Corporate action import receipt differs from the validated plan.")
                    result["corporate_import"] = {
                        "status": status, "destination": str(destination),
                        "version": manifest["version_id"],
                        "records": manifest["summary"]["records"],
                    }
                    print(f"Bulk corporate action import: {status} | {manifest['version_id']}")
                finally:
                    daily_update.LOCK_PATH.unlink(missing_ok=True)
                    print("Exclusive execution lock: RELEASED")
            except Exception as exc:
                traceback.print_exc()
                result["error"] = f"Corporate action import failed; daily runner not started: {exc}"
                return result

        # Import locks are released. Controller acquires its own lock.
        try:
            code = daily_update_runner.run_daily_update(execute=True)
            result["exit_code"] = code
        except Exception as exc:
            traceback.print_exc()
            result["error"] = f"Successfully imported files retained; daily runner failed: {exc}"
            return result

        if code in {0, 3, 2}:
            try:
                if code in {0, 3}:
                    self.snapshot_date = resolve_snapshot_date(controller=daily_update)
                result["payload"] = self.refresh()
            except Exception as exc:
                traceback.print_exc()
                result["error"] = f"Post-update dashboard verification failed: {exc}"
        return result

    def add(self, symbols, expected_providers=None):
        if self.preview is not None:
            raise RuntimeError("Preview cannot modify the watchlist.")
        from src.ingestion import watchlist_manager as manager

        catalogue, version = manager.load_current_catalogue()
        if expected_providers is not None:
            current = catalogue.set_index("symbol")["provider_symbol"].to_dict()
            if any(current.get(symbol) != expected_providers[symbol] for symbol in symbols):
                raise RuntimeError("Catalogue mapping changed. Refresh before adding stocks.")
        return manager.add_stocks(manager.DATABASE_PATH, catalogue, version, symbols)

    def prepare(self, symbol, expected_provider, *, execute=False,
                corporate_action_source=None, legacy_sessions=None,
                confirm_reference_formats=False):
        if self.preview is not None:
            raise RuntimeError("Preview cannot start onboarding.")
        from src.ingestion import watchlist_manager as manager
        from src.ingestion import stock_onboarding as controller

        catalogue, _ = manager.load_current_catalogue()
        saved = manager.read_watchlist(manager.DATABASE_PATH)
        current = catalogue.set_index("symbol")["provider_symbol"].to_dict()
        membership = saved.set_index("symbol")["provider_symbol"].to_dict()
        if not expected_provider or current.get(symbol) != expected_provider or membership.get(symbol) != expected_provider:
            raise RuntimeError("Saved stock identity changed. Refresh the watchlist before preparing it.")
        report = controller.onboard_stock(
            symbol=symbol,
            snapshot_date=self.snapshot_date,
            execute=execute,
            corporate_action_source=corporate_action_source,
            legacy_sessions=legacy_sessions,
            confirm_reference_formats=confirm_reference_formats,
        )
        controller.display_report(report)
        if report["symbol"] != symbol or report["production_forecast_eligible"] or report["live_forecasting_enabled"]:
            raise RuntimeError("Unexpected onboarding report identity or approval.")
        return report

    def remove(self, symbols):
        if self.preview is not None:
            raise RuntimeError("Preview cannot modify the watchlist.")
        from src.ingestion import watchlist_manager as manager

        return manager.remove_stocks(manager.DATABASE_PATH, symbols)


class Dashboard:
    def __init__(self, root, services):
        self.root = root
        self.services = services
        self.catalogue = None
        self.records = {}
        self.catalogue_rows = {}
        self.busy = False
        self.events = queue.Queue()
        self.query = tk.StringVar()
        self.market_text = tk.StringVar(value="Market data: checking…")
        self.reference_text = tk.StringVar(
            value=f"Security reference snapshot: {self.services.snapshot_date or 'selecting automatically…'}")
        self.count_text = tk.StringVar(value="Loading…")
        self.footer = tk.StringVar(value="Connecting to local project data…")
        self.controls = []
        self.onboarding_dialog = None
        self.root.title("NSE Research Dashboard")
        self.root.configure(bg=BG)
        self.root.geometry(f"{min(1360, self.root.winfo_screenwidth()-60)}x{min(820, self.root.winfo_screenheight()-100)}")
        self.root.minsize(980, 650)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.configure_style()
        self.build()
        self.query.trace_add("write", lambda *_: self.populate_search())
        self.root.after(80, self.poll)
        self.root.after(100, self.refresh)

    def configure_style(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", font=("Segoe UI", 10), background=PANEL, foreground=TEXT)
        style.configure("TFrame", background=PANEL)
        style.configure("TButton", padding=(12, 8), background=INPUT, foreground=TEXT,
                        bordercolor=LINE, lightcolor=INPUT, darkcolor=INPUT)
        style.map("TButton", background=[("active", LINE), ("disabled", PANEL)],
                  foreground=[("disabled", MUTED)])
        style.configure("Accent.TButton", background=ACCENT, foreground=BG,
                        bordercolor=ACCENT, font=("Segoe UI", 10, "bold"))
        style.map("Accent.TButton", background=[("active", "#82e0d6"), ("disabled", LINE)],
                  foreground=[("disabled", MUTED)])
        style.configure("TEntry", fieldbackground=INPUT, foreground=TEXT,
                        insertcolor=TEXT, bordercolor=LINE, padding=7)
        style.configure("Treeview", background=PANEL, fieldbackground=PANEL,
                        foreground=TEXT, rowheight=32, borderwidth=0)
        style.configure("Treeview.Heading", background=INPUT, foreground=MUTED,
                        font=("Segoe UI", 9, "bold"), padding=6, relief="flat")
        style.map("Treeview", background=[("selected", "#265767")],
                  foreground=[("selected", TEXT)])
        style.map("Treeview.Heading", background=[("active", LINE)])
        style.configure("TScrollbar", background=INPUT, troughcolor=PANEL,
                        bordercolor=LINE, arrowcolor=MUTED)

    def text(self, parent, value=None, *, size=10, color=TEXT, bold=False,
             bg=PANEL, variable=None, wrap=None):
        options = dict(bg=bg, fg=color, font=("Segoe UI", size, "bold" if bold else "normal"),
                       anchor="w", justify="left")
        if wrap:
            options["wraplength"] = wrap
        if variable is not None:
            options["textvariable"] = variable
        else:
            options["text"] = value
        return tk.Label(parent, **options)

    def button(self, parent, name, command, accent=False):
        widget = ttk.Button(parent, text=name, command=command,
                            style="Accent.TButton" if accent else "TButton")
        self.controls.append(widget)
        return widget

    def make_table(self, parent, columns, headers, widths, height, multiple=False):
        frame = tk.Frame(parent, bg=PANEL)
        table = ttk.Treeview(frame, columns=columns, show="headings", height=height,
                             selectmode="extended" if multiple else "browse")
        for column, heading, width in zip(columns, headers, widths):
            table.heading(column, text=heading)
            table.column(column, width=width, minwidth=width, stretch=False,
                         anchor="w" if column in ("symbol", "status", "provider") else "e")
        vertical = ttk.Scrollbar(frame, orient="vertical", command=table.yview)
        horizontal = ttk.Scrollbar(frame, orient="horizontal", command=table.xview)
        table.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        table.grid(row=0, column=0, sticky="nsew")
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        frame.pack(fill="both", expand=True)
        table.tag_configure("archive", foreground=ACCENT)
        table.tag_configure("demo", foreground=AMBER)
        table.tag_configure("blocked", foreground=MUTED)
        return table

    def build(self):
        header = tk.Frame(self.root, bg=BG, padx=22, pady=15)
        header.pack(fill="x")
        top = tk.Frame(header, bg=BG)
        top.pack(fill="x")
        self.text(top, "NSE Research", size=23, bold=True, bg=BG).pack(side="left")
        self.text(top, "EXPERIMENTAL  •  NO LIVE TRADING", color=AMBER, bold=True,
                  bg=BG).pack(side="right")
        market_bar = tk.Frame(header, bg=BG)
        market_bar.pack(fill="x", pady=(5, 0))
        market_info = tk.Frame(market_bar, bg=BG)
        market_info.pack(side="left", fill="x", expand=True)
        self.text(market_info, variable=self.market_text, size=11, color=MUTED,
                  bg=BG).pack(anchor="w")
        self.text(market_info, variable=self.reference_text, color=MUTED,
                  bg=BG).pack(anchor="w", pady=(3, 0))
        self.import_button = self.button(market_bar, "Import & update", self.import_market_data, True)
        self.import_button.pack(side="right", padx=(8, 0))
        self.logs_button = self.button(market_bar, "Update logs", self.open_update_logs)
        self.logs_button.pack(side="right", padx=(8, 0))

        body = tk.Frame(self.root, bg=BG, padx=20)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=0, minsize=282)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        left = tk.Frame(body, bg=PANEL, padx=14, pady=14)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        self.text(left, "Find securities", size=16, bold=True).pack(anchor="w")
        self.text(left, "Search NSE symbols or provider codes.", color=MUTED,
                  wrap=250).pack(anchor="w", pady=(5, 10))
        self.search_entry = ttk.Entry(left, textvariable=self.query, width=25)
        self.search_entry.pack(fill="x", pady=(0, 10))
        self.search_table = self.make_table(left, ("symbol", "provider"),
                                            ("Symbol", "Provider"), (100, 135), 8, True)
        self.search_table.bind("<Double-1>", lambda _: self.add_selected())
        self.add_button = self.button(left, "Add selected stocks", self.add_selected, True)
        self.add_button.pack(fill="x", pady=(12, 0))
        self.text(left, "Adding a stock does not start downloads or model training.",
                  color=MUTED, wrap=245).pack(anchor="w", pady=(10, 0))

        right = tk.Frame(body, bg=PANEL, padx=15, pady=14)
        right.grid(row=0, column=1, sticky="nsew")
        bar = tk.Frame(right, bg=PANEL)
        bar.pack(fill="x")
        title = "Read-only preview" if self.services.preview is not None else "My watchlist"
        self.text(bar, title, size=16, bold=True).pack(side="left")
        self.button(bar, "Refresh", self.refresh, True).pack(side="right")
        self.remove_button = self.button(bar, "Remove selected", self.remove_selected)
        self.remove_button.pack(side="right", padx=(0, 8))
        self.prepare_button = self.button(bar, "Prepare stock", self.open_onboarding)
        self.prepare_button.pack(side="right", padx=(0, 8))
        self.text(right, variable=self.count_text, color=MUTED).pack(anchor="w", pady=(5, 9))
        self.table = self.make_table(
            right, ("symbol", "status", "ref", "open", "high", "low", "close", "session"),
            ("Symbol", "Forecast status", "Last close", "Open", "High", "Low", "Close", "Session"),
            (130, 190, 90, 90, 90, 90, 90, 105), 5, True)
        self.table.bind("<<TreeviewSelect>>", lambda _: self.show_selection())
        self.text(right, "Table: statistical benchmark prices (INR) • Select a stock for AI comparison", color=MUTED).pack(anchor="w", pady=(6, 8))
        tk.Frame(right, bg=LINE, height=1).pack(fill="x", pady=(0, 9))

        self.detail = tk.Frame(right, bg=PANEL)
        self.detail.pack(fill="x")
        self.detail_title = self.text(self.detail, "Select a stock to view details", size=15, bold=True)
        self.detail_title.pack(anchor="w")
        self.detail_meta = self.text(self.detail, "", color=MUTED, wrap=700)
        self.detail_meta.pack(anchor="w", pady=(3, 7))
        comparison = tk.Frame(self.detail, bg=PANEL)
        comparison.pack(fill="x")
        self.detail_numbers = {}
        for i, field in enumerate(FIELDS):
            cell = tk.Frame(comparison, bg=INPUT, padx=9, pady=7)
            cell.grid(row=0, column=i, sticky="nsew", padx=(0, 6))
            comparison.columnconfigure(i, weight=1)
            self.text(cell, f"{field.capitalize()} · benchmark", bg=INPUT, color=MUTED, bold=True).pack(anchor="w")
            primary = self.text(cell, "—", bg=INPUT, size=16, bold=True)
            primary.pack(anchor="w")
            secondary = self.text(cell, "AI (experimental): —", bg=INPUT, color=AMBER)
            secondary.pack(anchor="w")
            self.detail_numbers[field] = primary, secondary
        self.probability = self.text(self.detail, "", color=MUTED, wrap=700)
        self.probability.pack(anchor="w", pady=(9, 3))
        self.interval = self.text(self.detail, "", color=MUTED, wrap=700)
        self.interval.pack(anchor="w")
        self.detail_message = self.text(self.detail, "", color=AMBER, wrap=700)
        self.detail_message.pack(anchor="w", pady=(5, 0))
        self.detail.bind("<Configure>", self.resize_detail)

        footer = tk.Frame(self.root, bg=BG, padx=22, pady=12)
        footer.pack(fill="x")
        self.text(footer, variable=self.footer, color=MUTED, bg=BG, wrap=1100).pack(anchor="w")
        self.text(footer, "Research only. AI superiority has not been established. No orders or live forecasts.",
                  color=AMBER, bg=BG).pack(anchor="w", pady=(3, 0))
        self.set_busy(False)

    def resize_detail(self, event):
        for widget in (self.detail_meta, self.probability, self.interval, self.detail_message):
            widget.configure(wraplength=max(300, event.width - 8))

    def set_busy(self, value):
        self.busy = value
        for widget in self.controls:
            widget.configure(state="disabled" if value else "normal")
        self.search_entry.configure(state="disabled" if value else "normal")
        if self.services.preview is not None:
            self.add_button.configure(state="disabled")
            self.remove_button.configure(state="disabled")
            self.import_button.configure(state="disabled")
        self.update_prepare_button()

    def open_update_logs(self):
        from src.ingestion.daily_update_runner import LOG_DIR
        if not LOG_DIR.is_dir():
            messagebox.showinfo("Update logs", "No daily update logs yet.", parent=self.root)
            return
        if os.name == "nt":
            try:
                os.startfile(str(LOG_DIR))
            except OSError as exc:
                messagebox.showerror("Update logs", str(exc), parent=self.root)
        else:
            messagebox.showinfo("Update logs", str(LOG_DIR), parent=self.root)

    def import_market_data(self):
        if self.busy or self.services.preview is not None:
            return
        DailyImportDialog(self)

    def finish_market_update(self, result):
        code = result["exit_code"]
        imported = result["import"]
        action = result.get("corporate_import")
        title, detail, kind = market_update_outcome(code)
        payload = result.get("payload")
        self.clear_view()
        if payload is not None:
            self.render(payload)
        if result.get("error"):
            title = "Update requires review"
            detail += "\n\n" + result["error"]
            kind = "error"
        state = ("New market archive saved" if imported["status"] == "imported"
                 else "Existing market archive verified (no duplicate created)") if imported else (
                    "No new market ZIP selected")
        session = f"\nSelected market session: {imported['market_session']}" if imported else ""
        if action is not None:
            action_note = ("Corporate action CSV archived" if action["status"] == "imported"
                           else "Existing corporate action CSV verified (no duplicate created)")
            action_note += f" | {action['records']} records; manually attested coverage"
        elif result.get("error") and "Corporate action import failed" in result["error"]:
            action_note = "Corporate action import requires review"
        else:
            action_note = "No new corporate action CSV imported; existing evidence used where eligible"
        self.footer.set(f"{title} | {state} | {action_note}")
        message = (f"{state}.{session}\n{action_note}.\n\n"
                   f"{detail}\n\n"
                   "Execution logs are available through the Update logs button. "
                   "Import errors are also printed in the terminal.")
        getattr(messagebox, {"info": "showinfo", "warning": "showwarning",
                             "error": "showerror"}[kind])(title, message, parent=self.root)

    def selected_record(self):
        selected = self.table.selection()
        if len(selected) != 1:
            return None
        values = self.table.item(selected[0], "values")
        return self.records.get(str(values[0])) if values else None

    def update_prepare_button(self):
        if not hasattr(self, "prepare_button"):
            return
        row = self.selected_record()
        ready = (
            not self.busy and self.services.preview is None
            and row is not None
            and row.get("forecast_status") in ONBOARDING_ROUTES
            and row.get("readiness_status") == "historical_data_acquisition_required"
            and bool(row.get("provider_symbol"))
        )
        self.prepare_button.configure(state="normal" if ready else "disabled")

    def open_onboarding(self):
        if self.busy or self.services.preview is not None:
            return
        row = self.selected_record()
        if (row is None or row.get("forecast_status") not in ONBOARDING_ROUTES
                or row.get("readiness_status") != "historical_data_acquisition_required"):
            return
        self.onboarding_dialog = OnboardingDialog(self, row)

    def run_task(self, action, success, message, failure=None):
        if self.busy:
            return
        self.set_busy(True)
        self.footer.set(message)

        def worker():
            try:
                result = action()
            except Exception as exc:
                traceback.print_exc()
                self.events.put((False, str(exc), success, failure))
            else:
                self.events.put((True, result, success, failure))

        threading.Thread(target=worker, daemon=False).start()

    def poll(self):
        try:
            ok, result, success, failure = self.events.get_nowait()
        except queue.Empty:
            pass
        else:
            self.set_busy(False)
            if ok:
                try:
                    success(result)
                except Exception as exc:
                    traceback.print_exc()
                    self.clear_view()
                    self.footer.set("Display error. Refresh to retry.")
                    messagebox.showerror("Display error", str(exc), parent=self.root)
            else:
                if failure:
                    failure()
                self.footer.set("Operation failed. See the terminal for details.")
                messagebox.showerror("Operation failed", result, parent=self.onboarding_dialog.window if self.onboarding_dialog else self.root)
        self.root.after(100, self.poll)

    def clear_view(self):
        self.records.clear()
        self.catalogue = None
        self.table.delete(*self.table.get_children())
        self.search_table.delete(*self.search_table.get_children())
        self.catalogue_rows.clear()
        self.count_text.set("Forecasts not displayed until verification succeeds.")
        self.market_text.set("Market status: verification required")
        self.show_selection()

    def refresh(self):
        if self.busy:
            return
        self.clear_view()
        self.run_task(self.services.refresh, self.render,
                      "Verifying market data, security reference and forecast archives…")

    def render(self, payload):
        self.catalogue, version, rows, latest, expected = payload
        self.records = {str(row["symbol"]): row for row in rows}
        freshness = "CURRENT" if latest == expected else "STALE — update required"
        self.market_text.set(f"Validated data: {latest}   |   Expected: {expected}   |   {freshness}")
        self.reference_text.set(f"Security reference snapshot: {self.services.snapshot_date}")
        self.populate_search()
        for i, row in enumerate(rows):
            tag = "blocked"
            if available(row):
                tag = "archive" if enabled(row["prospective_forecast"]) else "demo"
            self.table.insert("", "end", iid=f"r{i}", values=table_values(row), tags=(tag,))
        count = sum(available(row) for row in rows)
        suffix = " • Search and add stocks to begin." if not rows else ""
        stock_label = "stock" if len(rows) == 1 else "stocks"
        forecast_label = "forecast" if count == 1 else "forecasts"
        self.count_text.set(f"{len(rows)} {stock_label}  •  {count} verified experimental {forecast_label}{suffix}")
        self.footer.set(f"Catalogue {version}  |  Verification complete."
                        + (" Preview: no watchlist changes." if self.services.preview is not None else ""))
        if rows:
            self.table.selection_set("r0")
            self.table.focus("r0")
        self.show_selection()

    def populate_search(self):
        if self.catalogue is None:
            return
        catalogue = self.catalogue
        query = self.query.get().strip().upper()
        selectable = catalogue["watchlist_selectable"].astype(str).str.lower().eq("true")
        matches = catalogue.loc[selectable]
        if query:
            match = (matches["symbol"].str.upper().str.contains(query, regex=False)
                     | matches["provider_symbol"].str.upper().str.contains(query, regex=False))
            matches = matches.loc[match].copy()
            matches["_exact"] = matches["symbol"].str.upper().eq(query)
            matches = matches.sort_values(["_exact", "symbol"], ascending=[False, True])
        else:
            matches = matches.sort_values("symbol")
        self.search_table.delete(*self.search_table.get_children())
        self.catalogue_rows.clear()
        for i, row in enumerate(matches.head(100).to_dict("records")):
            key = f"s{i}"
            self.catalogue_rows[key] = row["symbol"]
            self.search_table.insert("", "end", iid=key, values=(row["symbol"], row["provider_symbol"]))

    def add_selected(self):
        if self.busy or self.services.preview is not None:
            return
        symbols = [self.catalogue_rows[k] for k in self.search_table.selection()]
        if not symbols:
            return
        providers = self.catalogue.set_index("symbol")["provider_symbol"].to_dict()
        expected = {symbol: providers[symbol] for symbol in symbols}
        self.run_task(lambda: self.services.add(symbols, expected), self.after_mutation,
                      "Saving selected stocks…", failure=self.clear_view)

    def remove_selected(self):
        if self.busy or self.services.preview is not None:
            return
        symbols = [str(self.table.item(k, "values")[0]) for k in self.table.selection()]
        if not symbols:
            return
        if not messagebox.askyesno("Remove stocks", "Remove from watchlist only?\n\n"
                                   + ", ".join(symbols), parent=self.root):
            return
        self.run_task(lambda: self.services.remove(symbols), self.after_mutation,
                      "Removing selected stocks…", failure=self.clear_view)

    def after_mutation(self, result):
        changed, unchanged = result
        print("Watchlist membership changed:", changed, "| Unchanged:", unchanged)
        self.refresh()

    def show_selection(self):
        self.update_prepare_button()
        chosen = self.table.selection()
        row = None
        if chosen:
            values = self.table.item(chosen[0], "values")
            if values:
                row = self.records.get(str(values[0]))
        self.detail_title.configure(text="Select a stock to view details" if row is None else
                                   f"{row['symbol']}  •  {table_values(row)[1]}")
        self.detail_meta.configure(text="")
        self.probability.configure(text="")
        self.interval.configure(text="")
        self.detail_message.configure(text="")
        for primary, secondary in self.detail_numbers.values():
            primary.configure(text="—")
            secondary.configure(text="AI (experimental): —")
        if row is None:
            return
        ok = available(row)
        self.detail_meta.configure(text=f"Provider: {row.get('provider_symbol') or '—'}  |  "
                                        f"ISIN: {row.get('official_isin') or '—'}")
        if not ok:
            self.detail_message.configure(text=row.get("message") or "No verified forecast available.")
            return
        self.detail_meta.configure(text=f"Data as of {row['data_as_of']}  •  "
                                        f"Forecast session {row['forecast_session']}  •  "
                                        f"Reference close ₹{price(row['reference_close'])}")
        for field, (primary, secondary) in self.detail_numbers.items():
            primary.configure(text=price(row[f"benchmark_{field}"]))
            secondary.configure(text="AI (experimental): " + price(row[f"experimental_{field}"]))
        probabilities = []
        for direction in DIRECTIONS:
            p = float(row[f"experimental_probability_{direction}"])
            probabilities.append(f"{direction.capitalize()} {p:.1%}")
        self.probability.configure(text="Experimental AI direction probabilities: " + "   |   ".join(probabilities))
        low = price(row["experimental_nominal_90_close_lower"])
        high = price(row["experimental_nominal_90_close_upper"])
        self.interval.configure(text=f"Nominal 90% AI close interval: ₹{low} – ₹{high}. "
                                     "Historical coverage is not guaranteed.")
        classification = ("Archived before its target session; experimental, not production-approved."
                          if enabled(row["prospective_forecast"]) else
                          "Historical demonstration only — not a prospective forecast.")
        self.detail_message.configure(text=classification)

    def close(self):
        if self.busy:
            messagebox.showinfo("Operation in progress", "Please wait for the current operation to finish.",
                                parent=self.root)
            return
        self.root.destroy()



def parse_legacy_dates(value):
    """Require unambiguous ISO dates; never infer a historical file format."""
    dates = []
    for item in value.replace(",", " ").split():
        parsed = date.fromisoformat(item)
        if parsed.isoformat() != item:
            raise ValueError("Legacy dates must use YYYY-MM-DD.")
        dates.append(item)
    return sorted(set(dates))


class DailyImportDialog:
    """Select local attachments and optionally attest a bulk NSE export."""
    def __init__(self, app):
        self.app = app
        self.paths = ()
        self.csv_path = None
        self.window = tk.Toplevel(app.root)
        self.window.title("Import daily market data")
        self.window.configure(bg=PANEL)
        self.window.transient(app.root)
        self.window.geometry("790x640")
        self.window.minsize(720, 600)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.window.grab_set()

        self.zip_text = tk.StringVar(value="No new ZIP selected")
        self.csv_text = tk.StringVar(value="No new CSV selected")
        self.coverage_text = tk.StringVar(value="Select an original NSE date-range CSV.")
        self.retrieved = tk.StringVar(value=datetime.now(IST).date().isoformat())
        self.count = tk.StringVar()
        self.confirm = tk.BooleanVar(value=False)
        frame = tk.Frame(self.window, bg=PANEL, padx=20, pady=18)
        frame.pack(fill="both", expand=True)
        app.text(frame, "Import & update", size=19, bold=True).pack(anchor="w")
        app.text(frame, "Select new local files, or import a corporate action CSV after the market update.",
                 color=MUTED, wrap=680).pack(anchor="w", pady=(4, 15))

        app.text(frame, "Market data ZIP files", bold=True).pack(anchor="w")
        zipper = tk.Frame(frame, bg=PANEL)
        zipper.pack(fill="x", pady=(5, 4))
        ttk.Button(zipper, text="Browse ZIP files…", command=self.browse_zips).pack(side="right")
        ttk.Button(zipper, text="Clear", command=self.clear_zips).pack(side="right", padx=(0, 6))
        app.text(zipper, variable=self.zip_text, wrap=425).pack(side="left", fill="x", expand=True)
        app.text(frame, "One combined ZIP or both matching STOCK and INDICES ZIPs.", color=MUTED,
                 wrap=680).pack(anchor="w", pady=(0, 14))

        csv_heading = tk.Frame(frame, bg=PANEL)
        csv_heading.pack(fill="x")
        app.text(csv_heading, "NSE bulk corporate actions CSV (optional)", bold=True).pack(side="left")
        ttk.Button(csv_heading, text="NSE download guide", command=self.open_nse_guide).pack(side="right")
        csvrow = tk.Frame(frame, bg=PANEL)
        csvrow.pack(fill="x", pady=(5, 4))
        ttk.Button(csvrow, text="Browse CSV…", command=self.browse_csv).pack(side="right")
        ttk.Button(csvrow, text="Clear", command=self.clear_csv).pack(side="right", padx=(0, 6))
        app.text(csvrow, variable=self.csv_text, wrap=425).pack(side="left", fill="x", expand=True)
        app.text(frame, variable=self.coverage_text, color=MUTED, wrap=680).pack(anchor="w", pady=(0, 9))

        metadata = tk.Frame(frame, bg=PANEL)
        metadata.pack(fill="x")
        left = tk.Frame(metadata, bg=PANEL)
        left.pack(side="left", fill="x", expand=True, padx=(0, 10))
        right = tk.Frame(metadata, bg=PANEL)
        right.pack(side="left", fill="x", expand=True)
        app.text(left, "Actual download date (YYYY-MM-DD)").pack(anchor="w")
        self.date_entry = ttk.Entry(left, textvariable=self.retrieved)
        self.date_entry.pack(fill="x", pady=(3, 5))
        app.text(right, "Total records shown on NSE").pack(anchor="w")
        self.count_entry = ttk.Entry(right, textvariable=self.count)
        self.count_entry.pack(fill="x", pady=(3, 5))

        self.check = tk.Checkbutton(
            frame, text="I downloaded the original Equity CSV with no symbol or purpose filters,\n"
                        "and checked the date range, actual download date and full record count.",
            variable=self.confirm, bg=PANEL, fg=TEXT, activebackground=PANEL,
            activeforeground=TEXT, selectcolor=INPUT, justify="left", anchor="w",
            font=("Segoe UI", 10))
        self.check.pack(anchor="w", fill="x", pady=(3, 10))
        app.text(frame, "Without a current CSV, core data can still update; affected watchlist stocks "
                 "may require review. No email login or subscription API is used.",
                 color=AMBER, wrap=680).pack(anchor="w", pady=(0, 10))
        actions = tk.Frame(frame, bg=PANEL)
        actions.pack(side="bottom", fill="x", pady=(6, 0))
        ttk.Button(actions, text="Cancel", command=self.close).pack(side="right")
        ttk.Button(actions, text="Import & update", style="Accent.TButton",
                   command=self.submit).pack(side="right", padx=(0, 10))
        self.set_csv_controls(False)
        self.retrieved.trace_add("write", self.reset_confirmation)
        self.count.trace_add("write", self.reset_confirmation)

    def open_nse_guide(self):
        try:
            from src.ingestion import daily_update
            _, expected, _ = daily_update.get_current_schedule()
        except Exception:
            expected = None
        if messagebox.askyesno("NSE corporate action download guide",
                               bulk_download_guidance(expected), parent=self.window):
            try:
                if not webbrowser.open(NSE_ACTIONS_URL):
                    raise RuntimeError("Default browser could not be opened.")
            except Exception:
                messagebox.showinfo("Open NSE manually", NSE_ACTIONS_URL, parent=self.window)

    def reset_confirmation(self, *_):
        self.confirm.set(False)

    def set_csv_controls(self, enabled):
        for widget in (self.date_entry, self.count_entry, self.check):
            widget.configure(state="normal" if enabled else "disabled")

    def browse_zips(self):
        paths = filedialog.askopenfilenames(
            parent=self.window,
            title="Select one combined ZIP or both STOCK and INDICES ZIPs",
            filetypes=[("ZIP market data", "*.zip")])
        if not paths:
            return
        if len(paths) not in (1, 2):
            messagebox.showwarning("Select market ZIPs", "Choose one combined ZIP or two matching ZIPs.",
                                   parent=self.window)
            return
        self.paths = tuple(paths)
        self.zip_text.set("\n".join(Path(path).name for path in paths))

    def clear_zips(self):
        self.paths = ()
        self.zip_text.set("No new ZIP selected")

    def browse_csv(self):
        from src.ingestion import corporate_action_import
        path = filedialog.askopenfilename(parent=self.window, title="Select original NSE bulk Equity CSV",
                                          filetypes=[("CSV files", "*.csv")])
        if not path:
            return
        try:
            start, end = corporate_action_import.parse_filename(Path(path).name)
        except ValueError as exc:
            messagebox.showerror("Invalid bulk CSV filename", str(exc), parent=self.window)
            return
        self.csv_path = path
        self.csv_text.set(Path(path).name)
        self.coverage_text.set(f"Date range: {start} to {end}  |  Enter the NSE screen's total records.")
        self.retrieved.set(datetime.now(IST).date().isoformat())
        self.count.set("")
        self.confirm.set(False)
        self.set_csv_controls(True)

    def clear_csv(self):
        self.csv_path = None
        self.csv_text.set("No new CSV selected")
        self.coverage_text.set("Select an original NSE date-range CSV.")
        self.count.set("")
        self.confirm.set(False)
        self.set_csv_controls(False)

    def submit(self):
        if self.app.busy:
            return
        try:
            request = (build_bulk_request(self.csv_path, self.retrieved.get(), self.count.get(),
                                          self.confirm.get()) if self.csv_path else None)
            if not self.paths and request is None:
                raise ValueError("Select market ZIP files, a corporate action CSV, or both.")
        except (ValueError, OSError) as exc:
            messagebox.showerror("Check import inputs", str(exc), parent=self.window)
            return
        if not messagebox.askyesno(
            "Import & update",
            ("Validate the selected local files and run the daily update?\n\n"
             + ("Market ZIPs: " + str(len(self.paths)) if self.paths else
                "No new ZIP: use previously imported market archives.")
             + ("\nCorporate action CSV: " + Path(self.csv_path).name if request else
                "\nNo new corporate action CSV: use previously available evidence.")),
            parent=self.window,
        ):
            return
        paths = self.paths
        self.close()
        self.app.clear_view()
        self.app.run_task(lambda: self.app.services.import_and_update(paths, request),
                          self.app.finish_market_update,
                          "Validating local files and running daily update. Please wait…",
                          failure=self.app.clear_view)

    def close(self):
        self.window.grab_release()
        self.window.destroy()


class OnboardingDialog:
    def __init__(self, app, row):
        self.app = app
        self.row = row
        self.symbol = str(row["symbol"])
        self.provider = str(row["provider_symbol"])
        self.window = tk.Toplevel(app.root)
        self.window.title(f"Prepare {self.symbol}")
        self.window.configure(bg=PANEL)
        self.window.transient(app.root)
        self.window.geometry("830x650")
        self.window.minsize(640, 540)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.window.grab_set()
        self.source = tk.StringVar()
        self.legacy = tk.StringVar()
        self.confirm = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value="Choose Review plan to verify existing stages without publishing new versions.")
        frame = tk.Frame(self.window, bg=PANEL, padx=18, pady=16)
        frame.pack(fill="both", expand=True)
        app.text(frame, f"Prepare {self.symbol}", size=19, bold=True).pack(anchor="w")
        app.text(frame, f"Provider: {self.provider} | ISIN: {row.get('official_isin') or '—'}",
                 color=MUTED).pack(anchor="w", pady=(3, 10))
        app.text(frame, "Experimental onboarding only. Existing research and prospective forecasts remain protected.",
                 color=AMBER, wrap=760).pack(anchor="w", pady=(0, 10))

        app.text(frame, "Official NSE corporate action CSV (only when requested)", bold=True).pack(anchor="w")
        source_row = tk.Frame(frame, bg=PANEL)
        source_row.pack(fill="x", pady=(4, 9))
        self.source_entry = ttk.Entry(source_row, textvariable=self.source)
        self.source_entry.pack(side="left", fill="x", expand=True)
        self.browse_button = ttk.Button(source_row, text="Browse…", command=self.browse)
        self.browse_button.pack(side="right", padx=(8, 0))
        app.text(frame, "Legacy reference dates (only when requested; YYYY-MM-DD, comma separated)", 
                 color=MUTED, wrap=760).pack(anchor="w")
        self.legacy_entry = ttk.Entry(frame, textvariable=self.legacy)
        self.legacy_entry.pack(fill="x", pady=(4, 5))
        self.confirm_check = tk.Checkbutton(
            frame, text="I reviewed the requested official reference formats",
            variable=self.confirm, bg=PANEL, fg=TEXT, activebackground=PANEL,
            activeforeground=TEXT, selectcolor=INPUT, font=("Segoe UI", 10))
        self.confirm_check.pack(anchor="w", pady=(0, 9))

        self.stage_table = app.make_table(frame, ("stage", "status", "version"),
                                          ("Processing stage", "Status", "Version"),
                                          (245, 220, 175), 5)
        self.status_label = app.text(frame, variable=self.status, color=AMBER, wrap=755)
        self.status_label.pack(anchor="w", fill="x", pady=(8, 8))
        frame.bind("<Configure>", lambda e: self.status_label.configure(wraplength=max(300,e.width-36)))
        actions = tk.Frame(frame, bg=PANEL)
        actions.pack(fill="x")
        self.plan_button = ttk.Button(actions, text="Review plan", command=lambda: self.run(False))
        self.plan_button.pack(side="left")
        self.execute_button = ttk.Button(actions, text="Run / resume onboarding", style="Accent.TButton",
                                         command=lambda: self.run(True))
        self.execute_button.pack(side="left", padx=(8, 0))
        self.close_button = ttk.Button(actions, text="Close & refresh", command=self.close)
        self.close_button.pack(side="right")
        self.widgets = (self.source_entry, self.browse_button, self.legacy_entry, self.confirm_check,
                        self.plan_button, self.execute_button, self.close_button)

    def browse(self):
        from src.ingestion import corporate_action_validation as corporate
        root = Path(corporate.RAW_DIR).resolve()
        chosen = filedialog.askopenfilename(
            parent=self.window, title="Select an existing official NSE corporate action CSV",
            initialdir=str(root), filetypes=[("CSV files", "*.csv")])
        if chosen:
            path = Path(chosen).resolve()
            if not path.is_relative_to(root):
                messagebox.showerror("Invalid CSV location", f"Save the original NSE CSV under:\n{root}",
                                     parent=self.window)
                return
            self.source.set(str(path))

    def set_busy(self, busy):
        for widget in self.widgets:
            widget.configure(state="disabled" if busy else "normal")

    def run(self, execute):
        if self.app.busy:
            return
        try:
            dates = parse_legacy_dates(self.legacy.get())
            confirmed = bool(self.confirm.get())
            if dates and not confirmed:
                raise ValueError("Review and confirm the official reference formats before using legacy dates.")
            source = self.source.get().strip() or None
            if source:
                from src.ingestion import corporate_action_validation as corporate
                path = Path(source).resolve()
                if (not path.is_file() or path.suffix.lower() != ".csv" or
                        not path.is_relative_to(Path(corporate.RAW_DIR).resolve())):
                    raise ValueError("Select an existing CSV inside the official corporate action reference directory.")
                source = str(path)
        except (ValueError, OSError) as exc:
            messagebox.showerror("Check onboarding inputs", str(exc), parent=self.window)
            return
        if execute:
            if not messagebox.askyesno(
                    "Run experimental onboarding",
                    f"Prepare {self.symbol}? This may download historical data and publish isolated "
                    "experimental artifacts. The controller will pause when official evidence is required. "
                    "No model retraining, production approval or trades. Continue?",
                    parent=self.window):
                return
        self.stage_table.delete(*self.stage_table.get_children())
        self.status.set("Running verification… See the VS Code terminal for detailed progress.")
        self.set_busy(True)
        self.app.run_task(
            lambda: self.app.services.prepare(
                self.symbol, self.provider, execute=execute,
                corporate_action_source=source, legacy_sessions=dates,
                confirm_reference_formats=confirmed),
            self.finish, f"{'Preparing' if execute else 'Reviewing'} {self.symbol}…",
            failure=self.failed)

    def finish(self, report):
        self.set_busy(False)
        for item in report["stages"]:
            self.stage_table.insert("", "end", values=(
                str(item["stage"]).replace("_", " ").title(),
                label_status(item["status"]), item.get("version") or "—"))
        self.status.set(f"{label_status(report['status'])}: {report['message']}")
        self.app.footer.set(f"{self.symbol}: {label_status(report['status'])}")

    def failed(self):
        self.set_busy(False)
        self.status.set("Onboarding did not complete. Review the error and terminal; no approval has been granted.")

    def close(self):
        if self.app.busy:
            messagebox.showinfo("Operation in progress", "Please wait for verification to finish.",
                                parent=self.window)
            return
        self.window.grab_release()
        self.window.destroy()
        self.app.onboarding_dialog = None
        self.app.refresh()


def test_daily_import():
    """Exercise orchestration using isolated in-memory project API substitutes."""
    import hashlib
    import sys
    import types
    from unittest.mock import patch

    request = build_bulk_request("bulk.csv", "2026-01-01", "0", True)
    assert request["expected_rows"] == 0
    for args in (("bulk.csv", "20260101", "0", True),
                 ("bulk.csv", "2026-01-01", "-1", True),
                 ("bulk.csv", "2026-01-01", "0", False),
                 ("bulk.txt", "2026-01-01", "0", True)):
        try:
            build_bulk_request(*args)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid bulk import attestation accepted.")
    events = []
    body = b"test payload"
    digest = hashlib.sha256(body).hexdigest()
    manifest = {"version_id": "test-version", "summary": {"records": 0},
                "identity": {"sha256": digest}}
    state = {"changed": False, "bad_csv": False}

    def import_csv(**kwargs):
        if kwargs["execute"]:
            assert Path(kwargs["source"]).read_bytes() == body
            events.append("csv_execute")
        else:
            events.append("csv_plan")
            if state["bad_csv"]:
                raise ValueError("Invalid CSV")
        return ("already_imported" if kwargs["execute"] else "ready_to_import",
                Path("dummy"), manifest)

    def import_zip(paths, execute=False):
        assert execute and paths
        events.append("zip_execute")
        return {"status": "imported", "market_session": "2026-01-01"}

    def runner(execute=False):
        assert execute and events[-1] in ("unlock", "zip_execute")
        events.append("runner")
        return 2

    module = types.ModuleType("src")
    module.__path__ = []
    ingestion = types.ModuleType("src.ingestion")
    ingestion.__path__ = []
    module.ingestion = ingestion
    ingestion.corporate_action_import = types.SimpleNamespace(
        import_csv=import_csv, sha=lambda b: hashlib.sha256(b).hexdigest(),
        read_payload=lambda p: b"changed" if state["changed"] else body)
    ingestion.market_zip_import = types.SimpleNamespace(import_market_zips=import_zip)
    ingestion.daily_update = types.SimpleNamespace(acquire_lock=lambda: events.append("lock"),
        LOCK_PATH=types.SimpleNamespace(unlink=lambda **kwargs: events.append("unlock")))
    ingestion.daily_update_runner = types.SimpleNamespace(LOG_DIR=Path("unused"), run_daily_update=runner)
    services = Services(date(2026, 1, 1))
    services.refresh = lambda: "verified refresh"
    with patch.dict(sys.modules, {"src": module, "src.ingestion": ingestion}):
        result = services.import_and_update(["test.zip"], request)
        assert events == ["csv_plan", "zip_execute", "lock", "csv_execute", "unlock", "runner"]
        assert result["corporate_import"]["status"] == "already_imported"
        assert result["payload"] == "verified refresh"
        events.clear()
        result = services.import_and_update(["test.zip"])
        assert events == ["zip_execute", "runner"] and result["corporate_import"] is None
        events.clear()
        result = services.import_and_update([], request)
        assert events == ["csv_plan", "lock", "csv_execute", "unlock", "runner"]
        assert result["import"] is None and result["corporate_import"] is not None
        events.clear()
        state["bad_csv"] = True
        try:
            services.import_and_update(["test.zip"], request)
        except ValueError:
            assert events == ["csv_plan"]
        else:
            raise AssertionError("Invalid CSV silently ignored")
        state["bad_csv"] = False
        events.clear()
        state["changed"] = True
        with patch.object(traceback, "print_exc"):
            result = services.import_and_update(["test.zip"], request)
        assert events == ["csv_plan", "zip_execute", "lock", "unlock"]
        assert "changed" in result["error"] and result["exit_code"] is None
        assert result["import"]["status"] == "imported" and result["corporate_import"] is None
        try:
            Services(date(2026, 1, 1), ["TEST"]).import_and_update([], request)
        except RuntimeError as exc:
            assert "Preview" in str(exc)
        else:
            raise AssertionError("CSV-only preview mutation accepted.")
    print("Bulk CSV attestation, combined / ZIP-only / CSV-only routing, import order and lock release: PASSED")
    print("Invalid or changed CSV rejection and preview CSV-only mutation protection: PASSED")


def self_test():
    row = dict(symbol="TEST&TEST", forecast_status="expanded_historical_demo_available",
               forecast_classification="experimental_historical_demonstration",
               forecast_available=True, prospective_forecast=False,
               production_forecast_eligible=False, live_forecasting_enabled=False,
               reference_close=1234.0, benchmark_open=1234.567, benchmark_high=1249.0,
               benchmark_low=1210.0, benchmark_close=1234.0, forecast_session="2026-12-28")
    assert available(row)
    assert table_values(row)[3] == "1,234.57"
    assert table_values(row)[1] == "Historical demo"
    shadow = dict(row, forecast_status="archived_shadow_available",
                  forecast_classification="prospective_shadow", prospective_forecast=True)
    assert available(shadow) and table_values(shadow)[1] == "Prospective archive"
    for blocked in (dict(row, forecast_available=False),
                    dict(row, prospective_forecast=True),
                    dict(row, production_forecast_eligible=True),
                    dict(row, live_forecasting_enabled=True),
                    dict(row, forecast_status="market_data_stale"),
                    dict(row, forecast_classification="unknown")):
        assert not available(blocked)
        assert all(v == "—" for v in table_values(blocked)[2:])
    assert price(None) == price(float("nan")) == price(float("inf")) == "—"
    assert price(0) == "0.00"
    for action in (Services(date(2026, 12, 27), ["TEST&TEST"]).add,
                   Services(date(2026, 12, 27), ["TEST&TEST"]).remove,
                   lambda _: Services(date(2026, 12, 27), ["TEST&TEST"]).prepare("TEST&TEST", "TEST&TEST.NSE"),
                   Services(date(2026, 12, 27), ["TEST&TEST"]).import_and_update):
        try:
            action(["TEST&TEST"])
        except RuntimeError as error:
            assert "Preview" in str(error)
        else:
            raise AssertionError("Preview mutation was not blocked.")
    assert parse_legacy_dates("2024-01-20, 2024-01-20 2025-03-18") == ["2024-01-20", "2025-03-18"]
    for invalid in ("20/01/2024", "2024-02-30", "20240120"):
        try:
            parse_legacy_dates(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid reference date accepted.")
    assert market_update_outcome(0)[2] == "info"
    assert market_update_outcome(3)[2] == "warning"
    assert "stock review" in market_update_outcome(3)[0]
    assert market_update_outcome(2)[2] == "warning"
    assert market_update_outcome(1)[2] == "error"
    assert market_update_outcome(None)[2] == "error"
    print("Daily import outcome classification and preview import protection: PASSED")
    print("Explicit legacy reference date validation: PASSED")
    print("Forecast classification and price masking: PASSED")
    print("Prospective / historical demonstration separation: PASSED")
    print("Read-only preview mutation protection: PASSED")
    print("No live or production values displayed: PASSED")
    print("Numeric formatting: PASSED")
    test_daily_import()
    from types import SimpleNamespace
    today = date(2026, 12, 31)
    selected = date(2026, 12, 27)
    def inspect(as_of):
        assert as_of == today
        return selected
    controller = SimpleNamespace(
        get_current_schedule=lambda: (datetime(2026, 12, 31, 10, tzinfo=IST),
                                     date(2026, 12, 30), today),
        inspect_reference_snapshot=inspect)
    assert resolve_snapshot_date(selected, controller=object()) == selected
    assert resolve_snapshot_date(controller=controller) == selected
    for invalid in (None, date(2027, 1, 1)):
        controller.inspect_reference_snapshot = lambda _: invalid
        try:
            resolve_snapshot_date(controller=controller)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Missing or future reference accepted")
    assert Services().auto_snapshot
    assert not Services(selected).auto_snapshot
    assert "24-12-2026 to 30-12-2026" in bulk_download_guidance(date(2026, 12, 30))
    assert "latest completed market session" in bulk_download_guidance()
    print("Automatic local snapshot selection, explicit override and missing/future rejection: PASSED")
    print("Corporate action download guidance and suggested date range: PASSED")
    print("No project data accessed or modified by self-tests.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-date", type=date.fromisoformat,
                        help="Optional local reference date; default selects the latest complete snapshot.")
    parser.add_argument("--preview", nargs="+", metavar="SYMBOL",
                        help="Read-only preview of selected symbols; does not modify the watchlist.")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    root = tk.Tk()
    Dashboard(root, Services(args.snapshot_date, args.preview))
    root.mainloop()


if __name__ == "__main__":
    main()
