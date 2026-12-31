"""PRIVATE helper: render the real V1 UI with entirely invented demonstration records."""
import sys
from pathlib import Path
import tkinter as tk

root_path = Path.cwd()
if not (root_path / "src" / "desktop_app.py").is_file():
    raise SystemExit("Run this from the private Trading App project root.")
sys.path.insert(0, str(root_path))
import pandas as pd
from src.desktop_app import Dashboard, available, table_values

DAY = "2026-01-05"
NEXT = "2026-01-06"
SYMS = ["DEMO-ALPHA", "DEMO-BETA", "DEMO-GAMMA", "DEMO-DELTA"]
STATUS = {"archived_shadow_available": "Simulated archive",
          "expanded_historical_demo_available": "Simulated demo",
          "expanded_forecast_stale": "Simulated evidence gap"}

def make_payload():
    catalogue = pd.DataFrame([
        {"symbol": symbol, "provider_symbol": symbol + ".EXAMPLE",
         "watchlist_selectable": True}
        for symbol in SYMS + ["DEMO-EPSILON", "DEMO-ZETA", "DEMO-ETA", "DEMO-THETA"]
    ])
    rows = []
    for i, (symbol, base) in enumerate(zip(SYMS, [100.0, 250.0, 80.0, 420.0])):
        prospective = i == 0
        ready = i != 3
        status = "archived_shadow_available" if prospective else (
            "expanded_historical_demo_available" if ready else "expanded_forecast_stale")
        r = dict(symbol=symbol, provider_symbol=symbol+".EXAMPLE",
                 official_isin="NOT-REAL", forecast_status=status,
                 forecast_available=ready, prospective_forecast=prospective,
                 forecast_classification="prospective_shadow" if prospective else "experimental_historical_demonstration",
                 production_forecast_eligible=False, live_forecasting_enabled=False,
                 data_as_of=DAY, forecast_session=NEXT, reference_close=base,
                 experimental_probability_bearish=0.32,
                 experimental_probability_sideways=0.25,
                 experimental_probability_bullish=0.43,
                 experimental_nominal_90_close_lower=base*.97,
                 experimental_nominal_90_close_upper=base*1.03,
                 message="Simulated unavailable state; no real evidence checked.")
        for field, b, e in zip(("open", "high", "low", "close"),
                               (.998, 1.012, .988, 1.0), (1.001, 1.015, .989, 1.003)):
            r["benchmark_"+field] = round(base*b, 2)
            r["experimental_"+field] = round(base*e, 2)
        rows.append(r)
    return catalogue, "SYNTHETIC", rows, DAY, DAY

class DemoServices:
    preview = SYMS
    snapshot_date = "SIMULATED"
    @staticmethod
    def refresh():
        return make_payload()

class PortfolioDashboard(Dashboard):
    def set_busy(self, value):
        super().set_busy(value)
        self.logs_button.configure(state="disabled")

    def open_update_logs(self):
        return

    def render(self, payload):
        super().render(payload)
        self.market_text.set("SYNTHETIC UI DEMO | All symbols, prices, dates and outputs are illustrative")
        self.reference_text.set("No market data, forecasts or watchlist loaded")
        self.count_text.set("4 fictional stocks | 3 example outputs | 1 simulated evidence gap")
        self.footer.set("PORTFOLIO PREVIEW | Fictional demonstration data only")
        for i, row in enumerate(payload[2]):
            values = list(table_values(row))
            values[1] = STATUS[row["forecast_status"]]
            self.table.item(f"r{i}", values=values)
        self.show_selection()

    def show_selection(self):
        super().show_selection()
        row = self.selected_record()
        if row:
            self.detail_title.configure(text=f"{row['symbol']}  |  {STATUS[row['forecast_status']]}")
            self.detail_message.configure(text="Synthetic UI example only — not a forecast or evaluation result.")

def main():
    if "--self-test" in sys.argv:
        catalogue, version, rows, latest, expected = make_payload()
        assert version == "SYNTHETIC" and len(catalogue) == 8
        assert [available(r) for r in rows] == [True, True, True, False]
        assert all(v == "—" for v in table_values(rows[-1])[2:])
        print("Synthetic payload, classification and masked-output checks: PASSED")
        return
    root = tk.Tk()
    PortfolioDashboard(root, DemoServices())
    root.title("NSE Research — SYNTHETIC PORTFOLIO DEMO")
    root.mainloop()

if __name__ == "__main__":
    main()
