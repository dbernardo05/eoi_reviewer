from __future__ import annotations

import os
from datetime import datetime
from zoneinfo import ZoneInfo

from dash import Dash, Input, Output, callback, html


APP_NAME = "EOI Reviewer"
SERVER_LABEL = os.getenv("EOI_DASH_SERVER_LABEL", "Private server")
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8050
LOCAL_TZ = ZoneInfo("America/Los_Angeles")


def _current_status_time() -> str:
    return datetime.now(LOCAL_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")


app = Dash(__name__, title=APP_NAME)
server = app.server

app.layout = html.Main(
    [
        html.Header(
            [
                html.P(SERVER_LABEL, className="eyebrow"),
                html.H1(APP_NAME),
                html.P("Dashboard reachable", className="status-line"),
            ],
            className="page-header",
        ),
        html.Section(
            [
                html.Div(
                    [
                        html.Span("Server", className="metric-label"),
                        html.Strong(SERVER_LABEL, className="metric-value"),
                    ],
                    className="metric",
                ),
                html.Div(
                    [
                        html.Span("Status", className="metric-label"),
                        html.Strong("Connected", className="metric-value"),
                    ],
                    className="metric",
                ),
                html.Div(
                    [
                        html.Span("Last refresh", className="metric-label"),
                        html.Strong(id="server-time", className="metric-value"),
                    ],
                    className="metric",
                ),
            ],
            className="status-grid",
        ),
        html.Button("Refresh status", id="refresh-status", n_clicks=0, className="refresh-button"),
    ],
    className="app-shell",
)

app.index_string = """
<!DOCTYPE html>
<html>
  <head>
    {%metas%}
    <title>{%title%}</title>
    {%favicon%}
    {%css%}
    <style>
      :root {
        color-scheme: light;
        --bg: #f7f8fa;
        --ink: #16202a;
        --muted: #5a6775;
        --line: #d8dee6;
        --accent: #0f766e;
        --accent-dark: #115e59;
        --surface: #ffffff;
      }

      * {
        box-sizing: border-box;
      }

      body {
        margin: 0;
        min-height: 100vh;
        background: var(--bg);
        color: var(--ink);
        font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      }

      .app-shell {
        width: min(920px, calc(100vw - 40px));
        margin: 0 auto;
        padding: 56px 0;
      }

      .page-header {
        padding-bottom: 28px;
        border-bottom: 1px solid var(--line);
      }

      .eyebrow {
        margin: 0 0 10px;
        color: var(--accent-dark);
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0;
        text-transform: uppercase;
      }

      h1 {
        margin: 0;
        font-size: 2.25rem;
        line-height: 1.1;
        font-weight: 750;
        letter-spacing: 0;
      }

      .status-line {
        margin: 12px 0 0;
        color: var(--muted);
        font-size: 1rem;
      }

      .status-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0;
        margin: 34px 0 28px;
        border-top: 1px solid var(--line);
        border-bottom: 1px solid var(--line);
        background: var(--surface);
      }

      .metric {
        min-height: 96px;
        padding: 20px 22px;
        border-right: 1px solid var(--line);
      }

      .metric:last-child {
        border-right: 0;
      }

      .metric-label {
        display: block;
        margin-bottom: 8px;
        color: var(--muted);
        font-size: 0.82rem;
      }

      .metric-value {
        display: block;
        overflow-wrap: anywhere;
        font-size: 1.15rem;
        line-height: 1.35;
      }

      .refresh-button {
        min-height: 42px;
        padding: 0 18px;
        border: 1px solid var(--accent);
        border-radius: 6px;
        background: var(--accent);
        color: #ffffff;
        cursor: pointer;
        font: inherit;
        font-weight: 700;
      }

      .refresh-button:hover {
        background: var(--accent-dark);
      }

      .refresh-button:focus-visible {
        outline: 3px solid rgba(15, 118, 110, 0.28);
        outline-offset: 2px;
      }

      @media (max-width: 680px) {
        .app-shell {
          width: min(100vw - 28px, 920px);
          padding: 34px 0;
        }

        h1 {
          font-size: 1.8rem;
        }

        .status-grid {
          grid-template-columns: 1fr;
        }

        .metric {
          border-right: 0;
          border-bottom: 1px solid var(--line);
        }

        .metric:last-child {
          border-bottom: 0;
        }
      }
    </style>
  </head>
  <body>
    {%app_entry%}
    <footer>
      {%config%}
      {%scripts%}
      {%renderer%}
    </footer>
  </body>
</html>
"""


@callback(Output("server-time", "children"), Input("refresh-status", "n_clicks"))
def refresh_status(_n_clicks: int) -> str:
    return _current_status_time()


def main() -> None:
    host = os.getenv("EOI_DASH_HOST", DEFAULT_HOST)
    port = int(os.getenv("EOI_DASH_PORT", str(DEFAULT_PORT)))
    debug = os.getenv("EOI_DASH_DEBUG", "0") == "1"
    app.run(host=host, port=port, debug=debug)


if __name__ == "__main__":
    main()
