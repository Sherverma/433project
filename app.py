"""Dash front end for the overbooking decision-support workflow."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, Input, Output, dcc, html, dash_table

from src.overbooking_optimizer import optimize_overbooking
from src.utils import TABLES_DIR, get_logger, load_json


LOGGER = get_logger(__name__)

PALETTE = {
    "ink": "#102033",
    "muted": "#5B6C82",
    "line": "#D8E1EA",
    "navy": "#16324F",
    "cobalt": "#1F5EFF",
    "teal": "#118A7E",
    "sun": "#F3B53F",
    "coral": "#D84C63",
}


def load_table(file_name: str) -> pd.DataFrame:
    """Load a required output table from the pipeline."""
    path = TABLES_DIR / file_name
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run `python main.py` before launching the dashboard."
        )
    return pd.read_csv(path)


def load_dashboard_data() -> dict[str, object]:
    """Load dashboard inputs from saved pipeline outputs."""
    manifests = {
        path.stem.replace("manifest_", ""): pd.read_csv(path)
        for path in sorted(TABLES_DIR.glob("manifest_*.csv"))
    }
    if not manifests:
        raise FileNotFoundError(
            "No manifest files found in outputs/tables. Run `python main.py` first."
        )

    return {
        "recommendations": load_table("recommended_overbooking_policies.csv"),
        "test_metrics": load_table("final_test_metrics.csv"),
        "sensitivity": load_table("sensitivity_analysis_results.csv"),
        "data_dictionary": load_table("data_dictionary.csv"),
        "subgroup_errors": load_table("subgroup_error_analysis.csv"),
        "manifests": manifests,
        "config": load_json(TABLES_DIR / "run_config.json"),
    }


try:
    DASHBOARD_DATA = load_dashboard_data()
except FileNotFoundError as exc:
    DASHBOARD_DATA = {"error": str(exc)}


def format_scenario_name(name: str) -> str:
    """Make scenario names presentation-friendly."""
    return name.replace("_", " ").title()


def build_tradeoff_figure(curve: pd.DataFrame, recommendation: dict[str, object]) -> go.Figure:
    """Create the main risk-reward chart."""
    figure = make_subplots(specs=[[{"secondary_y": True}]])
    figure.add_trace(
        go.Scatter(
            x=curve["overbook_seats"],
            y=curve["expected_net_value"],
            mode="lines+markers",
            name="Expected net value",
            line={"color": PALETTE["cobalt"], "width": 3},
            marker={"size": 8, "color": PALETTE["cobalt"]},
        ),
        secondary_y=False,
    )
    figure.add_trace(
        go.Scatter(
            x=curve["overbook_seats"],
            y=curve["denied_boarding_probability"],
            mode="lines+markers",
            name="Denied boarding probability",
            line={"color": PALETTE["coral"], "width": 2.5},
            marker={"size": 7, "color": PALETTE["coral"]},
        ),
        secondary_y=True,
    )
    figure.add_vline(
        x=recommendation["recommended_overbook_seats"],
        line_dash="dash",
        line_color=PALETTE["teal"],
        line_width=2,
    )
    figure.add_trace(
        go.Scatter(
            x=[recommendation["recommended_overbook_seats"]],
            y=[recommendation["expected_net_value"]],
            mode="markers",
            name="Recommended point",
            marker={
                "size": 14,
                "color": PALETTE["sun"],
                "line": {"color": "#FFFFFF", "width": 2},
            },
        ),
        secondary_y=False,
    )
    figure.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FBFDFF",
        margin={"l": 20, "r": 20, "t": 20, "b": 20},
        legend={"orientation": "h", "y": 1.1, "x": 0.0},
        font={"family": "Plus Jakarta Sans, sans-serif", "color": PALETTE["ink"]},
        hovermode="x unified",
    )
    figure.update_xaxes(title="Overbook seats", gridcolor="#EAF0F6", zeroline=False)
    figure.update_yaxes(title="Expected net value", secondary_y=False, gridcolor="#EAF0F6", zeroline=False)
    figure.update_yaxes(
        title="Denied boarding probability",
        secondary_y=True,
        tickformat=".0%",
        showgrid=False,
        zeroline=False,
    )
    return figure


def build_manifest_mix_figure(manifest: pd.DataFrame) -> go.Figure:
    """Create a two-panel manifest mix figure."""
    route_counts = manifest["route"].value_counts().head(8).sort_values()
    service_counts = manifest["service_intensity"].value_counts().reindex(
        ["none", "one_add_on", "multi_add_on"],
        fill_value=0,
    )

    figure = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Top Routes", "Service Intensity Mix"),
        horizontal_spacing=0.30,
    )
    figure.add_trace(
        go.Bar(
            x=route_counts.values,
            y=route_counts.index,
            orientation="h",
            marker={"color": PALETTE["cobalt"]},
            name="Routes",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Bar(
            x=service_counts.index,
            y=service_counts.values,
            marker={"color": [PALETTE["navy"], PALETTE["teal"], PALETTE["sun"]]},
            name="Service intensity",
        ),
        row=1,
        col=2,
    )
    figure.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FBFDFF",
        margin={"l": 20, "r": 20, "t": 72, "b": 28},
        showlegend=False,
        font={"family": "Plus Jakarta Sans, sans-serif", "color": PALETTE["ink"]},
        bargap=0.18,
    )
    figure.update_annotations(font={"size": 15, "color": PALETTE["ink"]})
    figure.update_xaxes(gridcolor="#EAF0F6", zeroline=False, row=1, col=1, title="Bookings")
    figure.update_yaxes(gridcolor="#EAF0F6", zeroline=False, row=1, col=1)
    figure.update_xaxes(showgrid=False, zeroline=False, row=1, col=2)
    figure.update_yaxes(gridcolor="#EAF0F6", zeroline=False, row=1, col=2, title="Bookings", title_standoff=8)
    return figure


def build_sensitivity_figure(sensitivity: pd.DataFrame) -> go.Figure:
    """Create a compact sensitivity chart."""
    compensation = sensitivity.loc[
        sensitivity["analysis_type"] == "compensation_vs_risk"
    ].copy()
    compensation["risk_label"] = compensation["risk_tolerance"].map(lambda value: f"{value:.0%}")

    figure = go.Figure()
    for risk_label, subset in compensation.groupby("risk_label", sort=True):
        figure.add_trace(
            go.Scatter(
                x=subset["denied_boarding_compensation"],
                y=subset["recommended_overbook_seats"],
                mode="lines+markers",
                name=f"Risk tolerance {risk_label}",
                line={"width": 2.5},
                marker={"size": 8},
            )
        )

    figure.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FBFDFF",
        margin={"l": 20, "r": 20, "t": 20, "b": 20},
        legend={"orientation": "h", "y": 1.12, "x": 0.0},
        font={"family": "Plus Jakarta Sans, sans-serif", "color": PALETTE["ink"]},
    )
    figure.update_xaxes(title="Denied boarding compensation", gridcolor="#EAF0F6")
    figure.update_yaxes(title="Recommended overbook seats", gridcolor="#EAF0F6")
    return figure


def dataframe_records(frame: pd.DataFrame) -> list[dict[str, object]]:
    """Convert a DataFrame into Dash-friendly records."""
    return frame.to_dict("records")


def build_data_table(table_id: str, frame: pd.DataFrame, page_size: int = 8) -> dash_table.DataTable:
    """Create a consistently styled Dash table."""
    return dash_table.DataTable(
        id=table_id,
        columns=[{"name": column.replace("_", " ").title(), "id": column} for column in frame.columns],
        data=dataframe_records(frame),
        page_size=page_size,
        sort_action="native",
        style_as_list_view=True,
        style_header={
            "backgroundColor": "#F4F7FB",
            "color": PALETTE["ink"],
            "fontWeight": "700",
            "border": "none",
            "padding": "12px 14px",
            "fontFamily": "Plus Jakarta Sans, sans-serif",
        },
        style_cell={
            "backgroundColor": "#FFFFFF",
            "color": PALETTE["ink"],
            "border": "none",
            "padding": "12px 14px",
            "fontFamily": "Plus Jakarta Sans, sans-serif",
            "fontSize": "13px",
            "textAlign": "left",
            "whiteSpace": "normal",
            "height": "auto",
            "minWidth": "110px",
            "maxWidth": "320px",
        },
        style_table={"overflowX": "auto"},
    )


def metric_card(card_id: str, label: str, accent_class: str) -> html.Div:
    """Build a reusable metric card shell."""
    return html.Div(
        className=f"metric-card {accent_class}",
        children=[
            html.Div(label, className="metric-label"),
            html.Div(id=f"{card_id}-value", className="metric-value"),
            html.Div(id=f"{card_id}-delta", className="metric-delta"),
        ],
    )


def card(title: str, kicker: str, children: list[object]) -> html.Div:
    """Wrap content in a dashboard card."""
    return html.Div(
        className="panel-card",
        children=[
            html.Div(kicker, className="panel-kicker"),
            html.H3(title, className="panel-title"),
            *children,
        ],
    )


def compute_recommendation(
    scenario_name: str,
    capacity: int,
    revenue_per_passenger: float,
    denied_boarding_compensation: float,
    soft_service_penalty: float,
    forecast_concentration: float,
    risk_tolerance: float,
    max_overbook_seats: int,
    probability_bias: float,
) -> tuple[pd.DataFrame, dict[str, object], pd.DataFrame]:
    """Re-run the optimizer for the selected scenario and assumptions."""
    manifests: dict[str, pd.DataFrame] = DASHBOARD_DATA["manifests"]  # type: ignore[index]
    manifest = manifests[scenario_name].copy()
    curve, recommendation = optimize_overbooking(
        scored_manifest=manifest,
        capacity=capacity,
        revenue_per_passenger=revenue_per_passenger,
        denied_boarding_compensation=denied_boarding_compensation,
        soft_service_penalty=soft_service_penalty,
        forecast_concentration=forecast_concentration,
        max_overbook_seats=max_overbook_seats,
        risk_tolerance=risk_tolerance,
        n_simulations=5000,
        random_state=42,
        probability_bias=probability_bias,
    )
    return curve, recommendation, manifest


def build_app() -> Dash:
    """Construct the Dash application."""
    app = Dash(__name__, title="Airline Overbooking Dashboard")

    if "error" in DASHBOARD_DATA:
        app.layout = html.Div(
            className="fatal-shell",
            children=[
                html.H1("Dashboard Not Ready"),
                html.P(str(DASHBOARD_DATA["error"])),
                html.P("Run `python main.py` first, then restart the app."),
            ],
        )
        return app

    config = DASHBOARD_DATA["config"]  # type: ignore[index]
    business = config["business_assumptions"]
    recommendations = DASHBOARD_DATA["recommendations"]  # type: ignore[index]
    manifests: dict[str, pd.DataFrame] = DASHBOARD_DATA["manifests"]  # type: ignore[index]

    scenario_options = [
        {"label": format_scenario_name(name), "value": name} for name in sorted(manifests.keys())
    ]

    test_metrics = DASHBOARD_DATA["test_metrics"]  # type: ignore[index]
    subgroup_errors = DASHBOARD_DATA["subgroup_errors"]  # type: ignore[index]
    data_dictionary = DASHBOARD_DATA["data_dictionary"]  # type: ignore[index]
    sensitivity = DASHBOARD_DATA["sensitivity"]  # type: ignore[index]

    app.layout = html.Div(
        className="app-shell",
        children=[
            html.Div(className="backdrop-orb orb-a"),
            html.Div(className="backdrop-orb orb-b"),
            html.Div(
                className="layout-grid",
                children=[
                    html.Aside(
                        className="control-rail",
                        children=[
                            html.Div(
                                className="rail-head",
                                children=[
                                    html.Div("Decision Controls", className="rail-kicker"),
                                    html.H2("Scenario Tuning"),
                                    html.P(
                                        "Adjust assumptions and compare the economic upside against service disruption risk."
                                    ),
                                ],
                            ),
                            html.Label("Scenario", className="control-label"),
                            dcc.Dropdown(
                                id="scenario-name",
                                options=scenario_options,
                                value=scenario_options[0]["value"],
                                clearable=False,
                            ),
                            html.Label("Aircraft capacity", className="control-label"),
                            dcc.Slider(
                                id="capacity",
                                min=120,
                                max=300,
                                step=5,
                                value=int(business["base_capacity"]),
                                marks={120: "120", 180: "180", 240: "240", 300: "300"},
                            ),
                            html.Label("Revenue per boarded passenger", className="control-label"),
                            dcc.Input(
                                id="revenue-per-passenger",
                                type="number",
                                min=50,
                                max=1000,
                                step=10,
                                value=float(business["avg_revenue_per_boarded_passenger"]),
                                className="control-input",
                            ),
                            html.Label("Denied boarding compensation", className="control-label"),
                            dcc.Input(
                                id="denied-boarding-compensation",
                                type="number",
                                min=100,
                                max=2000,
                                step=25,
                                value=float(business["denied_boarding_compensation"]),
                                className="control-input",
                            ),
                            html.Label("Soft service penalty", className="control-label"),
                            dcc.Input(
                                id="soft-service-penalty",
                                type="number",
                                min=0,
                                max=1000,
                                step=10,
                                value=float(business["soft_service_penalty"]),
                                className="control-input",
                            ),
                            html.Label("Maximum denied boarding probability", className="control-label"),
                            dcc.Slider(
                                id="risk-tolerance",
                                min=0.01,
                                max=0.25,
                                step=0.01,
                                value=float(business["risk_tolerance"]),
                                marks={0.01: "1%", 0.05: "5%", 0.10: "10%", 0.20: "20%"},
                            ),
                            html.Label("Forecast confidence", className="control-label"),
                            dcc.Slider(
                                id="forecast-concentration",
                                min=20,
                                max=200,
                                step=10,
                                value=float(business["forecast_concentration"]),
                                marks={20: "20", 80: "80", 140: "140", 200: "200"},
                            ),
                            html.Label("Search range for overbook seats", className="control-label"),
                            dcc.Slider(
                                id="max-overbook-seats",
                                min=5,
                                max=40,
                                step=1,
                                value=int(business["max_overbook_seats"]),
                                marks={5: "5", 15: "15", 25: "25", 40: "40"},
                            ),
                            html.Label("Attendance stress adjustment", className="control-label"),
                            dcc.Slider(
                                id="probability-bias",
                                min=-0.08,
                                max=0.08,
                                step=0.01,
                                value=0.0,
                                marks={-0.08: "-8%", 0.0: "0%", 0.08: "+8%"},
                            ),
                        ],
                    ),
                    html.Main(
                        className="content-stage",
                        children=[
                            html.Section(
                                className="hero-panel",
                                children=[
                                    html.Div(
                                        className="hero-copy",
                                        children=[
                                            html.Div("Revenue Management Dashboard", className="hero-kicker"),
                                            html.H1("Airline Overbooking Dashboard"),
                                            html.P(
                                                "This dashboard turns the British Airways booking data into a practical tool for testing overbooking decisions under uncertainty."
                                            ),
                                        ],
                                    ),
                                    html.Div(
                                        className="hero-stats",
                                        children=[
                                            html.Div(
                                                className="hero-stat",
                                                children=[
                                                    html.Div("Default capacity", className="hero-stat-label"),
                                                    html.Div(f"{int(business['base_capacity'])} seats", className="hero-stat-value"),
                                                ],
                                            ),
                                            html.Div(
                                                className="hero-stat",
                                                children=[
                                                    html.Div("Baseline show-up", className="hero-stat-label"),
                                                    html.Div(f"{business['baseline_show_up_rate']:.0%}", className="hero-stat-value"),
                                                ],
                                            ),
                                            html.Div(
                                                className="hero-stat",
                                                children=[
                                                    html.Div("Decision frame", className="hero-stat-label"),
                                                    html.Div("Net value vs service quality", className="hero-stat-value"),
                                                ],
                                            ),
                                        ],
                                    ),
                                ],
                            ),
                            html.Section(
                                className="metric-grid",
                                children=[
                                    metric_card("overbook", "Recommended overbook seats", "accent-cobalt"),
                                    metric_card("authorization", "Seat authorization", "accent-teal"),
                                    metric_card("risk", "Denied boarding risk", "accent-coral"),
                                    metric_card("value", "Expected net value", "accent-sun"),
                                ],
                            ),
                            dcc.Tabs(
                                value="cockpit",
                                className="dashboard-tabs",
                                parent_className="dashboard-tabs-parent",
                                children=[
                                    dcc.Tab(
                                        label="Decision Cockpit",
                                        value="cockpit",
                                        className="dashboard-tab",
                                        selected_className="dashboard-tab--selected",
                                        children=[
                                            html.Div(
                                                className="two-column-grid",
                                                children=[
                                                    html.Div(
                                                        children=[
                                                            card(
                                                                "Optimization Frontier",
                                                                "Risk-Reward Curve",
                                                                [
                                                                    html.P(
                                                                        "The recommended policy is the highest expected-value choice that stays within the denied boarding risk limit.",
                                                                        className="panel-note",
                                                                    ),
                                                                    dcc.Graph(id="tradeoff-graph", config={"displayModeBar": False}),
                                                                ],
                                                            ),
                                                            card(
                                                                "Recommendation Table",
                                                                "Seat-Level Decision Options",
                                                                [html.Div(id="curve-table-shell")],
                                                            ),
                                                        ],
                                                    ),
                                                    html.Div(
                                                        children=[
                                                            card(
                                                                "Scenario Snapshot",
                                                                "Manifest Profile",
                                                                [
                                                                    html.P(
                                                                        "The sampled manifest reflects historically similar bookings feeding the recommendation engine.",
                                                                        className="panel-note",
                                                                    ),
                                                                    dcc.Graph(id="manifest-graph", config={"displayModeBar": False}),
                                                                    html.Div(id="manifest-summary-shell"),
                                                                ],
                                                            ),
                                                        ],
                                                    ),
                                                ],
                                            ),
                                        ],
                                    ),
                                    dcc.Tab(
                                        label="Model Diagnostics",
                                        value="diagnostics",
                                        className="dashboard-tab",
                                        selected_className="dashboard-tab--selected",
                                        children=[
                                            html.Div(
                                                className="two-column-grid",
                                                children=[
                                                    html.Div(
                                                        children=[
                                                            card(
                                                                "Final Model Quality",
                                                                "Held-Out Metrics",
                                                                [build_data_table("test-metrics-table", test_metrics, page_size=5)],
                                                            ),
                                                            card(
                                                                "Calibration Risk Flags",
                                                                "Largest Subgroup Gaps",
                                                                [build_data_table("subgroup-errors-table", subgroup_errors.head(12), page_size=8)],
                                                            ),
                                                        ],
                                                    ),
                                                    html.Div(
                                                        children=[
                                                            card(
                                                                "Sensitivity Readout",
                                                                "Policy Response to Commercial Assumptions",
                                                                [
                                                                    dcc.Graph(
                                                                        id="sensitivity-graph",
                                                                        figure=build_sensitivity_figure(sensitivity),
                                                                        config={"displayModeBar": False},
                                                                    ),
                                                                    build_data_table("sensitivity-table", sensitivity, page_size=8),
                                                                ],
                                                            ),
                                                        ],
                                                    ),
                                                ],
                                            ),
                                        ],
                                    ),
                                    dcc.Tab(
                                        label="Data Context",
                                        value="context",
                                        className="dashboard-tab",
                                        selected_className="dashboard-tab--selected",
                                        children=[
                                            html.Div(
                                                className="two-column-grid",
                                                children=[
                                                    html.Div(
                                                        children=[
                                                            card(
                                                                "Data Dictionary",
                                                                "Observed Booking Inputs",
                                                                [
                                                                    build_data_table(
                                                                        "data-dictionary-table",
                                                                        data_dictionary[["column", "dtype", "n_unique", "description"]],
                                                                        page_size=10,
                                                                    )
                                                                ],
                                                            ),
                                                        ],
                                                    ),
                                                ],
                                            ),
                                        ],
                                    ),
                                ],
                            ),
                        ],
                    ),
                ],
            ),
        ],
    )

    @app.callback(
        Output("overbook-value", "children"),
        Output("overbook-delta", "children"),
        Output("authorization-value", "children"),
        Output("authorization-delta", "children"),
        Output("risk-value", "children"),
        Output("risk-delta", "children"),
        Output("value-value", "children"),
        Output("value-delta", "children"),
        Output("tradeoff-graph", "figure"),
        Output("manifest-graph", "figure"),
        Output("curve-table-shell", "children"),
        Output("manifest-summary-shell", "children"),
        Input("scenario-name", "value"),
        Input("capacity", "value"),
        Input("revenue-per-passenger", "value"),
        Input("denied-boarding-compensation", "value"),
        Input("soft-service-penalty", "value"),
        Input("forecast-concentration", "value"),
        Input("risk-tolerance", "value"),
        Input("max-overbook-seats", "value"),
        Input("probability-bias", "value"),
    )
    def update_dashboard(
        scenario_name: str,
        capacity: int,
        revenue_per_passenger: float,
        denied_boarding_compensation: float,
        soft_service_penalty: float,
        forecast_concentration: float,
        risk_tolerance: float,
        max_overbook_seats: int,
        probability_bias: float,
    ) -> tuple[object, ...]:
        curve, recommendation, manifest = compute_recommendation(
            scenario_name=scenario_name,
            capacity=int(capacity),
            revenue_per_passenger=float(revenue_per_passenger),
            denied_boarding_compensation=float(denied_boarding_compensation),
            soft_service_penalty=float(soft_service_penalty),
            forecast_concentration=float(forecast_concentration),
            risk_tolerance=float(risk_tolerance),
            max_overbook_seats=int(max_overbook_seats),
            probability_bias=float(probability_bias),
        )

        baseline_frame: pd.DataFrame = DASHBOARD_DATA["recommendations"]  # type: ignore[assignment]
        baseline_row = baseline_frame.loc[baseline_frame["scenario_name"] == scenario_name].iloc[0]

        curve_display = curve[
            [
                "overbook_seats",
                "expected_net_value",
                "denied_boarding_probability",
                "expected_denied_boardings",
                "expected_empty_seats",
            ]
        ].copy()
        curve_display["expected_net_value"] = curve_display["expected_net_value"].round(0)
        curve_display["denied_boarding_probability"] = (
            curve_display["denied_boarding_probability"] * 100
        ).round(2)
        curve_display["expected_denied_boardings"] = curve_display["expected_denied_boardings"].round(3)
        curve_display["expected_empty_seats"] = curve_display["expected_empty_seats"].round(2)

        manifest_summary = pd.DataFrame(
            {
                "Metric": [
                    "Sampled booking requests",
                    "Sampled seats",
                    "Average attendance probability",
                    "Average party size",
                    "Top route share",
                ],
                "Value": [
                    len(manifest),
                    int(manifest["num_passengers"].sum()),
                    f"{manifest['attendance_probability'].mean():.1%}",
                    round(manifest["num_passengers"].mean(), 2),
                    f"{manifest['route'].value_counts(normalize=True).iloc[0]:.1%}",
                ],
            }
        )

        return (
            f"{int(recommendation['recommended_overbook_seats'])}",
            f"{int(recommendation['recommended_overbook_seats'] - baseline_row['recommended_overbook_seats']):+d} vs batch run",
            f"{int(recommendation['recommended_authorization_seats'])}",
            f"Baseline {int(baseline_row['recommended_authorization_seats'])}",
            f"{recommendation['denied_boarding_probability']:.1%}",
            f"{recommendation['denied_boarding_probability'] - baseline_row['denied_boarding_probability']:+.1%} vs batch run",
            f"${recommendation['expected_net_value']:,.0f}",
            f"${recommendation['expected_net_value'] - baseline_row['expected_net_value']:+,.0f} vs batch run",
            build_tradeoff_figure(curve, recommendation),
            build_manifest_mix_figure(manifest),
            build_data_table("curve-table", curve_display, page_size=8),
            build_data_table("manifest-summary", manifest_summary, page_size=5),
        )

    return app


app = build_app()
server = app.server


if __name__ == "__main__":
    app.run(debug=False, port=8050)
