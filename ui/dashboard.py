"""Streamlit-based dashboard module for claims fraud investigation.

Provides KPI overview, interactive claim browser, detailed case investigation panels,
manual claim data input forms, and custom CSV batch uploader.
"""

import logging
from pathlib import Path
from datetime import datetime
import pandas as pd
import streamlit as st

from agents.fraud_agent import FraudAgent, InvestigationResult
from core.exceptions import FraudAgentError
from reports.report_generator import ReportGenerator


class Dashboard:
    """Streamlit-based user interface dashboard for claims fraud investigation.

    Acts as the main interactive visualization and entry portal for investigators.
    """

    def __init__(self) -> None:
        """Initialise the Dashboard with a module-level logger."""
        self._logger = logging.getLogger(self.__class__.__name__)
        self._agent = None
        self._report_generator = ReportGenerator()

    def _lazy_init(self) -> None:
        """Initialize the orchestration agent on first view."""
        if self._agent is None:
            with st.spinner("Initializing Fraud Investigation Agent and loading datasets..."):
                try:
                    self._agent = FraudAgent()
                    self._agent.initialize()
                    self._logger.info("FraudAgent initialized successfully for dashboard")
                except Exception as e:
                    self._logger.error("Failed to initialize FraudAgent: %s", e)
                    st.error(f"Failed to load background systems: {e}")

    def render(self) -> None:
        """Main entry point to render the full dashboard."""
        # 1. Custom premium light/white CSS injection
        st.markdown(
            """
            <style>
                /* Premium Light/White Theme overrides */
                .main {
                    background-color: #FFFFFF;
                }
                h1, h2, h3 {
                    color: #1C1C1E;
                    font-family: 'Outfit', 'Segoe UI', sans-serif;
                }
                .kpi-card {
                    background-color: #F8F9FA;
                    border: 1px solid #E5E5EA;
                    border-radius: 12px;
                    padding: 18px;
                    text-align: center;
                    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.03);
                    margin-bottom: 12px;
                }
                .kpi-num {
                    font-size: 28px;
                    font-weight: 700;
                    color: #007AFF;
                    margin-bottom: 2px;
                }
                .kpi-label {
                    font-size: 13px;
                    color: #8E8E93;
                    text-transform: uppercase;
                    letter-spacing: 0.5px;
                }
                /* Evidence blocks */
                .evidence-block {
                    background-color: #FFF9E6;
                    border-left: 5px solid #FFCC00;
                    padding: 12px 16px;
                    border-radius: 6px;
                    margin-bottom: 10px;
                    color: #1C1C1E;
                    font-size: 14px;
                }
                .critical-anomaly-block {
                    background-color: #FFEEEE;
                    border-left: 5px solid #FF3B30;
                    padding: 12px 16px;
                    border-radius: 6px;
                    margin-bottom: 10px;
                    color: #1C1C1E;
                    font-size: 14px;
                    font-weight: 500;
                }
                .adjuster-note {
                    background-color: #F2F2F7;
                    padding: 15px;
                    border-radius: 8px;
                    border: 1px solid #D1D1D6;
                    color: #1C1C1E;
                }
                .stTabs [data-baseweb="tab-list"] {
                    gap: 24px;
                }
                .stTabs [data-baseweb="tab"] {
                    height: 50px;
                    white-space: pre-wrap;
                    background-color: transparent;
                    border: none;
                    color: #8E8E93;
                    font-weight: 600;
                }
                .stTabs [aria-selected="true"] {
                    color: #007AFF !important;
                    border-bottom: 3px solid #007AFF !important;
                }
            </style>
            """,
            unsafe_allow_html=True,
        )

        st.title("🛡️ Claims Fraud Investigation Portal")
        st.subheader("Agentic AI Insurance Anomaly Detection & Reasoning")

        # Lazy init the core agent
        self._lazy_init()
        if self._agent is None:
            return

        # 2. Render Sidebar Navigation
        page = self._render_sidebar()

        # 3. Routing
        if page == "Overview":
            self._render_kpi_header()
            self._render_claims_table()
        elif page == "Investigate Case":
            self._render_investigation_view()
        elif page == "Analyze New Claim":
            self._render_new_claim_form()
        elif page == "Upload Batch Data":
            self._render_batch_upload()

    def _render_sidebar(self) -> str:
        """Render the sidebar with controls."""
        st.sidebar.image(
            "https://img.icons8.com/color/120/shield.png", width=70
        )
        st.sidebar.header("Investigation Agent")

        menu = st.sidebar.radio(
            "Navigation",
            [
                "Overview",
                "Investigate Case",
                "Analyze New Claim",
                "Upload Batch Data",
            ],
        )

        st.sidebar.markdown("---")
        st.sidebar.markdown(
            "**Model Specifications**:\n"
            "- **Accuracy**: `94.85%`\n"
            "- **Precision**: `46.00%`\n"
            "- **Recall**: `48.00%`\n"
            "- **ROC-AUC**: `0.945`"
        )
        st.sidebar.markdown("---")
        st.sidebar.caption("PS079 Insurance Agent Backend")

        return menu

    def _render_kpi_header(self) -> None:
        """Render the KPI summary header with key metrics."""
        df = self._agent._insurance_df

        total_claims = len(df)
        high_critical = 0
        avg_risk = 0.0

        # We can quickly compute high/critical cases and risk score distribution if already run,
        # otherwise we show global counts
        high_risk_vendors = len(df[df["INCIDENT_SEVERITY"] == "Total Loss"])

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.markdown(
                f'<div class="kpi-card">'
                f'<div class="kpi-num">{total_claims}</div>'
                f'<div class="kpi-label">Claims Database</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f'<div class="kpi-card">'
                f'<div class="kpi-num">{high_risk_vendors}</div>'
                f'<div class="kpi-label">Total Loss Events</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f'<div class="kpi-card">'
                f'<div class="kpi-num">94.85%</div>'
                f'<div class="kpi-label">ML Accuracy</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
        with c4:
            st.markdown(
                f'<div class="kpi-card">'
                f'<div class="kpi-num">0.945</div>'
                f'<div class="kpi-label">ROC-AUC Benchmark</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

    def _render_claims_table(self) -> None:
        """Render the interactive claims data table."""
        st.subheader("📋 Claims Record Register")

        df = self._agent._insurance_df

        # Search and filters
        col1, col2 = st.columns([2, 1])
        with col1:
            search_query = st.text_input(
                "🔎 Search by Customer Name or Claim ID:", ""
            )
        with col2:
            ins_filter = st.selectbox(
                "Filter by Insurance Type:",
                ["All"] + sorted(list(df["INSURANCE_TYPE"].unique())),
            )

        # Apply filtering
        filtered_df = df.copy()
        if search_query:
            filtered_df = filtered_df[
                filtered_df["CUSTOMER_NAME"]
                .str.contains(search_query, case=False, na=False)
                | filtered_df["TRANSACTION_ID"]
                .astype(str)
                .str.contains(search_query, case=False, na=False)
            ]

        if ins_filter != "All":
            filtered_df = filtered_df[
                filtered_df["INSURANCE_TYPE"] == ins_filter
            ]

        # Display dataframe
        display_df = filtered_df[
            [
                "TRANSACTION_ID",
                "CUSTOMER_NAME",
                "INSURANCE_TYPE",
                "PREMIUM_AMOUNT",
                "CLAIM_AMOUNT",
                "INCIDENT_SEVERITY",
            ]
        ].copy()

        # Format currencies
        display_df["PREMIUM_AMOUNT"] = display_df["PREMIUM_AMOUNT"].map(
            "${:,.2f}".format
        )
        display_df["CLAIM_AMOUNT"] = display_df["CLAIM_AMOUNT"].map(
            "${:,.2f}".format
        )

        st.dataframe(display_df, use_container_width=True, hide_index=True)
        st.caption(f"Showing {len(display_df)} records.")

    def _render_investigation_view(self) -> None:
        """Render the detailed investigation panel for a specific claim."""
        st.subheader("🔍 Claim Case Investigation")

        df = self._agent._insurance_df
        claim_ids = sorted(list(df["TRANSACTION_ID"].astype(str).unique()))

        selected_id = st.selectbox(
            "Select TRANSACTION_ID to investigate:", claim_ids
        )

        if st.button("Run Digital Investigation Pipeline", type="primary"):
            with st.spinner(f"Analyzing claim {selected_id}..."):
                try:
                    result = self._agent.investigate_claim(selected_id)
                    self._render_investigation_panel(result)
                except Exception as e:
                    st.error(f"Investigation failed: {e}")

    def _render_investigation_panel(self, result: InvestigationResult) -> None:
        """Render the detailed investigation panel for a specific claim."""
        st.markdown("---")
        st.subheader(
            f"Case Dossier: {result.customer_name} (ID: {result.claim_id})"
        )

        # 1. Summary details cards
        c1, c2, c3 = st.columns(3)
        with c1:
            # Color indicator for risk level
            if result.risk_level == "LOW":
                level_color = "green"
            elif result.risk_level == "MEDIUM":
                level_color = "orange"
            else:
                level_color = "red"

            st.markdown(
                f'<div class="kpi-card">'
                f'<div class="kpi-num" style="color: {level_color};">{result.risk_level}</div>'
                f'<div class="kpi-label">Blended Risk Level</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f'<div class="kpi-card">'
                f'<div class="kpi-num">{result.risk_score:.2%}</div>'
                f'<div class="kpi-label">Blended Risk Score</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f'<div class="kpi-card">'
                f'<div class="kpi-num">{result.anomaly_score:.2%}</div>'
                f'<div class="kpi-label">ML Anomaly Score</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

        # 2. Flagged Evidence
        st.write("### 🚨 Flagged Evidence Statements")
        if result.evidence:
            for ev in result.evidence:
                if "critical anomaly" in ev.lower():
                    st.markdown(
                        f'<div class="critical-anomaly-block">⚠️ {ev}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div class="evidence-block">🔸 {ev}</div>',
                        unsafe_allow_html=True,
                    )
        else:
            st.info("No suspicious evidence indicators were flagged.")

        # 3. Narrative & Recommendation
        st.write("### ✍️ Investigator Narrative Report")
        st.markdown(result.agent_narrative)

        st.write("### 📌 Suggested Action Recommendation")
        st.markdown(
            f'<div class="adjuster-note"><strong>Adjuster Recommendation:</strong> {result.recommendation}</div>',
            unsafe_allow_html=True,
        )

        # 4. Downloads
        st.markdown("---")
        st.write("### 💾 Export Case Dossier")

        # Generate markdown string
        md_content = self._report_generator.generate_markdown_report(result)
        json_content = self._report_generator.generate_json_report(result)

        col1, col2 = st.columns(2)
        with col1:
            st.download_button(
                label="📥 Download Markdown Report",
                data=md_content,
                file_name=f"investigation_{result.claim_id}.md",
                mime="text/markdown",
            )
        with col2:
            st.download_button(
                label="📥 Download JSON Dossier",
                data=json.dumps(json_content, indent=4),
                file_name=f"investigation_{result.claim_id}.json",
                mime="application/json",
            )

    def _render_new_claim_form(self) -> None:
        """Render the form for submitting a new claim for analysis."""
        st.subheader("➕ Analyze New Claim Record")
        st.write(
            "Enter details manually to run the fraud detection engine in real-time."
        )

        with st.form("manual_claim_entry"):
            # Personal details
            st.markdown("##### 👤 Customer Profile Details")
            c1, c2, c3 = st.columns(3)
            with c1:
                customer_name = st.text_input("Customer Name:", "John Adjuster")
            with c2:
                age = st.number_input("Age:", min_value=18, max_value=120, value=35)
            with c3:
                employment = st.selectbox(
                    "Employment Status (Employed?):", ["Y", "N"]
                )

            c4, c5 = st.columns(2)
            with c4:
                tenure = st.number_input(
                    "Policy Tenure (Months):", min_value=0, max_value=600, value=24
                )
            with c5:
                family_members = st.number_input(
                    "Number of Family Members:", min_value=0, max_value=10, value=2
                )

            st.markdown("##### 📄 Policy & Claim Specifics")
            p1, p2, p3 = st.columns(3)
            with p1:
                ins_type = st.selectbox(
                    "Insurance Coverage Type:",
                    ["Motor", "Property", "Health", "Life", "Mobile", "Travel"],
                )
            with p2:
                premium = st.number_input(
                    "Premium Amount ($):", min_value=10.0, value=1200.0, step=50.0
                )
            with p3:
                claim_amount = st.number_input(
                    "Claim Amount ($):", min_value=10.0, value=15000.0, step=100.0
                )

            # Timeline
            t1, t2, t3 = st.columns(3)
            with t1:
                policy_eff = st.date_input(
                    "Policy Effective Date:", datetime(2025, 1, 1)
                )
            with t2:
                loss_dt = st.date_input("Loss Incident Date:", datetime(2025, 6, 1))
            with t3:
                report_dt = st.date_input("Claim Report Date:", datetime(2025, 6, 15))

            # Case details
            st.markdown("##### 🚨 Incident Specifics")
            i1, i2, i3 = st.columns(3)
            with i1:
                severity = st.selectbox(
                    "Incident Loss Severity:",
                    ["Minor Loss", "Major Loss", "Total Loss"],
                )
            with i2:
                hour = st.slider(
                    "Incident Hour of the Day (0-23):", 0, 23, 14
                )
            with i3:
                risk_seg = st.selectbox("Risk Segmentation Level:", ["M", "L", "H"])

            i4, i5 = st.columns(2)
            with i4:
                injury = st.selectbox("Any Injuries Reported?", [0, 1])
            with i5:
                police = st.selectbox("Police Report Available?", ["Y", "N"])

            # Setup entities
            st.markdown("##### 🏢 Agent & Vendor Details")
            e1, e2 = st.columns(2)
            with e1:
                agent_id = st.text_input("AGENT_ID (1-1200):", "1")
            with e2:
                vendor_id = st.text_input("VENDOR_ID (1-407):", "1")

            submit = st.form_submit_button(
                "Submit Claim for Investigation", type="primary"
            )

        if submit:
            # Build payload
            # Format dates to string to emulate CSV loading
            claim_payload = {
                "TRANSACTION_ID": f"MANUAL_{int(datetime.now().timestamp())}",
                "CUSTOMER_ID": "C_MANUAL",
                "CUSTOMER_NAME": customer_name,
                "AGE": age,
                "EMPLOYMENT_STATUS": employment,
                "TENURE": tenure,
                "NO_OF_FAMILY_MEMBERS": family_members,
                "INSURANCE_TYPE": ins_type,
                "PREMIUM_AMOUNT": premium,
                "CLAIM_AMOUNT": claim_amount,
                "POLICY_EFF_DT": pd.to_datetime(policy_eff),
                "LOSS_DT": pd.to_datetime(loss_dt),
                "REPORT_DT": pd.to_datetime(report_dt),
                "INCIDENT_SEVERITY": severity,
                "INCIDENT_HOUR_OF_THE_DAY": hour,
                "RISK_SEGMENTATION": risk_seg,
                "ANY_INJURY": int(injury),
                "POLICE_REPORT_AVAILABLE": 1 if police == "Y" else 0,
                "AGENT_ID": agent_id,
                "VENDOR_ID": vendor_id,
                "TXN_DATE_TIME": pd.to_datetime(datetime.now()),
                "POLICY_NUMBER": f"P_{int(datetime.now().timestamp())}",
                "ADDRESS_LINE1": "123 Main St",
                "CITY": "Metropolis",
                "STATE": "NY",
                "POSTAL_CODE": "10001",
            }

            with st.spinner("Executing fraud investigation pipeline..."):
                try:
                    # Convert to pd.Series
                    claim_row = pd.Series(claim_payload)
                    result = self._agent._run_pipeline(claim_row)
                    self._render_investigation_panel(result)
                except Exception as e:
                    st.error(f"Failed to process manual entry: {e}")

    def _render_batch_upload(self) -> None:
        """Render the view for uploading and analyzing a batch CSV claims dataset."""
        st.subheader("📤 Batch Claims CSV Uploader")
        st.write("Upload a custom insurance claims dataset file to run batch analysis.")

        uploaded_file = st.file_uploader(
            "Choose a claims CSV file:", type=["csv"]
        )

        if uploaded_file is not None:
            try:
                # Read CSV
                custom_df = pd.read_csv(uploaded_file)
                st.success("File uploaded successfully!")
                st.write("### Preview of uploaded dataset:")
                st.dataframe(custom_df.head(5), use_container_width=True)

                if st.button("Analyze Batch Dataset", type="primary"):
                    with st.spinner("Processing batch dataset claims..."):
                        # To validate dates, we replicate DataLoader's conversion
                        date_cols = [
                            "TXN_DATE_TIME",
                            "POLICY_EFF_DT",
                            "LOSS_DT",
                            "REPORT_DT",
                        ]
                        for col in date_cols:
                            if col in custom_df.columns:
                                custom_df[col] = pd.to_datetime(
                                    custom_df[col], errors="coerce"
                                )

                        # Replace the cached insurance dataframe temporarily to run batch lookups
                        orig_df = self._agent._insurance_df
                        self._agent._insurance_df = custom_df

                        try:
                            results = self._agent.investigate_all()

                            # Statistics
                            total_cases = len(results)
                            low = sum(1 for r in results if r.risk_level == "LOW")
                            med = sum(
                                1 for r in results if r.risk_level == "MEDIUM"
                            )
                            high = sum(
                                1 for r in results if r.risk_level == "HIGH"
                            )
                            crit = sum(
                                1 for r in results if r.risk_level == "CRITICAL"
                            )

                            st.write("### 📊 Analysis Summary Results")
                            col1, col2, col3, col4 = st.columns(4)
                            col1.metric("🟢 Low Risk Claims", low)
                            col2.metric("🟡 Medium Risk Claims", med)
                            col3.metric("🟠 High Risk Claims", high)
                            col4.metric("🔴 Critical Risk Claims", crit)

                            # Batch Markdown Report
                            batch_md = (
                                self._report_generator.generate_batch_report(
                                    results
                                )
                            )

                            st.write("### 📋 Combined Batch Report Dossier")
                            st.markdown(batch_md)

                            st.download_button(
                                label="📥 Download Batch Markdown Report",
                                data=batch_md,
                                file_name="batch_investigation_report.md",
                                mime="text/markdown",
                            )

                        finally:
                            # Restore original dataframe
                            self._agent._insurance_df = orig_df

            except Exception as e:
                st.error(f"Error parsing or analyzing dataset: {e}")
import json
