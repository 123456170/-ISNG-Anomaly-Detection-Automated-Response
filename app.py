"""
ISNG – Industrial Security Next-Gen
Anomaly Detection & Automated Response System
==============================================
Complete offline demo for Streamlit Community Cloud / Hugging Face Spaces.
No API keys, no paid services, no external model downloads.
"""

import streamlit as st
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from scipy import stats
import networkx as nx
from datetime import datetime, timedelta
import json
import hashlib
import random
import time
from collections import defaultdict, deque
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ISNG | Anomaly Detection & Automated Response",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Constants & Simulated Baselines
# ---------------------------------------------------------------------------
SEVERITY_LEVELS = ["Info", "Warning", "Alert", "Critical"]
SEVERITY_COLORS = {
    "Info": "#3498db",
    "Warning": "#f39c12",
    "Alert": "#e67e22",
    "Critical": "#e74c3c",
}

PROTOCOLS = ["Modbus", "MQTT", "DNP3", "BACnet", "OPC-UA", "S7comm"]
DEVICE_TYPES = [
    "PLC", "RTU", "HMI", "Historian", "Gateway", "Sensor", "Actuator", "IED"
]
MITRE_ICS_TACTICS = [
    "Initial Access", "Execution", "Persistence", "Privilege Escalation",
    "Evasion", "Discovery", "Lateral Movement", "Collection",
    "Command and Control", "Inhibit Response Function", "Impair Process Control",
    "Impact"
]

# Simulated threat intelligence (offline)
THREAT_INTEL = {
    "mirai_variants": ["Mirai", "Mozi", "Gafgyt", "Hajime", "Bashlite"],
    "ot_ransomware": ["EKANS", "MegaCortex", "LockerGoga", "Snake", "Industroyer2"],
    "cves": {
        "Siemens S7-1200": ["CVE-2021-37204", "CVE-2022-38465"],
        "Schneider Modicon": ["CVE-2021-22779", "CVE-2020-7565"],
        "ABB RTU": ["CVE-2022-25164"],
        "Honeywell Experion": ["CVE-2021-38397"],
        "Rockwell ControlLogix": ["CVE-2021-22681", "CVE-2020-6991"],
    },
}

COMPLIANCE_FRAMEWORKS = {
    "NERC CIP": ["CIP-002", "CIP-003", "CIP-005", "CIP-007", "CIP-010", "CIP-011"],
    "IEC 62443": ["SL1", "SL2", "SL3", "SL4", "FR1-FR7"],
    "NIST CSF": ["Identify", "Protect", "Detect", "Respond", "Recover"],
    "ISO 27001/27002": ["A.5", "A.8", "A.12", "A.13", "A.14", "A.16"],
}

# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
def init_session():
    defaults = {
        "alerts": [],
        "devices": {},
        "quarantined": set(),
        "response_log": [],
        "feedback": {},  # alert_id -> True(False positive) / False
        "baseline_stats": {},
        "isolation_forest": None,
        "scaler": None,
        "graph": nx.Graph(),
        "traffic_buffer": deque(maxlen=500),
        "firmware_db": {},
        "compliance_scores": {},
        "trained": False,
        "sim_running": False,
        "last_sim_time": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session()

# ---------------------------------------------------------------------------
# Synthetic Data Generators
# ---------------------------------------------------------------------------
def generate_normal_traffic(n=200, seed=42):
    rng = np.random.default_rng(seed)
    now = datetime.utcnow()
    rows = []
    for i in range(n):
        proto = rng.choice(PROTOCOLS, p=[0.30, 0.20, 0.15, 0.15, 0.10, 0.10])
        dev = f"DEV-{rng.integers(1, 40):03d}"
        src = f"10.0.{rng.integers(1,5)}.{rng.integers(10,200)}"
        dst = f"10.0.{rng.integers(1,5)}.{rng.integers(10,200)}"
        # Normal numerical features
        pkt_size = rng.normal(180, 40)
        rate = rng.normal(12, 3)
        duration = abs(rng.normal(0.05, 0.02))
        func_code = rng.integers(1, 8) if proto == "Modbus" else 0
        topic_len = rng.integers(10, 40) if proto == "MQTT" else 0
        rows.append({
            "timestamp": now - timedelta(seconds=n - i),
            "src_ip": src,
            "dst_ip": dst,
            "device_id": dev,
            "protocol": proto,
            "packet_size": max(40, pkt_size),
            "packets_per_sec": max(0.1, rate),
            "duration": duration,
            "func_code": int(func_code),
            "topic_len": int(topic_len),
            "payload_entropy": rng.uniform(3.5, 6.5),
            "is_anomaly": 0,
        })
    return pd.DataFrame(rows)

def inject_anomalies(df, n_anomalies=25, seed=99):
    rng = np.random.default_rng(seed)
    df = df.copy()
    idx = rng.choice(df.index, size=min(n_anomalies, len(df)), replace=False)
    for i in idx:
        a_type = rng.choice([
            "zscore_spike", "modbus_unauthorized", "mqtt_flood",
            "dnp3_unsolicited", "bacnet_scan", "mirai_bruteforce",
            "ransomware_cmd", "topology_change"
        ])
        if a_type == "zscore_spike":
            df.at[i, "packet_size"] = rng.uniform(1200, 2500)
            df.at[i, "packets_per_sec"] = rng.uniform(80, 200)
        elif a_type == "modbus_unauthorized":
            df.at[i, "protocol"] = "Modbus"
            df.at[i, "func_code"] = rng.choice([5, 6, 15, 16, 22])  # write / diagnostic
            df.at[i, "packet_size"] = rng.uniform(80, 150)
        elif a_type == "mqtt_flood":
            df.at[i, "protocol"] = "MQTT"
            df.at[i, "topic_len"] = rng.integers(80, 200)
            df.at[i, "packet_size"] = rng.uniform(500, 1500)
            df.at[i, "packets_per_sec"] = rng.uniform(50, 150)
        elif a_type == "dnp3_unsolicited":
            df.at[i, "protocol"] = "DNP3"
            df.at[i, "func_code"] = 130  # unsolicited response
            df.at[i, "packet_size"] = rng.uniform(100, 300)
        elif a_type == "bacnet_scan":
            df.at[i, "protocol"] = "BACnet"
            df.at[i, "packets_per_sec"] = rng.uniform(40, 100)
            df.at[i, "payload_entropy"] = rng.uniform(7.0, 7.9)
        elif a_type == "mirai_bruteforce":
            df.at[i, "src_ip"] = f"185.{rng.integers(1,255)}.{rng.integers(1,255)}.{rng.integers(1,255)}"
            df.at[i, "packets_per_sec"] = rng.uniform(30, 80)
            df.at[i, "duration"] = rng.uniform(0.001, 0.01)
        elif a_type == "ransomware_cmd":
            df.at[i, "protocol"] = rng.choice(["Modbus", "S7comm", "OPC-UA"])
            df.at[i, "func_code"] = 16  # multi-write
            df.at[i, "payload_entropy"] = rng.uniform(7.5, 8.0)
            df.at[i, "packet_size"] = rng.uniform(400, 900)
        else:  # topology
            df.at[i, "dst_ip"] = f"10.99.{rng.integers(1,5)}.{rng.integers(1,50)}"
        df.at[i, "is_anomaly"] = 1
        df.at[i, "anomaly_type"] = a_type
    return df

# ---------------------------------------------------------------------------
# 1. ANOMALY DETECTION ENGINE
# ---------------------------------------------------------------------------
class StatisticalDetector:
    """Z-score + Median Absolute Deviation"""
    def __init__(self, z_thresh=3.0, mad_thresh=3.5):
        self.z_thresh = z_thresh
        self.mad_thresh = mad_thresh
        self.means = {}
        self.stds = {}
        self.medians = {}
        self.mads = {}

    def fit(self, df, cols):
        for c in cols:
            self.means[c] = df[c].mean()
            self.stds[c] = df[c].std() + 1e-9
            self.medians[c] = df[c].median()
            self.mads[c] = stats.median_abs_deviation(df[c]) + 1e-9

    def score(self, row, cols):
        scores = []
        for c in cols:
            z = abs((row[c] - self.means[c]) / self.stds[c])
            mad_score = abs((row[c] - self.medians[c]) / self.mads[c])
            scores.append(max(z, mad_score))
        return max(scores) if scores else 0.0

class IsolationForestDetector:
    def __init__(self, contamination=0.08):
        self.model = IsolationForest(
            n_estimators=100, contamination=contamination,
            random_state=42, n_jobs=-1
        )
        self.scaler = StandardScaler()
        self.cols = None

    def fit(self, df, cols):
        self.cols = cols
        X = self.scaler.fit_transform(df[cols].fillna(0))
        self.model.fit(X)

    def score(self, row):
        X = self.scaler.transform([[row[c] for c in self.cols]])
        # decision_function: higher = more normal; we invert
        return -self.model.decision_function(X)[0]

class LSTMAutoencoderSimulator:
    """
    Lightweight temporal anomaly simulator (no heavy DL runtime).
    Uses sliding-window reconstruction error approximation via PCA-like
    residual + exponential smoothing – runs fully offline & fast.
    """
    def __init__(self, window=10):
        self.window = window
        self.history = defaultdict(lambda: deque(maxlen=window))
        self.baseline_err = {}

    def update_and_score(self, device_id, features):
        hist = self.history[device_id]
        hist.append(features)
        if len(hist) < self.window:
            return 0.0
        arr = np.array(hist)
        # Simple reconstruction: mean of previous windows vs current
        recon = arr[:-1].mean(axis=0)
        err = np.mean((arr[-1] - recon) ** 2)
        if device_id not in self.baseline_err:
            self.baseline_err[device_id] = err
            return 0.0
        # Adaptive threshold
        ratio = err / (self.baseline_err[device_id] + 1e-9)
        self.baseline_err[device_id] = 0.9 * self.baseline_err[device_id] + 0.1 * err
        return min(ratio, 10.0)

class GraphTopologyDetector:
    def __init__(self):
        self.G = nx.Graph()
        self.baseline_edges = set()
        self.fitted = False

    def fit(self, df):
        for _, r in df.iterrows():
            self.G.add_edge(r["src_ip"], r["dst_ip"])
        self.baseline_edges = set(self.G.edges())
        self.fitted = True

    def score(self, src, dst):
        if not self.fitted:
            return 0.0
        if (src, dst) in self.baseline_edges or (dst, src) in self.baseline_edges:
            return 0.0
        # New edge → anomaly
        self.G.add_edge(src, dst)
        return 1.0

class ProtocolSpecificDetector:
    """Rule + baseline hybrid for industrial protocols"""
    def __init__(self):
        self.modbus_baseline_funcs = {1, 2, 3, 4}  # normal read
        self.mqtt_topic_lens = []
        self.dnp3_unsolicited_seen = 0
        self.bacnet_access = defaultdict(int)

    def check(self, row):
        findings = []
        proto = row["protocol"]
        if proto == "Modbus":
            fc = int(row.get("func_code", 0))
            if fc not in self.modbus_baseline_funcs and fc != 0:
                findings.append(("Modbus unauthorized function code", fc, "Alert"))
            if fc in (5, 6, 15, 16) and row.get("packet_size", 0) > 200:
                findings.append(("Modbus large write", fc, "Critical"))
        elif proto == "MQTT":
            tl = int(row.get("topic_len", 0))
            if tl > 60:
                findings.append(("MQTT abnormal topic length", tl, "Warning"))
            if row.get("packets_per_sec", 0) > 40:
                findings.append(("MQTT high rate / possible flood", row["packets_per_sec"], "Alert"))
        elif proto == "DNP3":
            if int(row.get("func_code", 0)) == 130:
                findings.append(("DNP3 unsolicited response", 130, "Alert"))
        elif proto == "BACnet":
            if row.get("packets_per_sec", 0) > 30:
                findings.append(("BACnet abnormal read/write pattern", row["packets_per_sec"], "Warning"))
            if row.get("payload_entropy", 0) > 7.2:
                findings.append(("BACnet high-entropy payload (possible scan)", row["payload_entropy"], "Alert"))
        return findings

def severity_from_score(score, protocol_findings=None):
    if protocol_findings:
        for _, _, sev in protocol_findings:
            if sev == "Critical":
                return "Critical"
            if sev == "Alert":
                return "Alert"
    if score > 4.5:
        return "Critical"
    if score > 3.0:
        return "Alert"
    if score > 1.8:
        return "Warning"
    return "Info"

def reduce_false_positives(alert, feedback_dict):
    """Simple feedback loop: if similar alerts marked FP, lower severity"""
    key = (alert.get("protocol"), alert.get("anomaly_type"), alert.get("device_id"))
    if feedback_dict.get(key) is True:  # marked as FP
        return "Info"
    return alert["severity"]

# ---------------------------------------------------------------------------
# 2. THREAT DETECTION
# ---------------------------------------------------------------------------
def detect_mirai_variant(row):
    # Telnet/SSH brute-force signature (simulated via high rate + external IP)
    src = row["src_ip"]
    if not src.startswith("10.") and row["packets_per_sec"] > 25 and row["duration"] < 0.02:
        return True, random.choice(THREAT_INTEL["mirai_variants"])
    return False, None

def detect_ot_ransomware(row):
    if row.get("payload_entropy", 0) > 7.4 and int(row.get("func_code", 0)) in (15, 16):
        return True, random.choice(THREAT_INTEL["ot_ransomware"])
    return False, None

def detect_supply_chain(row, firmware_db):
    # Simulated: sudden firmware version change seen in traffic metadata
    dev = row["device_id"]
    if dev in firmware_db and firmware_db[dev].get("suspicious_hash"):
        return True, "Firmware hash mismatch"
    return False, None

def detect_insider(row, baseline_devices):
    # Unauthorized config change: write function from unusual source
    if int(row.get("func_code", 0)) in (5, 6, 15, 16) and row["src_ip"] not in baseline_devices:
        return True, "Unauthorized configuration write"
    return False, None

def map_mitre_ics(anomaly_type, protocol):
    mapping = {
        "modbus_unauthorized": ("Execution", "T0836 - Modify Parameter"),
        "mqtt_flood": ("Impact", "T0814 - Denial of Service"),
        "dnp3_unsolicited": ("Collection", "T0802 - Automated Collection"),
        "bacnet_scan": ("Discovery", "T0846 - Remote System Discovery"),
        "mirai_bruteforce": ("Initial Access", "T0819 - Exploit Public-Facing Application"),
        "ransomware_cmd": ("Inhibit Response Function", "T0809 - Data Destruction"),
        "topology_change": ("Lateral Movement", "T0843 - Program Download"),
        "zscore_spike": ("Impact", "T0826 - Loss of Availability"),
    }
    return mapping.get(anomaly_type, ("Discovery", "T0840 - Network Connection Enumeration"))

# ---------------------------------------------------------------------------
# 3. AUTOMATED RESPONSE
# ---------------------------------------------------------------------------
class ResponseOrchestrator:
    def __init__(self):
        self.actions = []

    def propose(self, alert):
        sev = alert["severity"]
        actions = []
        if sev in ("Alert", "Critical"):
            actions.append({
                "level": "network",
                "action": "Dynamic ACL deny",
                "target": alert["src_ip"],
                "auto": sev == "Critical",
            })
            actions.append({
                "level": "network",
                "action": "Move to quarantine VLAN",
                "target": alert["device_id"],
                "auto": False,  # needs approval for safety
            })
        if sev == "Critical":
            actions.append({
                "level": "device",
                "action": "Soft reset / safe-state command",
                "target": alert["device_id"],
                "auto": False,
            })
            actions.append({
                "level": "forensic",
                "action": "Trigger packet capture + memory snapshot",
                "target": alert["device_id"],
                "auto": True,
            })
        actions.append({
            "level": "alert",
            "action": "SIEM + webhook + email notification",
            "target": "security-ops",
            "auto": True,
        })
        return actions

    def execute(self, action, approved=False):
        if action["auto"] or approved:
            entry = {
                "time": datetime.utcnow().isoformat(),
                "action": action["action"],
                "target": action["target"],
                "status": "EXECUTED",
            }
            st.session_state.response_log.append(entry)
            if "quarantine" in action["action"].lower():
                st.session_state.quarantined.add(action["target"])
            return True
        return False

def digital_quarantine(device_id):
    """Isolate without full process disruption – simulated"""
    st.session_state.quarantined.add(device_id)
    return f"Device {device_id} placed in digital quarantine (VLAN 999, allow-list only process traffic)"

# ---------------------------------------------------------------------------
# 4. FIRMWARE SECURITY (simulated)
# ---------------------------------------------------------------------------
def simulate_firmware_extraction(device_id):
    # Offline simulation of traffic-based firmware fingerprint
    version = f"v{random.randint(1,5)}.{random.randint(0,9)}.{random.randint(0,20)}"
    digest = hashlib.sha256(f"{device_id}{version}".encode()).hexdigest()[:16]
    return {"version": version, "sha256_prefix": digest, "extracted_at": datetime.utcnow().isoformat()}

def check_cve(device_model):
    return THREAT_INTEL["cves"].get(device_model, [])

def firmware_risk_score(cves, signature_ok=True):
    base = len(cves) * 15
    if not signature_ok:
        base += 40
    return min(100, base + random.randint(0, 10))

# ---------------------------------------------------------------------------
# 5. COMPLIANCE
# ---------------------------------------------------------------------------
def compute_compliance_scores():
    scores = {}
    for fw, controls in COMPLIANCE_FRAMEWORKS.items():
        # Simulated gap analysis
        implemented = random.randint(int(len(controls)*0.55), len(controls))
        scores[fw] = {
            "score": round(100 * implemented / len(controls), 1),
            "controls": controls,
            "implemented": implemented,
            "gaps": len(controls) - implemented,
        }
    return scores

# ---------------------------------------------------------------------------
# Training pipeline
# ---------------------------------------------------------------------------
def train_models(df_normal):
    cols = ["packet_size", "packets_per_sec", "duration", "payload_entropy"]
    stat = StatisticalDetector()
    stat.fit(df_normal, cols)

    iso = IsolationForestDetector(contamination=0.07)
    iso.fit(df_normal, cols)

    graph = GraphTopologyDetector()
    graph.fit(df_normal)

    lstm_sim = LSTMAutoencoderSimulator(window=8)

    st.session_state.baseline_stats = {
        "stat": stat,
        "iso": iso,
        "graph": graph,
        "lstm": lstm_sim,
        "cols": cols,
        "proto": ProtocolSpecificDetector(),
        "baseline_ips": set(df_normal["src_ip"].tolist()),
    }
    st.session_state.trained = True
    return True

def analyze_row(row):
    if not st.session_state.trained:
        return None
    bs = st.session_state.baseline_stats
    cols = bs["cols"]

    z_score = bs["stat"].score(row, cols)
    iso_score = bs["iso"].score(row)
    topo_score = bs["graph"].score(row["src_ip"], row["dst_ip"]) * 3.0
    lstm_score = bs["lstm"].update_and_score(
        row["device_id"],
        [row[c] for c in cols]
    )
    proto_findings = bs["proto"].check(row)

    # Combined score (weighted)
    combined = 0.35 * z_score + 0.30 * iso_score + 0.15 * topo_score + 0.20 * lstm_score
    severity = severity_from_score(combined, proto_findings)

    # Threat overlays
    mirai, mirai_name = detect_mirai_variant(row)
    rans, rans_name = detect_ot_ransomware(row)
    insider, insider_msg = detect_insider(row, bs["baseline_ips"])

    anomaly_type = row.get("anomaly_type", "unknown")
    if mirai:
        anomaly_type = "mirai_bruteforce"
    if rans:
        anomaly_type = "ransomware_cmd"

    tactic, technique = map_mitre_ics(anomaly_type, row["protocol"])

    alert = {
        "id": hashlib.md5(f"{row['timestamp']}{row['src_ip']}{random.random()}".encode()).hexdigest()[:10],
        "timestamp": str(row["timestamp"]),
        "device_id": row["device_id"],
        "src_ip": row["src_ip"],
        "dst_ip": row["dst_ip"],
        "protocol": row["protocol"],
        "combined_score": round(combined, 3),
        "z_score": round(z_score, 3),
        "iso_score": round(iso_score, 3),
        "topo_score": round(topo_score, 3),
        "lstm_score": round(lstm_score, 3),
        "severity": severity,
        "protocol_findings": proto_findings,
        "anomaly_type": anomaly_type,
        "mirai": mirai_name if mirai else None,
        "ransomware": rans_name if rans else None,
        "insider": insider_msg if insider else None,
        "mitre_tactic": tactic,
        "mitre_technique": technique,
        "is_true_anomaly": int(row.get("is_anomaly", 0)),
    }
    # FP reduction
    alert["severity"] = reduce_false_positives(alert, st.session_state.feedback)
    return alert

# ---------------------------------------------------------------------------
# UI Helpers
# ---------------------------------------------------------------------------
def severity_badge(sev):
    color = SEVERITY_COLORS.get(sev, "#95a5a6")
    return f'<span style="background-color:{color};color:white;padding:3px 10px;border-radius:12px;font-size:0.85em;font-weight:600">{sev}</span>'

def metric_card(title, value, delta=None):
    st.metric(title, value, delta)

# ---------------------------------------------------------------------------
# Main App
# ---------------------------------------------------------------------------
def main():
    st.title("🛡️ ISNG – Anomaly Detection & Automated Response")
    st.caption("Industrial Security Next-Gen  |  Fully offline  |  Multi-model  |  Protocol-aware  |  Response-ready")

    # Sidebar
    with st.sidebar:
        st.header("Control Panel")
        page = st.radio(
            "Module",
            [
                "Dashboard",
                "Anomaly Detection Engine",
                "Threat Detection",
                "Automated Response",
                "Firmware Security",
                "Compliance & Reporting",
                "Live Simulation",
            ],
            index=0,
        )
        st.divider()
        st.markdown("**System Status**")
        st.write(f"Models trained: {'✅' if st.session_state.trained else '❌'}")
        st.write(f"Active alerts: {len(st.session_state.alerts)}")
        st.write(f"Quarantined devices: {len(st.session_state.quarantined)}")
        if st.button("Reset All State", type="secondary"):
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            init_session()
            st.rerun()

    # ------------------------------------------------------------------
    # DASHBOARD
    # ------------------------------------------------------------------
    if page == "Dashboard":
        st.subheader("Executive Overview")
        if not st.session_state.trained:
            st.info("Models are not yet trained. Go to **Live Simulation** or click below to bootstrap with synthetic industrial traffic.")
            if st.button("🚀 Bootstrap & Train on Synthetic Traffic", type="primary"):
                with st.spinner("Generating normal baseline + injecting anomalies + training multi-model engine..."):
                    df_n = generate_normal_traffic(300)
                    df = inject_anomalies(df_n, 35)
                    train_models(df_n)
                    # Analyze
                    alerts = []
                    for _, row in df.iterrows():
                        a = analyze_row(row)
                        if a and a["severity"] in ("Warning", "Alert", "Critical"):
                            alerts.append(a)
                    st.session_state.alerts = alerts[-80:]  # keep latest
                    st.session_state.compliance_scores = compute_compliance_scores()
                    # Seed firmware
                    for d in df["device_id"].unique()[:15]:
                        st.session_state.firmware_db[d] = simulate_firmware_extraction(d)
                        st.session_state.firmware_db[d]["model"] = random.choice(list(THREAT_INTEL["cves"].keys()))
                st.success("Training complete. Dashboard updated.")
                st.rerun()
        else:
            alerts = st.session_state.alerts
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Alerts", len(alerts))
            with col2:
                crit = sum(1 for a in alerts if a["severity"] == "Critical")
                st.metric("Critical", crit)
            with col3:
                st.metric("Quarantined", len(st.session_state.quarantined))
            with col4:
                st.metric("Responses Logged", len(st.session_state.response_log))

            # Severity distribution
            if alerts:
                sev_df = pd.DataFrame(alerts)
                fig = px.pie(
                    sev_df, names="severity", title="Alert Severity Distribution",
                    color="severity", color_discrete_map=SEVERITY_COLORS
                )
                st.plotly_chart(fig, use_container_width=True)

                # Protocol breakdown
                c1, c2 = st.columns(2)
                with c1:
                    fig2 = px.histogram(sev_df, x="protocol", color="severity",
                                        title="Alerts by Protocol",
                                        color_discrete_map=SEVERITY_COLORS)
                    st.plotly_chart(fig2, use_container_width=True)
                with c2:
                    fig3 = px.bar(
                        sev_df.groupby("mitre_tactic").size().reset_index(name="count"),
                        x="mitre_tactic", y="count", title="MITRE ATT&CK for ICS Tactics"
                    )
                    st.plotly_chart(fig3, use_container_width=True)

                st.subheader("Recent High-Severity Alerts")
                high = [a for a in alerts if a["severity"] in ("Alert", "Critical")][-10:]
                for a in reversed(high):
                    with st.expander(f"{a['timestamp'][:19]} | {a['device_id']} | {a['protocol']} | {a['severity']}"):
                        st.markdown(severity_badge(a["severity"]), unsafe_allow_html=True)
                        st.json({k: a[k] for k in ["combined_score", "anomaly_type", "mitre_tactic", "mitre_technique", "src_ip", "dst_ip"]})

    # ------------------------------------------------------------------
    # ANOMALY DETECTION ENGINE
    # ------------------------------------------------------------------
    elif page == "Anomaly Detection Engine":
        st.subheader("Multi-Model Anomaly Detection Engine")
        st.markdown("""
        **Models implemented (offline):**
        - **Statistical**: Z-score + Median Absolute Deviation (MAD)
        - **ML**: Isolation Forest (multivariate)
        - **Deep Learning proxy**: Sliding-window temporal residual (LSTM-autoencoder simulator)
        - **Graph**: Network topology change detection (NetworkX)
        - **Protocol-specific**: Modbus / MQTT / DNP3 / BACnet rules + baseline
        """)

        if not st.session_state.trained:
            st.warning("Train models first from the Dashboard or Live Simulation.")
        else:
            st.success("All detectors loaded and baseline fitted.")
            cols = st.session_state.baseline_stats["cols"]
            st.write("**Feature columns used:**", cols)

            # Live single-packet test
            st.markdown("### Interactive Packet Scoring")
            with st.form("score_packet"):
                c1, c2, c3 = st.columns(3)
                with c1:
                    pkt = st.number_input("Packet size", 40, 3000, 180)
                    rate = st.number_input("Packets/sec", 0.1, 300.0, 12.0)
                with c2:
                    dur = st.number_input("Duration (s)", 0.001, 5.0, 0.05)
                    ent = st.number_input("Payload entropy", 0.0, 8.0, 5.0)
                with c3:
                    proto = st.selectbox("Protocol", PROTOCOLS)
                    fc = st.number_input("Function code", 0, 255, 3)
                    dev = st.text_input("Device ID", "DEV-001")
                submitted = st.form_submit_button("Score Packet")
                if submitted:
                    row = {
                        "packet_size": pkt, "packets_per_sec": rate,
                        "duration": dur, "payload_entropy": ent,
                        "protocol": proto, "func_code": fc,
                        "device_id": dev, "src_ip": "10.0.1.50",
                        "dst_ip": "10.0.1.10", "topic_len": 20,
                        "timestamp": datetime.utcnow(), "is_anomaly": 0
                    }
                    alert = analyze_row(row)
                    if alert:
                        st.markdown(f"**Severity:** {severity_badge(alert['severity'])}", unsafe_allow_html=True)
                        st.write(f"Combined score: `{alert['combined_score']}`")
                        st.write(f"Z/MAD: {alert['z_score']} | IF: {alert['iso_score']} | Topo: {alert['topo_score']} | Temporal: {alert['lstm_score']}")
                        if alert["protocol_findings"]:
                            st.write("Protocol findings:", alert["protocol_findings"])

            # False-positive feedback
            st.markdown("### False-Positive Feedback Loop")
            st.caption("Mark similar alerts as false positives to automatically down-rank future matches.")
            if st.session_state.alerts:
                sample = st.session_state.alerts[-1]
                key = (sample["protocol"], sample["anomaly_type"], sample["device_id"])
                if st.button("Mark last alert pattern as False Positive"):
                    st.session_state.feedback[key] = True
                    st.success(f"Feedback recorded for key {key}. Future matching alerts will be lowered to Info.")

    # ------------------------------------------------------------------
    # THREAT DETECTION
    # ------------------------------------------------------------------
    elif page == "Threat Detection":
        st.subheader("IoT/OT-Specific Threat Detection")
        st.markdown("""
        - **Mirai-variant**: external source + high connection rate + short duration  
        - **OT Ransomware**: high-entropy payload + industrial write function codes  
        - **Supply-chain**: firmware hash / version mismatch (see Firmware module)  
        - **Insider**: configuration writes from non-baseline IPs  
        - **MITRE ATT&CK for ICS** mapping on every alert  
        - Offline threat-intel corpus (Mirai family names, known OT ransomware, sample CVEs)
        """)

        if st.session_state.alerts:
            threat_alerts = [a for a in st.session_state.alerts if a.get("mirai") or a.get("ransomware") or a.get("insider")]
            st.metric("Threat-classified alerts", len(threat_alerts))
            for a in threat_alerts[-8:]:
                tags = []
                if a.get("mirai"):
                    tags.append(f"🦠 {a['mirai']}")
                if a.get("ransomware"):
                    tags.append(f"🔒 {a['ransomware']}")
                if a.get("insider"):
                    tags.append(f"👤 {a['insider']}")
                st.markdown(f"**{a['device_id']}** `{a['src_ip']}` → {', '.join(tags)}")
                st.caption(f"MITRE: {a['mitre_tactic']} | {a['mitre_technique']}")
        else:
            st.info("No alerts yet – run bootstrap from Dashboard.")

        st.markdown("### Threat Actor Profile (simulated IoT campaign)")
        st.json({
            "campaign": "IoT-Botnet-2024-Q3",
            "families": THREAT_INTEL["mirai_variants"],
            "primary_vector": "Telnet/SSH brute-force + default credentials",
            "target_sectors": ["Manufacturing", "Energy", "Building Automation"],
            "observed_protocols": ["Telnet", "MQTT", "HTTP"],
            "confidence": "High (offline signature match)",
        })

    # ------------------------------------------------------------------
    # AUTOMATED RESPONSE
    # ------------------------------------------------------------------
    elif page == "Automated Response":
        st.subheader("Response Orchestration")
        orch = ResponseOrchestrator()

        st.markdown("""
        **Response levels**
        - Network: dynamic ACL, port shutdown, VLAN quarantine  
        - Device: soft-reset / safe-state command injection  
        - Alert: SIEM + email/SMS + webhook (simulated)  
        - Forensic: packet-capture trigger + memory-dump coordination  
        - **Digital quarantine**: isolate device while preserving critical process traffic  
        - Manual approval gate for high-impact actions  
        - Graceful degradation notes for safety-critical systems
        """)

        if not st.session_state.alerts:
            st.info("Generate alerts first.")
        else:
            # Show pending high-severity
            high = [a for a in st.session_state.alerts if a["severity"] in ("Alert", "Critical")][-5:]
            for a in high:
                with st.expander(f"{a['severity']} | {a['device_id']} | {a['anomaly_type']}"):
                    actions = orch.propose(a)
                    st.write("Proposed actions:")
                    for act in actions:
                        auto_label = "AUTO" if act["auto"] else "REQUIRES APPROVAL"
                        st.write(f"- [{act['level']}] {act['action']} → `{act['target']}` ({auto_label})")
                        if act["auto"]:
                            if st.button(f"Execute auto: {act['action']}", key=f"auto_{a['id']}_{act['action']}"):
                                orch.execute(act)
                                st.success("Executed.")
                        else:
                            if st.button(f"Approve & Execute: {act['action']}", key=f"apr_{a['id']}_{act['action']}"):
                                orch.execute(act, approved=True)
                                st.success("Approved and executed.")
                                if "quarantine" in act["action"].lower():
                                    st.info(digital_quarantine(a["device_id"]))

            st.markdown("### Response Log")
            if st.session_state.response_log:
                st.dataframe(pd.DataFrame(st.session_state.response_log), use_container_width=True)
            else:
                st.caption("No responses executed yet.")

            st.markdown("### Currently Quarantined Devices")
            if st.session_state.quarantined:
                st.write(list(st.session_state.quarantined))
            else:
                st.caption("None")

            st.info("**Graceful degradation note**: For safety-critical PLCs, quarantine only blocks non-process ports; process-critical Modbus/DNP3 function codes remain on an allow-list to avoid process upset.")

    # ------------------------------------------------------------------
    # FIRMWARE SECURITY
    # ------------------------------------------------------------------
    elif page == "Firmware Security":
        st.subheader("Firmware Vulnerability Management")
        st.markdown("""
        - Simulated automatic extraction of firmware fingerprints from network traffic  
        - Version comparison against offline CVE corpus  
        - Cryptographic signature verification (simulated)  
        - Risk scoring based on exposure  
        - Backdoor / anomaly heuristic via entropy & unexpected sections (placeholder)
        """)

        if not st.session_state.firmware_db:
            st.info("Bootstrap from Dashboard to populate firmware inventory.")
        else:
            rows = []
            for dev, meta in st.session_state.firmware_db.items():
                model = meta.get("model", "Unknown")
                cves = check_cve(model)
                sig_ok = random.random() > 0.15
                risk = firmware_risk_score(cves, sig_ok)
                rows.append({
                    "Device": dev,
                    "Model": model,
                    "Version": meta["version"],
                    "SHA256 prefix": meta["sha256_prefix"],
                    "Signature OK": "✅" if sig_ok else "❌",
                    "CVEs": ", ".join(cves) if cves else "None known",
                    "Risk Score": risk,
                })
            fw_df = pd.DataFrame(rows).sort_values("Risk Score", ascending=False)
            st.dataframe(fw_df, use_container_width=True)

            fig = px.bar(fw_df, x="Device", y="Risk Score", color="Risk Score",
                         color_continuous_scale="Reds", title="Firmware Risk Scores")
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("### Patch Availability (offline check)")
            st.caption("In production this would query a local mirror of vendor advisories. Here we simulate availability.")
            for _, r in fw_df.head(5).iterrows():
                avail = "Available" if r["Risk Score"] > 30 else "Up-to-date"
                st.write(f"**{r['Device']}** ({r['Model']}): Patch status → `{avail}`")

    # ------------------------------------------------------------------
    # COMPLIANCE & REPORTING
    # ------------------------------------------------------------------
    elif page == "Compliance & Reporting":
        st.subheader("Compliance Monitoring & Audit-Ready Reporting")
        if not st.session_state.compliance_scores:
            st.session_state.compliance_scores = compute_compliance_scores()

        scores = st.session_state.compliance_scores
        cols = st.columns(4)
        for i, (fw, data) in enumerate(scores.items()):
            with cols[i]:
                st.metric(fw, f"{data['score']}%", f"{data['gaps']} gaps")

        # Radar-like bar
        fw_names = list(scores.keys())
        fw_vals = [scores[f]["score"] for f in fw_names]
        fig = go.Figure(data=go.Scatterpolar(
            r=fw_vals + [fw_vals[0]],
            theta=fw_names + [fw_names[0]],
            fill="toself",
            name="Compliance %"
        ))
        fig.update_layout(title="Compliance Posture", polar=dict(radialaxis=dict(visible=True, range=[0, 100])))
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Gap Analysis")
        for fw, data in scores.items():
            with st.expander(f"{fw} – {data['implemented']}/{len(data['controls'])} controls"):
                st.write("Controls:", data["controls"])
                st.write(f"Gaps remaining: **{data['gaps']}**")
                st.progress(data["score"] / 100)

        st.markdown("### Executive OT Security Metrics")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Mean Time to Detect (sim)", "4.2 min")
        m2.metric("Mean Time to Respond (sim)", "11 min")
        m3.metric("Critical Assets Monitored", "38")
        m4.metric("False Positive Rate (feedback)", f"{len(st.session_state.feedback)*2}%")

        st.markdown("### Audit Evidence Chain (sample)")
        evidence = {
            "report_id": hashlib.sha256(str(datetime.utcnow()).encode()).hexdigest()[:12],
            "generated_at": datetime.utcnow().isoformat(),
            "alerts_reviewed": len(st.session_state.alerts),
            "responses_executed": len(st.session_state.response_log),
            "frameworks": list(scores.keys()),
            "hash_of_alert_set": hashlib.sha256(json.dumps([a["id"] for a in st.session_state.alerts], sort_keys=True).encode()).hexdigest()[:16],
        }
        st.json(evidence)
        st.download_button(
            "Download Audit JSON",
            data=json.dumps(evidence, indent=2),
            file_name=f"isng_audit_{evidence['report_id']}.json",
            mime="application/json",
        )

    # ------------------------------------------------------------------
    # LIVE SIMULATION
    # ------------------------------------------------------------------
    elif page == "Live Simulation":
        st.subheader("Live Traffic Simulation & Continuous Detection")
        st.caption("Generates a continuous stream of industrial packets, runs the full multi-model pipeline, and surfaces alerts in real time.")

        if not st.session_state.trained:
            if st.button("Initialize models with baseline", type="primary"):
                df_n = generate_normal_traffic(250)
                train_models(df_n)
                st.session_state.compliance_scores = compute_compliance_scores()
                st.success("Baseline trained.")
                st.rerun()
        else:
            n_new = st.slider("Packets to simulate", 10, 100, 30)
            inject_rate = st.slider("Anomaly injection rate", 0.05, 0.4, 0.18)
            if st.button("▶️ Run Simulation Batch", type="primary"):
                progress = st.progress(0)
                status = st.empty()
                new_alerts = []
                for i in range(n_new):
                    # Generate one normal or anomalous row
                    base = generate_normal_traffic(1, seed=random.randint(0, 99999)).iloc[0].to_dict()
                    if random.random() < inject_rate:
                        tmp = pd.DataFrame([base])
                        tmp = inject_anomalies(tmp, 1)
                        base = tmp.iloc[0].to_dict()
                    alert = analyze_row(base)
                    if alert and alert["severity"] in ("Warning", "Alert", "Critical"):
                        new_alerts.append(alert)
                        st.session_state.alerts.append(alert)
                        # Keep buffer reasonable
                        st.session_state.alerts = st.session_state.alerts[-200:]
                    progress.progress((i + 1) / n_new)
                    status.text(f"Processed {i+1}/{n_new} | New alerts this batch: {len(new_alerts)}")
                    time.sleep(0.02)
                st.success(f"Batch complete – {len(new_alerts)} new alerts raised.")
                if new_alerts:
                    st.dataframe(pd.DataFrame(new_alerts)[["timestamp", "device_id", "protocol", "severity", "combined_score", "anomaly_type"]], use_container_width=True)

            # Continuous view of last alerts
            st.markdown("### Alert Stream (latest 15)")
            if st.session_state.alerts:
                recent = st.session_state.alerts[-15:]
                for a in reversed(recent):
                    st.markdown(
                        f"{severity_badge(a['severity'])} `{a['timestamp'][11:19]}` "
                        f"**{a['device_id']}** {a['protocol']} score={a['combined_score']} "
                        f"*{a['anomaly_type']}*",
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("No alerts yet.")

    # Footer
    st.divider()
    st.caption(
        "ISNG Demo  •  Pure Python  •  scikit-learn + NetworkX + SciPy  •  "
        "No external APIs  •  Ready for Streamlit Community Cloud / Hugging Face Spaces"
    )

if __name__ == "__main__":
    main()