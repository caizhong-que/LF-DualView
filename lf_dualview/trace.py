from datetime import datetime, timezone

from lf_dualview.base_adapter import DarpaBaseReader


def utc_ts(s):
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()


# ---------- Attack time windows ----------
TRACE_ATTACK_WINDOWS = [
    # Section 3.2 – Firefox backdoor (successful)
    {"attack_id": "trace_firefox_backdoor_drakon",
     "start": utc_ts("2018-04-10 09:45:00"),
     "end":   utc_ts("2018-04-10 11:15:00")},
    # Section 3.12 – Browser extension dropper (failed, but still generated malicious activity)
    {"attack_id": "trace_browser_extension_dropper",
     "start": utc_ts("2018-04-12 13:35:00"),
     "end":   utc_ts("2018-04-12 13:40:00")},
    # Section 3.15 – Pine backdoor (successful)
    {"attack_id": "trace_pine_backdoor_microapt",
     "start": utc_ts("2018-04-13 12:40:00"),
     "end":   utc_ts("2018-04-13 13:00:00")},
    # Section 4.5 – Phishing email link (successful)
    {"attack_id": "trace_phishing_email_link",
     "start": utc_ts("2018-04-10 12:28:00"),
     "end":   utc_ts("2018-04-10 12:35:00")},
    # Section 4.9 – Phishing email with executable (successful)
    {"attack_id": "trace_phishing_executable",
     "start": utc_ts("2018-04-13 13:50:00"),
     "end":   utc_ts("2018-04-13 14:35:00")},
]

# ---------- IOC IP blacklist ----------
TRACE_KNOWN_IPS = {
    # Section 3.2
    "145.199.103.57", "61.130.69.232", "2.233.33.52",
    "180.156.107.146", "5.214.163.155",
    # Section 3.12
    "104.228.117.212",
    # Section 3.15
    "45.26.25.240", "162.66.239.75", "17.146.0.252",
    "146.153.68.151", "141.43.176.203", "149.52.198.23",
    # Section 4.5
    "62.83.155.175", "208.75.117.3", "208.75.117.2",
    # Section 4.9
    "103.12.253.24", "207.103.191.4",
}


class TraceReader(DarpaBaseReader):
    PLATFORM = "TRACE"

    def label_event(self, timestamp, platform, event_type,
                    exec_name, process_path, cmdline, ip, port, props):
        exec_name = str(exec_name or "").lower()
        ip = str(ip) if ip else None
        if not isinstance(props, dict):
            props = {}

        attack_id = None
        in_window = False
        for w in TRACE_ATTACK_WINDOWS:
            if w["start"] <= float(timestamp) <= w["end"]:
                attack_id = w["attack_id"]
                in_window = True
                break

        evidence = []

        # 1. IP-based evidence (strong evidence)
        if ip in TRACE_KNOWN_IPS:
            evidence.append(f"trace_ip:{ip}")

        # 2. File-based evidence (strong evidence – from PDF §4.9)
        file_path = str(props.get("file_path", "") if isinstance(props, dict) else "")
        if any(f in file_path.lower() for f in ["tcexec", "tcexfil"]):
            evidence.append("suspicious_file:tcexec")

        # 3. Process-based evidence (weak evidence – only effective inside attack window)
        suspicious_procs = {"firefox", "pine", "alpine", "wget", "drakon", "microapt"}
        if any(p in exec_name for p in suspicious_procs) and in_window:
            evidence.append(f"suspicious_exec:{exec_name}")

        # 4. Strong evidence: IP blacklist hit OR specific malicious file names
        strong = any(x.startswith("trace_ip") or x == "suspicious_file:tcexec" for x in evidence)

        # 5. Weak evidence: in_window AND any other evidence (excluding strong-only items)
        label = int(bool(strong) or (in_window and bool(evidence)))

        return label, attack_id if label else None, evidence, in_window