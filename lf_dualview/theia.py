from datetime import datetime, timezone

from lf_dualview.base_adapter import DarpaBaseReader


def utc_ts(s):
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()


# Attack windows from TC Ground Truth Report E3 Update
# Section 3.3  - 2018-04-10 14:00 - Firefox Backdoor w/ Drakon In-Memory (Nation State)
# Section 3.11 - 2018-04-12       - Browser Extension w/ Drakon Dropper (Nation State)
# Section 4.6  - 2018-04-10 13:00 - Phishing E-mail w/ Link (Common Threat)
# Section 4.8  - 2018-04-13 14:00 - Phishing E-mail w/ Executable (Common Threat)
THEIA_ATTACK_WINDOWS = [
    {"attack_id": "theia_firefox_backdoor_drakon",
     "start": utc_ts("2018-04-10 14:00:00"),
     "end":   utc_ts("2018-04-10 14:30:00")},
    {"attack_id": "theia_browser_extension_drakon_dropper",
     "start": utc_ts("2018-04-12 12:44:00"),
     "end":   utc_ts("2018-04-12 13:50:00")},
    {"attack_id": "theia_phishing_email_link",
     "start": utc_ts("2018-04-10 13:00:00"),
     "end":   utc_ts("2018-04-10 14:00:00")},
    {"attack_id": "theia_phishing_executable",
     "start": utc_ts("2018-04-13 14:00:00"),
     "end":   utc_ts("2018-04-13 15:00:00")},
]

THEIA_IPS = {
    "67.28.122.168", "8.15.32.18", "8.15.32.34", "8.15.32.41",
    "72.21.211.32", "63.99.250.195", "63.215.202.17", "72.246.127.180",
    "216.148.223.72", "216.73.86.152", "165.254.127.74", "81.247.254.74",
    "208.44.49.52", "216.239.122.227", "66.160.193.141",
    # PDF-sourced THEIA-specific IPs
    # Section 3.3 addresses: 161.116.88.72 (drakon), 146.153.68.151 (loaderDrakon),
    # 104.228.117.212 (webserver), 141.43.176.203 (shellcode_server),
    # 149.52.198.23 (micro)
    "161.116.88.72", "146.153.68.151", "104.228.117.212",
    "141.43.176.203", "149.52.198.23",
}


class TheiaReader(DarpaBaseReader):
    """Reader for the THEIA DARPA TC engagement dataset."""

    PLATFORM = "THEIA"

    def label_event(self, timestamp, platform, event_type,
                    exec_name, process_path, cmdline, ip, port, props):
        event_type = str(event_type or "").upper()
        exec_name = str(exec_name or "").lower()
        process_path = str(process_path or "").lower()
        cmdline = str(cmdline or "").lower()
        ip = str(ip) if ip else None

        attack_id = None
        in_window = False
        for w in THEIA_ATTACK_WINDOWS:
            if w["start"] <= float(timestamp) <= w["end"]:
                attack_id = w["attack_id"]
                in_window = True
                break

        evidence = []
        prot = str(props.get("prot", "")).upper()
        if ip in THEIA_IPS:
            evidence.append(f"theia_ip:{ip}")
        if event_type in {"EVENT_MPROTECT", "EVENT_MMAP"} and "PROT_EXEC" in prot:
            evidence.append("exec_memory")
        if in_window and event_type in {"EVENT_RECVFROM", "EVENT_RECVMSG"}:
            evidence.append("recv_in_attack_window")
        if "firefox" in cmdline or "firefox" in process_path:
            evidence.append("browser_process")

        strong = any(x.startswith("theia_ip") for x in evidence)
        label = int(bool(strong) or (in_window and bool(evidence)))
        return label, attack_id if label else None, evidence, in_window
