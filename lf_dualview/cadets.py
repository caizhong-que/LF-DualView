from datetime import datetime, timezone
import ipaddress

from lf_dualview.base_adapter import DarpaBaseReader


def utc_ts(s):
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()


# Attack windows from TC Ground Truth Report E3 Update
# Section 3.1  - 2018-04-06 11:00 - Nginx Backdoor w/ Drakon In-Memory
# Section 3.8  - 2018-04-11 15:00 - Nginx Backdoor w/ Drakon In-Memory
# Section 3.13 - 2018-04-12 14:00 - Nginx Backdoor w/ Drakon In-Memory
# Section 3.14 - 2018-04-13 09:00 - Nginx Backdoor w/ Drakon In-Memory
# Section 4.1  - 2018-04-06 15:00 - E-mail Server (Common Threat)
CADETS_ATTACK_WINDOWS = [
    {"attack_id": "cadets_nginx_backdoor_drakon_1",
     "start": utc_ts("2018-04-06 11:00:00"),
     "end":   utc_ts("2018-04-06 12:30:00")},
    {"attack_id": "cadets_nginx_backdoor_drakon_2",
     "start": utc_ts("2018-04-11 15:00:00"),
     "end":   utc_ts("2018-04-11 15:30:00")},
    {"attack_id": "cadets_nginx_backdoor_drakon_3",
     "start": utc_ts("2018-04-12 14:00:00"),
     "end":   utc_ts("2018-04-12 15:00:00")},
    {"attack_id": "cadets_nginx_backdoor_drakon_4",
     "start": utc_ts("2018-04-13 09:00:00"),
     "end":   utc_ts("2018-04-13 09:30:00")},
    {"attack_id": "cadets_phishing_email_server",
     "start": utc_ts("2018-04-06 15:00:00"),
     "end":   utc_ts("2018-04-06 15:20:00")},
]

# CADETS-specific C2 / infrastructure IPs extracted from the report
# Section 3.1: 154.145.113.18 (failed netcat), 61.167.39.128 (successful netcat)
# Section 3.8: 25.159.96.207, 76.56.184.25, 155.162.39.48, 198.115.236.119
# Section 3.13: 25.159.96.207, 76.56.184.25, 155.162.39.48, 198.115.236.119,
#               53.158.101.118, 98.15.44.232, 192.113.144.28
# Section 3.14: 25.159.96.207, 53.158.101.118, 198.115.236.119
# Section 4.1: 62.83.155.175 (phishing), 208.75.117.2/3/5/6 (phishing landing)
CADETS_IPS = {
    # Section 3.1
    "154.145.113.18", "61.167.39.128",
    # Section 3.8
    "25.159.96.207", "76.56.184.25", "155.162.39.48", "198.115.236.119",
    # Section 3.13
    "53.158.101.118", "98.15.44.232", "192.113.144.28",
    # Section 3.14 (uses same IPs as 3.8/3.13)
    # Section 4.1 (phishing / email server abuse)
    "62.83.155.175",
    # Phishing landing pages (common infrastructure)
    "208.75.117.2", "208.75.117.3", "208.75.117.5", "208.75.117.6",
}

CADETS_EXECS = {
    "nginx", "wget", "ping", "php-fpm", "sudo", "dd", "rm", "cat",
    "grep", "mkdir", "route", "hostname", "dmesg", "ps", "kill", "env",
    "drakon", "microapt", "loaderDrakon", "libdrakon", "netrecon", "sshd",
}


def _internal_ip(ip):
    if not ip:
        return False
    try:
        x = ipaddress.ip_address(str(ip))
        return x.is_private or x.is_loopback or str(ip).startswith("128.55.12.")
    except Exception:
        return False


class CadetsReader(DarpaBaseReader):
    """Reader for the CADETS DARPA TC engagement dataset."""

    PLATFORM = "CADETS"

    def label_event(self, timestamp, platform, event_type,
                    exec_name, process_path, cmdline, ip, port, props):
        exec_name = str(exec_name or "").lower()
        ip = str(ip) if ip else None

        attack_id = None
        in_window = False
        for w in CADETS_ATTACK_WINDOWS:
            if w["start"] <= float(timestamp) <= w["end"]:
                attack_id = w["attack_id"]
                in_window = True
                break

        evidence = []
        if ip in CADETS_IPS:
            evidence.append(f"cadets_ip:{ip}")
        if exec_name == "nginx" and ip == "61.167.39.128":
            evidence.append("nginx_c2")
        if exec_name == "ping" and ip and not _internal_ip(ip):
            evidence.append("gt_ping_ip")
        if exec_name == "wget" and ip and not _internal_ip(ip):
            evidence.append("wget_external")
        if in_window and exec_name in CADETS_EXECS:
            evidence.append(f"suspicious_exec:{exec_name}")

        strong = any(
            x.startswith("cadets_ip") or x in {"nginx_c2", "gt_ping_ip", "wget_external"}
            for x in evidence
        )
        label = int(bool(strong) or (in_window and bool(evidence)))
        return label, attack_id if label else None, evidence, in_window
