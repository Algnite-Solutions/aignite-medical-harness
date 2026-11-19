#!/usr/bin/env python3
"""Start/status/stop the isolated, locally provisioned official HAPI application."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import urllib.request

REPO = Path(__file__).resolve().parents[1]
SETTINGS = REPO / "local_data/medagentbench/runtime.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("start", "status", "stop"))
    args = parser.parse_args()
    if not SETTINGS.exists():
        raise SystemExit("FHIR runtime is not provisioned; see docs/medagentbench-ui.zh-CN.md")
    config = json.loads(SETTINGS.read_text())
    root = Path(config["root"])
    pid_file = root / "fhir.pid"
    pid = int(pid_file.read_text()) if pid_file.exists() else None
    def owns_process():
        if not pid:
            return False
        command = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True).stdout
        return config["war"] in command and "org.springframework.boot.loader.PropertiesLauncher" in command
    def health():
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(config["url"] + "metadata", timeout=3) as response:
                metadata = json.load(response)
            with opener.open(config["url"] + "Patient?_summary=count&_format=json", timeout=3) as response:
                total = json.load(response).get("total")
            with opener.open(config["url"] + "Patient?identifier=S6534835&_format=json", timeout=3) as response:
                anchor = json.load(response)
            valid = any(e.get("resource", {}).get("id") == "S6534835" for e in anchor.get("entry", []))
            return {"ready": bool(metadata.get("resourceType") == "CapabilityStatement" and total and valid), "patients": total}
        except Exception as exc:
            return {"ready": False, "error": str(exc)}
    if args.action == "status":
        print(json.dumps({"pid": pid, "owned_process": owns_process(), **health(), "log": str(root / "fhir.log")}, indent=2))
        return
    if args.action == "stop":
        if owns_process():
            os.kill(pid, signal.SIGTERM)
            print("SIGTERM sent to this FHIR process; wait for shutdown before starting again.")
        else:
            print("No matching FHIR process; nothing stopped.")
        return
    if owns_process():
        print(json.dumps({"status": "already_running", "pid": pid, **health()}))
        return
    if health()["ready"]:
        print("A ready FHIR service already occupies the configured endpoint; no duplicate started.")
        return
    for key in ("java", "war", "application_yaml"):
        if not Path(config[key]).is_file():
            raise SystemExit("Missing runtime file: " + key)
    env = os.environ.copy()
    env["SPRING_CONFIG_LOCATION"] = Path(config["application_yaml"]).as_uri()
    command = [config["java"], "-Xms512m", "-Xmx3g", "-XX:ActiveProcessorCount=4", "--class-path", config["war"],
               "-Dloader.path=main.war!/WEB-INF/classes/,main.war!/WEB-INF/,extra-classes",
               "org.springframework.boot.loader.PropertiesLauncher", "--server.address=127.0.0.1", "--server.port=8080"]
    log = (root / "fhir.log").open("a")
    process = subprocess.Popen(command, cwd=Path(config["war"]).parent, env=env, stdout=log, stderr=log, start_new_session=True)
    pid_file.write_text(str(process.pid))
    print(json.dumps({"status": "starting", "pid": process.pid, "url": config["url"], "log": str(root / "fhir.log")}))


if __name__ == "__main__":
    main()
