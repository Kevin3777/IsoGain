import datetime
import json
import os
import pathlib
import subprocess
import sys
import time

STAGING = pathlib.Path(r"D:\AAA_Workspaec\task32_main_eval_staging")
PID_FILE = STAGING / "watch_task32_main_eval.pid"
LOG_FILE = STAGING / "watch_task32_main_eval.log"
INTERVAL_SECONDS = 1320  # 22 minutes (within 20-25 min)

M1 = "/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task32_online_iso_gain/main_v1"
PY = "/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task16_p1_direct_grpo/env/bin/python"


def log(msg: str):
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def run_ssh(cmd: str, timeout: int = 120):
    res = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "hkust-gz-hpc3", cmd],
        capture_output=True, text=True, timeout=timeout
    )
    return res.returncode, res.stdout.strip(), res.stderr.strip()


def package_interim_zip(step_label: int, zip_name: str):
    out_local = pathlib.Path(r"D:\AAA_Workspaec") / zip_name
    if out_local.exists():
        return
    remote_zip = f"{M1}/evaluations/{zip_name}"
    cmd = (
        f"cd {M1}/evaluations && "
        f"zip -r {remote_zip} manifests/task32_main_evaluation_protocol.json "
        f"eval_progress_ledger.json refill_submissions.csv "
        f"scored/*_step{step_label:03d}_summary.json scored/task32_main_stats_summary.json "
        f"predictions/*_step{step_label:03d}/summary.json predictions/*_step{step_label:03d}/per_question_metrics.csv "
        f"predictions/*_step{step_label:03d}/complete.json predictions/*_step{step_label:03d}/scored_predictions.jsonl.gz"
    )
    rc, out, err = run_ssh(cmd, timeout=180)
    if rc == 0:
        subprocess.run(["scp", f"hkust-gz-hpc3:{remote_zip}", str(out_local)], check=False, timeout=180)
        log(f"PACKAGED_AND_DOWNLOADED {out_local}")
    else:
        log(f"PACKAGE_WARN {zip_name}: rc={rc} err={err}")


def is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    res = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True)
    return str(pid) in res.stdout


def main():
    if PID_FILE.exists():
        try:
            old_pid = int(PID_FILE.read_text().strip())
            if old_pid != os.getpid() and is_pid_alive(old_pid):
                log(f"Another watcher instance is already running (PID={old_pid}); exiting.")
                return 0
        except Exception:
            pass
    PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
    log(f"Watcher started PID={os.getpid()} interval={INTERVAL_SECONDS}s")

    try:
        while True:
            try:
                rc, out, err = run_ssh(f"{M1}/evaluations/scripts/refill_task32_main_debug_fast.sh")
                log(f"REFILL rc={rc} out={out.replace(chr(10), ' | ')} err={err}")

                rc2, ledger_txt, _ = run_ssh(f"cat {M1}/evaluations/eval_progress_ledger.json")
                rc3, train_sq, _ = run_ssh("squeue -h -u ywang404 -p acd_u,acd_ue -o '%i|%j|%T'")
                if rc2 == 0 and ledger_txt:
                    ledger = json.loads(ledger_txt)
                    counts = ledger["summary_counts"]
                    arms = ledger["arms"]
                    s500_done = sum(1 for a in arms if a["step"] == 500 and a["state"] == "COMPLETED_SCORED")
                    s600_done = sum(1 for a in arms if a["step"] == 600 and a["state"] == "COMPLETED_SCORED")
                    log(f"PROGRESS counts={counts} s500_scored={s500_done}/9 s600_scored={s600_done}/9 active_train_jobs={len(train_sq.splitlines()) if train_sq else 0}")

                    run_ssh(f"{PY} {M1}/evaluations/scripts/compute_task32_main_eval_stats.py")
                    if s500_done == 9:
                        package_interim_zip(500, "TASK32_MAIN_INTERIM_S500_REVIEW.zip")
                    if s600_done == 9:
                        package_interim_zip(600, "TASK32_MAIN_INTERIM_S600_REVIEW.zip")

                    if counts["completed_scored"] == 45:
                        log("ALL_45_EVAL_ARMS_COMPLETED_SCORED; exiting cleanly.")
                        break
                    if (not train_sq) and counts["active"] == 0 and counts["partial_ready"] == 0 and counts["new_ready"] == 0:
                        log(f"NO_ACTIVE_TRAINING_AND_NO_PENDING_EVAL; exiting cleanly. final_counts={counts}")
                        break
            except Exception as exc:
                log(f"TICK_ERROR: {exc}")

            time.sleep(INTERVAL_SECONDS)
    finally:
        if PID_FILE.exists():
            try:
                if int(PID_FILE.read_text().strip()) == os.getpid():
                    PID_FILE.unlink()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
