import json
import pathlib
import sys

MAIN = pathlib.Path("/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task32_online_iso_gain/main_v1")
sys.path.insert(0, str(MAIN))
import train_task32_main as m

# 1. Test length runaway protection (3 consecutive steps -> trigger; normal step -> reset; resume state)
c, trig = m.update_length_runaway_state(0, 1850.0, 0.50)
assert (c, trig) == (1, False)
c, trig = m.update_length_runaway_state(c, 1900.0, 0.60)
assert (c, trig) == (2, False)
# Normal step resets consecutive window
c, trig = m.update_length_runaway_state(c, 1200.0, 0.10)
assert (c, trig) == (0, False)
# 3 consecutive abnormal steps trigger
c, trig = m.update_length_runaway_state(0, 1843.2, 0.50)
c, trig = m.update_length_runaway_state(c, 1844.0, 0.51)
c, trig = m.update_length_runaway_state(c, 1845.0, 0.52)
assert (c, trig) == (3, True)
# Simulated resume state preservation
meta_saved = {"__task32_consecutive_runaway__": 2}
c_resumed = int(meta_saved.pop("__task32_consecutive_runaway__", 0))
c_resumed, trig_resumed = m.update_length_runaway_state(c_resumed, 1850.0, 0.55)
assert (c_resumed, trig_resumed) == (3, True)

# 2. Test 9 sbatch configs, unique run_ids, output_dirs, TMPDIRs, and parent Step400 checkpoints
T31 = pathlib.Path("/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task31_forgetting_environment")
for seed in [0, 1, 2]:
    ckpt = T31 / f"aligned_fresh_v1/runs/T31-N-ALIGNED-FRESH-S{seed}/checkpoints/step_000400"
    comp = json.loads((ckpt / "complete.json").read_text())
    assert comp["complete"] is True and comp["step"] == 400 and comp["cursor"] == 25600
    rc = json.loads((ckpt.parent.parent / "run_config.json").read_text())
    assert int(rc["seed"]) == seed

sbatches = sorted((MAIN / "slurm").glob("submit_t32_main_*.sbatch"))
assert len(sbatches) == 9, f"Expected 9 sbatch scripts, got {len(sbatches)}"
run_ids, out_dirs, tmpdirs = set(), set(), set()
for sb in sbatches:
    txt = sb.read_text()
    for line in txt.splitlines():
        if "--run-id " in line:
            run_ids.add(line.split("--run-id ")[1].split()[0].strip('"'))
        if line.startswith("OUT="):
            out_dirs.add(line.split("OUT=")[1].strip('"'))
        if line.startswith("export TMPDIR="):
            tmpdirs.add(line.split("export TMPDIR=")[1].strip('"'))
assert len(run_ids) == 9, f"Non-unique run_ids: {run_ids}"
assert len(out_dirs) == 9, f"Non-unique out_dirs: {out_dirs}"
assert len(tmpdirs) == 9, f"Non-unique tmpdirs: {tmpdirs}"
print("MAIN_V1_CPU_PRODUCTION_CHECKS_PASSED", json.dumps({"run_ids": sorted(run_ids)}))
