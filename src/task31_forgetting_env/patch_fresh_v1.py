import pathlib

p = pathlib.Path("/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task31_forgetting_environment/aligned_fresh_v1/src/train_task31_dr_grpo_aligned_r1.py")
s = p.read_text()
s1 = s.replace(
    "choices=['T31-H','T31-N']",
    "choices=['T31-H','T31-N','T31-N-ALIGNED-FRESH-S0','T31-N-ALIGNED-FRESH-S1','T31-N-ALIGNED-FRESH-S2']",
)
s2 = s1.replace(
    "if args.lr not in (3e-6,1e-6) or args.seed!=0:",
    "if args.lr not in (3e-6,1e-6) or args.seed not in (0, 1, 2):",
)
assert s1 != s, "run_id choices not replaced"
assert s2 != s1, "seed check not replaced"
p.write_text(s2)
print("PATCHED_OK")
