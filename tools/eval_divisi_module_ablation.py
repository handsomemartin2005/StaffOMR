"""Evaluate trained module ablations on the fixed and full OLiMPiC panels."""
from evaluate_eventnet_dual import run
from run_eventnet_dual import DEST
from run_divisi_module_ablation import BUILDERS, build
from acl_cohorts import SHOTS


if __name__ == "__main__":
    jobs = [(shots, False) for shots in (0, *SHOTS)]
    run(arms=tuple(BUILDERS), jobs=jobs,
        out=DEST / "module_ablation" / "recovered" / "eval_v2", builder=build)
