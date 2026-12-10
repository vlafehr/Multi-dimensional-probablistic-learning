"""Pretrain on varied training schedules instead of fully random ones.

A wrapper around pretrain.py: it takes all the same options, plus ONE of
  --env-file PATH   train on a fixed set saved by make_schedules.py
  --env-mix SPEC    draw a fresh schedule each iteration, e.g. "random:1,feature:1,conjunction:1,mixed:1"
pretrain.py itself is not changed; running pretrain.py directly still trains on random
schedules exactly as before.

The run folder gets two extra files:
  schedules_used.json   which schedule option the run used
  families.csv          the schedule family of every training iteration

Examples
--------
  python pretrain_schedules.py --env-file schedule_sets/train_mix.npz --preset bio --smoke
  python pretrain_schedules.py --env-mix "feature:1,conjunction:1" --preset generic --out generic_fc_seed0
"""
import argparse
import json
import os
import sys

import numpy as np

import mdpl_task as task
import schedules


def main():
    p = argparse.ArgumentParser(add_help=False)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--env-file")
    g.add_argument("--env-mix")
    own, rest = p.parse_known_args()

    # the run folder name, worked out the same way pretrain.py does it
    q = argparse.ArgumentParser(add_help=False)
    q.add_argument("--out"); q.add_argument("--preset", default="bio")
    q.add_argument("--seed", type=int, default=0); q.add_argument("--smoke", action="store_true")
    r, _ = q.parse_known_args(rest)
    name = r.out or ("smoke_" + r.preset if r.smoke else f"{r.preset}_seed{r.seed}")
    run_dir = os.path.join("runs", name)
    os.makedirs(run_dir, exist_ok=True)

    if own.env_file:
        d = np.load(own.env_file)
        sampler = schedules.schedule_sampler(schedules=(d["probs"], d["families"]))
        info = dict(env_file=os.path.abspath(own.env_file), n_schedules=int(len(d["probs"])))
        print(f"Training schedules: {len(d['probs'])} from {own.env_file}")
    else:
        sampler = schedules.schedule_sampler(own.env_mix)
        info = dict(env_mix=own.env_mix)
        print(f"Training schedules: drawn fresh each iteration from {own.env_mix}")
    with open(os.path.join(run_dir, "schedules_used.json"), "w") as f:
        json.dump(info, f, indent=2)

    fam_path = os.path.join(run_dir, "families.csv")
    resuming = "--resume" in rest and os.path.exists(fam_path)
    if not resuming:
        with open(fam_path, "w") as f:
            f.write("training_session,family\n")
    counter = {"n": sum(1 for _ in open(fam_path)) - 1}

    def environment(rng):
        """Replaces the fully random environment that pretrain.py asks for each iteration."""
        prob, family = sampler(rng)
        counter["n"] += 1
        with open(fam_path, "a") as f:
            f.write(f"{counter['n']},{family}\n")
        return prob

    task.random_environment = environment       # pretrain.py calls task.random_environment(rng)
    import pretrain
    sys.argv = [sys.argv[0]] + rest
    pretrain.main()


if __name__ == "__main__":
    main()
