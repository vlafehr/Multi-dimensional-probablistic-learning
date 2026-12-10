"""Generate a set of varied training schedules (reward environments) and save them.

Each schedule gives the 27 objects reward probabilities. Families differ in what predicts
reward (see schedules.sample_schedule):
  random       every object independent (the notebook's prob_rand)
  feature      mostly additive feature effects
  conjunction  mostly pairs of features
  mixed        random proportions of features, pairs and single objects
  mdprl_like   one informative feature + a pair of the other two, like the human schedule

Examples
--------
  python make_schedules.py --n 1000 --out schedule_sets/train_mix.npz
  python make_schedules.py --n 1000 --mix "feature:1,conjunction:1" --out schedule_sets/fc.npz
Then train on the saved set with:
  python pretrain_schedules.py --env-file schedule_sets/train_mix.npz --preset bio
"""
import argparse
import os

import numpy as np

import mdpl_task as task
import schedules


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=1000, help="number of schedules")
    p.add_argument("--mix", default="random:1,feature:1,conjunction:1,mixed:1",
                   help="families and relative weights, e.g. 'random:2,feature:1'")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="schedule_sets/train_mix.npz")
    p.add_argument("--plot", action="store_true", help="also save a PNG summary next to the file")
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    sampler = schedules.schedule_sampler(a.mix)
    probs, fams = zip(*(sampler(rng) for _ in range(a.n)))
    probs = np.stack(probs)
    fams = np.array(fams)
    dec = np.array([[*schedules.decompose(x).values()] for x in probs])   # feature, conjunction, object

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez(a.out, probs=probs, families=fams, decomposition=dec,
             mix=a.mix, seed=a.seed)

    human = schedules.decompose(task.PROB_MDPRL)
    print(f"Saved {a.n} schedules to {a.out}  (mix: {a.mix})\n")
    print(f"{'family':12s} {'count':>6s} {'feature':>8s} {'pairs':>8s} {'object':>8s}   share of variance explained")
    for f in sorted(set(fams)):
        m = fams == f
        print(f"{f:12s} {m.sum():6d} {dec[m,0].mean():8.2f} {dec[m,1].mean():8.2f} {dec[m,2].mean():8.2f}")
    print(f"{'human sched.':12s} {'':6s} {human['feature']:8.2f} {human['conjunction']:8.2f} {human['object']:8.2f}")

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        for f in sorted(set(fams)):
            m = fams == f
            ax[0].scatter(dec[m, 0], dec[m, 1], s=6, alpha=0.5, label=f)
        ax[0].scatter([human["feature"]], [human["conjunction"]], marker="*", s=200, c="k", label="human schedule")
        ax[0].set(xlabel="share explained by single features", ylabel="share explained by feature pairs",
                  xlim=(0, 1), ylim=(0, 1))
        ax[0].legend(fontsize=8)
        ax[1].hist(probs.reshape(len(probs), -1).ravel(), bins=40)
        ax[1].set(xlabel="reward probability", ylabel="objects (all schedules)")
        fig.tight_layout()
        png = os.path.splitext(a.out)[0] + ".png"
        fig.savefig(png, dpi=120)
        print(f"\nPlot saved to {png}")


if __name__ == "__main__":
    main()
