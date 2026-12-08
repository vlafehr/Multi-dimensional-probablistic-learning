"""Stage 2: run a pretrained network on the human reward schedule (prob_mdprl), no training.

Only the dopamine-gated plasticity changes the weights. Saves each trial's reward
estimate and prints how well the estimates track the true probabilities block by block.

Example
-------
  python run_experiment.py runs/bio_seed0/final.p --nrep 10
Results go to runs/<name>/experiment.npz
"""
import argparse
import os
import pickle

import numpy as np

import mdpl_task as task
import mdpl_model as model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("weights", help="final.p or latest.p from pretrain.py")
    p.add_argument("--nrep", type=int, default=10, help="independent sessions (notebook: 10)")
    p.add_argument("--n-reps", type=int, default=10, help="appearances of each object per session")
    p.add_argument("--seed", type=int, default=123)
    a = p.parse_args()

    with open(a.weights, "rb") as f:
        ck = pickle.load(f)
    cfg, params = ck["config"], ck["params"]
    rng = np.random.default_rng(a.seed)
    g = model.build_graph(cfg, params)

    n_trials = task.N_OBJ * a.n_reps
    est = np.zeros((a.nrep, n_trials))
    obj = np.zeros((a.nrep, n_trials), int)
    prob = np.zeros((a.nrep, n_trials))
    reward = np.zeros((a.nrep, n_trials), int)
    corr = np.zeros((a.nrep, a.n_reps))
    with model.make_session() as sess:
        sess.run(model.tf.global_variables_initializer())
        for k in range(a.nrep):
            s = task.generate_session(task.PROB_MDPRL, a.n_reps, rng, cfg["shuffle"])
            z = sess.run(g["z"], model.feed(g, s, cfg, rng))
            est[k] = task.trial_estimates(z, s["n_trials"])
            obj[k], prob[k], reward[k] = s["obj"], s["prob_trial"], s["reward"]
            corr[k], _ = task.summarize(est[k], s, a.n_reps)
            print(f"session {k+1}/{a.nrep}: corr with true probability, first block {corr[k,0]:.3f}, last block {corr[k,-1]:.3f}")

    out = os.path.join(os.path.dirname(a.weights), "experiment.npz")
    np.savez(out, est=est, obj=obj, prob=prob, reward=reward, corr=corr)
    print("\nMean correlation by block (across sessions):")
    print("  " + "  ".join(f"{c:.3f}" for c in np.nanmean(corr, axis=0)))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
