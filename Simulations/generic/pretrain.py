"""Pretrain the MDPL RNN on random reward environments (stage 1 of the paper).

Each iteration: draw a new random reward probability for each of the 27 objects, build a
session (each object n_reps times), run the network through the whole session with
dopamine-gated plasticity on, and take one Adam step on the parameters (baseline weights,
biases, starting state and the plasticity coefficients C_da).

Every --eval-every iterations the network is tested on the human schedule (prob_mdprl)
without training, to track whether it is learning to learn.

Examples
--------
  # quick check that everything runs (a few minutes)
  python pretrain.py --preset bio --smoke
  # the original (biological) model
  python pretrain.py --preset bio --out bio_seed0 --seed 0
  # the generic version
  python pretrain.py --preset generic --out generic_seed0 --seed 0
  # one constraint at a time, e.g. the original model without Dale's law
  python pretrain.py --preset bio --no-dale --out bio_nodale_seed0
"""
import argparse
import json
import os
import pickle
import time

import numpy as np

import mdpl_task as task
import mdpl_model as model


def str2bool(v):
    return str(v).lower() in ("1", "true", "yes", "y")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=list(model.PRESETS), default="bio")
    p.add_argument("--out", default=None, help="run name; files go to runs/<out>/")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-iter", type=int, default=2000, help="training sessions (environments)")
    p.add_argument("--n-reps", type=int, default=10, help="appearances of each object per session (10 -> 270 trials)")
    p.add_argument("--nrec", type=int, default=120, help="recurrent units (paper: 120)")
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--clip", type=float, default=1.0, help="gradient clipping norm; 0 = off")
    p.add_argument("--shuffle", action="store_true", help="random object order within each block (notebook: fixed order)")
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--resume", action="store_true", help="continue from runs/<out>/latest.p")
    p.add_argument("--smoke", action="store_true", help="tiny run to check the code works")
    # initialization (not in the original repo; see mdpl_model.initial_weights)
    p.add_argument("--init-gain", type=float, default=0.5)
    p.add_argument("--init-in", type=float, default=0.1)
    p.add_argument("--init-out", type=float, default=0.1)
    p.add_argument("--init-cda", type=float, default=0.01)
    # constraint switches (override the preset); e.g. --dale false
    for name in ("dale", "exc_readout", "plastic_masks", "no_self_conn", "noise", "train_out_bias"):
        flag = "--" + name.replace("_", "-")
        p.add_argument(flag, type=str2bool, default=None, metavar="true|false")
        p.add_argument("--no-" + name.replace("_", "-"), dest=name, action="store_false", default=None)
    p.add_argument("--hidden", choices=list(model.ACTIVATIONS), default=None)
    p.add_argument("--output", choices=list(model.ACTIVATIONS), default=None)
    p.add_argument("--rate-penalty", type=float, default=None)
    return p.parse_args()


def make_config(a):
    cfg = dict(model.PRESETS[a.preset])
    for k in ("dale", "exc_readout", "plastic_masks", "no_self_conn", "noise", "train_out_bias",
              "hidden", "output", "rate_penalty"):
        v = getattr(a, k)
        if v is not None:
            cfg[k] = v
    cfg.update(preset=a.preset, seed=a.seed, n_iter=a.n_iter, n_reps=a.n_reps, nrec=a.nrec,
               lr=a.lr, clip=a.clip, shuffle=a.shuffle, init_gain=a.init_gain, init_in=a.init_in,
               init_out=a.init_out, init_cda=a.init_cda)
    if a.smoke:
        cfg.update(n_iter=3, n_reps=2)
    return cfg


def save_weights(path, vals, cfg, iteration):
    with open(path, "wb") as f:
        pickle.dump(dict(params=vals, iteration=iteration, config=cfg), f)


def evaluate(sess, g, cfg, rng, n_reps=10):
    """Run one session on the human schedule, no training. Returns per-block correlation and MSE."""
    s = task.generate_session(task.PROB_MDPRL, n_reps, rng, cfg["shuffle"])
    z = sess.run(g["z"], model.feed(g, s, cfg, rng))
    est = task.trial_estimates(z, s["n_trials"])
    return task.summarize(est, s, n_reps)


def main():
    a = parse_args()
    cfg = make_config(a)
    name = a.out or ("smoke_" + a.preset if a.smoke else f"{a.preset}_seed{a.seed}")
    run_dir = os.path.join("runs", name)
    os.makedirs(run_dir, exist_ok=True)
    rng = np.random.default_rng(cfg["seed"])

    start = 0
    latest = os.path.join(run_dir, "latest.p")
    if a.resume and os.path.exists(latest):
        with open(latest, "rb") as f:
            ck = pickle.load(f)
        init, start = ck["params"], ck["iteration"]
        cfg = dict(ck["config"], n_iter=a.n_iter)   # allow extending a run
        rng = np.random.default_rng(cfg["seed"] + start)
        print(f"Resuming {name} from iteration {start}")
    else:
        init = model.initial_weights(cfg, rng)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    print("Config:", json.dumps(cfg))

    g = model.build_graph(cfg, init)
    log_path = os.path.join(run_dir, "log.csv")
    if start == 0:
        with open(log_path, "w") as f:
            f.write("iteration,loss,loss_z,grad_norm,seconds,eval_corr_last,eval_corr_first,eval_mse_last\n")

    eval_every = 1 if a.smoke else a.eval_every
    save_every = 1 if a.smoke else a.save_every
    with model.make_session() as sess:
        sess.run(model.tf.global_variables_initializer())
        for it in range(start, cfg["n_iter"]):
            t_start = time.time()
            s = task.generate_session(task.random_environment(rng), cfg["n_reps"], rng, cfg["shuffle"])
            _, loss, loss_z, gn = sess.run([g["train_op"], g["loss"], g["loss_z"], g["grad_norm"]],
                                           model.feed(g, s, cfg, rng))
            secs = time.time() - t_start
            ev = ("", "", "")
            if (it + 1) % eval_every == 0:
                corr, mse = evaluate(sess, g, cfg, rng, n_reps=2 if a.smoke else 10)
                ev = (f"{corr[-1]:.4f}", f"{corr[0]:.4f}", f"{mse[-1]:.5f}")
                print(f"[{it+1}/{cfg['n_iter']}] loss {loss:.5f}  |grad| {gn:.3f}  {secs:.1f}s  "
                      f"human-schedule corr: first block {ev[1]}, last block {ev[0]}", flush=True)
            elif not np.isfinite(loss):
                print(f"[{it+1}] loss is {loss}: training diverged. Try a lower --lr or --init-cda.", flush=True)
                break
            with open(log_path, "a") as f:
                f.write(f"{it+1},{loss:.6f},{loss_z:.6f},{gn:.4f},{secs:.2f},{ev[0]},{ev[1]},{ev[2]}\n")
            if (it + 1) % save_every == 0 or it + 1 == cfg["n_iter"]:
                vals = sess.run(g["params"])
                save_weights(latest, vals, cfg, it + 1)
        vals = sess.run(g["params"])
        save_weights(os.path.join(run_dir, "final.p"), vals, cfg, cfg["n_iter"])
        # notebook-compatible copy (same 6-item order as RNN_0.p); only meaningful for --preset bio
        with open(os.path.join(run_dir, "RNN_0.p"), "wb") as f:
            pickle.dump(vals[:6], f)
    print(f"Done. Weights and log in {run_dir}/")


if __name__ == "__main__":
    main()
