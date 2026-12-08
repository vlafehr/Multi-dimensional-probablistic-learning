"""The MDPL RNN (from the notebooks) with switches for each biological constraint.

With the "bio" preset, the graph matches the notebook code in analyzeRNN_weights.ipynb
(cells 5, 7 and 8): same dynamics, dopamine-gated plasticity, loss and optimizer.
Gradient clipping is added (set clip=0 to turn it off).

Uses TensorFlow 1-style graphs through tf.compat.v1, as the original code does.
"""
import numpy as np
import tensorflow.compat.v1 as tf

import mdpl_task as task

tf.disable_v2_behavior()

# ---------------------------------------------------------------------------
# Presets: which constraints are on
# ---------------------------------------------------------------------------
PRESETS = {
    # the original model
    "bio": dict(dale=True, exc_readout=True, plastic_masks=True, no_self_conn=True,
                hidden="relu", output="relu", noise=True, rate_penalty=0.001,
                train_out_bias=False),
    # as generic as possible while keeping dopamine-gated plasticity as the learning rule
    "generic": dict(dale=False, exc_readout=False, plastic_masks=False, no_self_conn=False,
                    hidden="tanh", output="linear", noise=False, rate_penalty=0.0,
                    train_out_bias=True),
}

ACTIVATIONS = {"relu": tf.nn.relu, "tanh": tf.nn.tanh, "linear": tf.identity,
               "sigmoid": tf.nn.sigmoid}


def structure(cfg):
    """NumPy constants that define the architecture: E/I signs, readout mask, plasticity masks."""
    n_rec, n_in = cfg["nrec"], task.N_IN
    n_exc = int(0.8 * n_rec)
    n_inh = n_rec - n_exc
    idx = np.arange(n_rec)
    exc, inh = idx[:n_exc], idx[n_exc:]

    f_rec = np.ones((1, n_rec))                 # sign of each presynaptic unit
    if cfg["dale"]:
        f_rec[:, inh] = -1

    f_out = np.ones((n_rec, 1))                 # which units feed the output
    if cfg["exc_readout"]:
        f_out[:] = 0
        f_out[exc] = 1

    if cfg["plastic_masks"]:                    # notebook cell 5
        mda_in = np.zeros((n_in, n_rec))
        mda_in[:, idx[:int(n_exc / 2)]] = 1
        mda_in[:, idx[-int(n_inh / 2):]] = 1
        mda_rec = np.zeros((n_rec, n_rec))
        mda_rec[:, idx[int(n_exc / 4):int(3 * n_exc / 4)]] = 1
        mda_rec[:, idx[-int(3 * n_inh / 4):-int(n_inh / 4)]] = 1
    else:
        mda_in = np.ones((n_in, n_rec))
        mda_rec = np.ones((n_rec, n_rec))

    offdiag = 1 - np.eye(n_rec) if cfg["no_self_conn"] else np.ones((n_rec, n_rec))
    return dict(n_exc=n_exc, n_inh=n_inh, exc=exc, inh=inh, f_rec=f_rec, f_out=f_out,
                mda_in=mda_in, mda_rec=mda_rec, offdiag=offdiag)


def initial_weights(cfg, rng):
    """Random starting weights. The original initialization is not in the repo, so these
    are reasonable choices: small positive weights (E/I balanced) when Dale's law is on,
    zero-mean weights scaled by 1/sqrt(N) when it is off."""
    n_rec, n_in = cfg["nrec"], task.N_IN
    st = structure(cfg)
    g = cfg["init_gain"]
    if cfg["dale"]:
        w_in = np.abs(rng.normal(0, cfg["init_in"], (n_in, n_rec)))
        w_rec = np.abs(rng.normal(0, g / np.sqrt(n_rec), (n_rec, n_rec)))
        w_rec[st["inh"], :] *= st["n_exc"] / st["n_inh"]     # balance E and I input on average
        # all-positive readout from ~100 E units: scale down so outputs start near 0-1
        w_out = np.abs(rng.normal(0, cfg["init_out"] / np.sqrt(st["n_exc"]), (n_rec, 1)))
    else:
        w_in = rng.normal(0, cfg["init_in"], (n_in, n_rec))
        w_rec = rng.normal(0, g / np.sqrt(n_rec), (n_rec, n_rec))
        w_out = rng.normal(0, cfg["init_out"], (n_rec, 1))
    w_rec *= st["offdiag"]
    x0 = np.zeros((1, n_rec))
    c_da = rng.normal(0, cfg["init_cda"], (6, 1))
    b_rec = np.zeros((1, n_rec))
    b_out = np.zeros((1, 1))
    # same order as the notebooks' RNN_0.p, plus b_out at the end
    return [x0, w_in, w_rec, w_out, c_da, b_rec, b_out]


def build_graph(cfg, init):
    """Build the TF graph. `init` = [x0, W0_in, W0_rec, W0_out, C_da, b_rec, (b_out)]."""
    tf.reset_default_graph()
    n_rec, n_in = cfg["nrec"], task.N_IN
    st = structure(cfg)
    f32 = lambda a: np.asarray(a, dtype=np.float32)
    f_hidden = ACTIVATIONS[cfg["hidden"]]
    f_output = ACTIVATIONS[cfg["output"]]
    f_weight = tf.nn.relu if cfg["dale"] else tf.identity   # keeps weights >= 0 under Dale's law
    alpha, dt = task.ALPHA, task.DT

    # inputs, one row per 20 ms step
    u_ph = tf.placeholder(tf.float32, (None, n_in), name="u")
    nrec_ph = tf.placeholder(tf.float32, (None, n_rec), name="noise_rec")
    t0_ph = tf.placeholder(tf.float32, (None, 1), name="t0")
    da_ph = tf.placeholder(tf.float32, (None, 1), name="da")
    target_ph = tf.placeholder(tf.float32, (None, 1), name="target")
    tsch_ph = tf.placeholder(tf.float32, (None, 1), name="t_sch")

    # trainable parameters (outer loop)
    x0 = tf.Variable(f32(init[0]), name="x0_RNN")
    w0_in = tf.Variable(f32(init[1]), name="W0_in")
    w0_rec = tf.Variable(f32(init[2]), name="W0_rec")
    w0_out = tf.Variable(f32(init[3]), name="W0_out")
    c_da = tf.Variable(f32(init[4]), name="C_da")
    b_rec = tf.Variable(f32(init[5]), name="b_rec")
    b_out_init = init[6] if len(init) > 6 else np.zeros((1, 1))
    b_out = tf.Variable(f32(b_out_init), name="b_out", trainable=cfg["train_out_bias"])

    f_rec = tf.constant(f32(st["f_rec"]))
    f_out = tf.constant(f32(st["f_out"]))
    mda_in = tf.constant(f32(st["mda_in"]))
    mda_rec = tf.constant(f32(st["mda_rec"]))
    offdiag = tf.constant(f32(st["offdiag"]))

    def step(state, elems):
        """One 20 ms step (notebook cell 8): activity update, then dopamine-gated plasticity."""
        x, w_in, w_rec = tf.split(state, [1, n_in, n_rec], 0)
        u_in, n_r, t0, tda = elems
        w_in = f_weight(w_in)
        w_rec = f_weight(w_rec) * offdiag

        r = f_hidden(x)
        x = (1 - t0) * ((1 - alpha) * x
                        + alpha * (tf.matmul(r * f_rec, w_rec)            # recurrent
                                   + b_rec                                # bias
                                   + tf.matmul(tf.reshape(u_in, (1, -1)), w_in)   # input
                                   + tf.reshape(n_r, (1, -1)))            # noise
                        ) + t0 * x0                                       # reset at trial start

        u_col, r_col, r_row = tf.reshape(u_in, (-1, 1)), tf.reshape(r, (-1, 1)), tf.reshape(r, (1, -1))
        d_in = dt * (tda * c_da[0] * tf.matmul(u_col, tf.ones((1, n_rec)))      # presynaptic only
                     + tda * c_da[1] * tf.matmul(tf.ones((n_in, 1)), r_row)     # postsynaptic only
                     + tda * c_da[2] * tf.matmul(u_col, r_row))                 # Hebbian
        w_in = w_in + d_in * mda_in
        d_rec = dt * (tda * c_da[3] * tf.matmul(r_col, tf.ones((1, n_rec)))
                      + tda * c_da[4] * tf.matmul(tf.ones((n_rec, 1)), r_row)
                      + tda * c_da[5] * tf.matmul(r_col, r_row))
        w_rec = w_rec + d_rec * mda_rec

        w_in = f_weight(w_in)
        w_rec = f_weight(w_rec) * offdiag
        return tf.concat([x, w_in, w_rec], 0)

    states = tf.scan(step, (u_ph, nrec_ph, t0_ph, da_ph),
                     initializer=tf.concat([x0, w0_in, w0_rec], 0))
    x_seq = states[:, 0, :]                                   # (L, n_rec) activity state
    r_seq = f_hidden(x_seq)                                   # firing rates
    z = f_output(tf.matmul(r_seq, f_weight(w0_out) * f_out) + b_out)   # reward estimate

    loss_z = tf.reduce_mean((target_ph - z * tsch_ph) ** 2)
    loss_r = tf.reduce_mean(r_seq ** 2)
    loss = loss_z + cfg["rate_penalty"] * loss_r

    opt = tf.train.AdamOptimizer(learning_rate=cfg["lr"])
    grads_vars = [(g, v) for g, v in opt.compute_gradients(loss) if g is not None]
    grads, tvars = zip(*grads_vars)
    if cfg["clip"] > 0:
        grads, gnorm = tf.clip_by_global_norm(grads, cfg["clip"])
    else:
        gnorm = tf.global_norm(grads)
    train_op = opt.apply_gradients(zip(grads, tvars))

    return dict(u=u_ph, noise_rec=nrec_ph, t0=t0_ph, da=da_ph, target=target_ph, t_sch=tsch_ph,
                z=z, r=r_seq, loss=loss, loss_z=loss_z, loss_r=loss_r, grad_norm=gnorm,
                train_op=train_op, params=[x0, w0_in, w0_rec, w0_out, c_da, b_rec, b_out])


def feed(g, session, cfg, rng):
    """Feed dict for one session; draws fresh recurrent noise each call."""
    L = session["u"].shape[0]
    if cfg["noise"]:
        std = np.sqrt(2 / task.DT * 0.015 ** 2)    # notebook: var_rec = 2/dt * 0.015^2
        noise = rng.normal(0, std, (L, cfg["nrec"])).astype(np.float32)
    else:
        noise = np.zeros((L, cfg["nrec"]), np.float32)
    return {g["u"]: session["u"], g["noise_rec"]: noise, g["t0"]: session["t0"],
            g["da"]: session["da"], g["target"]: session["target"], g["t_sch"]: session["t_sch"]}


def make_session(threads=None):
    """TF session limited to the CPUs Slurm gave the job."""
    import os
    n = threads or int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    conf = tf.ConfigProto(intra_op_parallelism_threads=n, inter_op_parallelism_threads=n)
    return tf.Session(config=conf)
