"""Task generation for the multi-dimensional probabilistic learning (MDPL) RNN.

Pure NumPy. Reproduces `generateinput` and the trial ordering (`sdshffle`) from the
notebooks in ../ (analyzeRNN_*.ipynb), so the scripts in this folder see exactly
the same inputs, targets and dopamine signals as the original model.
"""
import numpy as np

# ---------------------------------------------------------------------------
# Trial timing (identical to the notebooks)
# ---------------------------------------------------------------------------
DT = 0.020                       # 20 ms time step
TAU = 0.100                      # 100 ms time constant
ALPHA = DT / TAU                 # 0.2
T = np.linspace(-0.5, 1.5, 1 + 2 * int(1.0 / DT))   # 101 time points per trial
STEPS = len(T)
T_S = (T > 0.0) & (T <= 1.2)     # stimulus on screen
T_DA = (T > 1.0) & (T <= 1.2)    # dopamine / feedback window
T_CH = (T > 0.7) & (T <= 1.0)    # readout window (target = reward probability)
T_SCH = 1.5 * (T < 0.0) + T_CH   # loss weights: quiet before stimulus, correct in readout
T0 = np.isclose(T, -0.5).astype(float)   # first step of each trial: reset activity to x0

N_OBJ = 27
N_IN = 63                        # 9 features + 27 conjunctions + 27 object identities

# ---------------------------------------------------------------------------
# Reward schedules
# ---------------------------------------------------------------------------
PROB_MDPRL = np.zeros((3, 3, 3))
PROB_MDPRL[:, :, 0] = [[0.92, 0.75, 0.43], [0.50, 0.50, 0.50], [0.57, 0.25, 0.08]]
PROB_MDPRL[:, :, 1] = [[0.16, 0.75, 0.98], [0.50, 0.50, 0.50], [0.02, 0.25, 0.84]]
PROB_MDPRL[:, :, 2] = PROB_MDPRL[:, :, 0]

# Object o = flat index of (row i, column j, slice d) in C order: o = 9*i + 3*j + d.
# Following generateinput: shape = column j, pattern = row i, color = slice d.
_i, _j, _d = np.indices((3, 3, 3))
SHAPE = _j.flatten()
PATTERN = _i.flatten()
COLOR = _d.flatten()


def object_inputs():
    """(27, 63) on/off input pattern for each object, same unit layout as generateinput."""
    U = np.zeros((N_OBJ, N_IN))
    for o in range(N_OBJ):
        s, p, c = SHAPE[o], PATTERN[o], COLOR[o]
        U[o, s] = 1                      # shape        0-2
        U[o, 3 + p] = 1                  # pattern      3-5
        U[o, 6 + c] = 1                  # color        6-8
        U[o, 9 + s * 3 + p] = 1          # shape x pattern   9-17
        U[o, 18 + p * 3 + c] = 1         # pattern x color  18-26
        U[o, 27 + s * 3 + c] = 1         # shape x color    27-35
        U[o, 36 + o] = 1                 # object identity  36-62
    return U


_OBJ_INPUT = object_inputs()


def trial_order(n_reps, rng=None, shuffle=False):
    """Object shown on each trial: n_reps blocks, each containing all 27 objects once.

    The notebooks always use the fixed order 0..26 within every block (`sdshffle`).
    shuffle=True randomizes the order within each block instead.
    """
    blocks = []
    for _ in range(n_reps):
        b = np.arange(N_OBJ)
        if shuffle:
            b = rng.permutation(b)
        blocks.append(b)
    return np.concatenate(blocks)


def generate_session(prob, n_reps, rng, shuffle=False):
    """Build one session as a single long sequence (trials concatenated in time).

    Returns a dict of float32 arrays with L = n_trials * 101 rows:
      u      (L, 63)  stimulus input
      da     (L, 1)   dopamine: +1 rewarded / -1 unrewarded during the feedback window
      target (L, 1)   object's true reward probability during the readout window, else 0
      t_sch  (L, 1)   loss weights
      t0     (L, 1)   1 on the first step of each trial (activity reset)
    plus per-trial arrays: obj, prob_trial, reward.
    """
    prob_flat = np.asarray(prob, float).flatten()
    obj = trial_order(n_reps, rng, shuffle)
    n_trials = len(obj)
    p_trial = prob_flat[obj]
    reward = rng.binomial(1, p_trial)

    s_on = T_S.astype(float)
    u = (_OBJ_INPUT[obj][:, None, :] * s_on[None, :, None]).reshape(-1, N_IN)
    da = (T_DA[None, :] * np.where(reward, 1.0, -1.0)[:, None]).reshape(-1, 1)
    target = (T_CH[None, :] * p_trial[:, None]).reshape(-1, 1)
    t_sch = np.tile(T_SCH, n_trials).reshape(-1, 1)
    t0 = np.tile(T0, n_trials).reshape(-1, 1)
    f32 = lambda a: a.astype(np.float32)
    return dict(u=f32(u), da=f32(da), target=f32(target), t_sch=f32(t_sch), t0=f32(t0),
                obj=obj, prob_trial=p_trial, reward=reward, n_trials=n_trials)


def random_environment(rng):
    """Pretraining environment: an independent random reward probability for each object."""
    return rng.uniform(0.0, 1.0, size=(3, 3, 3))


def trial_estimates(z, n_trials):
    """Network's reward estimate on each trial: mean output during the readout window."""
    z = np.asarray(z).reshape(n_trials, STEPS)
    return z[:, T_CH].mean(axis=1)


def summarize(est, session, n_reps):
    """Per-block Pearson correlation and mean squared error between estimates and truth."""
    est = np.asarray(est).reshape(n_reps, N_OBJ)
    true = session["prob_trial"].reshape(n_reps, N_OBJ)
    corr = [np.corrcoef(e, t)[0, 1] if np.std(e) > 0 else np.nan for e, t in zip(est, true)]
    mse = ((est - true) ** 2).mean(axis=1)
    return np.array(corr), mse
