"""Reusable aphid helpers for full profile HMM training and evaluation.

Requires R, the R package aphid, and the Python packages rpy2, numpy,
and pandas in the active environment. Importing this module loads aphid.
"""

import time

import numpy as np
import pandas as pd
import rpy2.robjects as ro
from rpy2.robjects.packages import importr

aphid = importr("aphid")
AMINO = frozenset("ACDEFGHIKLMNPQRSTVWY")


def clean_sequence(seq):
    """Return an unaligned protein string, without explicit boundary markers."""
    if hasattr(seq, "seq"):
        seq = seq.seq

    if isinstance(seq, (ro.StrVector, list, tuple, np.ndarray)):
        seq = "".join(str(residue) for residue in seq)
    else:
        seq = str(seq)

    seq = seq.strip().upper()
    if seq.startswith("^"):
        seq = seq[1:]
    if seq.endswith("$"):
        seq = seq[:-1]

    if not seq:
        raise ValueError("Empty protein sequence.")
    invalid = set(seq) - AMINO
    if invalid:
        raise ValueError(f"Unsupported residues: {sorted(invalid)}")
    return seq


def clean_sequences(sequences, name="sequences"):
    if sequences is None:
        return None
    if isinstance(sequences, (str, ro.StrVector)):
        raise TypeError(f"{name} must be a collection of sequences, not a single sequence.")
    cleaned = []
    for i, seq in enumerate(sequences):
        try:
            cleaned.append(clean_sequence(seq))
        except ValueError as exc:
            raise ValueError(f"{name}[{i}]: {exc}") from exc
    return cleaned


def to_r_sequences(sequences):
    """Convert a collection of sequences to an R list of residue vectors."""
    return ro.r["strsplit"](
        ro.StrVector(clean_sequences(sequences)), ""
    )


def build_aphid_model(A0, B0, match_len):
    """
    Construct an aphid profile HMM using predefined
    transition and emission probability matrices.

    Silent delete states are retained.

    Parameters
    ----------
    A0 : pd.DataFrame
        Transition matrix (TO, FROM).
        Each column must sum to 1.

    B0 : pd.DataFrame
        Emission matrix (SYMBOL, STATE).
        Each column must sum to 1.

    match_len : int
        Index of the terminal match state.

    Returns
    -------
    model : R PHMM object
        Profile HMM compatible with aphid.
    """

    # Convert NumPy integer to native Python integer
    match_len = int(match_len)
    L = match_len - 1

    if L < 1:
        raise ValueError(
            "At least one internal match state is required."
        )

    amino = list("ACDEFGHIKLMNPQRSTVWY")

    transitions = [
        "DD", "DM", "DI",
        "MD", "MM", "MI",
        "ID", "IM", "II"
    ]

    # =========================================
    # 1. Convert transition matrix
    # =========================================

    A = pd.DataFrame(
        0.0,
        index=transitions,
        columns=range(L + 1),
        dtype=np.float64
    )

    def get_transition(to_state, from_state):
        if (
            to_state in A0.index
            and from_state in A0.columns
        ):
            return float(
                A0.loc[to_state, from_state]
            )

        return 0.0

    for j in range(L + 1):

        # Delete -> Delete
        A.loc["DD", j] = get_transition(
            f"D{j+1}", f"D{j}"
        )

        # Delete -> Match
        A.loc["DM", j] = get_transition(
            f"M{j+1}", f"D{j}"
        )

        # Match -> Delete
        A.loc["MD", j] = get_transition(
            f"D{j+1}", f"M{j}"
        )

        # Match -> Match
        A.loc["MM", j] = get_transition(
            f"M{j+1}", f"M{j}"
        )

        # Match -> Insert
        A.loc["MI", j] = get_transition(
            f"I{j}", f"M{j}"
        )

        # Insert -> Match
        A.loc["IM", j] = get_transition(
            f"M{j+1}", f"I{j}"
        )

        # Insert -> Insert
        A.loc["II", j] = get_transition(
            f"I{j}", f"I{j}"
        )

        # Forbidden Plan7 transitions
        A.loc["DI", j] = 0.0
        A.loc["ID", j] = 0.0

    # =========================================
    # 2. Extract match emission probabilities
    # =========================================

    match_states = [
        f"M{j}" for j in range(1, L + 1)
    ]

    E = B0.loc[
        amino,
        match_states
    ].copy()

    E.columns = range(1, L + 1)

    # =========================================
    # 3. Extract insert emission probabilities
    # =========================================

    insert_states = [
        f"I{j}" for j in range(L + 1)
    ]

    insert_emissions = B0.loc[
        amino,
        insert_states
    ].to_numpy(dtype=np.float64)

    qe = insert_emissions[:, 0].copy()

    # aphid uses a shared insert emission
    # distribution across all insert states

    if not np.allclose(
        insert_emissions,
        qe[:, None]
    ):
        raise ValueError(
            "aphid requires identical emission "
            "probabilities across insert states."
        )

    # =========================================
    # 4. Background transition probabilities
    # =========================================

    qa = A.sum(axis=1).to_numpy(dtype=np.float64, copy=True)

    # Normalize background transitions by source-state group (D, M, I).
    for offset in (0, 3, 6):
        total = qa[offset:offset + 3].sum()
        if total > 0:
            qa[offset:offset + 3] /= total

    # =========================================
    # 5. Validate probability matrices
    # =========================================

    if not np.allclose(
        A0.sum(axis=0), 1.0
    ):
        raise ValueError(
            "Original transition matrix is "
            "not column-stochastic."
        )

    if not np.allclose(
        B0.sum(axis=0), 1.0
    ):
        raise ValueError(
            "Original emission matrix is "
            "not column-stochastic."
        )

    for values in [A.to_numpy(), E.to_numpy(), qe]:
        if not np.all(np.isfinite(values)):
            raise ValueError("Non-finite probabilities.")

        if np.any(values < 0):
            raise ValueError("Negative probabilities.")

    # Match emission normalization
    np.testing.assert_allclose(
        E.sum(axis=0),
        1.0
    )

    # Insert emission normalization
    np.testing.assert_allclose(
        qe.sum(),
        1.0
    )

    # Match transition normalization
    np.testing.assert_allclose(
        A.loc[
            ["MM", "MI", "MD"]
        ].sum(axis=0),
        1.0
    )

    # Insert transition normalization
    np.testing.assert_allclose(
        A.loc[
            ["IM", "II", "ID"]
        ].sum(axis=0),
        1.0
    )

    # Delete transition normalization
    # Exclude position 0 because D0 does not exist
    np.testing.assert_allclose(
        A.loc[
            ["DM", "DD", "DI"]
        ].sum(axis=0).iloc[1:],
        1.0
    )

    # Background transition normalization
    np.testing.assert_allclose(
        qa.reshape(3, 3).sum(axis=1),
        1.0
    )

    # =========================================
    # 6. Construct the R PHMM object
    # =========================================

    make_phmm = ro.r("""
        function(A, E, qe, qa, L, amino, transitions) {

            L <- as.integer(L)

            A <- matrix(
                A,
                nrow = 9,
                ncol = L + 1,
                dimnames = list(
                    transition = transitions,
                    position = 0:L
                )
            )

            E <- matrix(
                E,
                nrow = length(amino),
                ncol = L,
                dimnames = list(
                    residue = amino,
                    position = seq_len(L)
                )
            )

            names(qe) <- amino
            names(qa) <- transitions

            model <- structure(
                list(
                    name = "Custom profile HMM",
                    description = "Manually initialized PHMM",
                    size = L,
                    alphabet = "amino",
                    A = log(A),
                    E = log(E),
                    qe = log(qe),
                    qa = log(qa)
                ),
                class = "PHMM"
            )

            return(model)
        }
    """)

    # =========================================
    # 7. Convert Python objects to R objects
    # =========================================

    model = make_phmm(
        ro.FloatVector(
            A.to_numpy().flatten(order="F").tolist()
        ),
        ro.FloatVector(
            E.to_numpy().flatten(order="F").tolist()
        ),
        ro.FloatVector(qe.tolist()),
        ro.FloatVector(qa.tolist()),
        ro.IntVector([int(L)]),
        ro.StrVector(amino),
        ro.StrVector(transitions)
    )

    return model


def forward_score_aphid(m, seq):
    """Full global log-likelihood of one validated protein sequence."""
    seq = clean_sequence(seq)
    result = aphid.forward(
        m,
        ro.StrVector(list(seq)),
        type="global",
        odds=False,
        logspace=True,
        DI=False,
        ID=False
    )
    ll = float(result.rx2("score")[0])
    if np.isnan(ll) or ll > 1e-8:
        raise ValueError(f"Invalid sequence log-likelihood: {ll}")
    return ll


def da_from_loglik(loglik, lengths, s=21):
    """Original DA convention, including the implicit terminal event."""
    loglik = np.asarray(loglik, dtype=float)
    lengths = np.asarray(lengths, dtype=float)
    x = 1.0 + loglik / (lengths * np.log(s))
    return np.where(x > 0, x, np.tanh(x / 8.0))


def evaluate_aphid(m, seqs):
    """Score each sequence once, then derive both LL and DA."""
    seqs = clean_sequences(seqs)
    ll = np.array([forward_score_aphid(m, seq) for seq in seqs])
    lengths = np.array([len(seq) + 1 for seq in seqs])
    return ll, da_from_loglik(ll, lengths)


def description_accuracy_aphid(m, seqs):
    """Per-sequence PHMM description accuracy."""
    return evaluate_aphid(m, seqs)[1]


def reference_forward_full(A0, B0, match_len, seq):
    """Scaled forward recursion on the original full pHMM (no delete elimination)."""
    seq = clean_sequence(seq)
    L = int(match_len) - 1
    states = list(A0.columns)
    index = {state: i for i, state in enumerate(states)}
    A = A0.loc[states, states].to_numpy(dtype=float)
    emitting = [state for state in B0.columns if state not in ("M0", f"M{L+1}")]
    ei = [index[state] for state in emitting]
    di = [index[f"D{j}"] for j in range(1, L + 1)]
    begin, end = index["M0"], index[f"M{L+1}"]

    def close_deletes(alpha):
        for d in di:
            alpha[d] = A[d, :] @ alpha
        return alpha

    alpha = np.zeros(len(states))
    alpha[begin] = 1.0
    alpha = close_deletes(alpha)
    logp = 0.0

    for residue in seq:
        next_alpha = np.zeros_like(alpha)
        next_alpha[ei] = (A[ei, :] @ alpha) * B0.loc[residue, emitting].to_numpy(dtype=float)
        scale = next_alpha.sum()
        if scale <= 0:
            return -np.inf
        alpha = close_deletes(next_alpha / scale)
        logp += np.log(scale)

    termination = A[end, :] @ alpha
    return float(logp + np.log(termination)) if termination > 0 else -np.inf


def build_aphid_pseudocounts(
    m,
    trans_strength=5.0,
    emit_strength=20.0
):
    """Fixed pseudocounts centered on the initial model."""

    make_pseudocounts = ro.r("""
        function(model, trans_strength, emit_strength) {

            n_insert <- model$size + 1L

            list(
                A = trans_strength * exp(model$A),

                E = emit_strength * exp(model$E),

                qe = n_insert * emit_strength *
                     exp(model$qe)
            )
        }
    """)

    return make_pseudocounts(
        m,
        float(trans_strength),
        float(emit_strength)
    )


def train_aphid(
    m,
    train_seqs,
    val_seqs=None,
    test_seqs=None,
    max_iter=200,
    tol=1e-3,
    trans_strength=5.0,
    emit_strength=20.0,
    verbose=True
):
    """One Baum–Welch update at a time, with silent delete states retained.

    Record iteration 0 and each update, cumulative CPU training time,
    training log-likelihood, and train/validation DA mean and std.
    Restore the best validation-DA model (including iteration 0).
    The test set is deliberately not scored during training.

    Convergence uses log-likelihood change, as in the original train_phmm
    implementation, rather than the MAP log-posterior.
    """
    train_seqs = clean_sequences(train_seqs, "train")
    val_seqs = clean_sequences(val_seqs, "validation")
    if not train_seqs:
        raise ValueError("At least one training sequence is required.")

    r_sequences = to_r_sequences(train_seqs)
    pseudocounts = build_aphid_pseudocounts(
        m, trans_strength=trans_strength, emit_strength=emit_strength
    )
    history, cpu = [], 0.0

    def copy_model(model):
        return ro.r["unserialize"](ro.r["serialize"](model, ro.NULL))

    def record(it):
        ll, da = evaluate_aphid(m, train_seqs)
        row = {
            "iter": it,
            "cpu_time": cpu,
            "loglik": float(ll.sum()),
            "train_da_mean": float(da.mean()),
            "train_da_std": float(da.std())
        }
        if val_seqs:
            val_da = description_accuracy_aphid(m, val_seqs)
            row["val_da_mean"] = float(val_da.mean())
            row["val_da_std"] = float(val_da.std())
        history.append(row)
        if verbose:
            extra = "".join(f"  {k} {v:.4f}" for k, v in row.items() if k.endswith("da_mean"))
            print(f"iter {it:3d}  cpu {cpu:7.1f}s  log-lik {row['loglik']:.2f}{extra}", flush=True)
        return row

    initial_row = record(0)
    best_score = initial_row.get("val_da_mean", -np.inf)
    best_model = copy_model(m) if val_seqs else None
    best_iter = 0

    for it in range(1, int(max_iter) + 1):
        t0 = time.process_time()
        m = aphid.train(
            m,
            r_sequences,
            method="BaumWelch",
            pseudocounts=pseudocounts,
            seqweights=ro.NULL,
            wfactor=1.0,
            logspace=True,
            maxiter=1,
            cores=1,
            quiet=True
        )
        cpu += time.process_time() - t0
        row = record(it)

        if val_seqs and row["val_da_mean"] > best_score:
            best_score = row["val_da_mean"]
            best_model = copy_model(m)
            best_iter = it

        previous_ll = history[-2]["loglik"]
        if np.isfinite(row["loglik"]) and np.isfinite(previous_ll):
            if abs(row["loglik"] - previous_ll) < tol:
                if verbose:
                    print(f"Converged at iteration {it}.")
                break

    if val_seqs:
        m = best_model
        if verbose:
            print(f"\nBest validation DA: {best_score:.4f} at iteration {best_iter}")
    else:
        best_iter = history[-1]["iter"]

    result = pd.DataFrame(history)
    result.attrs["selected_iter"] = best_iter
    return m, result
