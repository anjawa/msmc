import numpy as np

import msmc._core as _core


def standard_error(x):
    """
    Standard error of the mean of a correlated series.

    The autocovariances are computed via FFT; the integrated
    autocorrelation time tau is estimated with Geyer's initial monotone
    sequence (as in Stan's ESS diagnostic) and floored at 1.
    """
    x = np.asarray(x, dtype=float)
    m = x.size
    dev = x - x.mean()

    # autocovariances c(0..m-1); rfft zero-pads to 2m
    spectrum = np.fft.rfft(dev, 2 * m)
    c = np.fft.irfft(np.abs(spectrum) ** 2, 2 * m)[:m] / m

    if c[0] == 0.0:
        return 0.0  # constant series

    # tau = 1 + 2 sum_k rho(k), summed over pair sums rho(2k) + rho(2k+1)
    # while they stay positive and monotonically decreasing.
    n_pairs = m // 2
    pairs = (c[0 : 2 * n_pairs : 2] + c[1 : 2 * n_pairs : 2]) / c[0]
    negative = np.nonzero(pairs < 0)[0]
    if negative.size:
        pairs = pairs[: negative[0]]
    pairs = np.minimum.accumulate(pairs)
    tau = max(-1.0 + 2.0 * pairs.sum(), 1.0)

    return np.sqrt(c[0] * tau / m)


def overlap_estimate(sign_t, over_t, sign_r, over_r):
    """
    Ratio (s_t / o_t) (o_r / s_r) of the cluster integrals and its standard
    error, from the batch means of the target chain (sign_t, over_t) and of
    the reference chain (sign_r, over_r).

    The error is linearized in absolute form, so it stays finite if the mean
    sign s_t is zero. The chains are independent, so their variances add.
    """
    s_t, o_t = sign_t.mean(), over_t.mean()
    s_r, o_r = sign_r.mean(), over_r.mean()
    ratio = (s_t / o_t) * (o_r / s_r)

    # d ratio = scale ds_t - ratio do_t/o_t + ratio (do_r/o_r - ds_r/s_r)
    scale = o_r / (o_t * s_r)
    influence_t = scale * sign_t - ratio * over_t / o_t
    influence_r = ratio * (over_r / o_r - sign_r / s_r)
    error_t = standard_error(influence_t)
    error_r = standard_error(influence_r)
    error = np.sqrt(error_t**2 + error_r**2)

    return ratio, error


class MetropolisHastings(_core.MetropolisHastings):
    """
    Mayer Sampling Monte Carlo (Singh & Kofke, 2004).

    Computes virial coefficients using Metropolis-Hastings MCMC
    with a hard-sphere reference system.

    Parameters
    ----------
    target_model : Model
        Target model (PairPotential + virial coefficients).
    ref_model : Model
        Reference model (PairPotential + virial coefficients).
    """

    def __init__(self, target_model, ref_model):
        super().__init__(target_model=target_model, ref_model=ref_model)
        self._ref_model = ref_model

    def sample_virial(self, virial_no=2, num_samples=100000, warmup=20000, seed=42):
        """
        Overlap sampling MSMC (Benjamin, Schultz & Kofke, 2007).

        The proposal step size is tuned during warmup (target 30-40 %
        acceptance) and frozen afterwards.

        The standard error accounts for autocorrelation (as in Stan's ESS
        diagnostic).

        The call releases the GIL, so several calls can run in parallel threads.

        Parameters
        ----------
        virial_no : int, optional
            Virial coefficient number (default 2).
        num_samples : int, optional
            Number of production MCMC samples per chain (default 100000).
        warmup : int, optional
            Burn-in samples used for equilibration and step-size tuning
            (default 20000).
        seed : int, optional
            Random seed for reproducibility.

        Returns
        -------
        tuple[float, float]
            Estimated virial coefficient and its standard error.
        """
        sign_t, over_t, sign_r, over_r = super().sample_virial(
            virial_no, num_samples, warmup, seed
        )
        sign_t = np.asarray(sign_t)
        over_t = np.asarray(over_t)
        sign_r = np.asarray(sign_r)
        over_r = np.asarray(over_r)

        ratio, ratio_error = overlap_estimate(sign_t, over_t, sign_r, over_r)
        b_ref = self._ref_model.virial[virial_no]

        return b_ref * ratio, abs(b_ref) * ratio_error
