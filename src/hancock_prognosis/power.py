"""Power and minimum detectable effect for paired concordance-index comparisons.

Paper: Methods, "Statistical Power"; Supplementary Note S9. The minimum
detectable paired Delta c at 80% power with rho = 0.7 is mde_analytical(E, 0.7)
for E test events: 0.080 for 25 events, 0.082 for 24, 0.107 for 14 and 0.179
for 5. The root-mean-square error of the analytical power against the Monte
Carlo power is 0.009. The value for recurrence (0.102) applies the same formula
with the standard error of the recurrence analysis (0.047, from
clinpath_recurrence.json) in place of SE_ref.

The output's block "paper_values" also holds:
  * the test events needed to detect a gain of 0.05 at 80% power with rho = 0.7
    (64.3, so 65; Discussion, "Clinical Use and Next Steps");
  * the false-positive rate of the decision rule (a 95% CI of Delta c above zero
    in at least two of three seeds): each lower bound lies above zero with
    probability at most 2.5% when there is no gain, so the expected number of
    such seeds is at most 3 x 2.5% and, by Markov's inequality, the chance of
    two or more is at most 3 x 2.5% / 2 = 3.75%, whatever the dependence
    between seeds (Methods; Note S8);
  * the power of the rule if the three seeds were independent, each interval
    excluding zero with probability 0.8: 0.896 for at least two of three and
    0.512 for all three (Note S9).

Characterises the statistical power and the minimum detectable effect (MDE) of
paired-bootstrap tests of Delta c = c_B - c_A over a grid of
  * sample sizes   n_test in {50, 69, 100, 152, 200, 300, 500, 750, 1000}
  * event rates    r in {0.10, 0.16, 0.25, 0.40}
  * correlations   rho in {0.3, 0.5, 0.7, 0.9}  (paired-bootstrap c-index correlation)
  * effect sizes   Delta c in {0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.15, 0.20}

Method, analytical
------------------
1. Empirical SE anchor: the bootstrap standard deviation of the Clin+Path
   model's concordance index in clinpath_ci.json (3 seeds x B=500):
      SE_ref = mean(0.0386, 0.0355, 0.0367) = 0.03694  at n_events_ref = 25.
2. SE scaling:  SE_c(E) = SE_ref x sqrt(E_ref / E)  where E = n x event_rate.
3. Paired SE:   SE_Dc(E, rho) = SE_c(E) x sqrt(2(1 - rho)).
4. Power:       Phi(Dc / SE_Dc - z_{alpha/2})  (two-sided approximation; valid for Dc > 0).
5. MDE:         (z_{alpha/2} + z_beta) x SE_Dc  at target power beta.
6. CI width:    2 x z_{alpha/2} x SE_c  (single model) or  2 x z_{alpha/2} x SE_Dc  (paired).

Check, bivariate-normal Monte Carlo
-----------------------------------
Approximates the paired bootstrap as drawing B=500 sample pairs
  (c_A_b, c_B_b) ~ BivN([c_A, c_A+Dc], Sigma)
with Sigma = SE_c^2 x [[1, rho],[rho, 1]].
Power_MC = fraction of N_MC=2000 trials where the 95% percentile CI excludes 0.

Test sets of the paper: all patients, 152 test patients with 25 events; the
323 patients with both slide types, 69 test patients with 13 events.

Input:  results/clinpath_ci/clinpath_ci.json (run analyses/main/02_clinpath_model_ci.py first)
Output: results/power/power.json
"""
from __future__ import annotations

import json

import numpy as np
from scipy import stats

from hancock_prognosis.paths import REPO_ROOT, RESULTS_DIR, results_dir

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
OUT_DIR = results_dir("power")
CLINPATH_CI_FILE = RESULTS_DIR / "clinpath_ci" / "clinpath_ci.json"

# ---------------------------------------------------------------------------
# Simulation parameters
# ---------------------------------------------------------------------------
# SE anchor: mean over the three seeds of the bootstrap standard deviation of the
# Clin+Path model's concordance index (B=500), from clinpath_ci.json.
if not CLINPATH_CI_FILE.exists():
    raise FileNotFoundError(
        f"{CLINPATH_CI_FILE.relative_to(REPO_ROOT)} is missing: "
        "run analyses/main/02_clinpath_model_ci.py first")
_ci_per_seed = json.loads(CLINPATH_CI_FILE.read_text())["per_seed"]
SE_REF = sum(s["bootstrap_std"] for s in _ci_per_seed) / len(_ci_per_seed)
N_EVENTS_REF = 25

# Grid
N_TEST_GRID = [50, 69, 100, 152, 200, 300, 500, 750, 1000]
EVENT_RATE_GRID = [0.10, 0.16, 0.25, 0.40]
RHO_GRID = [0.3, 0.5, 0.7, 0.9]
DELTA_C_GRID = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.15, 0.20]

# Statistical parameters
ALPHA = 0.05
Z_ALPHA_2 = stats.norm.ppf(1 - ALPHA / 2)   # 1.9600
TARGET_POWER = 0.80
Z_BETA = stats.norm.ppf(TARGET_POWER)         # 0.8416

# Monte Carlo validation
N_MC = 2000
B_BOOT = 500
MC_SEED = 20260519

# ---------------------------------------------------------------------------
# Core analytical functions
# ---------------------------------------------------------------------------

def se_cindex(n_events: float) -> float:
    """Bootstrap SE of c-index, scaled from empirical anchor."""
    return SE_REF * np.sqrt(N_EVENTS_REF / max(n_events, 0.5))


def se_delta_c(n_events: float, rho: float) -> float:
    """Paired-bootstrap SE for Δc = c_B - c_A."""
    return se_cindex(n_events) * np.sqrt(2.0 * (1.0 - rho))


def ci_width_single(n_events: float, z: float = Z_ALPHA_2) -> float:
    """Full 95% CI width for a single c-index estimate."""
    return 2.0 * z * se_cindex(n_events)


def power_analytical(delta_c: float, n_events: float, rho: float,
                     alpha: float = ALPHA) -> float:
    """Two-sided power for paired-bootstrap Δc test (normal approximation)."""
    z = stats.norm.ppf(1.0 - alpha / 2.0)
    se = se_delta_c(n_events, rho)
    if se == 0:
        return 1.0 if delta_c > 0 else 0.0
    # Two-sided: P(reject | Δc_true = delta_c)
    ncp = delta_c / se
    return float(stats.norm.sf(z - ncp) + stats.norm.cdf(-z - ncp))


def mde_analytical(n_events: float, rho: float,
                   power: float = TARGET_POWER, alpha: float = ALPHA) -> float:
    """Minimum detectable effect at given power (two-sided)."""
    z_a = stats.norm.ppf(1.0 - alpha / 2.0)
    z_b = stats.norm.ppf(power)
    return float((z_a + z_b) * se_delta_c(n_events, rho))


def events_for_mde(delta_c: float, rho: float,
                   power: float = TARGET_POWER, alpha: float = ALPHA) -> float:
    """Test events at which the minimum detectable effect equals delta_c."""
    return float(N_EVENTS_REF * (mde_analytical(N_EVENTS_REF, rho, power, alpha) / delta_c) ** 2)


def paper_values() -> dict:
    """Values printed in the paper that follow from the formulas above."""
    e_005 = events_for_mde(0.05, 0.7)
    p_bound = ALPHA / 2          # one lower bound above zero when there is no gain
    p = TARGET_POWER             # one interval excluding zero at the minimum detectable effect
    return {
        "events_for_delta_c_0_05": {"rho": 0.7, "power": TARGET_POWER,
                                    "n_events": e_005, "n_events_whole": int(np.ceil(e_005))},
        "rule_two_of_three": {
            "false_positive_bound": 3 * p_bound / 2,
            "power_two_or_more_if_independent": 3 * p**2 * (1 - p) + p**3,
            "power_all_three_if_independent": p**3,
        },
    }


# ---------------------------------------------------------------------------
# BivariateNormal Monte Carlo validation
# ---------------------------------------------------------------------------

def power_mc(delta_c: float, n_events: float, rho: float,
             n_mc: int = N_MC, b_boot: int = B_BOOT,
             seed: int = MC_SEED, alpha: float = ALPHA) -> float:
    """
    BivariateNormal Monte Carlo for the paired bootstrap.

    Correctly simulates TWO sources of variability:
    1. Sampling variability: the observed (c_A_obs, c_B_obs) on a random test set
       is drawn from BivN([c_A_true, c_B_true], Σ) — different for each MC trial.
    2. Bootstrap variability: B bootstrap resamples of that test set each give a
       (c_A_b, c_B_b) drawn from BivN([c_A_obs, c_B_obs], Σ).
    Power = fraction of trials where percentile CI for (c_B_b − c_A_b) excludes 0.

    Under normality, this converges to Φ(Δc/SE_Δc − z_{α/2}) (same as analytical).
    """
    rng = np.random.default_rng(seed)
    se = se_cindex(n_events)
    c_A_true = 0.77
    c_B_true = c_A_true + delta_c
    cov = se**2 * np.array([[1.0, rho], [rho, 1.0]])

    reject_count = 0
    for _ in range(n_mc):
        # Step 1: draw one realised test-set observation (sampling variability)
        obs = rng.multivariate_normal([c_A_true, c_B_true], cov)
        # Step 2: simulate B bootstrap resamples of that test set
        boot = rng.multivariate_normal(obs, cov, size=b_boot)
        diffs = boot[:, 1] - boot[:, 0]
        lo = np.percentile(diffs, 100 * alpha / 2)
        if lo > 0:
            reject_count += 1
    return reject_count / n_mc


# ---------------------------------------------------------------------------
# Full grid computation
# ---------------------------------------------------------------------------

def compute_full_grid() -> dict:
    """Compute power / MDE / CI-width for the entire parameter grid."""
    results = {
        "parameters": {
            "se_ref": SE_REF,
            "n_events_ref": N_EVENTS_REF,
            "alpha": ALPHA,
            "target_power": TARGET_POWER,
            "z_alpha_2": float(Z_ALPHA_2),
            "z_beta": float(Z_BETA),
        },
        "grid": [],
        "mde_table": [],
        "ci_width_table": [],
    }

    for n in N_TEST_GRID:
        for er in EVENT_RATE_GRID:
            n_events = n * er
            se_c = se_cindex(n_events)
            ci_w = ci_width_single(n_events)

            results["ci_width_table"].append({
                "n_test": n,
                "event_rate": er,
                "n_events": n_events,
                "se_c": round(se_c, 6),
                "ci_width_single": round(ci_w, 6),
                "ci_halfwidth": round(ci_w / 2, 6),
            })

            for rho in RHO_GRID:
                mde = mde_analytical(n_events, rho)
                results["mde_table"].append({
                    "n_test": n,
                    "event_rate": er,
                    "n_events": round(n_events, 1),
                    "rho": rho,
                    "mde_80pct": round(mde, 6),
                    "se_delta_c": round(se_delta_c(n_events, rho), 6),
                    "ci_width_delta_c": round(2 * Z_ALPHA_2 * se_delta_c(n_events, rho), 6),
                })

                for dc in DELTA_C_GRID:
                    pw = power_analytical(dc, n_events, rho)
                    results["grid"].append({
                        "n_test": n,
                        "event_rate": er,
                        "n_events": round(n_events, 1),
                        "rho": rho,
                        "delta_c": dc,
                        "power_analytical": round(pw, 6),
                        "se_c": round(se_c, 6),
                        "se_delta_c": round(se_delta_c(n_events, rho), 6),
                    })

    return results


def run_mc_validation() -> list[dict]:
    """Run BivariateNormal MC for a reduced grid (key validation cells)."""
    validation_cells = [
        {"n_events": 25, "rho": 0.7, "delta_c": 0.04},
        {"n_events": 25, "rho": 0.7, "delta_c": 0.06},
        {"n_events": 25, "rho": 0.7, "delta_c": 0.10},
        {"n_events": 25, "rho": 0.7, "delta_c": 0.15},
        {"n_events": 25, "rho": 0.7, "delta_c": 0.20},
        {"n_events": 13, "rho": 0.7, "delta_c": 0.06},
        {"n_events": 13, "rho": 0.7, "delta_c": 0.10},
        {"n_events": 13, "rho": 0.7, "delta_c": 0.15},
        {"n_events": 13, "rho": 0.7, "delta_c": 0.20},
        {"n_events": 25, "rho": 0.5, "delta_c": 0.06},
        {"n_events": 25, "rho": 0.9, "delta_c": 0.06},
        {"n_events": 50, "rho": 0.7, "delta_c": 0.06},
        {"n_events": 100, "rho": 0.7, "delta_c": 0.06},
    ]

    mc_results = []
    for i, cell in enumerate(validation_cells):
        pw_analytic = power_analytical(cell["delta_c"], cell["n_events"], cell["rho"])
        seed = MC_SEED + i * 1000
        pw_mc = power_mc(cell["delta_c"], cell["n_events"], cell["rho"], seed=seed)
        mc_results.append({
            **cell,
            "power_analytical": round(pw_analytic, 6),
            "power_mc": round(pw_mc, 6),
            "mc_error": round(abs(pw_mc - pw_analytic), 6),
            "seed": seed,
            "n_mc": N_MC,
            "b_boot": B_BOOT,
        })
        print(f"  MC [{i+1}/{len(validation_cells)}] E={cell['n_events']}, ρ={cell['rho']}, "
              f"Δc={cell['delta_c']}: analytic={pw_analytic:.3f}, MC={pw_mc:.3f}")

    return mc_results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 65)
    print("Power simulation")
    print(f"SE anchor: {SE_REF:.5f} at n_events_ref = {N_EVENTS_REF}")
    print(f"Grid: {len(N_TEST_GRID)} n × {len(EVENT_RATE_GRID)} er × "
          f"{len(RHO_GRID)} ρ × {len(DELTA_C_GRID)} Δc = "
          f"{len(N_TEST_GRID)*len(EVENT_RATE_GRID)*len(RHO_GRID)*len(DELTA_C_GRID)} cells")
    print("=" * 65)

    # Step 1 — Analytical grid
    print("\n[1/3] Computing full analytical grid...")
    grid_results = compute_full_grid()

    # Step 2 — Monte Carlo validation
    print("\n[2/3] Running BivariateNormal MC validation (13 cells, N_MC=2000)...")
    mc_results = run_mc_validation()
    grid_results["mc_validation"] = mc_results
    grid_results["paper_values"] = paper_values()

    rmse = float(np.sqrt(np.mean([(r["power_mc"] - r["power_analytical"])**2
                                   for r in mc_results])))
    print(f"\n  MC validation RMSE: {rmse:.5f}")

    # Step 3 — Save JSON
    print("\n[3/3] Saving JSON...")
    json_path = OUT_DIR / "power.json"
    with open(json_path, "w") as f:
        json.dump(grid_results, f, indent=2)
    print(f"  JSON saved: {json_path}")

    mde_152 = mde_analytical(25, 0.7)
    mde_69  = mde_analytical(13, 0.7)

    # Print summary
    print("\n" + "=" * 65)
    print("COMPLETE — Key numbers:")
    print(f"  SE_ref              = {SE_REF:.5f} (at E=25)")
    print(f"  CI half-width E=25  = {se_cindex(25)*Z_ALPHA_2:.4f}")
    print(f"  CI half-width E=13  = {se_cindex(13)*Z_ALPHA_2:.4f}")
    print(f"  MDE (n=152, ρ=0.7)  = {mde_152:.4f}")
    print(f"  MDE (n=69,  ρ=0.7)  = {mde_69:.4f}")
    print(f"  MC validation RMSE  = {rmse:.5f}")
    print()
    print("Output path:")
    print(f"  JSON:    {json_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()
