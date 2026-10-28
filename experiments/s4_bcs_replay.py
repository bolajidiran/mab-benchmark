"""s4_bcs_replay.py (release 1.3.0, scripted in 1.4.0): the replay variant of the BCS for S4 on the
uniform-random OBD log and for the KuaiRec replays (Chapter Four, Sections "The BCS of S4 With the
Replay-Integrity Condition" and "Does the BCS Separate the Good Replay From the Bad?").

  obd_random_only        BCSCalculator.compute_replay with rho_S of the domain-matched Tier 1
                         against the full-log Tier 2 (s4_bcs_bridge.json, random_only), p_ind of
                         the 1-hour bins, T = mean accepted events, rho_shuffle and the matched
                         ratios of the within-hour shuffle test (s4_replay_bias.json).
  kuairec_p_indep        share of the 3,160 item pairs of the KuaiRec instance whose reward columns
                         over users have |Spearman rho| <= 0.3.
  kuairec_bursty         compute_replay for the BURSTY replay against the ONLINE truth (Tier 1).
  kuairec_three_condition  [rho_S vs online, T (Random's mean matched events), BCS, band] of the
                         IID, BURSTY and SHUFFLED replays.
Inputs: results/s4_bcs_bridge.json, s4_replay_bias.json, kuairec_bias.json, kuairec_dataset/.
Output: results/s4_bcs_replay.json
"""
import json

import numpy as np
from scipy import stats

import exp_common as E
from mab_benchmark.analysis.bcs import BCSCalculator
from mab_benchmark.environments import KuaiRecBandit

PRIMARY = "random_only: full-log Tier 2, domain-matched Tier 1"


def main():
    br = json.loads((E.OUT / "s4_bcs_bridge.json").read_text())
    rb = json.loads((E.OUT / "s4_replay_bias.json").read_text())["shuffle"]["random_only"]
    v = br["bcs_variants"][PRIMARY]
    p_ind = br["arm_independence"]["1h"]["p_indep"]
    obd = BCSCalculator.compute_replay(v["rho_S"], p_ind, 80, v["T_accepted"], rb["rho_shuffle"],
                                       rb["matched_ratio_vs_random_logged"], tier1_bias_free=True)

    env = KuaiRecBandit()
    rho = stats.spearmanr(env.R).statistic
    iu = np.triu_indices(env.K, 1)
    kp = float((np.abs(rho[iu]) <= 0.3).mean())

    kb = json.loads((E.OUT / "kuairec_bias.json").read_text())
    summ = kb["summary"]
    three = {}
    for cond in ("IID", "BURSTY", "SHUFFLED"):
        T = int(round(summ[cond]["mean_matched"]["B0_Random"]))
        b = BCSCalculator.compute(summ[cond]["spearman_vs_online"], kp, env.K, T)
        three[cond] = [round(summ[cond]["spearman_vs_online"], 4), T, b["BCS"], b["band"]]
    Tb = int(round(summ["BURSTY"]["mean_matched"]["B0_Random"]))
    bursty = BCSCalculator.compute_replay(summ["BURSTY"]["spearman_vs_online"], kp, env.K, Tb, kb["rho_shuffle"],
                                          summ["BURSTY"]["matched_ratio_vs_random"], tier1_bias_free=True)
    out = {"obd_random_only": obd, "kuairec_p_indep": kp, "kuairec_bursty": bursty, "kuairec_three_condition": three}
    E.write_json(out, E.OUT / "s4_bcs_replay.json")
    print(json.dumps({"BCS_R_obd": obd["BCS_R"], "kuairec_p_indep": kp, "BCS_R_kuairec_bursty": bursty["BCS_R"],
                      "three": three}, indent=1))


if __name__ == "__main__":
    main()
