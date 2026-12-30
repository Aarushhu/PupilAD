"""Train and validate the two PupilAD networks on the superdataset, over many epochs. Rules: TRAINING_PLAN.md.

python train_superdataset.py --data data/superdataset --repo . --out results/superdataset
    --task effort|flag|both   which network (default both)
    --epochs N --patience N   change the training length (defaults are the ones in the plan)
    --rehearse                run the final-test code on ordinary training people, to check that it works
    --final-test              score the locked people ONCE, after the design is frozen

Only group results are written. A research screening signal, not a diagnosis.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch import nn

SEEDS = (0, 1, 2)
STOP_SHARE = 0.15  # people of each training part who only decide when to stop
EFFORT = {"epochs": 60, "patience": 8, "batch": 512, "lr": 1e-3, "decay": 1e-3, "hidden": (64, 32), "dropout": 0.2}
FLAG = {"epochs": 300, "patience": 30, "batch": 256, "lr": 1e-3, "decay": 1e-2, "hidden": (32, 16), "dropout": 0.3}
MEMORY_WEIGHT, HIDE_SHARE = 0.2, 0.15
FIVE = ("digit_span", "nback", "oddball", "mci", "stroop")
SCORES = ["animals_60s", "words_learned", "words_recalled", "trails_a_s", "trails_b_s", "span_forward",
          "span_backward", "pupil_effort"]
PLAIN = ["age", "education", "apoe4_copies", "female"]
INPUTS = PLAIN + SCORES  # MMSE and tau are left out on purpose
FLAG_SOURCES, MIN_HEALTHY = ("ADNI", "El Haj 2022"), 10


class Net(nn.Module):
    def __init__(self, n_in, hidden, dropout, n_out=1):
        super().__init__()
        sizes, layers = (n_in, *hidden), []
        for a, b in zip(sizes, sizes[1:]):
            layers += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(dropout)]
        self.body, self.head = nn.Sequential(*layers), nn.Linear(sizes[-1], n_out)

    def forward(self, x):
        return self.head(self.body(x))


def tensor(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


def people_to_stop_on(people, strata, seed):
    """A share of the people in each stratum."""
    table = pd.DataFrame({"p": np.asarray(people), "s": np.asarray(strata)}).drop_duplicates("p")
    rng = np.random.default_rng(1000 + seed)
    out = []
    for _, part in table.groupby("s"):
        names = np.sort(part["p"].to_numpy())
        out.extend(rng.choice(names, max(1, round(STOP_SHARE * len(names))), replace=False))
    return set(out)


def fit_epochs(net, step_loss, stop_loss, n_rows, setting, seed):
    """Train until the loss of the stopping people hasn't improved for `patience` epochs. Keeps the best epoch."""
    generator = torch.Generator().manual_seed(seed)
    optimiser = torch.optim.AdamW(net.parameters(), lr=setting["lr"], weight_decay=setting["decay"])
    best, best_state, best_epoch, history = np.inf, None, 0, []
    for epoch in range(1, setting["epochs"] + 1):
        net.train()
        total = 0.0
        for rows in torch.randperm(n_rows, generator=generator).split(setting["batch"]):
            optimiser.zero_grad()
            loss = step_loss(net, rows)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimiser.step()
            total += float(loss.detach()) * len(rows)
        net.eval()
        with torch.no_grad():
            now = float(stop_loss(net))
        history.append((total / n_rows, now))
        if now < best - 1e-5:
            best, best_state, best_epoch = now, copy.deepcopy(net.state_dict()), epoch
        elif epoch - best_epoch >= setting["patience"]:
            break
    net.load_state_dict(best_state)
    net.eval()
    return net, best_epoch, history


# ---------------------------------------------------------------- network 1: effort, from pupil trials
def effort_inputs(trials, tasks):
    from pupilad.combined.features import standardise_within_person
    task = np.stack([(trials["dataset"] == t).to_numpy(float) for t in tasks], axis=1)
    return np.hstack([standardise_within_person(trials).to_numpy(), task]).astype(np.float32)


def fit_effort(trials, tasks, seed):
    from pupilad.combined.model import trial_weights
    trials = trials.reset_index(drop=True)
    X, y = effort_inputs(trials, tasks), trials["y"].to_numpy()
    stop = trials["person"].isin(people_to_stop_on(trials["person"], trials["dataset"], seed)).to_numpy()
    data = {}
    for name, use in (("fit", ~stop), ("stop", stop)):
        part = trials[use].reset_index(drop=True)
        data[name] = [tensor(X[use]), tensor(y[use]), tensor(trial_weights(part, y[use]))]
    torch.manual_seed(seed)
    net = Net(X.shape[1], EFFORT["hidden"], EFFORT["dropout"])

    def loss(model, block, rows=slice(None)):
        x, target, weight = (d[rows] for d in block)
        each = nn.functional.binary_cross_entropy_with_logits(model(x)[:, 0], target, reduction="none")
        return (each * weight).sum() / weight.sum()

    return fit_epochs(net, lambda m, r: loss(m, data["fit"], r), lambda m: loss(m, data["stop"]),
                      len(data["fit"][0]), EFFORT, seed)


def effort_scores(nets, trials, tasks):
    x = tensor(effort_inputs(trials.reset_index(drop=True), tasks))
    with torch.no_grad():
        return np.mean([net(x)[:, 0].numpy() for net in nets], axis=0)


def effort_report(trials, scores):
    from pupilad.combined.model import bootstrap, dataset_aucs, sets_of
    out = {}
    for k in (1, 5):
        sets = sets_of(trials, trials["y"].to_numpy(), scores, k)
        five = sets[sets["dataset"].isin(FIVE)]
        aucs, interval = dataset_aucs(sets), bootstrap(five)
        out[f"{k}_trials"] = {"mean_auc_five": float(np.mean([aucs[d] for d in FIVE if d in aucs])),
                              "ci95": interval["mean"], "auc_by_dataset": aucs}
    return out


def paired_effort(trials, a, b, n=1000):
    """Mean-AUC difference a - b for sets of 5 trials, resampling people within datasets."""
    from pupilad.combined.model import sets_of
    y = trials["y"].to_numpy()
    s, t = sets_of(trials, y, a, 5), sets_of(trials, y, b, 5)
    if not (s["person"].equals(t["person"]) and np.array_equal(s["y"], t["y"])):
        raise ValueError("sets differ")
    rng, draws, point = np.random.default_rng(0), [], []
    for name in FIVE:
        here = (s["dataset"] == name).to_numpy()
        label, sa, sb = s["y"].to_numpy()[here], s["score"].to_numpy()[here], t["score"].to_numpy()[here]
        rows = list(pd.Series(np.arange(here.sum())).groupby(s["person"].to_numpy()[here]).indices.values())
        point.append(roc_auc_score(label, sa) - roc_auc_score(label, sb))
        one = []
        for _ in range(n):
            pick = np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])
            one.append(roc_auc_score(label[pick], sa[pick]) - roc_auc_score(label[pick], sb[pick]))
        draws.append(one)
    low, high = np.percentile(np.mean(draws, axis=0), [2.5, 97.5])
    return {"difference": float(np.mean(point)), "ci95": [float(low), float(high)]}


def run_effort(trials, out):
    from pupilad.combined.features import standardise_within_person
    from pupilad.combined.model import trial_weights
    tasks = sorted(trials["dataset"].unique())
    names = ("network", "logistic_shared", "logistic_per_task")
    scores, epochs, history = {n: np.full(len(trials), np.nan) for n in names}, [], []

    def logistic(part):
        y = part["y"].to_numpy()
        return LogisticRegression(max_iter=1000).fit(standardise_within_person(part), y,
                                                     sample_weight=trial_weights(part, y))

    for fold in range(5):
        held = (trials["fold"] == fold).to_numpy()
        train, valid = trials[~held].reset_index(drop=True), trials[held].reset_index(drop=True)
        fitted = [fit_effort(train, tasks, seed) for seed in SEEDS]
        epochs += [f[1] for f in fitted]
        history.append(fitted[0][2])
        scores["network"][held] = effort_scores([f[0] for f in fitted], valid, tasks)
        z = standardise_within_person(valid)
        five = train[train["dataset"].isin(FIVE)].reset_index(drop=True)
        scores["logistic_shared"][held] = logistic(five).decision_function(z)
        own = np.full(len(valid), np.nan)
        for task in tasks:
            here = (valid["dataset"] == task).to_numpy()
            own[here] = logistic(train[train["dataset"] == task].reset_index(drop=True)).decision_function(z[here])
        scores["logistic_per_task"][held] = own
        print(f"effort fold {fold + 1}/5 done, best epochs {epochs[-3:]}", flush=True)
    result = {"people": int(trials["person"].nunique()), "trials": len(trials), "best_epochs": epochs}
    result["models"] = {n: effort_report(trials, s) for n, s in scores.items()}
    result["network_minus_logistic_shared"] = paired_effort(trials, scores["network"], scores["logistic_shared"])
    result["network_minus_logistic_per_task"] = paired_effort(trials, scores["network"], scores["logistic_per_task"])
    final = [fit_effort(trials, tasks, seed)[0] for seed in SEEDS]
    torch.save({"tasks": tasks, "setting": EFFORT, "nets": [n.state_dict() for n in final]}, out / "effort_net.pt")
    return result, history


# ---------------------------------------------------------------- network 2: the flag, one row per person
def references(train):
    """Mean and SD of healthy training people, for each source and age group, and of the plain inputs."""
    ref = {}
    for key, part in train[train["impaired"] == 0].groupby(["source", "age_group"]):
        for c in [*SCORES, "score"]:
            v = part.drop_duplicates("person_id")[c].dropna()
            if len(v) >= MIN_HEALTHY and v.std() > 0:
                ref[(*key, c)] = (v.mean(), v.std())
    adni = train[train["source"] == "ADNI"]
    for c in ("age", "education"):
        ref[c] = (adni[c].mean(), adni[c].std())
    return ref


def scaled(table, column, ref):
    out = pd.Series(np.nan, index=table.index)
    for key, part in table.groupby(["source", "age_group"]):
        if (*key, column) in ref:
            mean, sd = ref[(*key, column)]
            out[part.index] = (part[column] - mean) / sd
    return out.clip(-5, 5)


def flag_inputs(table, ref):
    """Scaled values with 0 where missing, and a second block that says what was measured."""
    v = pd.DataFrame(index=table.index)
    for c in ("age", "education"):
        v[c] = ((table[c] - ref[c][0]) / ref[c][1]).clip(-5, 5)
    v["apoe4_copies"], v["female"] = table["apoe4_copies"], table["sex"].map({"f": 1.0, "m": 0.0})
    for c in SCORES:
        v[c] = scaled(table, c, ref)
    v = v[INPUTS].to_numpy(float)
    seen = np.isfinite(v)
    return np.where(seen, v, 0.0).astype(np.float32), seen.astype(np.float32)


def flag_weights(table):
    """People count once however often they came; classes count equally within a source; sources by root n."""
    w = 1.0 / table.groupby("person_id")["person_id"].transform("size")
    n = table.groupby("source")["person_id"].transform("nunique")
    total = w.groupby([table["source"], table["impaired"]]).transform("sum")
    w = (w / total * np.sqrt(n)).to_numpy()
    return w * len(w) / w.sum()


def fit_flag(rows, memory, seed, use_pupil=True):
    """`rows`: diagnosis rows (ADNI visits, El Haj). `memory`: people with a pupil value and a memory score."""
    ref = references(pd.concat([rows, memory[~memory["source"].isin(FLAG_SOURCES)]], ignore_index=True))
    rows, memory = rows.reset_index(drop=True), memory.reset_index(drop=True)
    both = pd.concat([rows, memory], ignore_index=True)
    stop_people = people_to_stop_on(both["person_id"], both["source"] + both["impaired"].astype(str), seed)
    pupil = INPUTS.index("pupil_effort")

    def block(table, only_pupil=False):
        v, seen = flag_inputs(table, ref)
        if only_pupil:
            seen = seen * (np.arange(len(INPUTS)) == pupil)
        elif not use_pupil:
            seen = seen * (np.arange(len(INPUTS)) != pupil)
        return tensor(v), tensor(seen)

    data = {}
    for name, keep in (("fit", False), ("stop", True)):
        r = rows[rows["person_id"].isin(stop_people) == keep].reset_index(drop=True)
        m = memory[memory["person_id"].isin(stop_people) == keep].reset_index(drop=True)
        target = scaled(m, "score", ref)
        m, target = m[target.notna()].reset_index(drop=True), target.dropna().to_numpy()
        data[name] = (*block(r), tensor(r["impaired"]), tensor(flag_weights(r)), *block(m, True), tensor(target))
    torch.manual_seed(seed)
    net = Net(2 * len(INPUTS), FLAG["hidden"], FLAG["dropout"], n_out=2)

    def loss(model, d, pick=None, hide=False):
        v, seen, y, w = (d[i] if pick is None else d[i][pick] for i in range(4))
        if hide:  # hide some measured values, so the network copes with missing tests
            seen = seen * (torch.rand_like(seen) > HIDE_SHARE)
        out = model(torch.cat([v * seen, seen], 1))[:, 0]
        main = (nn.functional.binary_cross_entropy_with_logits(out, y, reduction="none") * w).sum() / w.sum()
        if not use_pupil:
            return main
        guess = model(torch.cat([d[4] * d[5], d[5]], 1))[:, 1]
        return main + MEMORY_WEIGHT * nn.functional.mse_loss(guess, d[6])

    net, best, history = fit_epochs(net, lambda m, r: loss(m, data["fit"], r, True), lambda m: loss(m, data["stop"]),
                                    len(data["fit"][0]), FLAG, seed)
    return net, best, history, ref


def flag_scores(fitted, table, use_pupil=True):
    out = []
    for net, _, _, ref in fitted:
        v, seen = flag_inputs(table, ref)
        if not use_pupil:
            seen = seen * (np.arange(len(INPUTS)) != INPUTS.index("pupil_effort"))
        with torch.no_grad():
            out.append(net(tensor(np.hstack([v * seen, seen])))[:, 0].numpy())
    return np.mean(out, axis=0)


def logistic_flag(rows, table):
    ref = references(rows)
    X, Z = (np.hstack(flag_inputs(t, ref)) for t in (rows, table))
    return LogisticRegression(max_iter=5000).fit(X, rows["impaired"], sample_weight=flag_weights(rows)).decision_function(Z)


def flag_report(table, score):
    from pupilad.evaluation import auc_with_ci, metrics_at_threshold, threshold_for_sensitivity
    out = {}
    for name, patients in (("impaired_vs_normal", ("MCI", "dementia")), ("mci_vs_normal", ("MCI",)),
                           ("dementia_vs_normal", ("dementia",))):
        use = table["diagnosis"].isin(["healthy", *patients]).to_numpy()
        y = table["impaired"].to_numpy()[use]
        out[name] = {"people": int(use.sum()), **auc_with_ci(y, score[use])}
        if name == "impaired_vs_normal":
            out[name]["at_85_sensitivity"] = metrics_at_threshold(y, score[use], threshold_for_sensitivity(y, score[use]))
    out["score_vs_ptau217"] = {}
    for name, use in (("everyone", table["diagnosis"].notna()), ("normal_only", table["diagnosis"] == "healthy")):
        use = (use & table["plasma_ptau217"].notna()).to_numpy()
        r = stats.spearmanr(score[use], table["plasma_ptau217"].to_numpy()[use])
        out["score_vs_ptau217"][name] = {"people": int(use.sum()), "rho": float(r.statistic), "p": float(r.pvalue)}
    return out


def difference(y, a, b):
    from pupilad.evaluation import paired_auc_difference
    return paired_auc_difference(y, a, b, np.arange(len(y)))


def flag_rows(people, visits):
    """Diagnosis rows for training: every ADNI visit and the El Haj people."""
    return pd.concat([visits, people[people["source"] == "El Haj 2022"]], ignore_index=True)


def run_flag(people, visits, out):
    from pupilad.evaluation import auc_with_ci
    adni = (people["source"] == "ADNI").to_numpy()
    haj = (people["source"] == "El Haj 2022").to_numpy()
    memory = people["used_for"].str.contains("memory").to_numpy()
    names = ("network", "network_no_pupil", "network_one_visit", "logistic")
    scores, epochs, history = {n: np.full(len(people), np.nan) for n in names}, [], []
    for fold in range(5):
        held = (people["fold"] == fold).to_numpy()
        rows = flag_rows(people[~held], visits[visits["fold"] != fold])
        single = people[~held & (adni | haj)]
        mem, valid = people[~held & memory], held & (adni | haj)
        full = [fit_flag(rows, mem, s) for s in SEEDS]
        scores["network"][valid] = flag_scores(full, people[valid])
        scores["network_no_pupil"][valid] = flag_scores(
            [fit_flag(rows, mem, s, use_pupil=False) for s in SEEDS], people[valid], use_pupil=False)
        scores["network_one_visit"][valid] = flag_scores([fit_flag(single, mem, s) for s in SEEDS], people[valid])
        scores["logistic"][valid] = logistic_flag(rows, people[valid])
        epochs += [f[1] for f in full]
        history.append(full[0][2])
        print(f"flag fold {fold + 1}/5 done, best epochs {epochs[-3:]}", flush=True)
    A, y = people[adni], people["impaired"].to_numpy()
    result = {"adni_people": int(adni.sum()), "adni_visits": len(visits), "el_haj_people": int(haj.sum()),
              "memory_people": int(memory.sum()), "best_epochs": epochs,
              "adni": {n: flag_report(A, s[adni]) for n, s in scores.items()},
              "network_minus_logistic": difference(y[adni], scores["network"][adni], scores["logistic"][adni]),
              "every_visit_minus_one_visit": difference(y[adni], scores["network"][adni],
                                                        scores["network_one_visit"][adni]),
              "el_haj": {n: auc_with_ci(y[haj], scores[n][haj]) for n in names},
              "el_haj_pupil_minus_no_pupil": difference(y[haj], scores["network"][haj],
                                                        scores["network_no_pupil"][haj])}
    final = [fit_flag(flag_rows(people, visits), people[memory], s) for s in SEEDS]
    torch.save({"inputs": INPUTS, "setting": FLAG, "nets": [f[0].state_dict() for f in final],
                "references": [{"|".join(np.atleast_1d(k)): [float(x) for x in v] for k, v in f[3].items()}
                               for f in final]}, out / "flag_net.pt")
    return result, history


# ---------------------------------------------------------------- the one final test, and its rehearsal
def final_test(data, task, rehearse):
    people = pd.read_csv(data / "PRIVATE_superdataset_people.csv", low_memory=False)
    visits = pd.read_csv(data / "PRIVATE_superdataset_adni_visits.csv", low_memory=False)
    trials = pd.read_parquet(data / "superdataset_trials.parquet")
    if rehearse:  # fold 0 plays the part of the locked people
        test_people = people[(people["fold"] == 0) & (people["source"] == "ADNI")]
        test_trials = trials[trials["fold"] == 0]
        people, visits, trials = (t[t["fold"] != 0] for t in (people, visits, trials))
    else:
        test_people = pd.read_csv(data / "PRIVATE_locked_people.csv", low_memory=False)
        test_trials = pd.read_parquet(data / "locked_trials.parquet")
        if set(test_people["person_id"]) & set(visits["person_id"]) or set(test_trials["person"]) & set(trials["person"]):
            raise SystemExit("A locked person is in the training data. Stop.")
    out = {}
    if task != "flag":
        tasks = sorted(trials["dataset"].unique())
        nets = [fit_effort(trials, tasks, s)[0] for s in SEEDS]
        test_trials = test_trials.reset_index(drop=True)
        out["effort"] = effort_report(test_trials, effort_scores(nets, test_trials, tasks))
    if task != "effort":
        memory = people[people["used_for"].str.contains("memory")]
        rows = flag_rows(people, visits)
        test_people = test_people.reset_index(drop=True)
        out["flag"] = {"network": flag_report(test_people, flag_scores([fit_flag(rows, memory, s) for s in SEEDS], test_people)),
                       "logistic": flag_report(test_people, logistic_flag(rows, test_people))}
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", type=Path, default=Path("data/superdataset"))
    a.add_argument("--repo", type=Path, default=Path("."))
    a.add_argument("--out", type=Path, default=Path("results/superdataset"))
    a.add_argument("--task", choices=("effort", "flag", "both"), default="both")
    a.add_argument("--epochs", type=int, help="most epochs allowed (default 60 for effort, 300 for the flag)")
    a.add_argument("--patience", type=int, help="stop after this many epochs with no gain (default 8 and 30)")
    a.add_argument("--rehearse", action="store_true")
    a.add_argument("--final-test", action="store_true")
    a = a.parse_args()
    for setting in (EFFORT, FLAG):
        setting["epochs"], setting["patience"] = a.epochs or setting["epochs"], a.patience or setting["patience"]
    sys.path.insert(0, str(a.repo / "src"))
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    a.out.mkdir(parents=True, exist_ok=True)
    if a.rehearse or a.final_test:
        path = a.out / ("rehearsal.json" if a.rehearse else "final_test.json")
        if a.final_test and not a.rehearse and path.exists():
            raise SystemExit("The locked people were already scored. See final_test.json.")
        result = final_test(a.data, a.task, a.rehearse)
        path.write_text(json.dumps(result, indent=1) + "\n")
        print(json.dumps(result, indent=1))
        return
    if a.task != "flag":
        result, history = run_effort(pd.read_parquet(a.data / "superdataset_trials.parquet"), a.out)
        (a.out / "effort.json").write_text(json.dumps({**result, "history": history}, indent=1) + "\n")
        print(json.dumps(result, indent=1))
    if a.task != "effort":
        people = pd.read_csv(a.data / "PRIVATE_superdataset_people.csv", low_memory=False)
        visits = pd.read_csv(a.data / "PRIVATE_superdataset_adni_visits.csv", low_memory=False)
        result, history = run_flag(people, visits, a.out)
        (a.out / "flag.json").write_text(json.dumps({**result, "history": history}, indent=1) + "\n")
        print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
