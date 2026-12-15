"""
analysis/reported_statistics.py
Created on December 7, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import json
from pathlib import Path
from typing import Dict, List

import pandas as pd

from config.serde import read_config
from data_loader.dev_sets import sample_csv
from data_loader.downloads import new_manifest_csv
from data_loader.sets import modality_sets
from data_loader.source_inputs import external_sets, read_answers, read_manifest, read_partition
from Inference.stats_utils import auroc
from Inference.tasks import benchmark_rows, indication_rows, reader_rows
from analysis.settings_and_readers import reader_kept
from Inference.resume_utils import write_csv_if_changed
from models.panel import read_facts

PROJECT = "Selfground"
ALPHA = 0.05
LARGEST_FURTHER = "Qwen3.5-122B-A10B"
MEDICAL_SMALL = "MedGemma-1.5-4B"
PATIENT_DATASETS = {"lidc", "brats2021", "picai", "busbra", "camelyon17", "cbis_ddsm", "cmmd", "padchest", "taix", "cq500", "busi_whu", "isic2020",
                    "padufes", "bus_uclm"}


class Rows:
    def __init__(self):
        self.rows: List[Dict] = []

    def add(self, quantity: str, value, scope: str = "") -> None:
        self.rows.append({"quantity": quantity, "scope": scope, "value": value})


def _table(cfg: Dict, name: str) -> pd.DataFrame:
    from analysis.manuscript_estimates import estimates
    folder = Path(cfg["outputs"]["tables_dir"])
    return estimates(pd.read_csv(folder / f"{name}.csv", low_memory=False), name, folder / "paired")


def _paired(cfg, name):
    return pd.read_csv(Path(cfg["outputs"]["tables_dir"]) / "paired" / f"{name}.csv", low_memory=False)


def _sig(d: pd.DataFrame, direction: int = 0) -> int:
    m = d["p_fdr"] < ALPHA
    if direction:
        m &= (d["mean_raw"] > 0) if direction > 0 else (d["mean_raw"] < 0)
    return int(m.sum())


def _parameters(cfg: Dict) -> pd.Series:
    return read_facts(cfg).set_index("model")["hf_parameters_float"].astype(float)


def _primary(cfg: Dict) -> Dict[str, tuple]:
    return {str(n): (str(ms[0]), str(ms[-1])) for n, role, ms in cfg["comparisons"]["series"] if role == "primary"}


def labels(cfg: Dict, r: Rows) -> None:
    r.add("panel", len(cfg["models"]))
    r.add("questions", int(sum(len(read_manifest(cfg, s, usecols=["question_id"])) for s in modality_sets(cfg))))
    original = _paired(cfg, "original_finding_results")
    budgets = sorted(original.budget.unique())
    for budget, data in original.groupby("budget"):
        cells = data.groupby(["model","set"])[["fused","head","raw"]].mean()
        delta = cells.fused - cells.raw
        if budget in (budgets[0], budgets[-1]):
            r.add("budgets", float(delta.median()), f"{budget} median")
        if budget != cfg["tests"]["budget"]:
            continue
        r.add("fused above zero-shot", int((delta > 0).sum()))
        draws = _paired(cfg, "draw_interval_pairs")
        r.add("interval", int((draws["lower"] > 0).sum()), "pairs with the 95% interval of the draws above zero")
        r.add("interval", int((draws["upper"] < 0).sum()), "pairs with the 95% interval of the draws below zero")
        r.add("fused above zero-shot", len(delta), "pairs")
        r.add("median gain", delta.median())
        r.add("largest loss", -delta.min())
        diff = (data.fused - data.raw).groupby(data.finding).median()
        r.add("findings positive", int((diff > 0).sum()))
        r.add("other pairs", int((delta <= 0).sum()))
        sensitivity = (data.fused_sensitivity - data.raw_sensitivity).groupby([data.model,data.set]).mean()
        r.add("sensitivity", sensitivity.median())
        below = cells["head"] < cells.raw
        r.add("classifier below", int(below.sum()))
        r.add("fusion in these pairs", int((below & (delta > 0)).sum()))


def size(cfg: Dict, r: Rows) -> None:
    par = _parameters(cfg)
    ratios = {name: par[large] / par[small] for name, (small, large) in _primary(cfg).items()}
    r.add("parameter ratios", float(min(ratios.values())), "smallest")
    r.add("parameter ratios", float(max(ratios.values())), "largest")
    for small, large in cfg["comparisons"]["further"]:
        r.add("122B ratio", float(par[large] / par[small]), f"{small} {large}")
    margin = float(cfg["tests"]["margin"])
    sizes = _paired(cfg, "native_size_cells")
    main = sizes[sizes.n == cfg["tests"]["budget"]]
    below = max(n for n in sizes.n.unique() if n < cfg["tests"]["budget"])
    r.add("matched by budget", int((sizes[sizes.n == below].with_fusion >= -margin).sum()), str(below))
    r.add("matched", int((main.with_fusion >= -margin).sum()))
    r.add("size bound", int((_paired(cfg, "draw_interval_sizes")["bound"] >= -margin).sum()), "pairs with the 5th percentile of the draws at or above the margin")
    r.add("matched without labels", int((main.without >= -margin).sum()))
    findings = _paired(cfg, "original_finding_results")
    findings = findings[findings.budget == cfg["tests"]["budget"]]
    levels = findings.groupby(["model", "set"])[["fused", "raw"]].mean()
    for small, large in cfg["comparisons"]["further"]:
        delta = levels.loc[small, "fused"] - levels.loc[large, "raw"]
        r.add("122B", int((delta >= -margin).sum()), "modalities within the margin")
    gaps = {name: levels.loc[models[-1]].subtract(levels.loc[models[0]]).mean()
            for name, _, models in cfg["comparisons"]["series"]}
    fused = pd.Series({name: row.fused for name, row in gaps.items()})
    frozen = pd.Series({name: row.raw for name, row in gaps.items()})
    r.add("largest minus smallest, fused", float(fused.min()), "smallest")
    r.add("largest minus smallest, fused", float(fused.max()), "largest")
    r.add("largest minus smallest, zero-shot", float(frozen.min()), "smallest")
    r.add("largest minus smallest, zero-shot", float(frozen.max()), "largest")
    r.add("Gemma 3", frozen["Gemma 3"], "zero-shot")
    r.add("Gemma 3", fused["Gemma 3"], "fused")
    selection = _paired(cfg, "selection_and_adaptation")
    lift = selection[selection.quantity == "fused_small_minus_small"]
    level = selection[selection.quantity == "fused_small_minus_all"]
    r.add("selection, small models", int(selection.small_models.iloc[0]))
    r.add("selection, fused", float(lift["mean"].mean()), "mean over the modalities")
    r.add("selection, fused", int((lift["mean"] > 0).sum()), "modalities with a higher mean")
    r.add("selection, fused", int((lift["lower"] > 0).sum()), "modalities with the 95% interval of the draws above zero")
    r.add("selection, level", float(level["mean"].mean()), "mean over the modalities")
    r.add("selection, level", int((level["lower"] > 0).sum()), "modalities with the 95% interval of the draws above zero")
    r.add("selection, level below zero", int((level["upper"] < 0).sum()), "modalities with the 95% interval of the draws below zero")
    advantage = []
    for general, medical in cfg["comparisons"]["medical"]:
        difference = levels.loc[medical, "fused"] - levels.loc[general, "fused"]
        advantage.append(float(difference.mean()))
        r.add("medical pairs", int((difference > 0).sum()), medical)
    r.add("medical", min(advantage), "smallest")
    r.add("medical", max(advantage), "largest")


def training(cfg: Dict, r: Rows) -> None:
    margin = float(cfg["tests"]["margin"])
    e6 = _table(cfg, "e6_macro")
    m = e6[(e6["set_kind"] == "main") & (e6["metric"] == "auroc")]
    d = m[m["quantity"] == "trained_minus_frozen"]
    r.add("trained above", int((d["mean_raw"] > 0).sum()))
    r.add("trained significant", _sig(d, 1))
    for _, x in d[d["mean_raw"] <= 0].iterrows():
        r.add("exception", float(x["mean_raw"]), f"{x['backbone']} {x['set']}")
        r.add("exception", float(x["p_fdr"]), f"{x['backbone']} {x['set']} p_fdr")
    k3 = m[m["quantity"] == "trained_minus_fused_taught"]
    r.add("matched fused", int((k3["mean_raw"] >= -margin).sum()))
    big = _table(cfg, "e6_largest")
    la = big[(big["metric"] == "auroc") & (big["set_kind"] == "main") & (big["scope"] == "taught") & (big["quantity"] == "trained_smallest_minus_frozen_largest")]
    prim = la[la["largest"] != LARGEST_FURTHER]
    r.add("trained matched largest", int((prim["mean_raw"] >= -margin).sum()))
    r.add("bound", int((prim["lower_bound_95_raw"] >= -margin).sum()))
    e9 = _table(cfg, "e9_comparisons")
    c = e9[(e9["metric"] == "auroc") & (e9["set_kind"] == "main")]
    c3 = c[(c["setting"] == "C3") & (c["quantity"] == "main_minus_setting")]
    for b, v in c3.groupby("backbone")["mean_raw"].mean().items():
        r.add("supervised finetuning", float(v), b)
    for b, v in c[(c["setting"] == "C10") & (c["quantity"] == "level")].groupby("backbone")["mean_raw"].mean().items():
        r.add("permuted labels", float(v), b)
    e11 = _table(cfg, "e11_settings")
    s = e11[(e11["metric"] == "auroc") & (e11["set_kind"] == "main")]
    lev = s[s["quantity"] == "level"].groupby("setting")["mean_raw"].mean()
    r.add("label budget", float(lev["n25"]), "n25")
    r.add("label budget", float(lev["nall"]), "nall")
    one = m[m["backbone"] == str(cfg["dev"]["e11_backbone"])]
    r.add("zero-shot level", float(one[one["quantity"] == "frozen"]["mean_raw"].mean()))
    other = s[(s["quantity"] == "setting_minus_main") & s["setting"].isin(["pool500", "pool8000", "natural", "lr3e-5", "lr3e-4"])].groupby("setting")["mean_raw"].mean().abs()
    variants = c[c["setting"].isin(["C7", "C8"]) & (c["quantity"] == "main_minus_setting")].groupby(["setting", "backbone"])["mean_raw"].mean().abs()
    r.add("further settings", float(max(other.max(), variants.max())))
    nat = s[(s["setting"] == "natural") & (s["quantity"] == "setting_minus_main")]
    r.add("unbalanced sampling", float(abs(nat["mean_raw"].mean())))


def design(cfg: Dict, r: Rows) -> None:
    findings, seeds, per_class = set(), set(), set()
    for dataset in sorted({str(d) for d, _ in cfg["inputs"]["dev_images"]}):
        for seed in cfg["dev"]["seeds"]:
            path = sample_csv(cfg, dataset, int(seed), "main")
            d = pd.read_csv(path, low_memory=False)
            lab = d[d["role"] == "labeled"]
            per = lab.groupby(["finding", "label"]).size()
            per_class |= set(int(x) for x in per)
            findings |= set(lab["finding"])
            seeds.add(int(seed))
    r.add("labeled images", len(findings), "findings with labels")
    r.add("labeled images", min(per_class), "per reference answer")
    r.add("runs", len(seeds))
    for variant in ("n25", "n400", "nall", "natural"):
        folder = Path(cfg["outputs"]["teachers_dir"]) / "Qwen3.5-4B"
        notes = pd.concat([pd.read_csv(folder / f"{variant}__fused__seed{seed}_notes.csv") for seed in sorted(seeds)])
        if variant == "natural":
            r.add("unbalanced samples", len(notes), "samples across findings and runs")
            r.add("unbalanced samples", int(notes["status"].str.startswith("no head:").sum()), "samples without a classifier")
        else:
            for bound in ("min", "max") if variant != "n25" else ("min",):
                r.add("label budgets", int(notes["n_labeled"].agg(bound)), f"{variant}, {bound} per finding")
    for variant in ("pool500", "pool8000"):
        counts = []
        for dataset, _ in cfg["inputs"]["dev_images"]:
            for seed in sorted(seeds):
                sample = pd.read_csv(sample_csv(cfg, str(dataset), seed, variant), usecols=["role"])
                counts.append(int((sample["role"] == "pool").sum()))
        r.add("unlabeled budgets", max(counts), f"{variant}, largest per dataset")


def text(cfg: Dict, r: Rows) -> None:
    e7 = _table(cfg, "e7_swap_following")
    for cond in ("swap_same", "swap_opp"):
        g = e7[e7["condition"] == cond]
        d = g[g["quantity"] == "swap_following_trained_minus_frozen"]
        r.add("replacement significant", _sig(d, 1), cond)
        r.add("replacement above", int((d["mean_raw"] > 0).sum()), cond)
        if cond == "swap_same":
            fr = g[g["quantity"] == "swap_following_frozen"].groupby("backbone")["mean_raw"].mean()
            tr = g[g["quantity"] == "swap_following_trained"].groupby("backbone")["mean_raw"].mean()
            for q, v in (("frozen smallest", fr.min()), ("frozen largest", fr.max()), ("trained smallest", tr.min()), ("trained largest", tr.max())):
                r.add("replacement same levels", float(v), q)
    ref = _table(cfg, "e8_referral")

    def changes(t, which):
        return ref[ref["quantity"] == f"yes_share_change_negatives_text_{t}_{which}"].set_index(["backbone", "set"])["mean_raw"]

    fr, tr = changes("same", "frozen"), changes("same", "trained")
    r.add("referral", float(fr.abs().mean()), "mean absolute change before training")
    r.add("referral", float(tr.abs().mean()), "mean absolute change after training")
    fo, to = changes("other", "frozen"), changes("other", "trained")
    r.add("other finding", float(fo.abs().mean()), "before training")
    r.add("other finding", float(to.abs().mean()), "after training")
    au = ref[ref["quantity"].str.startswith("auroc_text")].pivot_table(index=["backbone", "set"], columns="quantity", values="mean_raw")
    dz = au["auroc_text_other_frozen"] - au["auroc_text_none_frozen"]
    dt = au["auroc_text_other_trained"] - au["auroc_text_none_trained"]
    r.add("AUROC under the sentence", float(-dz.mean()), "mean decrease")
    r.add("AUROC after training", float(dt.abs().max()))
    ind = _table(cfg, "e8_indications")
    g = ind[(ind["findings"] == "all") & (ind["reference"] == "negative")]
    fz = g[g["quantity"] == "yes_share_change_indication_frozen"].set_index("backbone")
    tn = g[g["quantity"] == "yes_share_change_indication_trained"].set_index("backbone")
    dd = g[g["quantity"] == "yes_share_change_indication_trained_minus_frozen"].set_index("backbone")
    r.add("indication pairs", int(fz["n"].iloc[0]), "reference-negative pairs named by the indication")
    q = pd.DataFrame(indication_rows(cfg))
    r.add("indication radiographs", int(q["qid"].str.rsplit("__", n=2).str[0].nunique()))
    r.add("indication patients", int(q["reference"].map(lambda x: (x if isinstance(x, dict) else json.loads(x))["group"]).nunique()))
    r.add("indication pairs", int((q["label"] >= 0).sum() // 2), "pairs of radiograph and finding")
    named = ["Qwen3-VL-2B", "InternVL3.5-1B"]
    r.add("indication tests", float(dd["p_fdr"][named].max()), "corrected p of the two models")
    for b in named:
        r.add(f"indication {b}", float(fz["mean_raw"][b]), "before training")
        r.add(f"indication {b}", float(tn["mean_raw"][b]), "after training")
    rest = [b for b in fz.index if b not in named]
    for q_, v in (("before smallest", fz["mean_raw"][rest].min()), ("before largest", fz["mean_raw"][rest].max()),
                  ("after smallest", tn["mean_raw"][rest].min()), ("after largest", tn["mean_raw"][rest].max())):
        r.add("indication others", float(v), q_)
    r.add("indications after training", float(tn["mean_raw"].min()), "smallest change of a model")
    r.add("indications after training", float(tn["mean_raw"].max()), "largest change of a model")
    chest = tr.xs("cxr", level="set")
    r.add("referral sentence, chest radiography", float(chest.min()), "smallest change of a model after training")
    r.add("referral sentence, chest radiography", float(chest.max()), "largest change of a model after training")
    t9 = _table(cfg, "e9_tasks")
    rr = t9[(t9["task"] == "referral") & (t9["metric"] == "yes_share_change_negatives") & (t9["quantity"] == "level")]
    plain = rr[rr["setting"] == "C9a"].groupby(["text", "backbone"])["mean_raw"].mean()
    for b, v in plain["other"].items():
        r.add("no variation, other", float(v), f"{b} without the variation")
    r.add("no variation, same", float(plain["same"][MEDICAL_SMALL]), f"{MEDICAL_SMALL} without the variation")
    c3 = max(rr[(rr["setting"] == "C3") & (rr["text"] == t)].groupby("backbone")["mean_raw"].apply(lambda v: v.abs().mean()).max() for t in ("same", "other"))
    r.add("supervised finetuning, text", float(c3))
    st = _table(cfg, "e8_comprehension")
    st = st[st["rule"] == "stems"]

    def share(qn):
        return st[st["quantity"] == qn].groupby("backbone")["mean_raw"].mean()

    z, t = share("share_naming_comprehension_same_frozen"), share("share_naming_comprehension_same_trained")
    kept = [b for b in t.index if t[b] >= z[b]]
    lost = [b for b in t.index if t[b] < z[b]]
    r.add("comprehension kept", float(t[kept].min()), "smallest")
    r.add("comprehension kept", float(t[kept].max()), "largest")
    r.add("comprehension", len(lost), "models with a lower share after training")
    for b in lost:
        r.add("comprehension lost", float(z[b]), f"{b} before training")
        r.add("comprehension lost", float(t[b]), f"{b} after training")


def scope(cfg: Dict, r: Rows) -> None:
    margin = float(cfg["tests"]["margin"])
    external = _paired(cfg, "native_external_comparisons")
    r.add("external sets, fused", int(external.set.nunique()))
    pm = external.groupby(["model","modality"]).external_gain.mean()
    r.add("external pairs", int((pm > 0).sum()), f"of {len(pm)}")
    moved = _paired(cfg, "draw_interval_external")
    r.add("external interval", int((moved["lower"] > 0).sum()), "pairs with the 95% interval of the draws above zero")
    r.add("external interval", int((moved["upper"] < 0).sum()), "pairs with the 95% interval of the draws below zero")
    r.add("external mean", external.external_gain.mean(), "external sets")
    r.add("external mean", external.main_gain.mean(), "question sets")
    fm = external.groupby("modality")[["external_gain", "main_gain"]].mean()
    r.add("external by modality", int((fm.external_gain < fm.main_gain).sum()), "modalities with a smaller gain on the external sets, fused answers")
    local = _paired(cfg, "native_external_labels")
    part = local[local.labels == 50]
    r.add("external labels 50", (part.local - part.raw).mean(), "fused answer of the external set")
    r.add("external labels 50", (part.transferred - part.raw).mean(), "transferred fused answer")
    modality = _table(cfg, "e6_macro").drop_duplicates("set").set_index("set")["modality"]
    e6 = _table(cfg, "e6_macro")
    x = e6[(e6["set_kind"] != "main") & (e6["metric"] == "auroc") & (e6["quantity"] == "trained_minus_frozen")]
    for kind, name in (("external", "trained external"), ("new_external", "trained further")):
        g = x[x["set_kind"] == kind]
        r.add(name, int((g["mean_raw"] > 0).sum()), f"of {len(g)}")
        r.add(name, _sig(g, 1), "significant")
        r.add(name, _sig(g, -1), "significant, lower")
    ef = _table(cfg, "e6_findings")
    g6 = ef[(ef["metric"] == "auroc") & ef["method"].isin(["frozen", "trained"])].pivot_table(index=["backbone", "set", "set_kind", "finding"], columns="method",
                                                                                                values="mean_raw").reset_index()
    g6["gain"] = g6["trained"] - g6["frozen"]
    on_sets = g6[g6["set_kind"] == "main"].set_index(["backbone", "finding"])["gain"].rename("main").reset_index()
    both = g6[g6["set_kind"] != "main"].merge(on_sets, on=["backbone", "finding"], how="inner")
    r.add("trained external and question sets", float(both["gain"].mean()), "external sets")
    r.add("trained external and question sets", float(both["main"].mean()), "question sets")
    both["modality"] = both["set"].map(modality)
    tm = both.groupby("modality")[["gain", "main"]].mean()
    r.add("external by modality", int((tm["gain"] < tm["main"]).sum()), "modalities with a smaller gain on the external sets, trained models")
    for m_ in tm["gain"].sort_values().index[:3]:
        r.add("trained external none", float(tm.loc[m_, "gain"]), str(m_))
    big = _table(cfg, "e6_largest")
    le = big[(big["metric"] == "auroc") & (big["set_kind"] == "external") & (big["scope"] == "taught") & (big["quantity"] == "trained_smallest_minus_frozen_largest")
             & (big["largest"] != LARGEST_FURTHER)]
    r.add("largest external", int((le["mean_raw"] >= -margin).sum()), f"of {len(le)}")
    u = _table(cfg, "e10_untaught")
    ua = u[(u["metric"] == "auroc") & (u["scope"] == "all") & (u["quantity"] == "trained_minus_frozen")]
    r.add("without labels", int((ua["mean_raw"] > 0).sum()), f"of {len(ua)}")
    r.add("without labels, tests", _sig(ua, 1), "higher")
    r.add("without labels, tests", _sig(ua, -1), "lower")
    lu = big[(big["metric"] == "auroc") & (big["set_kind"] == "main") & (big["scope"] == "untaught") & (big["quantity"] == "trained_smallest_minus_frozen_largest")
             & (big["largest"] != LARGEST_FURTHER)]
    r.add("without labels, largest", int((lu["mean_raw"] >= -margin).sum()), f"of {len(lu)}")
    b = _table(cfg, "e10_benchmarks")
    bd = b[b["quantity"] == "accuracy_trained_minus_frozen"]
    pv = bd.pivot_table(index="benchmark", columns="backbone", values="mean_raw")
    r.add("PathVQA", float(-pv.loc["bench_pathvqa"].max()), "smallest decrease")
    r.add("PathVQA", float(-pv.loc["bench_pathvqa"].min()), "largest decrease")
    mg = bd[bd["backbone"] == MEDICAL_SMALL]
    r.add("MedGemma benchmarks", float(-mg["mean_raw"].max()), "smallest decrease")
    r.add("MedGemma benchmarks", float(-mg["mean_raw"].min()), "largest decrease")
    r.add("PathVQA", float(bd[bd["benchmark"] == "bench_pathvqa"]["p_fdr"].max()), "largest corrected p")
    r.add("MedGemma benchmarks", _sig(mg, -1), "significant")
    t9 = _table(cfg, "e9_tasks")
    k9 = t9[(t9["setting"] == "C9b") & (t9["task"] == "benchmarks") & (t9["quantity"] == "level")]
    for bname in sorted(k9["backbone"].unique()):
        acc = b[b["backbone"] == bname]
        label = "retention term" if bname == MEDICAL_SMALL else "retention term, second model"
        r.add(label, float(k9[k9["backbone"] == bname]["mean_raw"].mean()), f"{bname} without the term")
        r.add(label, float(acc[acc["quantity"] == "accuracy_trained"]["mean_raw"].mean()), f"{bname} with the term")
        if bname == MEDICAL_SMALL:
            r.add(label, float(acc[acc["quantity"] == "accuracy_frozen"]["mean_raw"].mean()), f"{bname} before training")
    rd = _table(cfg, "e11_readers").set_index(["backbone", "quantity"])
    rad = sorted(rd.xs("accuracy_radiologist", level="quantity")["mean_raw"], reverse=True)
    for v in rad:
        r.add("radiologists", float(v))
    inc = rd.xs("accuracy_trained_minus_frozen", level="quantity")
    up = inc.loc[["Qwen3-VL-2B", "InternVL3.5-1B", "Gemma-3-4B"]]
    r.add("readers increases", float(up["mean_raw"].min()), "smallest")
    r.add("readers increases", float(up["mean_raw"].max()), "largest")
    r.add("readers increases", float(up["p_fdr"].max()), "largest corrected p")
    rest = inc.loc[[x for x in inc.index if x not in up.index]]
    r.add("readers others", float(rest["mean_raw"].min()), "smallest change")
    r.add("readers others", float(rest["mean_raw"].max()), "largest change")
    r.add("readers others", float(rest["p_fdr"].min()), "smallest corrected p")
    every = pd.concat([rd.xs(q_, level="quantity")["mean_raw"] for q_ in ("accuracy_frozen", "accuracy_trained")])
    r.add("readers below radiologists", int((every < min(rad)).sum()), f"of {len(every)}")
    kept = reader_kept(cfg)
    cases = pd.DataFrame(reader_rows(cfg))
    r.add("reader questions left out", int(len(cases) - len(kept)))
    cases = cases[cases["qid"].isin(kept)]
    r.add("reader questions", len(cases))
    r.add("reader findings", int(cases["finding"].nunique()))
    taught = {f_ for b_ in cfg["question_sets"]["modalities"].values() for f_, v in b_["findings"].items() if v.get("role") != "untaught"}
    r.add("reader findings", int(len(set(cases["finding"]) - taught)), "without labeled images")


def design_facts(cfg: Dict, r: Rows) -> None:
    par = _parameters(cfg)
    names = [m["name"] for m in cfg["models"]]
    r.add("panel range", float(par[names].min() / 1e9), "smallest, billions")
    r.add("panel range", float(par[names].max() / 1e9), "largest, billions")
    for name in names:
        r.add("parameters", float(par[name] / 1e9), name)
    pairs = [(ms[0], ms[-1]) for _, _, ms in cfg["comparisons"]["series"]] + [tuple(x) for k in ("further", "medical") for x in cfg["comparisons"][k]]
    for first, second in pairs:
        r.add("pair ratio", float(round(par[second] / 1e9, 2) / round(par[first] / 1e9, 2)), f"{first} {second}")
    for s in modality_sets(cfg):
        r.add("questions per set", len(read_manifest(cfg, s, usecols=["question_id"])), s)
    ext_q = [len(read_manifest(cfg, s, usecols=["question_id"])) for s in external_sets(cfg)]
    ext_q += [len(pd.read_csv(new_manifest_csv(cfg, s), usecols=["question_id"])) for s in cfg["new_externals"]["sets"]]
    r.add("external questions", int(sum(ext_q)), f"{len(ext_q)} sets")
    r.add("trained models", len(cfg["backbones"]))
    r.add("series", len(_primary(cfg)))
    ext = _table(cfg, "e6_macro")
    r.add("external sets", int(ext[ext["set_kind"] != "main"]["set"].nunique()))
    r.add("benchmarks", int(_table(cfg, "e10_benchmarks")["benchmark"].nunique()))
    for s in [str(x) for x, _ in cfg["inputs"]["benchmark_questions"]]:
        r.add("benchmark sizes", len(benchmark_rows(cfg, s)), s)
    e1 = _table(cfg, "e1_findings").groupby("n_per_finding")["finding"].nunique()
    for n, v in e1.items():
        r.add("findings per budget", int(v), str(n))
    f1 = _table(cfg, "e1_findings")
    miss = f1[(f1["metric"] == "auroc") & (f1["method"] == "fused") & (f1["n_replicates"] < f1["n_replicates"].max())]
    for (s_, f_, n_), g in miss.groupby(["set", "finding", "n_per_finding"]):
        r.add("draws without fused answer", int(f1["n_replicates"].max() - g["n_replicates"].min()), f"{s_} {f_} {n_}")
    e4 = _table(cfg, "e4_external")
    ext = e4[(e4["metric"] == "auroc") & (e4["quantity"] == "external_fused") & (e4["n_replicates"] < e4["n_replicates"].max())]
    for (s_, n_), g in ext.groupby(["set", "n_per_finding"]):
        r.add("external draws without fused answer", int(e4["n_replicates"].max() - g["n_replicates"].min()), f"{s_} {n_}")
    e6 = _table(cfg, "e6_macro")
    fz = e6[(e6["set_kind"] == "main") & (e6["metric"] == "auroc") & (e6["quantity"] == "frozen")].set_index(["backbone", "set"])["point_raw"]
    signed = []
    for b in cfg["backbones"]:
        gaps = []
        for s in modality_sets(cfg):
            q = read_manifest(cfg, s, usecols=["question_id", "finding", "label"])
            a = read_answers(cfg, s, b, "original", q["question_id"].tolist())
            q = q.assign(p=a["p_yes"].to_numpy(), label=q["label"].astype(int))
            panel = sum(auroc(g["label"].to_numpy(), g["p"].to_numpy()) for _, g in q.groupby("finding")) / q["finding"].nunique()
            gaps.append(abs(float(fz[(b, s)]) - panel))
            signed.append(float(fz[(b, s)]) - panel)
        r.add("implementations", max(gaps), f"{b}, largest difference of the modality AUROC")
    r.add("implementations, mean", -sum(signed) / len(signed), "mean AUROC of the panel answers minus that of the second implementation")
    frames = [read_manifest(cfg, s, usecols=["dataset", "group_id", "image_path"]) for s in modality_sets(cfg) + external_sets(cfg)]
    frames += [pd.read_csv(new_manifest_csv(cfg, s), usecols=["dataset", "group_id", "image_path"], dtype=str, keep_default_na=False)
               for s in cfg["new_externals"]["sets"]]
    ev = pd.concat(frames).assign(role="evaluation")
    attributes = any(v.get("kind") == "attribute" for b_ in cfg["question_sets"]["modalities"].values() for v in b_["findings"].values())
    r.add("public datasets", int(ev["dataset"].nunique() + int(attributes)), "image datasets of the evaluation sets and the attribute labels of ISIC 2018")
    devs = []
    for dname, _ in cfg["inputs"]["dev_images"]:
        part = read_partition(cfg, str(dname))
        devs.append(part[part["partition"] == "dev"][["dataset", "group_id", "image_path"]])
    allr = pd.concat([ev, pd.concat(devs).assign(role="development")])
    allr["image"] = allr["image_path"].astype(str).str.split("#z=").str[0]
    brats = allr["dataset"] == "brats2021"
    allr.loc[brats, "image"] = allr.loc[brats, "group_id"]
    images = evaluation = development = patients = n_patient_sets = 0
    for dname, g in allr.groupby("dataset"):
        images += g["image"].nunique()
        evaluation += g.loc[g["role"] == "evaluation", "image"].nunique()
        development += g.loc[g["role"] == "development", "image"].nunique()
        if dname in PATIENT_DATASETS:
            patients += g["group_id"].nunique()
            n_patient_sets += 1
    r.add("images", int(images))
    r.add("evaluation images", int(evaluation))
    r.add("development images", int(development))
    r.add("patients", int(patients), "patients")
    r.add("patients", int(n_patient_sets), "datasets that identify patients")


def families(cfg: Dict, r: Rows) -> None:
    e6 = _table(cfg, "e6_macro")
    for family, n in e6[(e6["metric"] == "auroc") & (e6["quantity"] == "trained_minus_frozen")].groupby("family").size().items():
        r.add("family size", int(n), str(family))
    r.add("family size", int((_table(cfg, "e10_untaught")["family"] == "untaught").sum()), "untaught")
    r.add("family size", int(_table(cfg, "e7_swap_following")["p_fdr"].notna().sum()), "replacement")
    for name, family in (("e8_indications", "indications"), ("e10_benchmarks", "benchmarks"), ("e9_tasks", "retention term"), ("e11_readers", "radiologist questions")):
        r.add("family size", int((_table(cfg, name)["family"] == family).sum()), family)


def reported_rows(cfg: Dict) -> pd.DataFrame:
    r = Rows()
    for part in (labels, size, training, design, text, scope, design_facts, families):
        part(cfg, r)
    return pd.DataFrame(r.rows)


def main_reported_statistics(cfg_path: str) -> None:
    cfg = read_config(cfg_path)[PROJECT]
    from analysis.draw_intervals import draw_interval_tables
    from analysis.original_probabilities import external_sets_table, question_sets_table
    from analysis.paired_tests import paired_tests
    from analysis.selection_and_adaptation import selection_table
    folder = Path(cfg["outputs"]["tables_dir"])
    source, runs = Path(cfg["sources"]["question_sets_dir"]), Path(cfg["sources"]["runs_dir"])
    budget, margin, folds = int(cfg["tests"]["budget"]), float(cfg["tests"]["margin"]), int(cfg["heads"]["folds"])
    paired_tests(Path(cfg["outputs"]["answers_dir"]), source, Path(cfg["outputs"]["new_externals_dir"]), folder / "e6_findings.csv", folder / "paired", cfg["backbones"])
    internal = question_sets_table(source, runs, folder, cfg["draws"], _primary(cfg).values(), budget, margin, folds)
    external_sets_table(source, runs, folder, cfg["draws"], internal, budget, folds)
    draw_interval_tables(source, runs, Path(cfg["outputs"]["fused_dir"]), folder, cfg["draws"], list(_primary(cfg).values()), budget)
    selection_table(source, runs, Path(cfg["outputs"]["fused_dir"]), folder, cfg["draws"], _parameters(cfg), budget)
    write_csv_if_changed(reported_rows(cfg), str(folder / "reported_statistics.csv"))
