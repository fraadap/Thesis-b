"""Sessione 02: teste a pooling, standardizzazione per soggetto, ricetta a due fasi, REVE (CPU, piccoli)."""
import json

import numpy as np
import pytest
import torch

from pianob.models.cbramod import CBraModClassifier
from pianob.train.loop import TrialBank, compute_subject_stats
from pianob.train.twophase import make_phase_optimizer, set_phase, train_mode


def _model(head, norm="none", C=4):
    return CBraModClassifier(C, 400, 3, head=head, dropout=0.1, n_layer=1, subj_embed_norm=norm)


@pytest.mark.parametrize("head,dim", [("flat_official", None), ("pool_channel", 4 * 200), ("pool_global", 200)])
def test_head_shapes(head, dim):
    m = _model(head).eval()
    x = torch.randn(5, 4, 400)
    assert m(x).shape == (5, 3)
    if dim:
        assert m.pooled_embedding(x).shape == (5, dim)
        assert m.classifier[0].in_features == dim and m.classifier[0].out_features == 256


def test_lp_ft_trainable_and_groups():
    m = _model("pool_global")
    hp = {"lr_head_lp": 1e-3, "lr_backbone_ft": 2e-5, "lr_head_ft": 4e-4, "lp_epochs": 2, "ft_epochs": 3,
          "warmup_frac": 0.2, "weight_decay": 0.05}
    set_phase(m, "lp")
    train_mode(m, "lp")
    assert all(not p.requires_grad for n, p in m.named_parameters() if n.startswith("backbone."))
    assert all(p.requires_grad for n, p in m.named_parameters() if not n.startswith("backbone."))
    assert not m.backbone.training and m.classifier.training
    set_phase(m, "ft")
    assert all(p.requires_grad for p in m.parameters())
    opt, _ = make_phase_optimizer(m, hp, "ft", steps_per_epoch=10)
    assert len(opt.param_groups) == 2
    assert {id(p) for p in opt.param_groups[0]["params"]} == {id(p) for n, p in m.named_parameters() if n.startswith("backbone.")}


def test_one_cycle_peak_and_end():
    m = _model("pool_global")
    hp = {"lr_head_lp": 1e-3, "lp_epochs": 10, "warmup_frac": 0.2, "weight_decay": 0.05}
    set_phase(m, "lp")
    opt, sched = make_phase_optimizer(m, hp, "lp", steps_per_epoch=10)
    lrs = []
    for _ in range(100):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert int(np.argmax(lrs)) in (19, 20) and abs(max(lrs) - 1e-3) < 1e-9
    assert lrs[-1] < 1e-3 * 1e-3


def _bank(C=4, T=400, subjects=(5, 9), clips=(0, 1, 2)):
    rng = np.random.default_rng(0)
    n = len(subjects) * len(clips)
    data = rng.normal(size=(n, C, T * 2)).astype(np.float32)
    subj = np.repeat(subjects, len(clips))
    clip = np.tile(clips, len(subjects))
    return TrialBank(data, subj, clip, clip % 3, T, 0.0, "cpu")


def test_session_stats_label_free_and_standardized():
    m = _model("pool_channel", "session").eval()
    bank = _bank()
    lab_before = bank.win_label.clone()
    bank.win_label[:] = 0                      # le etichette non devono servire
    info = compute_subject_stats(m, bank, "cpu", amp=False)
    bank.win_label[:] = lab_before
    assert info["subjects"] == [5, 9]
    with torch.no_grad():
        for s in (5, 9):
            idx = np.where(bank.ws.subject == s)[0]
            x, _ = bank.get(idx, "cpu")
            z = m.norm(m.pooled_embedding(x), torch.full((len(idx),), s))
            assert torch.allclose(z.mean(0), torch.zeros(z.shape[1]), atol=1e-4)
            assert torch.allclose(z.std(0, unbiased=False), torch.ones(z.shape[1]), atol=1e-3)


def test_heldout_mask_excludes_test_fold_windows():
    m = _model("pool_global", "heldout").eval()
    bank = _bank(clips=(0, 1, 2, 3))
    mask = np.isin(bank.ws.clip, [0, 1])       # clip 2 e 3 = fold di test
    info = compute_subject_stats(m, bank, "cpu", mask=mask, amp=False)
    assert sum(info["n_windows"].values()) == int(mask.sum())
    with torch.no_grad():
        idx = np.where(mask & (bank.ws.subject == 5))[0]
        e = m.pooled_embedding(bank.get(idx, "cpu")[0]).double()
    assert torch.allclose(m.norm.mean[5].double(), e.mean(0), atol=1e-4)


def test_stats_recomputed_each_ft_epoch_and_before_validation(monkeypatch):
    import pianob.train.twophase as tp
    calls = []
    orig = tp.compute_subject_stats
    monkeypatch.setattr(tp, "compute_subject_stats", lambda model, bank, *a, **k: (calls.append(bank), orig(model, bank, *a, **k))[1])
    m = _model("pool_global", "session")
    tr, va = _bank(subjects=(1, 2)), _bank(subjects=(3,))
    hp = {"lp_epochs": 1, "ft_epochs": 2, "batch_size": 4, "amp": False, "patience": 0}
    res = tp.train_twophase(m, hp, tr, va, 3, "cpu", seed=0, log=lambda *_: None)
    # LP: train + val una volta; FT: per epoca train (inizio) + val (prima della validation)
    assert [b is tr for b in calls] == [True, False, True, False, True, False]
    assert res["phase_epochs"] == {"lp": 1, "ft": 2}


def test_trial_prediction_uses_log_probabilities():
    from pianob.eval.metrics import evaluate_predictions
    # due finestre dello stesso trial: media delle probabilità -> classe 0, media delle log-prob -> classe 1
    P = np.array([[0.9, 0.05, 0.05], [0.001, 0.5, 0.499]])
    ev = evaluate_predictions(P, [0, 0], [0, 0], [1, 1])
    assert ev["per_subject"][0]["ba_trial"] == 0.0 and ev["per_subject"][0]["ba_trial_lp"] == 1.0


def test_reve_shapes_params_and_positions():
    from pianob.data.faced_meta import CHANNELS
    from pianob.models.reve import REVE_NAME, positions_for
    from pianob.models.reve.model import ReveClassifier
    assert REVE_NAME["A1"] == "A2" and REVE_NAME["A2"] == "A1" and REVE_NAME["T7"] == "T3"
    pos = positions_for(CHANNELS)
    assert pos.shape == (32, 3)
    m = ReveClassifier(pos, 2000, 9).eval()
    assert m.n_tokens == 352 and m.out_shape == 180736
    m.set_phase("lp")
    assert sum(p.numel() for p in m.parameters() if p.requires_grad) == 1807881
    with torch.no_grad():
        assert m.tokens(torch.randn(1, 32, 2000)).shape == (1, 352, 512)
    keep = [c for c in CHANNELS if c not in ("FP1", "FP2", "F7", "F8")]        # rimozione vera dei canali
    assert positions_for(keep).shape == (28, 3)


def test_reve_warmup_and_stable_adamw():
    from pianob.train.reve_recipe import exponential_warmup
    from pianob.train.stable_adamw import StableAdamW
    f = exponential_warmup(100)
    assert f(0) == 0.0 and abs(f(50) - (10 ** 0.5 - 1) / 9) < 1e-12 and f(100) == 1.0
    p = torch.nn.Parameter(torch.ones(3))
    opt = StableAdamW([p], lr=0.1, betas=(0.92, 0.999), weight_decay=0.0, eps=1e-9)
    p.grad = torch.tensor([1.0, -1.0, 0.5])
    opt.step()
    # primo passo: m = g, v = g^2 -> update = -lr * sign(g) (rapporto RMS = 1)
    assert torch.allclose(p.data, torch.tensor([0.9, 1.1, 0.9]), atol=1e-6)


def test_safetensors_reader_roundtrip(tmp_path):
    import struct
    from pianob.models.reve.weights import read_safetensors
    t = {"a.weight": torch.randn(2, 3), "b": torch.arange(4, dtype=torch.float32)}
    header, blobs, off = {}, b"", 0
    for k, v in t.items():
        b = v.numpy().tobytes()
        header[k] = {"dtype": "F32", "shape": list(v.shape), "data_offsets": [off, off + len(b)]}
        blobs += b
        off += len(b)
    h = json.dumps(header).encode()
    f = tmp_path / "m.safetensors"
    f.write_bytes(struct.pack("<Q", len(h)) + h + blobs)
    import pianob.models.reve.weights as W
    import builtins
    real_import = builtins.__import__

    def no_safetensors(name, *a, **k):
        if name.startswith("safetensors"):
            raise ImportError
        return real_import(name, *a, **k)
    builtins.__import__ = no_safetensors
    try:
        out = W.read_safetensors(f)
    finally:
        builtins.__import__ = real_import
    assert all(torch.equal(out[k], t[k]) for k in t)


def test_queues_session02():
    from pianob.experiments.queue import QUEUES
    F, G = QUEUES["F"](), QUEUES["G"]()
    hpo = [j.job_id for j in F if j.kind == "hpo"]
    sanity = [j for j in F if j.overrides.get("sanity_min_val")]
    sel = [j for j in F if j.kind == "select"]
    cands = [j for j in F if j.overrides.get("hpo_params")]
    assert len(hpo) == 2 and len(sanity) == 1 and len(sel) == 1 and sanity[0].depends_on == [sel[0].job_id]
    # riselezione: candidati dopo Optuna, selezione dopo tutti i candidati, id distinti dai job della Parte A
    assert len(cands) == 12 and all(set(hpo) <= set(j.depends_on) for j in cands)
    assert set(sel[0].depends_on) == {j.job_id for j in cands} and all("__cand" in j.job_id for j in cands)
    partA = [j for j in F if j.config.startswith("cbramod_twophase") and j.kind == "train" and j is not sanity[0]
             and not j.overrides.get("hpo_params")]
    assert all(sanity[0].job_id in j.depends_on for j in partA)
    assert [j.config for j in G[:2]] == ["reve_base_lp", "reve_base"]
    assert sum(1 for j in G if j.config == "reve_base" and j.protocol == "split_fm_lco" and j.perm is None
               and j.task == "emo9") == 9


def test_reve_micro_batch_same_gradient_as_full_batch():
    """Accumulo su micro-batch (OOM su T4): stessi pesi finali del batch intero, mixup compreso."""
    import copy
    import numpy as np
    import torch
    from pianob.train.loop import TrialBank
    from pianob.train.reve_recipe import train_reve_official
    from pianob.experiments.registry import _REVE_OFFICIAL

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.f = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(4 * 40, 16), torch.nn.GELU(),
                                         torch.nn.Linear(16, 3))

        def set_phase(self, phase):
            pass

        def set_dropout(self, p):
            pass

        def forward(self, x, subj=None):
            return self.f(x)

    rng = np.random.default_rng(0)
    data = rng.normal(size=(12, 4, 120)).astype(np.float32)
    subj, clip, lab = np.repeat(np.arange(4), 3), np.tile(np.arange(3), 4), np.tile(np.arange(3), 4)
    tr = TrialBank(data, subj, clip, lab, 40)
    va = TrialBank(data[:6], subj[:6], clip[:6], lab[:6], 40)
    hp = {**_REVE_OFFICIAL, "training_mode": "ft", "ft_epochs": 2, "ft_warmup_epochs": 1, "batch_size": 16}
    torch.manual_seed(0)
    m0 = Tiny()
    outs = []
    for micro in (16, 4):
        m = copy.deepcopy(m0)
        torch.manual_seed(5)        # permutazione del mixup (nella pipeline il seed è fissato dal job)
        train_reve_official(m, {**hp, "micro_batch": micro}, tr, va, 3, "cpu", seed=1, log=lambda *a: None)
        outs.append(torch.cat([p.detach().flatten() for p in m.parameters()]))
    assert torch.allclose(outs[0], outs[1], atol=1e-5), (outs[0] - outs[1]).abs().max()


def test_reve_recipe_selection_and_invalidation(tmp_path, monkeypatch):
    """Diagnosi del Gate R2: scelta della ricetta solo in validation, con margine; se vince una variante i job
    REVE precedenti valgono come invalidati (righe e record) e i nuovi ricevono la patch."""
    import pandas as pd
    monkeypatch.setenv("PIANOB_WORKING", str(tmp_path))
    from pianob import kaggle_env
    from pianob.experiments import queue as Q
    from pianob.experiments.jobs import Context, _select_recipe, recipe_patch
    from pianob.experiments.registry import get_config
    G = Q.QUEUES["G"]()
    sel = next(j for j in G if j.kind == "select")
    pos = [j.job_id for j in G].index(sel.job_id)
    assert all(j.config in Q.RECIPE_VARIANTS for j in G[pos - 6:pos])
    assert all(sel.job_id in j.depends_on for j in G[pos + 1:] if j.config in Q.RECIPE_CONFIGS)
    assert all(not j.depends_on for j in G[:pos] if j.kind == "train")
    ctx = Context(None, device="cpu", log=lambda m: None)

    def jobs(vals):
        return [{"job_id": i, "val_best": v} for c, vs in vals.items()
                for i, v in zip(sel.overrides["candidate_jobs"][c], vs)]
    # variante migliore di meno del margine: resta la ricetta di base, nessuna invalidazione
    _select_recipe(sel, ctx, jobs({"reve_base": [0.45] * 3, "reve_base_yamldropout": [0.44] * 3,
                                   "reve_base_gradscaler": [0.455] * 3}))
    assert Q.recipe_choice()["winner"] == "reve_base" and not Q.is_invalid_record("reve_base__x", 0)
    cfg, _ = recipe_patch(get_config("reve_base"), "registry")
    assert cfg.hparams["grad_scaler"] is False
    # vince il GradScaler: patch applicata, record e righe REVE precedenti invalidati (non le varianti)
    _select_recipe(sel, ctx, jobs({"reve_base": [0.45] * 3, "reve_base_yamldropout": [0.44] * 3,
                                   "reve_base_gradscaler": [0.47] * 3}))
    ch = Q.recipe_choice()
    assert ch["winner"] == "reve_base_gradscaler" and ch["patch"] == {"grad_scaler": True}
    cfg, src = recipe_patch(get_config("reve_base_scratch"), "registry")
    assert cfg.hparams["grad_scaler"] is True and "gradscaler" in src
    assert get_config("reve_base_lp").hparams["grad_scaler"] is False
    t = ch["t"]
    assert Q.is_invalid_record("reve_base__split_fm__f0__s42__emo9__base", t - 1)
    assert not Q.is_invalid_record("reve_base__split_fm__f0__s42__emo9__base", t + 1)
    assert not Q.is_invalid_record("reve_base_gradscaler__split_fm__f0__s42__emo9__base", t - 1)
    df = pd.DataFrame({"config": ["reve_base", "reve_base", "reve_base_gradscaler", "reve_base_lp"],
                       "protocol": "split_fm", "fold": 0, "seed": 42, "task": "emo9", "variant": "base",
                       "t": [t - 1, t + 1, t - 1, t - 1]})
    assert Q.invalid_row_mask(df).tolist() == [True, False, False, False]
    assert (kaggle_env.state_dir() / "hpo_best" / "reve_recipe.json").exists()


def test_clip_identity_and_within_subject_jobs(tmp_path, monkeypatch):
    """Notebook K: task clip28 (28 classi) e protocollo entro soggetto (segmento k al test, gli altri due in
    training per gli stessi soggetti), su feature e su rete neurale, con il controllo anti-leakage."""
    import json
    import numpy as np
    monkeypatch.setenv("PIANOB_WORKING", str(tmp_path))
    from pianob.data.adapters import FacedAdapter
    from pianob.data.splits import make_split
    from pianob.data.windows import make_windows
    from pianob.experiments.jobs import Context, run_job, within_masks
    from pianob.experiments.queue import QUEUES, Job
    sp = make_split("split_fm_within", 1)
    assert sp.within_segment == 1 and not set(sp.train_subjects) & set(sp.test_subjects)
    ws = make_windows(np.repeat([0, 100], 2), np.tile([0, 1], 2), np.zeros(4, int), 6000, 800, overlap=0.5)
    tr, te = within_masks(sp, ws, 200, True), within_masks(sp, ws, 200, False)
    t = ws.subject == 100
    assert tr[~t].all() and not (tr & te)[t].any() and te[t].any()
    seg = (ws.win_start[t & tr] + 800 <= 2000) | (ws.win_start[t & tr] >= 4000)
    assert seg.all() and ((ws.win_start[te & t] >= 2000) & (ws.win_start[te & t] + 800 <= 4000)).all()
    ctx = Context(FacedAdapter(synthetic=True).load(), device="cpu", log=lambda m: None)
    for job in (Job("train", "de_asym_lr_zsub", "split_fm", 0, 0, "clip28", overrides={"max_subjects": 4}),
                Job("train", "de_asym_lr_zsub", "split_fm_within", 2, 0, overrides={"max_subjects": 4}),
                Job("train", "eegnet_lawhern_ea", "split_fm_within", 0, 0,
                    overrides={"max_subjects": 4, "hparams": {"epochs": 1}})):
        assert run_job(job, ctx) == "completed", job.job_id
    rows = [json.loads(l) for f in (tmp_path / "pianob_state" / "results").glob("rows_*.jsonl")
            for l in f.read_text().splitlines()]
    assert {(r["protocol"], r["task"]) for r in rows} >= {("split_fm", "clip28"), ("split_fm_within", "emo9")}
    jobs = [json.loads(l) for f in (tmp_path / "pianob_state" / "results").glob("jobs_*.jsonl")
            for l in f.read_text().splitlines()]
    cm = next(j for j in jobs if "clip28" in j["job_id"])["confusion_all"]
    assert len(cm) == 28
    assert len(QUEUES["K"]()) == 40


def test_reve_queue_split_into_G_and_L():
    """G e L sono disgiunti e insieme danno la coda REVE completa (stessi job_id); L non aspetta la scelta della
    ricetta, che esiste già nel codice."""
    from pianob.experiments import queue as Q
    G, L, full = Q.QUEUES["G"](), Q.QUEUES["L"](), Q._queue_reve_all()
    ids = lambda js: {j.job_id for j in js}
    assert not ids(G) & ids(L) and ids(G) | ids(L) == ids(full)
    assert all(not j.depends_on for j in L) and L[0].task == "val2"
    assert any(j.job_id == f"select__{Q.RECIPE_STUDY}" for j in G)
    assert Q.recipe_choice() is not None
