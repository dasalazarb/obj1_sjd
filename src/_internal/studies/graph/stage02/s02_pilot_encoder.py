"""Internal masked-cell feasibility benchmark. No fitted model is exported."""

from copy import deepcopy
from itertools import combinations

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import pairwise_distances, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from .s02_reconstruction import REGRESSION_KINDS, TypedImputer, scales
from .s02_reconstruction_data import NotEstimable, child_seed, fingerprint
from .s02_representations import Space


def mask_cells(observed, seed):
    indices = np.flatnonzero(observed)
    if len(indices) < 5:
        raise NotEstimable("INSUFFICIENT_MASK_TARGETS")
    hidden = np.zeros(observed.shape, bool)
    hidden.flat[np.random.default_rng(seed).choice(indices, round(0.1 * len(indices)), replace=False)] = True
    return hidden


class Codec:
    """Training-only numerical scales and disjoint categorical vocabularies."""

    def __init__(self, train):
        self.numeric, self.categories = {}, {}
        self.constructs, names = pd.factorize(train.metadata.construct)
        if min(self.constructs) < 0:
            raise NotEstimable("UNKNOWN_CONSTRUCT")
        self.n_tokens = len(names)
        for i, (name, meta) in enumerate(train.metadata.iterrows()):
            values = train.values[name].dropna()
            if values.empty:
                raise NotEstimable("EMPTY_TRAINING_VARIABLE")
            if meta.kind in REGRESSION_KINDS:
                scale = scales(values)
                self.numeric[i] = (float(values.median()), scale if scale > 0 else 1.0)
            else:
                self.categories[i] = sorted(values.unique())

    def tensors(self, bundle, device):
        x = np.zeros(bundle.values.shape, dtype=np.float32)
        for i, (center, scale) in self.numeric.items():
            x[:, i] = ((bundle.values.iloc[:, i] - center) / scale).fillna(0)
        for i, levels in self.categories.items():
            x[:, i] = pd.Categorical(bundle.values.iloc[:, i], categories=levels).codes
        valid = bundle.observed.to_numpy() & np.isfinite(x)
        for i in self.categories:
            valid[:, i] &= x[:, i] >= 0
        return torch.tensor(x, device=device), torch.tensor(valid, device=device)

    def decode(self, predictions, template):
        out = template.copy()
        for i, (center, scale) in self.numeric.items():
            out[out.columns[i]] = center + scale * predictions[:, i, 0]
        for i, levels in self.categories.items():
            out[out.columns[i]] = np.asarray(levels)[predictions[:, i, : len(levels)].argmax(1)]
        return out


class Encoder(nn.Module):
    """One token per construct, one decoder query per typed source."""

    def __init__(self, codec):
        super().__init__()
        self.codec = codec
        width = 16
        count = len(codec.constructs)
        self.variable = nn.Embedding(count, width)
        self.slope = nn.Parameter(torch.randn(count, width) * 0.1)
        self.level = nn.ModuleDict({str(i): nn.Embedding(len(v), width) for i, v in codec.categories.items()})
        self.register_buffer("group", F.one_hot(torch.tensor(codec.constructs), codec.n_tokens).float())
        self.layer = nn.TransformerEncoderLayer(width, 2, 32, 0.15, batch_first=True)
        self.decoder = nn.Sequential(
            nn.Linear(2 * width, 32), nn.GELU(), nn.Linear(32, max([1, *map(len, codec.categories.values())]))
        )

    def forward(self, x, visible):
        # Erase targets before any projection or categorical lookup.
        x = x.masked_fill(~visible, 0)
        values = x.unsqueeze(-1) * self.slope
        for i in self.codec.categories:
            values[:, i] = self.level[str(i)](x[:, i].long())
        values = (values + self.variable.weight) * visible.unsqueeze(-1)
        count = visible.float() @ self.group
        tokens = (self.group.T @ values) / count.clamp_min(1).unsqueeze(-1)
        if (count.sum(1) == 0).any():
            raise NotEstimable("NO_VISIBLE_CONSTRUCT")
        context = self.layer(tokens, src_key_padding_mask=count.eq(0))
        z = (context * count.gt(0).unsqueeze(-1)).sum(1) / count.gt(0).sum(1, keepdim=True)
        queries = self.variable.weight.expand(len(x), -1, -1)
        return z, self.decoder(torch.cat((z[:, None].expand_as(queries), queries), dim=-1))

    def loss(self, x, observed, hidden):
        target = hidden & observed
        if not target.any():
            raise NotEstimable("NO_OBSERVED_TARGETS")
        _, prediction = self(x, observed & ~target)
        numeric = list(self.codec.numeric)
        mask = target[:, numeric]
        loss = F.l1_loss(prediction[:, numeric, 0][mask], x[:, numeric][mask], reduction="sum")
        for i, levels in self.codec.categories.items():
            rows = target[:, i]
            if rows.any():
                loss = loss + F.cross_entropy(
                    prediction[rows, i, : len(levels)], x[rows, i].long(), reduction="sum"
                )
        return loss / target.sum()


def train_model(train, seed, validation=None, epochs=100):
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    codec = Codec(train)
    model = Encoder(codec).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    x, observed = codec.tensors(train, device)
    if validation is not None:
        val, known = codec.tensors(validation, device)
        fixed = torch.tensor(mask_cells(known.cpu().numpy(), child_seed(seed, "validation")), device=device)
    best, epoch_best = np.inf, 0
    for epoch in range(1, min(100, epochs) + 1):
        model.train()
        optimizer.zero_grad()
        hidden = torch.tensor(mask_cells(observed.cpu().numpy(), child_seed(seed, epoch)), device=device)
        loss = model.loss(x, observed, hidden)
        if not torch.isfinite(loss):
            raise NotEstimable("NONFINITE_MASKED_LOSS")
        loss.backward()
        optimizer.step()
        if validation is None:
            continue
        model.eval()
        with torch.no_grad():
            score = model.loss(val, known, fixed).item()
        if score < best:
            best, epoch_best, state = score, epoch, deepcopy(model.state_dict())
        if epoch - epoch_best >= 8:
            break
    if validation is not None:
        if not epoch_best:
            raise NotEstimable("NO_VALIDATION_SCORE")
        model.load_state_dict(state)
    return model.eval(), epoch_best or epoch


@torch.no_grad()
def predict(model, bundle):
    x, visible = model.codec.tensors(bundle, model.variable.weight.device)
    embedding, preds = model(x, visible)
    if not torch.isfinite(preds).all():
        raise NotEstimable("NONFINITE_ENCODER_PREDICTION")
    return embedding.cpu().numpy(), model.codec.decode(preds.cpu().numpy(), bundle.values)


def paired_scores(train, test, hidden, i0, e2):
    """Macro-average over variables as in Graph02 benchmark_quality."""
    errors, accuracy = [], []
    evaluated_kinds = set()
    n = n_cat = n_num = 0
    for name, meta in train.metadata.iterrows():
        common = hidden[name] & i0[name].notna() & e2[name].notna()
        if not common.any():
            continue
        actual = test.values.loc[common, name]
        estimates = [frame.loc[common, name] for frame in (i0, e2)]
        n += len(actual)
        if meta.kind in REGRESSION_KINDS:
            scale = scales(train.values[name].dropna())
            if scale > 0:
                errors.append([(pred - actual).abs().mean() / scale for pred in estimates])
                n_num += len(actual)
        else:
            evaluated_kinds.add(meta.kind)
            accuracy.append([(pred == actual).mean() for pred in estimates])
            n_cat += len(actual)
    if not errors or set(train.metadata.kind) - REGRESSION_KINDS - evaluated_kinds:
        raise NotEstimable("PAIRED_BENCHMARK_NOT_ESTIMABLE")
    base, candidate = np.mean(errors, axis=0)
    if not base > 0:
        raise NotEstimable("ZERO_BASELINE_ERROR")
    a, b = np.mean(accuracy, axis=0) if accuracy else (None, None)
    return {
        "targets": int(hidden.to_numpy().sum()),
        "paired": n,
        "numeric": n_num,
        "categorical": n_cat,
        "coverage": n / hidden.to_numpy().sum(),
        "mae_i0": base,
        "mae_e2": candidate,
        "gain": 1 - candidate / base,
        "accuracy_i0": a,
        "accuracy_e2": b,
        "accuracy_drop": a - b if accuracy else 0.0,
    }


def gate(bundle, settings, seed):
    torch.set_num_threads(1)
    ids = np.random.default_rng(seed).permutation(bundle.values.index)
    train, validation, test = [
        bundle.slice(rows=part) for part in np.split(ids, [int(0.6 * len(ids)), int(0.8 * len(ids))])
    ]
    if len(test.values) < 7:
        raise NotEstimable("TEST_TOO_SMALL_FOR_K5")
    hidden = pd.DataFrame(
        mask_cells(test.observed.to_numpy(), child_seed(seed, "test")),
        index=test.values.index,
        columns=test.values.columns,
    )
    masked = test.hide(hidden)
    base = TypedImputer("I0", settings, seed).fit(train).transform(masked).values
    neighbors, rows = [], []
    support = test.observed.mean(axis=1).to_numpy()
    if np.ptp(support) == 0:
        raise NotEstimable("CONSTANT_TEST_AVAILABILITY")
    for i in range(5):
        run_seed = child_seed(seed, "encoder", i)
        model, epochs = train_model(train, run_seed, validation)
        _, pred = predict(model, masked)
        metrics = paired_scores(train, test, hidden, base, pred)
        z, _ = predict(model, test)
        if not np.isfinite(z).all() or np.linalg.matrix_rank(z - z.mean(0)) < 2:
            raise NotEstimable("DEGENERATE_TEST_EMBEDDING")
        d = pairwise_distances(z)
        np.fill_diagonal(d, np.inf)
        neighbors.append([set(order[:5]) for order in d.argsort(axis=1)])
        prediction = cross_val_predict(
            make_pipeline(StandardScaler(), Ridge()), z, support, cv=KFold(5, shuffle=True, random_state=seed)
        )
        rows.append(
            dict(
                seed=run_seed,
                epochs=epochs,
                r2=r2_score(support, prediction),
                variance=z.var(0).sum(),
                span=np.ptp(z, axis=0).max(),
                **metrics,
            )
        )
    similarity = np.mean(
        [len(a & b) / len(a | b) for x, y in combinations(neighbors, 2) for a, b in zip(x, y)]
    )
    means = pd.DataFrame(rows).mean()
    failed = [
        label
        for label, ok in (
            ("MAE", means.gain >= 0.02),
            ("COVERAGE", means.coverage >= 0.80),
            ("ACCURACY", means.accuracy_drop <= 0.05),
            ("K5", similarity >= 0.50),
            ("AVAILABILITY_R2", means.r2 < 0.25),
        )
        if not ok
    ]
    return {
        "status": "FAIL" if failed else "PASS",
        "reasons": failed,
        "seeds": rows,
        "k5_jaccard": similarity,
        "split": [len(part.values) for part in (train, validation, test)],
        "mask_hash": fingerprint(ids.tolist(), hidden.to_numpy().tolist()),
        "epochs": int(np.median([r["epochs"] for r in rows])),
        "device": str(model.variable.weight.device),
        "external_projection": False,
        "mean_gain": means.gain,
        "mean_r2": means.r2,
        "mean_accuracy_drop": means.accuracy_drop,
        "mean_coverage": means.coverage,
        "torch_version": str(torch.__version__),
    }


def embedding_space(bundle, seed, epochs):
    # Freeze the median validation stopping epoch before refitting each entire draw.
    model, _ = train_model(bundle, seed, epochs=epochs)
    z, _ = predict(model, bundle)
    lens = PCA(2, svd_solver="full").fit_transform(z)
    return Space(
        bundle.values, lens, z, pairwise_distances(z), pd.DataFrame(), "masked_encoder", list(bundle.values)
    )
