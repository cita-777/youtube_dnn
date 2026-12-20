# /// script
# requires-python = ">=3.10"
# dependencies = ["marimo", "numpy", "pandas", "torch", "altair"]
# ///
import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import io
    import urllib.request
    import zipfile

    import altair as alt
    import marimo as mo
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    return F, alt, io, mo, nn, np, pd, torch, urllib, zipfile


@app.cell
def _(mo):
    mo.md(r"""
    # YouTubeDNN candidate generation on MovieLens-100K

    A compact reproduction of the **candidate generation** tower from
    *Deep Neural Networks for YouTube Recommendations* (Covington et al., RecSys 2016).

    - **User tower**: average-pooled embeddings of the last *N* watched movies + user
      features (age bucket, gender, occupation) → ReLU MLP → user vector $u$.
    - **Training**: predict the *next* watched movie with softmax over all items,
      $P(i \mid u) = \frac{e^{u \cdot v_i}}{\sum_j e^{u \cdot v_j}}$ (catalogue is small, so no sampling needed).
    - **Serving**: nearest neighbours of $u$ in the item embedding table (dot product).
    - **Eval**: leave-last-out, HR@K and NDCG@K over the full catalogue, compared with a popularity baseline.
    """)
    return


@app.cell
def _(io, np, pd, urllib, zipfile):
    def load_ml100k():
        url = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
        try:
            raw = urllib.request.urlopen(url, timeout=30).read()
            z = zipfile.ZipFile(io.BytesIO(raw))
            r = pd.read_csv(z.open("ml-100k/u.data"), sep="\t", names=["user", "item", "rating", "ts"])
            u = pd.read_csv(z.open("ml-100k/u.user"), sep="|", names=["user", "age", "gender", "occ", "zip"])
            it = pd.read_csv(
                z.open("ml-100k/u.item"), sep="|", encoding="latin-1", header=None, usecols=[0, 1], names=["item", "title"]
            )
            return r, u, it, "MovieLens-100K"
        except Exception as e:  # offline fallback: synthetic clustered data
            rng = np.random.default_rng(0)
            n_u, n_i = 600, 800
            topic_u = rng.integers(0, 8, n_u)
            topic_i = rng.integers(0, 8, n_i)
            rows = []
            for uid in range(1, n_u + 1):
                pool = np.where(topic_i == topic_u[uid - 1])[0] + 1
                for k, iid in enumerate(rng.choice(pool, size=min(40, len(pool)), replace=False)):
                    rows.append((uid, int(iid), 5, k))
            r = pd.DataFrame(rows, columns=["user", "item", "rating", "ts"])
            u = pd.DataFrame(
                {"user": range(1, n_u + 1), "age": rng.integers(18, 60, n_u), "gender": rng.choice(["M", "F"], n_u),
                 "occ": rng.choice(["student", "other"], n_u), "zip": "0"}
            )
            it = pd.DataFrame({"item": range(1, n_i + 1), "title": [f"item {i}" for i in range(1, n_i + 1)]})
            return r, u, it, f"synthetic (download failed: {type(e).__name__})"

    ratings, users, items, source = load_ml100k()
    return items, ratings, source, users


@app.cell
def _(items, mo, ratings, source, users):
    mo.md(f"""
    **Data:** {source} · {ratings.user.nunique():,} users · {items.shape[0]:,} movies ·
    {len(ratings):,} interactions (every rating is treated as a "watch").
    """)
    return


@app.cell
def _(mo):
    hist_len = mo.ui.slider(5, 50, value=20, step=5, label="History length N")
    emb_dim = mo.ui.slider(16, 128, value=64, step=16, label="Embedding dim")
    epochs = mo.ui.slider(1, 20, value=8, step=1, label="Epochs")
    topk = mo.ui.slider(5, 50, value=10, step=5, label="K for HR@K / NDCG@K")
    train_btn = mo.ui.run_button(label="Train YouTubeDNN")
    mo.vstack([mo.md("## Settings"), mo.hstack([hist_len, emb_dim]), mo.hstack([epochs, topk]), train_btn])
    return emb_dim, epochs, hist_len, topk, train_btn


@app.cell
def _(hist_len, np, pd, ratings, users):
    # Index users/items from 1; 0 is the padding item.
    n_items = int(ratings.item.max()) + 1
    users_f = users.copy()
    users_f["age_b"] = pd.cut(users_f.age, [0, 18, 25, 35, 45, 50, 56, 200], labels=False).astype(int)
    users_f["gen_i"] = (users_f.gender == "F").astype(int)
    users_f["occ_i"] = users_f.occ.astype("category").cat.codes
    feat = users_f.set_index("user")[["age_b", "gen_i", "occ_i"]]
    n_occ = int(feat.occ_i.max()) + 1

    seqs = ratings.sort_values(["user", "ts"]).groupby("user").item.apply(list)
    N = int(hist_len.value)

    def pad(h):
        h = h[-N:]
        return [0] * (N - len(h)) + h

    train_rows, test_rows = [], []
    for _uid, _s in seqs.items():
        if len(_s) < 3:
            continue
        _f = feat.loc[_uid].tolist()
        for _t in range(1, len(_s) - 1):  # all next-item examples except the held-out last one
            train_rows.append((pad(_s[:_t]), *_f, _s[_t]))
        test_rows.append((pad(_s[:-1]), *_f, _s[-1], set(_s[:-1])))

    def to_np(rows):
        h = np.array([r[0] for r in rows], dtype=np.int64)
        x = np.array([r[1:4] for r in rows], dtype=np.int64)
        y = np.array([r[4] for r in rows], dtype=np.int64)
        return h, x, y

    tr = to_np(train_rows)
    te = to_np([r[:5] for r in test_rows])
    te_seen = [r[5] for r in test_rows]
    pop = np.bincount(ratings.item, minlength=n_items).astype(float)
    return N, n_items, n_occ, pop, te, te_seen, tr


@app.cell
def _(F, nn, torch):
    class YouTubeDNN(nn.Module):
        def __init__(self, n_items, n_occ, d):
            super().__init__()
            self.item = nn.Embedding(n_items, d, padding_idx=0)  # shared: history input + softmax output
            self.age = nn.Embedding(8, 8)
            self.gen = nn.Embedding(2, 4)
            self.occ = nn.Embedding(n_occ, 8)
            self.mlp = nn.Sequential(
                nn.Linear(d + 20, 2 * d), nn.ReLU(), nn.Dropout(0.1), nn.Linear(2 * d, d)
            )

        def user_vec(self, hist, x):
            mask = (hist > 0).float().unsqueeze(-1)
            h = (self.item(hist) * mask).sum(1) / mask.sum(1).clamp(min=1)
            z = torch.cat([h, self.age(x[:, 0]), self.gen(x[:, 1]), self.occ(x[:, 2])], -1)
            return self.mlp(z)

        def forward(self, hist, x):
            return self.user_vec(hist, x) @ self.item.weight.T  # logits over the catalogue

    def train_model(tr, n_items, n_occ, d, epochs, bs=512, lr=3e-3, seed=0):
        torch.manual_seed(seed)
        m = YouTubeDNN(n_items, n_occ, d)
        opt = torch.optim.Adam(m.parameters(), lr=lr)
        H, X, Y = (torch.from_numpy(a) for a in tr)
        losses = []
        for ep in range(epochs):
            m.train()
            perm = torch.randperm(len(Y))
            tot = 0.0
            for i in range(0, len(Y), bs):
                b = perm[i : i + bs]
                logits = m(H[b], X[b])
                logits[:, 0] = -1e9  # never predict padding
                loss = F.cross_entropy(logits, Y[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(b)
            losses.append({"epoch": ep + 1, "loss": tot / len(Y)})
        return m, losses
    return (train_model,)


@app.cell
def _(emb_dim, epochs, mo, n_items, n_occ, tr, train_btn, train_model):
    mo.stop(not train_btn.value, mo.md("Press **Train YouTubeDNN** to start (about 20 seconds on CPU)."))
    with mo.status.spinner(title="Training…"):
        model, losses = train_model(tr, n_items, n_occ, int(emb_dim.value), int(epochs.value))
    return losses, model


@app.cell
def _(np, torch):
    def evaluate(scores, y, seen, k):
        hr = ndcg = 0.0
        for s, t, sn in zip(scores, y, seen):
            s = s.copy()
            s[0] = -np.inf
            s[list(sn)] = -np.inf  # filter already-watched
            top = np.argpartition(-s, k)[:k]
            top = top[np.argsort(-s[top])]
            hit = np.where(top == t)[0]
            if len(hit):
                hr += 1
                ndcg += 1 / np.log2(hit[0] + 2)
        return hr / len(y), ndcg / len(y)

    def model_scores(model, te):
        model.eval()
        with torch.no_grad():
            H, X, _ = (torch.from_numpy(a) for a in te)
            return model(H, X).numpy()
    return evaluate, model_scores


@app.cell
def _(alt, evaluate, losses, mo, model, model_scores, np, pd, pop, te, te_seen, topk):
    k = int(topk.value)
    s_model = model_scores(model, te)
    s_pop = np.tile(pop, (len(te[2]), 1))
    hr_m, nd_m = evaluate(s_model, te[2], te_seen, k)
    hr_p, nd_p = evaluate(s_pop, te[2], te_seen, k)
    res = pd.DataFrame(
        [["Popularity", hr_p, nd_p], ["YouTubeDNN", hr_m, nd_m]], columns=["model", f"HR@{k}", f"NDCG@{k}"]
    ).round(4)
    loss_chart = (
        alt.Chart(pd.DataFrame(losses)).mark_line(point=True)
        .encode(x="epoch:O", y=alt.Y("loss:Q", scale=alt.Scale(zero=False)))
        .properties(height=220, title="Training loss")
    )
    mo.vstack([mo.md("## Results (leave-last-out, full ranking)"), mo.ui.table(res, selection=None), loss_chart])
    return


@app.cell
def _(items, mo, users):
    pick = mo.ui.dropdown(options=[str(u) for u in users.user.head(50)], value="1", label="Show recommendations for user")
    pick
    return (pick,)


@app.cell
def _(N, items, mo, model, model_scores, np, pd, pick, ratings, te, te_seen):
    _uid = int(pick.value)
    row = sorted(ratings.user.unique()).index(_uid)
    sc = model_scores(model, tuple(a[row : row + 1] for a in te))[0]
    sc[0] = -np.inf
    sc[list(te_seen[row])] = -np.inf
    top = np.argsort(-sc)[:10]
    title = items.set_index("item").title
    hist = [title.get(i, i) for i in te[0][row] if i > 0][-8:]
    mo.vstack(
        [
            mo.md(f"**Last watched (of {N}):** " + " · ".join(map(str, hist))),
            mo.md(f"**Held-out next movie:** {title.get(int(te[2][row]), te[2][row])}"),
            mo.ui.table(pd.DataFrame({"rank": range(1, 11), "movie": [title.get(i, i) for i in top]}), selection=None),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
