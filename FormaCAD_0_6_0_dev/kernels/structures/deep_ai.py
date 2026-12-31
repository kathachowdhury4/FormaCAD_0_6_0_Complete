"""Optional CPU PyTorch training, supplied data only. No automatic solver substitution.
No pre-trained weights are bundled. All outputs are candidate screening estimates."""

import typing as _sl_typing

import numpy as np
from kernels.structures.schema import require, integer
from kernels.structures.engine import plain


def deep_predict(
    algorithm: "_sl_typing.Any",
    features: "_sl_typing.Any",
    targets: "_sl_typing.Any",
    query: "_sl_typing.Any",
    epochs: "int" = 20,
    seed: "int | float" = 42,
    adjacency: "_sl_typing.Any" = None,
) -> "_sl_typing.Any":
    import torch
    from torch import nn

    torch.manual_seed(seed)
    epochs = integer(epochs, "epochs", 1, 100)
    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(targets, dtype=np.float32)
    q = np.asarray(query, dtype=np.float32)
    require(
        x.ndim in (2, 3, 4)
        and 20 <= len(x) <= 500
        and q.ndim == x.ndim
        and q.shape[1:] == x.shape[1:]
        and 1 <= len(q) <= 100
        and x.size <= 200000
        and np.isfinite(x).all()
        and np.isfinite(q).all(),
        "Bounded finite input tensors",
    )
    require(y.ndim in (1, 2) and len(y) == len(x) and np.isfinite(y).all(), "Finite regression labels")
    y = y.reshape(len(x), -1)
    nout = y.shape[1]
    require(nout <= 64, "Output width budget")
    seq = x.ndim == 3
    d = x.shape[-1]
    a = None
    if algorithm in ("gcn", "gat"):
        require(seq and d <= 64 and x.shape[1] <= 64, "Graph samples [sample,node,feature]")
        a = np.asarray(adjacency, dtype=np.float32)
        require(
            a.shape == (x.shape[1], x.shape[1]) and np.all((a == 0) | (a == 1)) and np.array_equal(a, a.T),
            "Symmetric binary adjacency",
        )
        a = torch.tensor(np.maximum(a, np.eye(len(a), dtype=np.float32)))

    class Predictor(nn.Module):
        def __init__(self) -> "None":
            super().__init__()
            if algorithm == "cnn":
                require(x.ndim == 4 and x.shape[1] <= 4, "Images [sample,channel,height,width]")
                self.net = nn.Sequential(
                    nn.Conv2d(x.shape[1], 16, 3, padding=1),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool2d((3, 3)),
                    nn.Flatten(),
                    nn.Linear(144, nout),
                )
            elif algorithm in ("rnn", "lstm", "gru"):
                require(seq, "Sequence [sample,time,feature] required")
                self.net = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[algorithm](d, 32, batch_first=True)
                self.out = nn.Linear(32, nout)
            elif algorithm == "transformer":
                require(seq and x.shape[1] <= 128, "Sequence required")
                self.input = nn.Linear(d, 32)
                self.pos = nn.Parameter(torch.randn(1, x.shape[1], 32) * 0.02)
                self.net = nn.TransformerEncoder(nn.TransformerEncoderLayer(32, 4, 64, batch_first=True, dropout=0), 1)
                self.out = nn.Linear(32, nout)
            elif algorithm in ("gcn", "gat"):
                self.input = nn.Linear(d, 32)
                self.out = nn.Linear(32, nout)
                if algorithm == "gat":
                    self.attn1 = nn.Linear(32, 1, bias=False)
                    self.attn2 = nn.Linear(32, 1, bias=False)
            elif algorithm == "neural_operator":
                require(seq and x.shape[1] >= 4, "1D regularly sampled field [sample,grid,channel]")
                self.input = nn.Linear(d, 16)
                self.weight = nn.Parameter(torch.randn(min(8, x.shape[1] // 2 + 1), 16, 16, dtype=torch.cfloat) * 0.02)
                self.local = nn.Linear(16, 16)
                self.out = nn.Linear(16 * x.shape[1], nout)
            else:
                raise ValueError("Unsupported deep architecture")

        def forward(self, v: "_sl_typing.Any") -> "_sl_typing.Any":
            if algorithm == "cnn":
                return self.net(v)
            if algorithm in ("rnn", "lstm", "gru"):
                return self.out(self.net(v)[0][:, -1])
            if algorithm == "transformer":
                return self.out(self.net(self.input(v) + self.pos).mean(1))
            if algorithm in ("gcn", "gat"):
                h = self.input(v)
                if algorithm == "gcn":
                    dd = a.sum(1).rsqrt()
                    weights = dd[:, None] * a * dd[None, :]
                else:
                    scores = torch.nn.functional.leaky_relu(self.attn1(h) + self.attn2(h).transpose(1, 2), 0.2)
                    weights = torch.softmax(scores.masked_fill(a == 0, -1e9), -1)
                return self.out(torch.relu(weights @ h).mean(1))
            h = self.input(v)
            f = torch.fft.rfft(h, dim=1)
            out = torch.zeros_like(f)
            k = len(self.weight)
            out[:, :k] = torch.einsum("bki,kio->bko", f[:, :k], self.weight)
            h = torch.relu(torch.fft.irfft(out, n=v.shape[1], dim=1) + self.local(h))
            return self.out(h.flatten(1))

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(x))
    nt = int(0.8 * len(x))
    tr, te = idx[:nt], idx[nt:]
    mean = x[tr].mean()
    std = max(float(x[tr].std()), 1e-8)
    ym = y[tr].mean(0)
    ys = np.maximum(y[tr].std(0), 1e-8)
    X = torch.tensor((x - mean) / std)
    Y = torch.tensor((y - ym) / ys)
    net = Predictor()
    opt = torch.optim.Adam(net.parameters(), lr=0.003)
    for _ in range(epochs):
        for ids in (
            rng.permutation(tr).reshape(-1, 1)
            if len(tr) < 32
            else np.array_split(rng.permutation(tr), int(np.ceil(len(tr) / 32)))
        ):
            opt.zero_grad()
            loss = (net(X[ids]) - Y[ids]).square().mean()
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        p = net(X[te]).numpy() * ys + ym
        pred = net(torch.tensor((q - mean) / std)).numpy() * ys + ym
    return plain(
        {
            "algorithm": algorithm,
            "holdout_indices": te,
            "holdout_actual": y[te],
            "holdout_prediction": p,
            "query_prediction": pred,
            "rmse": np.sqrt(np.mean((p - y[te]) ** 2)),
            "mean_baseline_rmse": np.sqrt(np.mean((ym - y[te]) ** 2)),
            "advisory_only": True,
            "model_updated": False,
        }
    )


def deep_generate(
    algorithm: "_sl_typing.Any",
    features: "_sl_typing.Any",
    count: "int" = 5,
    epochs: "int" = 30,
    seed: "int | float" = 42,
) -> "_sl_typing.Any":
    import torch
    from torch import nn
    from kernels.structures.normal_ai import matrix

    torch.manual_seed(seed)
    x = matrix(features, "features", 500)
    require(len(x) >= 20, "At least 20 samples")
    epochs = integer(epochs, "epochs", 1, 100)
    count = integer(count, "count", 1, 100)
    rng = np.random.default_rng(seed)
    ix = rng.permutation(len(x))
    tr, te = ix[: int(0.8 * len(x))], ix[int(0.8 * len(x)) :]
    mu = x[tr].mean(0)
    sd = np.maximum(x[tr].std(0), 1e-8)
    z = torch.tensor((x - mu) / sd, dtype=torch.float32)
    d = x.shape[1]
    k = min(8, max(1, d // 2))
    hist = []

    def mlp(a: "_sl_typing.Any", b: "_sl_typing.Any") -> "_sl_typing.Any":
        return nn.Sequential(nn.Linear(a, 32), nn.SiLU(), nn.Linear(32, b))

    if algorithm in ("autoencoder", "vae"):
        enc = mlp(d, k * (2 if algorithm == "vae" else 1))
        dec = mlp(k, d)
        opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=0.003)

        def run(v: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
            t = enc(v)
            if algorithm == "vae":
                m, lv = t.chunk(2, dim=1)
                lv = lv.clamp(-8, 8)
                latent = m + torch.exp(0.5 * lv) * torch.randn_like(m)
                kl = -0.5 * (1 + lv - m.square() - lv.exp()).mean()
            else:
                latent = t
                kl = 0
            return dec(latent), kl

        for _ in range(epochs):
            opt.zero_grad()
            out, kl = run(z[tr])
            loss = (out - z[tr]).square().mean() + 0.01 * kl
            loss.backward()
            opt.step()
            hist.append(float(loss.detach()))
        with torch.no_grad():
            t = enc(z[te])
            h = dec(t[:, :k])
            err = (h - z[te]).square().mean(1).numpy()
            gen = dec(torch.randn(count, k)) if algorithm == "vae" else dec(enc(z[tr[:count]]))
        metrics = {"holdout_reconstruction_error_standardized": err}
    elif algorithm == "gan":
        gen_net = mlp(k, d)
        critic = mlp(d, 1)
        og = torch.optim.Adam(gen_net.parameters(), lr=0.002)
        od = torch.optim.Adam(critic.parameters(), lr=0.002)
        bce = nn.BCEWithLogitsLoss()
        for _ in range(epochs):
            real = z[tr]
            fake = gen_net(torch.randn(len(tr), k))
            od.zero_grad()
            loss = bce(critic(real), torch.ones(len(tr), 1)) + bce(critic(fake.detach()), torch.zeros(len(tr), 1))
            loss.backward()
            od.step()
            og.zero_grad()
            g = bce(critic(fake), torch.ones(len(tr), 1))
            g.backward()
            og.step()
            hist.append(float(g.detach()))
        with torch.no_grad():
            gen = gen_net(torch.randn(count, k))
        metrics = {}
    elif algorithm == "diffusion":
        steps = 32
        beta = torch.linspace(0.0001, 0.08, steps)
        alpha = 1 - beta
        abar = torch.cumprod(alpha, 0)
        net = mlp(d + 1, d)
        opt = torch.optim.Adam(net.parameters(), lr=0.003)
        for _ in range(epochs):
            t = torch.randint(0, steps, (len(tr),))
            noise = torch.randn_like(z[tr])
            xt = abar[t, None].sqrt() * z[tr] + (1 - abar[t, None]).sqrt() * noise
            opt.zero_grad()
            loss = (net(torch.cat([xt, t[:, None] / steps], 1)) - noise).square().mean()
            loss.backward()
            opt.step()
            hist.append(float(loss.detach()))
        with torch.no_grad():
            gen = torch.randn(count, d)
            for t in reversed(range(steps)):
                eps = net(torch.cat([gen, torch.full((count, 1), t / steps)], 1))
                gen = (gen - beta[t] / (1 - abar[t]).sqrt() * eps) / alpha[t].sqrt()
                if t:
                    gen += ((1 - abar[t - 1]) / (1 - abar[t]) * beta[t]).sqrt() * torch.randn_like(gen)
        metrics = {}
    else:
        raise ValueError("Unsupported generator")
    generated = gen.detach().numpy() * sd + mu
    return plain(
        {
            "algorithm": algorithm,
            "training_loss": hist,
            "generated_features": generated,
            "holdout_count": len(te),
            **metrics,
            "requires_geometry_and_solver_validation": True,
            "advisory_only": True,
        }
    )


def pinn_beam(
    length: "float | int",
    E: "float | int",
    I: "float | int",
    tip_force: "float | int",
    epochs: "int" = 200,
    seed: "int | float" = 42,
) -> "_sl_typing.Any":
    """Dimensionless Euler-Bernoulli cantilever PINN; exact root constraints, tip
    moment/shear and fourth-derivative residual. Exact solution compared, not replaced."""
    import torch
    from torch import nn
    from kernels.structures.schema import num

    L = num(length, "length", 1e-6, 1000)
    E = num(E, "elastic modulus", 1, 1e15)
    I = num(I, "second moment", 1e-15, 100)
    P = num(tip_force, "tip force", -1e12, 1e12)
    require(P != 0, "Nonzero force")
    epochs = integer(epochs, "epochs", 10, 1000)
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 16), nn.Tanh(), nn.Linear(16, 1)).double()
    opt = torch.optim.Adam(net.parameters(), lr=0.005)

    def derivatives(x: "_sl_typing.Any") -> "_sl_typing.Any":
        u = x * x * net(x)
        ds = [u]
        for _ in range(4):
            ds.append(torch.autograd.grad(ds[-1].sum(), x, create_graph=True)[0])
        return ds

    for _ in range(epochs):
        x = torch.linspace(0, 1, 32, dtype=torch.float64).reshape(-1, 1).requires_grad_()
        d = derivatives(x)
        loss = d[4].square().mean() + 10 * d[2][-1].square().mean() + 10 * (d[3][-1] + 1).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    x = torch.linspace(0, 1, 101, dtype=torch.float64).reshape(-1, 1).requires_grad_()
    d = derivatives(x)
    q = x.detach().numpy().ravel()
    pred = d[0].detach().numpy().ravel()
    ref = q * q * (3 - q) / 6
    factor = P * L**3 / (E * I)
    err = np.max(abs(pred - ref)) / max(abs(ref))
    return plain(
        {
            "x_m": q * L,
            "exact_displacement_m": ref * factor,
            "pinn_displacement_m": pred * factor,
            "relative_max_error": err,
            "dimensionless_equilibrium_residual": float(d[4].detach().abs().max()),
            "advisory_only": True,
            "retained": "exact_euler_bernoulli",
        }
    )


def deep_rl(
    algorithm: "_sl_typing.Any",
    transition: "_sl_typing.Any",
    rewards: "_sl_typing.Any",
    start: "_sl_typing.Any",
    epochs: "int" = 40,
    horizon: "int" = 20,
    discount: "int | float" = 0.95,
    seed: "int | float" = 42,
) -> "_sl_typing.Any":
    """DQN with target network, or clipped-ratio PPO on customer-specified finite MDP."""
    import torch
    from torch import nn
    from kernels.structures.probabilistic_ai import reinforcement_q

    # Reuse finite-MDP input validation (short tabular run is not used by either algorithm).
    reinforcement_q(transition, rewards, start, episodes=10, horizon=1, discount=discount, seed=seed)
    t = np.asarray(transition, float)
    r = np.asarray(rewards, float)
    n, a, _ = t.shape
    epochs = integer(epochs, "epochs", 2, 200)
    horizon = integer(horizon, "horizon", 2, 100)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    eye = torch.eye(n)
    hist = []
    net = nn.Sequential(nn.Linear(n, 32), nn.Tanh(), nn.Linear(32, a))
    opt = torch.optim.Adam(net.parameters(), lr=0.003)
    if algorithm == "dqn":
        import copy

        target = copy.deepcopy(net)
        buffer = []
        for ep in range(epochs):
            s = start
            total = 0.0
            for _ in range(horizon):
                action = (
                    int(rng.integers(a))
                    if rng.random() < max(0.1, 0.6 * (1 - ep / epochs))
                    else int(net(eye[s]).argmax())
                )
                ns = int(rng.choice(n, p=t[s, action]))
                rr = r[s, action]
                buffer.append((s, action, rr, ns))
                buffer = buffer[-2000:]
                s = ns
                total += rr
            batch = np.array([buffer[i] for i in rng.choice(len(buffer), min(64, len(buffer)), replace=False)])
            si, ai, rr, ni = batch.T
            pred = net(eye[si.astype(int)]).gather(1, torch.tensor(ai.astype(int))[:, None]).ravel()
            with torch.no_grad():
                v = torch.tensor(rr, dtype=torch.float32) + discount * target(eye[ni.astype(int)]).max(1).values
            loss = (pred - v).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if ep % 5 == 0:
                target.load_state_dict(net.state_dict())
            hist.append(total)
        policy = net(eye).argmax(1).detach().numpy()
    elif algorithm == "ppo":
        critic = nn.Sequential(nn.Linear(n, 32), nn.Tanh(), nn.Linear(32, 1))
        vo = torch.optim.Adam(critic.parameters(), lr=0.003)
        for ep in range(epochs):
            s = start
            states = []
            actions = []
            rewards0 = []
            old = []
            for _ in range(horizon):
                dist = torch.distributions.Categorical(logits=net(eye[s]))
                act = dist.sample()
                j = int(act)
                states.append(s)
                actions.append(j)
                old.append(float(dist.log_prob(act).detach()))
                rewards0.append(r[s, j])
                s = int(rng.choice(n, p=t[s, j]))
            with torch.no_grad():
                g = float(critic(eye[s]))
                ret = []
            for v in reversed(rewards0):
                g = v + discount * g
                ret.append(g)
            xx = eye[states]
            yy = torch.tensor(ret[::-1], dtype=torch.float32)
            act = torch.tensor(actions)
            old = torch.tensor(old)
            adv = (yy - critic(xx).ravel()).detach()
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
            for _ in range(4):
                dist = torch.distributions.Categorical(logits=net(xx))
                ratio = (dist.log_prob(act) - old).exp()
                loss = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                vl = (critic(xx).ravel() - yy).square().mean()
                vo.zero_grad()
                vl.backward()
                vo.step()
            hist.append(sum(rewards0))
        policy = net(eye).argmax(1).detach().numpy()
    else:
        raise ValueError("Choose dqn or ppo")
    return plain(
        {
            "algorithm": algorithm,
            "policy": policy,
            "training_episode_rewards": hist,
            "advisory_only": True,
            "requires_independent_policy_evaluation": True,
        }
    )
