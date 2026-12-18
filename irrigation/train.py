"""PPO training, exact development grid, deterministic scoring and final checkpoints."""

from itertools import product
import math, csv, json
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.distributions import Beta
from .episodes import ReferenceEpisode as Episode
from .soil import make_bucket, stage_of
from .mpc import CAP, choose, cumulative_reference
from .data import CENTRES


def network(n, outputs):
    return nn.Sequential(
        nn.Linear(n, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, outputs)
    )


class Policy(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.actor, self.critic = network(n, 2), network(n, 1)

    def distribution(self, x):
        ab = torch.nn.functional.softplus(self.actor(x)) + 1.0
        return Beta(ab[..., 0], ab[..., 1])


def episode_writer(stream, keys):
    writer = csv.DictWriter(stream, fieldnames=keys)
    writer.writeheader()
    return writer


@torch.inference_mode()
def score(model, inputs, hybrid, quick=False):
    rows = []
    for r in inputs.panel.iloc[: 1 if quick else 500].itertuples():
        env = Episode(inputs, inputs.panel_case(r), hybrid)
        done = False
        while not done:
            u = model.distribution(torch.from_numpy(env.state())).mean.item()
            _, done, _ = env.step_unit(u)
        rows.append(dict(year=r.weather_year, cut=r.cut_pct, draw=r.draw, **env.result()))
    return pd.DataFrame(rows)


def train(inputs, arm, lr, entropy, seed, folder, *, quick=False, curve=True):
    folder.mkdir(parents=True, exist_ok=False)
    steps, updates, epochs = (448, 1, 2) if quick else (2048, 100, 10)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    hybrid = arm == "hybrid"

    def new():
        case = inputs.random_case(rng)
        return Episode(inputs, case, hybrid), case[:2]

    env, case_id = new()
    x = env.state()
    model = Policy(len(x))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = []

    def record(update):
        a = score(model, inputs, hybrid, quick)
        a.to_csv(folder / f"development_{update:03d}.csv", index=False)
        r = math.fsum(a.return_mm) / len(a)
        history.append(
            dict(
                arm=arm,
                lr=lr,
                entropy=entropy,
                seed=seed,
                transitions=update * steps,
                mean_return_mm=r,
                cases=len(a),
            )
        )
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)

    if curve:
        record(0)
    with (folder / "training_episodes.csv").open("w", newline="") as stream:
        writer = None
        for update in range(updates):
            states, actions, probs, values, rewards, ends = [], [], [], [], [], []
            for j in range(steps):
                tx = torch.from_numpy(x)
                with torch.no_grad():
                    dist = model.distribution(tx)
                    a = dist.sample()
                    probs.append(dist.log_prob(a).item())
                    values.append(model.critic(tx).item())
                states.append(x)
                actions.append(a.item())
                reward, end, _ = env.step_unit(a.item())
                rewards.append(reward)
                ends.append(end)
                if end:
                    row = dict(
                        transition=update * steps + j + 1,
                        year=case_id[0],
                        cut=case_id[1],
                        **env.result(),
                    )
                    if writer is None:
                        writer = episode_writer(stream, row)
                    writer.writerow(row)
                    stream.flush()
                    env, case_id = new()
                x = env.state()
            with torch.no_grad():
                future = model.critic(torch.from_numpy(x)).item()
            adv = np.empty(steps, np.float32)
            tail = 0.0
            for j in reversed(range(steps)):
                mask = 1.0 - ends[j]
                delta = rewards[j] + mask * future - values[j]
                tail = delta + 0.95 * mask * tail
                adv[j] = tail
                future = values[j]
            returns = torch.from_numpy(adv + np.array(values, dtype=np.float32))
            adv = torch.from_numpy(adv)
            xs = torch.from_numpy(np.stack(states))
            a, old = torch.tensor(actions), torch.tensor(probs)
            for epoch in range(epochs):
                for batch in torch.randperm(steps).split(64):
                    dist = model.distribution(xs[batch])
                    ratio = (dist.log_prob(a[batch]) - old[batch]).exp()
                    aa = adv[batch]
                    aa = (aa - aa.mean()) / (aa.std() + 1e-8)
                    v = model.critic(xs[batch]).squeeze(-1)
                    loss = (
                        -torch.minimum(ratio * aa, ratio.clamp(0.8, 1.2) * aa).mean()
                        + 0.5 * (v - returns[batch]).square().mean()
                        - entropy * dist.entropy().mean()
                    )
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    opt.step()
            if (curve and (update + 1) % 10 == 0) or update + 1 == updates:
                record(update + 1)
    torch.save(model.state_dict(), folder / "final.pt")
    return history[-1]


def load_policy(path):
    model = Policy(31)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def episode(case, weather, farm, cfg, tracking):
    dates = weather.index
    n = len(dates)
    stages = stage_of(dates)
    centres = CENTRES
    internal_kb = np.array([centres[s] for s in stages])
    truth = make_bucket(
        cfg,
        case[["theta_fc_30", "theta_fc_60", "theta_fc_120"]].to_numpy(float),
        case.theta_wp,
        case.fw,
        case.initial_available_fraction,
    )
    internal = make_bucket(cfg, [0.315] * 3, 0.185, 0.375, 0.85)
    farm_dose = farm.irrigation_mm
    weights = dates.month.map(farm_dose.groupby(farm.index.month).mean()).to_numpy(float)
    quota = sum(weights) * (1 - case.cut_pct / 100)
    warm = farm_dose.iloc[:7].to_numpy()
    closed = np.zeros(n, bool)
    ref = cumulative_reference(weights[7:], closed[7:], quota, sum(warm))
    station_theta = farm[["theta_30", "theta_60", "theta_120"]]
    residuals = station_theta - station_theta.rolling(3).mean()
    residuals -= residuals.mean()
    valid = [i for i in range(len(farm) - 6) if residuals.iloc[i : i + 7].notna().all().all()]
    rng = np.random.default_rng(711)
    noise = np.concatenate(
        [residuals.iloc[i : i + 7].to_numpy() for i in rng.choice(valid, (n + 6) // 7)]
    )
    forcing = weather[["et0_mm", "u2_m_s", "rhmin_pct", "precipitation_sum"]].to_numpy()
    start = sum(truth.s)
    doses, observations = [], []
    total_t = 0.0
    for i in range(n):
        if i < 7:
            dose = warm[i]
        else:
            filtered = np.mean(observations[-3:], axis=0)
            internal.s = np.clip(
                1000 * np.asarray(internal.thick) * filtered, internal.wp_mm, internal.fc_mm
            ).tolist()
            stop = min(i + 3, n)
            dose = choose(
                internal,
                forcing[i - 1, :3],
                internal_kb[i:stop],
                quota - sum(doses),
                sum(doses),
                ref[stop - 8],
                closed[i:],
                forcing[i - 3 : i, 3],
                4.7,
                tracking,
            )
            assert dose <= CAP + 1e-9 and (
                dose >= 1.0 - 1e-9 or (dose == 0.0 and max(forcing[i - 3 : i, 3]) >= 4.7)
            )
        et0, wind, rh, rain = forcing[i]
        internal.step(et0, rain, dose, wind, rh, internal_kb[i])
        row = truth.step(et0, rain, dose, wind, rh, case["kcb_" + stages[i]])
        total_t += row["t_mm"]
        observations.append(np.array([row["theta_L" + str(j)] for j in (1, 2, 3)]) + noise[i])
        doses.append(dose)
    assert abs(sum(doses) - quota) < 1e-7
    return dict(
        year=int(case.weather_year),
        cut=int(case.cut_pct),
        draw=int(case.draw),
        decisions=n - 7,
        quota_mm=quota,
        applied_mm=sum(doses),
        min_positive_mm=min(d for d in doses[7:] if d > 0),
        max_mm=max(doses[7:]),
        last_30_days_mm=sum(doses[-30:]),
        return_mm=total_t - max(0.0, start - sum(truth.s)),
    )


def select(inputs, weather, farm, folder):
    folder.mkdir(exist_ok=False, parents=True)
    data = []
    for strength in [0.25, 1.0, 4.0]:
        for _, r in inputs.panel.iterrows():
            z = episode(r, weather.loc[str(int(r.weather_year))], farm, inputs.cfg, strength)
            data.append(dict(tracking=strength, **z))
    scores = pd.DataFrame(data)
    scores.to_csv(folder / "tracking.csv", index=False)
    means = scores.groupby("tracking").return_mm.mean()
    winner = min(means[means >= max(means) - 1e-7].index)
    if winner != 0.25:
        raise ValueError(
            "Development selection differs from the fixed study setting. Inspect inputs."
        )
    selected = {}
    candidates = []
    for arm in ("ppo", "hybrid"):
        options = []
        for lr, ent in product((0.0001, 0.0003), (0.0, 0.01)):
            results = []
            for seed in (11, 12, 13):
                print("Tuning", arm, lr, ent, seed, flush=True)
                row = train(
                    inputs, arm, lr, ent, seed, folder / f"{arm}_{lr}_{ent}_{seed}", curve=False
                )
                results.append(row["mean_return_mm"])
                candidates.append(row)
                pd.DataFrame(candidates).to_csv(folder / "tuning.csv", index=False)
            options.append((math.fsum(results) / 3, lr, ent))
        _, lr, ent = min(options, key=lambda x: (-x[0], x[1], x[2]))
        selected[arm] = (lr, ent)
    (folder / "selection.json").write_text(json.dumps(selected, indent=2))
    return selected
