"""Daily FAO-56 balance. Water fluxes and stocks are expressed in mm."""

from dataclasses import dataclass
import numpy as np
import pandas as pd

RAIN_FW1_MM = 3.0


@dataclass
class Params:
    theta_fc: object  # scalaire ou une valeur par couche, m3 m-3
    theta_wp: object
    thickness_m: object  # épaisseur de chaque couche
    ze_m: float  # couche évaporante
    rew_mm: float
    fc: float  # fraction du sol couverte par la canopée
    height_m: float
    fw: float  # fraction mouillée par le goutte-à-goutte
    p: float  # fraction d'épuisement sans stress (tableau 22)
    root_weights: object  # poids racinaire de chaque couche
    f_i: float = 1.0  # facteur d'irrigation effective : I_eff = f_i * I enregistrée
    drip_under_canopy: bool = True  # few = min(1-fc, (1 - 2/3 fc) fw) au lieu de min(1-fc, fw)

    def layers(self):
        thick = np.asarray(self.thickness_m, float)
        fc = 1000.0 * np.broadcast_to(np.asarray(self.theta_fc, float), thick.shape) * thick
        wp = 1000.0 * np.broadcast_to(np.asarray(self.theta_wp, float), thick.shape) * thick
        return thick, fc, wp

    @property
    def taw_mm(self) -> float:
        _, fc, wp = self.layers()
        return float(np.sum(fc - wp))

    @property
    def tew_mm(self) -> float:
        """Éq. 73, avec les teneurs en eau de la couche 1."""
        fc1 = float(np.atleast_1d(self.theta_fc)[0])
        wp1 = float(np.atleast_1d(self.theta_wp)[0])
        return 1000.0 * (fc1 - 0.5 * wp1) * self.ze_m


def make_params(cfg, fc, wp, fw):
    return Params(
        fc,
        wp,
        np.diff([0.0, 0.45, 0.90, 1.5]),
        0.10,
        8.0,
        cfg["cover"],
        cfg["height_m"],
        fw,
        0.50,
        [0.50, 0.35, 0.15],
    )


def make_bucket(cfg, fc, wp, fw, fraction):
    return Bucket(make_params(cfg, fc, wp, fw), wp + fraction * (np.asarray(fc) - wp))


def stage_of(dates):
    from .data import NAMES

    return np.asarray([NAMES[np.searchsorted([2, 3, 4, 5, 10, 12], m)] for m in dates.month])


def kc_max(u2, rhmin, height_m, kcb):
    """Éq. 72, u2 borné à [1, 6] m/s et HRmin à [20, 80] % (domaine de validité de l'équation)."""
    u2 = min(max(u2, 1.0), 6.0)
    rhmin = min(max(rhmin, 20.0), 80.0)
    return max(
        1.2 + (0.04 * (u2 - 2.0) - 0.004 * (rhmin - 45.0)) * (height_m / 3.0) ** 0.3, kcb + 0.05
    )


FORCING = ["et0_mm", "rain_mm", "irrigation_mm", "u2_m_s", "rhmin_pct"]


class Bucket:
    """Three layer stores and an independent daily forecast copy."""

    def __init__(self, prm: Params, theta0, de0: float = 0.0):
        thick, fc_a, wp_a = prm.layers()
        self.prm, self.nl = prm, len(thick)
        self.thick = thick.tolist()
        self.fc_mm, self.wp_mm = fc_a.tolist(), wp_a.tolist()
        self.cap = [self.fc_mm[k] - self.wp_mm[k] for k in range(self.nl)]
        self.taw, self.tew = sum(self.cap), prm.tew_mm
        self.wr = np.asarray(prm.root_weights, float).tolist()
        th0 = np.broadcast_to(np.asarray(theta0, float), thick.shape)
        self.s = [min(1000.0 * th0[k] * thick[k], self.fc_mm[k]) for k in range(self.nl)]
        self.de, self.fw = float(de0), prm.fw
        self.k_few = 1.0 - 2.0 / 3.0 * prm.fc if prm.drip_under_canopy else 1.0

    def copy(self) -> "Bucket":
        b = Bucket.__new__(Bucket)
        b.__dict__.update(self.__dict__)
        b.s = list(self.s)
        return b

    @property
    def dr_mm(self) -> float:
        """Épuisement de la zone racinaire (mm sous la capacité au champ)."""
        return sum(self.fc_mm) - sum(self.s)

    def step(self, et0, rain, irr_rec, u2, rhmin, kb, instant=False) -> dict:
        prm, s, nl = self.prm, self.s, self.nl
        fc_mm, wp_mm, cap, wr, taw, tew, rew = (
            self.fc_mm,
            self.wp_mm,
            self.cap,
            self.wr,
            self.taw,
            self.tew,
            prm.rew_mm,
        )
        de, fw = self.de, self.fw
        irr = prm.f_i * irr_rec
        s_start = sum(s)

        # fraction mouillée (tableau 20) et fraction exposée et mouillée (Éq. 75)
        if irr > 0.0:
            fw = prm.fw
        elif rain >= RAIN_FW1_MM:
            fw = 1.0
        few = min(max(min(1.0 - prm.fc, self.k_few * fw), 0.01), 1.0)

        # coefficients, d'après l'état de la veille
        kcm = kc_max(u2, rhmin, prm.height_m, kb)
        surface = max(0.0, de - rain - irr / fw) if instant else de
        kr = min(max((tew - surface) / (tew - rew), 0.0), 1.0)  # Éq. 74
        ke = min(kr * (kcm - kb), few * kcm)  # Éq. 71
        dr = sum(fc_mm) - s_start
        p_adj = min(max(prm.p + 0.04 * (5.0 - (kb + ke) * et0), 0.1), 0.8)
        raw = p_adj * taw
        ks = min(max((taw - dr) / (taw - raw), 0.0), 1.0)  # Éq. 84
        e_dem, t_dem = ke * et0, ks * kb * et0

        # évaporation : couche 1, pas en dessous de la moitié du point de flétrissement (comme TEW)
        e = min(e_dem, max(s[0] - 0.5 * wp_mm[0], 0.0))
        s[0] -= e

        # transpiration : poids racinaires x eau disponible ; le reste est repris là où il en reste
        avail = [max(s[k] - wp_mm[k], 0.0) for k in range(nl)]
        wgt = [wr[k] * avail[k] / cap[k] for k in range(nl)]
        tot = sum(wgt)
        up = [0.0] * nl
        if tot > 0.0 and t_dem > 0.0:
            up = [min(t_dem * wgt[k] / tot, avail[k]) for k in range(nl)]
            rest = t_dem - sum(up)
            left = [avail[k] - up[k] for k in range(nl)]
            if rest > 1e-12 and sum(left) > 0.0:
                take = min(rest, sum(left))
                up = [up[k] + take * left[k] / sum(left) for k in range(nl)]
        for k in range(nl):
            s[k] -= up[k]
        t = sum(up)

        # infiltration en cascade ; l'excédent sous la dernière couche est la percolation
        w = rain + irr
        for k in range(nl):
            s[k] += w
            w = max(s[k] - fc_mm[k], 0.0)
            s[k] -= w
        dp = w

        # couche évaporante (Éqs. 77-79)
        dpe = max(rain + irr / fw - de, 0.0)
        de = min(max(de - rain - irr / fw + e / few + dpe, 0.0), tew)
        self.de, self.fw = de, fw

        s_end = sum(s)
        row = {
            "kcb": kb,
            "ke": ke,
            "kr": kr,
            "ks": ks,
            "e_mm": e,
            "t_mm": t,
            "eta_mm": e + t,
            "dp_mm": dp,
            "irr_eff_mm": irr,
            "dr_mm": sum(fc_mm) - s_end,
            "de_mm": de,
            "raw_mm": raw,
            "storage_mm": s_end,
            "dstorage_mm": s_end - s_start,
            "et_limited": (e < e_dem - 1e-9) or (t < t_dem - 1e-9),
        }
        for k in range(nl):
            row[f"theta_L{k + 1}"] = s[k] / (1000.0 * self.thick[k])
        return row


def simulate(forcing: pd.DataFrame, kcb, prm: Params, theta0, de0: float = 0.0) -> pd.DataFrame:
    """Bilan journalier. `forcing` : colonnes FORCING, sans valeur manquante. `kcb` : une valeur
    par jour. `theta0` : teneur en eau initiale par couche (bornée à la capacité au champ).
    `de0` : épuisement initial de la couche évaporante (mm)."""
    f = forcing[FORCING].to_numpy(float)
    kcb = np.asarray(kcb, float)
    if not (np.isfinite(f).all() and np.isfinite(kcb).all()):
        raise ValueError("Forçage incomplet : le bilan ne tourne pas sur des valeurs manquantes.")
    b = Bucket(prm, theta0, de0)
    rows = [b.step(*f[i], kcb[i]) for i in range(len(f))]
    return pd.DataFrame(rows, index=forcing.index)


def closure_residual(res: pd.DataFrame, rain) -> np.ndarray:
    """Résidu journalier dS - (P + I_eff - E - T - DP), en mm ; nul à la précision machine."""
    return (
        res.dstorage_mm
        - (np.asarray(rain, float) + res.irr_eff_mm - res.e_mm - res.t_mm - res.dp_mm)
    ).to_numpy()
