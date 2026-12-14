"""
Test PFE AmbuLink – ING-03 : Analyse prédictive et positionnement de la flotte
Auteur : Mohamed Thamer Benbaccar

1. Génère 3 mois de missions fictives (date, heure, zone) -> missions_fictives.csv
2. Compare 3 méthodes de prévision sur les 6 dernières semaines (backtest glissant)
3. Prévoit le nombre de missions de la semaine suivante par zone
4. Produit un graphique -> prevision_semaine.png
5. Propose un positionnement de la flotte -> positionnement_flotte.csv
"""
import os
# joblib (via sklearn) appelle « wmic », absent de Windows 11 : on fixe le nombre de cœurs pour éviter l'avertissement
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 2) // 2)))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import poisson
from sklearn.linear_model import PoissonRegressor

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

rng = np.random.default_rng(42)
DEBUT, FIN = "2026-09-14", "2026-12-13"          # 13 semaines complètes (lundi -> dimanche)
ZONES = {                                        # volume moyen par jour (fictif)
    "Centre-ville": 14, "Zone industrielle": 6, "Nord": 9, "Sud": 8, "Banlieue Ouest": 5,
}
JOUR = np.array([1.05, 1.00, 0.98, 1.00, 1.10, 1.20, 0.85])   # lun..dim
HEURE = np.array([3, 2, 2, 2, 2, 3, 4, 6, 7, 7, 6, 6, 6, 6, 5, 5, 6, 7, 7, 6, 5, 5, 4, 3], float)
HEURE /= HEURE.sum()

# ---------- 1. Données fictives ----------
lignes = []
for d in pd.date_range(DEBUT, FIN, freq="D"):
    t = (d - pd.Timestamp(DEBUT)).days
    for zone, base in ZONES.items():
        tendance = 1 + 0.002 * t if zone == "Nord" else 1.0          # quartier en croissance
        hiver = 1 + 0.15 * (d.month == 12)                           # pic saisonnier de décembre
        n = rng.poisson(base * JOUR[d.dayofweek] * tendance * hiver)
        for h in rng.choice(24, size=n, p=HEURE):
            m = rng.integers(0, 60)
            lignes.append((d.date(), f"{h:02d}:{m:02d}", zone))
missions = pd.DataFrame(lignes, columns=["date", "heure", "zone"]).sort_values(["date", "heure"])
missions.to_csv("missions_fictives.csv", index=False)

# Comptage journalier par zone (on garde les jours à 0)
missions["date"] = pd.to_datetime(missions["date"])
jours = pd.date_range(DEBUT, FIN, freq="D")
daily = (missions.groupby(["zone", "date"]).size()
         .reindex(pd.MultiIndex.from_product([list(ZONES), jours], names=["zone", "date"]), fill_value=0)
         .rename("n").reset_index())

# ---------- 2. Méthodes ----------
def naive_saisonniere(hist, jours_cible):
    """Même jour de la semaine précédente."""
    der = hist.set_index("date")["n"].iloc[-7:]
    return np.array([der[der.index.dayofweek == d.dayofweek].iloc[0] for d in jours_cible])

def moyenne_4sem(hist, jours_cible):
    """Moyenne des 4 dernières semaines, par jour de la semaine."""
    h = hist[hist["date"] > hist["date"].max() - pd.Timedelta(days=28)]
    moy = h.groupby(h["date"].dt.dayofweek)["n"].mean()
    return np.array([moy[d.dayofweek] for d in jours_cible])

def features(dates, t0):
    X = pd.get_dummies(pd.Series(dates).dt.dayofweek).reindex(columns=range(7), fill_value=0).astype(float)
    X["t"] = (pd.Series(dates) - t0).dt.days / 30.0                   # tendance linéaire (en mois)
    return X.values

def poisson_glm(hist, jours_cible):
    """Régression de Poisson : jour de la semaine + tendance. Adaptée à des comptages."""
    t0 = pd.Timestamp(DEBUT)
    mod = PoissonRegressor(alpha=1e-4, max_iter=1000).fit(features(hist["date"], t0), hist["n"])
    return mod.predict(features(pd.Series(jours_cible), t0))

METHODES = {"Naïve saisonnière": naive_saisonniere, "Moyenne 4 semaines": moyenne_4sem, "Poisson (jour + tendance)": poisson_glm}

# Backtest glissant : on prévoit chacune des 6 dernières semaines avec les seules données antérieures
erreurs = {m: [] for m in METHODES}
for k in range(6, 0, -1):
    fin_train = pd.Timestamp(FIN) - pd.Timedelta(days=7 * k)
    cible = pd.date_range(fin_train + pd.Timedelta(days=1), periods=7)
    for zone in ZONES:
        dz = daily[daily["zone"] == zone]
        hist, reel = dz[dz["date"] <= fin_train], dz[dz["date"].isin(cible)]["n"].sum()
        for m, f in METHODES.items():
            erreurs[m].append(abs(f(hist, cible).sum() - reel) / reel)
mape = {m: 100 * np.mean(e) for m, e in erreurs.items()}
meilleure = min(mape, key=mape.get)

# ---------- 3. Prévision de la semaine suivante ----------
semaine = pd.date_range(pd.Timestamp(FIN) + pd.Timedelta(days=1), periods=7)
prev = {}
for zone in ZONES:
    dz = daily[daily["zone"] == zone]
    p = METHODES[meilleure](dz, semaine)
    prev[zone] = p
res = pd.DataFrame({z: np.round(p).astype(int) for z, p in prev.items()}, index=semaine.strftime("%a %d/%m")).T
res["Total semaine"] = [int(round(prev[z].sum())) for z in res.index]
# Intervalle à 90 % sur le total hebdomadaire (loi de Poisson)
res["IC 90 %"] = [f"{poisson.ppf(0.05, prev[z].sum()):.0f}–{poisson.ppf(0.95, prev[z].sum()):.0f}" for z in res.index]
res.to_csv("prevision_semaine.csv", encoding="utf-8-sig")       # BOM : accents et « – » lisibles dans Excel

# ---------- 4. Graphique ----------
hebdo = daily.assign(sem=daily["date"].dt.to_period("W-SUN").dt.start_time).groupby(["zone", "sem"])["n"].sum().unstack(0)
fig, ax = plt.subplots(figsize=(10, 5.2))
couleurs = plt.cm.tab10.colors
for i, zone in enumerate(ZONES):
    ax.plot(hebdo.index, hebdo[zone], "-o", ms=3, color=couleurs[i], label=zone)
    tot = prev[zone].sum()
    lo, hi = poisson.ppf(0.05, tot), poisson.ppf(0.95, tot)
    ax.errorbar(semaine[0], tot, yerr=[[tot - lo], [hi - tot]], fmt="D", color=couleurs[i], capsize=4)
    ax.plot([hebdo.index[-1], semaine[0]], [hebdo[zone].iloc[-1], tot], "--", color=couleurs[i], alpha=.6)
ax.axvline(semaine[0] - pd.Timedelta(days=3), color="grey", lw=.8, ls=":")
ax.text(semaine[0] - pd.Timedelta(days=4), ax.get_ylim()[1] * .97, "Prévision S+1\n(IC 90 %)", ha="right", va="top", fontsize=9)
ax.set_title(f"Missions par semaine et par zone – prévision S+1 ({meilleure})")
ax.set_ylabel("Missions / semaine"); ax.grid(alpha=.3); ax.legend(fontsize=8, ncol=3, loc="upper left")
fig.tight_layout(); fig.savefig("prevision_semaine.png", dpi=160)

print(f"{len(missions)} missions générées")
print("MAPE backtest (6 semaines) :", {m: round(v, 1) for m, v in mape.items()})
print("Méthode retenue :", meilleure)
print(res)

# ---------- 5. Positionnement de la flotte (exemple : 10 ambulances) ----------
FLOTTE = 10
tot = pd.Series({z: prev[z].sum() for z in ZONES})
cible_flotte = tot / tot.sum() * FLOTTE
alloc = np.maximum(1, np.floor(cible_flotte)).astype(int)    # au moins 1 ambulance par zone
while alloc.sum() < FLOTTE:                                   # reste attribué aux plus gros écarts
    alloc[(cible_flotte - alloc).idxmax()] += 1
while alloc.sum() > FLOTTE:                                   # retrait sans descendre sous 1
    alloc[(alloc - cible_flotte)[alloc > 1].idxmax()] -= 1
alloc.rename("Ambulances").to_csv("positionnement_flotte.csv", encoding="utf-8-sig")
pd.Series(mape).round(1).rename("MAPE %").to_csv("backtest.csv", encoding="utf-8-sig")
print("Positionnement :", alloc.to_dict())
