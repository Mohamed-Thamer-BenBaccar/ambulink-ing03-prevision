# Test PFE AmbuLink – ING-03 : Analyse prédictive et positionnement de la flotte

Mohamed Thamer Benbaccar – Master 2 Data Science et IA, ESGITECH. Données 100 % fictives.

## Lancer
```
pip install pandas numpy scikit-learn scipy matplotlib
python ing03_prevision.py
```

## Fichiers produits
- `missions_fictives.csv` : 3 mois de missions (date, heure, zone)
- `backtest.csv` : erreur (MAPE) des 3 méthodes sur 6 semaines
- `prevision_semaine.csv` : prévision par zone et par jour, avec intervalle à 90 %
- `prevision_semaine.png` : graphique
- `positionnement_flotte.csv` : répartition de 10 ambulances

Le raisonnement complet est dans `Test_PFE_ING-03_Mohamed_Thamer_Benbaccar.pdf`.
