# Fine-tuning LoRA de Qwen2.5-1.5B-Instruct — classification de tâches en JSON

Adapter `Qwen/Qwen2.5-1.5B-Instruct` par fine-tuning supervisé (SFT) avec LoRA pour classer une tâche décrite en texte libre et répondre **uniquement** par un objet JSON :

```json
{"categorie": "bug", "priorite": "haute", "bloquant": true}
```

| Champ | Valeurs |
|---|---|
| `categorie` | developpement, bug, reunion, redaction, analyse_donnees, administratif, support_client, autre |
| `priorite` | haute, moyenne, basse |
| `bloquant` | true / false |

## Démarche

1. **Ligne de base** : évaluation du modèle de base sur `data/val.jsonl`.
2. **SFT + LoRA** (r=16, α=32, `all-linear`) sur `data/train.jsonl`, au format prompt/completion (perte calculée sur la réponse uniquement).
3. Sauvegarde de l'adaptateur, rechargement sur le modèle de base, évaluation avec les mêmes critères.
4. **Fusion** de l'adaptateur (`merge_and_unload`) et vérification du modèle fusionné.

## Métriques

`json_strict`, `json_valide`, exactitude par champ (`categorie`, `priorite`, `bloquant`), `exact` (3 champs justes), `cles_exactes` (pas de champ en trop).

## Lancer

```bash
pip install -r requirements.txt
jupyter notebook fine_tune_test.ipynb
```

Après l'entraînement et la fusion, classer une tâche en ligne de commande :

```bash
python inference.py "Le paiement échoue avec une erreur 500 depuis ce matin"
```

GPU recommandé (Colab T4 : passer à `Qwen/Qwen2.5-0.5B-Instruct` si la mémoire manque).

## Structure

```
├── fine_tune_test.ipynb   # notebook complet
├── inference.py           # inférence avec le modèle fusionné
├── src/
│   └── evaluation.py      # prédiction, parsing JSON, métriques
├── data/
│   ├── train.jsonl        # 24 exemples
│   └── val.jsonl          # 7 exemples
├── requirements.txt
└── LICENSE
```

> Les poids (adaptateur, modèle fusionné, checkpoints) ne sont pas versionnés.

## Licence

MIT, voir [LICENSE](LICENSE).
