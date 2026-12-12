"""Classer une tâche avec le modèle fusionné.

Usage :
    python inference.py "Le paiement échoue avec une erreur 500 depuis ce matin"
"""
import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.evaluation import parser, predire

SYSTEME = (
    "Tu es un assistant de gestion de tâches. Classe la tâche de l'utilisateur et réponds "
    "uniquement avec un objet JSON valide, sans texte autour. Champs : categorie (developpement, "
    "bug, reunion, redaction, analyse_donnees, administratif, support_client, autre), priorite "
    "(haute, moyenne, basse), bloquant (true ou false)."
)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("taches", nargs="+", help="description(s) de tâche à classer")
    ap.add_argument("--modele", default="./modele_fusionne", help="dossier du modèle fusionné")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.modele)
    model = AutoModelForCausalLM.from_pretrained(args.modele, dtype=dtype).to(device).eval()

    for t in args.taches:
        brut = predire(model, tokenizer, [{"role": "system", "content": SYSTEME},
                                          {"role": "user", "content": t}])
        pred, _ = parser(brut)
        print(json.dumps({"tache": t, "prediction": pred if pred is not None else brut},
                         ensure_ascii=False))


if __name__ == "__main__":
    main()
