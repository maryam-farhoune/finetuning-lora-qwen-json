"""Prédiction et évaluation du classifieur de tâches (sortie JSON)."""
import json

import torch

CLES = ["categorie", "priorite", "bloquant"]
METRIQUES = ["json_strict", "json_valide", "categorie", "priorite", "bloquant", "exact", "cles_exactes"]


def lire_jsonl(chemin):
    with open(chemin, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def predire(model, tokenizer, messages_prompt, max_new_tokens=64):
    """Génère la réponse du modèle avec le chat template (décodage glouton)."""
    texte = tokenizer.apply_chat_template(messages_prompt, tokenize=False, add_generation_prompt=True)
    entree = tokenizer(texte, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        sortie = model.generate(
            **entree,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    nouveaux = sortie[0][entree["input_ids"].shape[1]:]
    return tokenizer.decode(nouveaux, skip_special_tokens=True).strip()


def parser(brut):
    """Retourne (dict ou None, strict) ; strict = JSON exploitable sans nettoyage."""
    try:
        p = json.loads(brut)
        return (p, True) if isinstance(p, dict) else (None, False)
    except Exception:
        pass
    nettoye = brut.replace("```json", "").replace("```", "").strip()
    try:
        p = json.loads(nettoye)
        return (p, False) if isinstance(p, dict) else (None, False)
    except Exception:
        return None, False


def evaluer(model, tokenizer, exemples, nom=""):
    """Calcule les métriques sur une liste d'exemples au format messages."""
    ok = {m: 0 for m in METRIQUES}
    details = []
    for ex in exemples:
        msgs = ex["messages"]
        attendu = json.loads(msgs[-1]["content"])
        brut = predire(model, tokenizer, msgs[:-1])
        pred, strict = parser(brut)

        ok["json_strict"] += strict
        if pred is not None:
            ok["json_valide"] += 1
            bons = {k: pred.get(k) == attendu[k] for k in CLES}
            for k in CLES:
                ok[k] += bons[k]
            ok["exact"] += all(bons.values())
            ok["cles_exactes"] += set(pred) == set(CLES)
        details.append({"tache": msgs[1]["content"], "obtenu": brut, "attendu": attendu})

    n = len(exemples)
    res = {m: ok[m] / n for m in METRIQUES}
    print(f"=== {nom} ({n} exemples) ===")
    for m in METRIQUES:
        print(f"  {m:<14}: {res[m]:.0%}")
    return res, details
