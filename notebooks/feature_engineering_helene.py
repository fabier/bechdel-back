"""Features de casting et d'écriture pour la prédiction du score Bechdel."""

import json
import pandas as pd

NUMERICAL_COLUMNS = [
    "female_count_top5",
    "unknown_count_top5",
    "female_writer_count",
    "unknown_writer_count",
    "writer_count",
]


def cast_features(cast):
    # Trier les rôles par ordre de crédit et conserver les cinq premiers
    top5 = sorted(cast, key=lambda actor: actor["order"])[:5]
    female_count = sum(actor["gender"] == 1 for actor in top5)
    unknown_count = 5 - sum(actor["gender"] in [1, 2, 3] for actor in top5)
    return female_count, unknown_count


def writer_features(crew):
    # Compter les personnes du département Writing sans doublons d'identifiant
    writers = [person for person in crew if person["department"] == "Writing"]
    female_ids = {person["id"] for person in writers if person["gender"] == 1}
    unknown_ids = {person["id"] for person in writers if person["gender"] == 0}
    writer_ids = {person["id"] for person in writers}
    return len(female_ids), len(unknown_ids), len(writer_ids)


def add_features(df):
    """Retourner une copie du DataFrame enrichie, sans filtrer les films.

    Colonnes attendues : cast, crew (listes encodées en JSON), description.
    Codes TMDB : 0 = inconnu, 1 = femme, 2 = homme, 3 = non binaire.
    Les JSON non valides déclenchent une erreur plutôt que d'être ignorés.
    """
    df = df.copy()
    cast = df["cast"].fillna("[]").apply(json.loads)
    crew = df["crew"].fillna("[]").apply(json.loads)

    df[NUMERICAL_COLUMNS[:2]] = pd.DataFrame(
        cast.apply(cast_features).tolist(), index=df.index,
        columns=NUMERICAL_COLUMNS[:2]
    )
    df[NUMERICAL_COLUMNS[2:]] = pd.DataFrame(
        crew.apply(writer_features).tolist(), index=df.index,
        columns=NUMERICAL_COLUMNS[2:]
    )

    # Préparer les synopsis pour un traitement NLP ultérieur
    df["description"] = df["description"].fillna("")
    return df
