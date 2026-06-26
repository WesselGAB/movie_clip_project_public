import argparse
import math
from pathlib import Path
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_movies_data.csv"


# Deze functie leest het opgeschoonde CSV-bestand in met pandas.
# Het resultaat is een DataFrame waarin elke rij een clip uit de dataset is.
def load_data(csv_path=DATA_PATH):
    return pd.read_csv(csv_path)


# Deze functie zet de genres van een film om naar een set met losse genrenamen.
# We gebruiken casefold zodat hoofdletters en kleine letters geen verschil maken.
def split_genres(genres):
    if pd.isna(genres):
        return set()

    return {genre.strip().casefold() for genre in genres.split(",")}


# Deze functie zoekt alle unieke genres die in de dataset voorkomen.
# Dit kan later handig zijn om de genre-opties automatisch naar HTML te sturen.
def get_available_genres(csv_path=DATA_PATH):
    df = load_data(csv_path)
    genres = set()

    for genre_text in df["genres"]:
        if pd.isna(genre_text):
            continue

        for genre in genre_text.split(","):
            genres.add(genre.strip())

    return sorted(genres)


# Deze functie maakt een YouTube embed-link met een start- en eindtijd.
# De tijden worden afgerond naar hele seconden, omdat YouTube embed-links daarmee werken.
def make_embed_url(row):
    start = math.floor(row["start"])
    original_end = math.ceil(row["end"])

    end = min(start + 15, original_end)

    return f"https://www.youtube.com/embed/{row['yt_id']}?start={start}&end={end}"


# Dit is de hoofdfunctie voor de clipselectie.
# Hij filtert de dataset op de gekozen genres en kiest daarna maximaal 5 films verspreid over de jaren.
def select_clips(
    selected_genres,
    number_of_clips=5,
    csv_path=DATA_PATH,
    randomize=False,
    random_state=None,
):
    selected_genres = [genre.strip() for genre in selected_genres if genre.strip()]

    if not selected_genres:
        return {
            "selected_genres": [],
            "matched_movie_count": 0,
            "matched_clip_count": 0,
            "clips": [],
            "message": "Select at least one genre.",
        }

    selected_genres_lower = {genre.casefold() for genre in selected_genres}

    df = load_data(csv_path)
    df["genre_set"] = df["genres"].apply(split_genres)

    matching_clips = df[
        df["genre_set"].apply(lambda movie_genres: selected_genres_lower.issubset(movie_genres))
    ].copy()

    if matching_clips.empty:
        return {
            "selected_genres": selected_genres,
            "matched_movie_count": 0,
            "matched_clip_count": 0,
            "clips": [],
            "message": "No matching movies found for this genre selection.",
        }

    matching_clips = matching_clips.sort_values(["year", "title", "start"])

    clip_counts_per_movie = matching_clips.groupby("imdb_id").size()

    # Keep one clip row per movie, so the final selection contains different movies.
    matching_movies = matching_clips.drop_duplicates(subset="imdb_id", keep="first").reset_index(drop=True)

    rng = np.random.default_rng(random_state) if randomize else None

    if randomize:
        selected_movies = pick_random_movies_from_eras(
            matching_movies,
            number_of_clips,
            rng=rng,
        )
        selected_clip_rows = pick_random_clip_for_each_movie(
            selected_movies,
            matching_clips,
            rng=rng,
        )
    else:
        selected_movies = pick_evenly_spaced_movies(matching_movies, number_of_clips)
        selected_clip_rows = selected_movies

    clips = format_clips(selected_clip_rows, clip_counts_per_movie, matching_clips)

    message = ""
    if len(matching_movies) < number_of_clips:
        message = f"Geen 5 films gevonden, maar {len(matching_movies)}."

    return {
        "selected_genres": selected_genres,
        "randomized": randomize,
        "matched_movie_count": len(matching_movies),
        "matched_clip_count": len(matching_clips),
        "clips": clips,
        "message": message,
    }


# Deze functie kiest films die zo gelijk mogelijk over de gevonden tijdlijn verspreid liggen.
# Bij genoeg films krijg je dus ongeveer: eerste film, laatste film, en drie films ertussen.
def pick_evenly_spaced_movies(matching_movies, number_of_clips):
    if len(matching_movies) <= number_of_clips:
        return matching_movies

    min_year = matching_movies["year"].min()
    max_year = matching_movies["year"].max()

    target_years = np.linspace(min_year, max_year, number_of_clips)
    remaining_movies = matching_movies.copy()
    selected_indices = []

    for target_year in target_years:
        remaining_movies["distance"] = abs(remaining_movies["year"] - target_year)

        closest_movie = (remaining_movies.sort_values(["distance", "rating"],
             ascending=[True, False]).iloc[0])

        selected_indices.append(closest_movie.name)

        remaining_movies = remaining_movies[
            remaining_movies["imdb_id"] != closest_movie["imdb_id"]]

    return matching_movies.loc[selected_indices]


# Deze functie verdeelt de gevonden jaren in tijdvakken ("era's").
# Uit ieder gevuld tijdvak wordt willekeurig één film gekozen.
def pick_random_movies_from_eras(
    matching_movies,
    number_of_clips,
    random_state=None,
    rng=None,
):
    if len(matching_movies) <= number_of_clips:
        return matching_movies.sort_values(["year", "title"])

    if rng is None:
        rng = np.random.default_rng(random_state)

    min_year = matching_movies["year"].min()
    max_year = matching_movies["year"].max()

    # De +1 zorgt ervoor dat films uit het laatste jaar ook in het laatste tijdvak vallen.
    era_edges = np.linspace(min_year, max_year + 1, number_of_clips + 1)
    selected_indices = []

    for era_number in range(number_of_clips):
        era_start = era_edges[era_number]
        era_end = era_edges[era_number + 1]

        era_movies = matching_movies[
            (matching_movies["year"] >= era_start)
            & (matching_movies["year"] < era_end)
        ]

        if not era_movies.empty:
            selected_indices.append(rng.choice(era_movies.index.to_numpy()))

    # Sommige genrecombinaties hebben lege tijdvakken.
    # Vul die plekken op met willekeurige films die nog niet gekozen zijn.
    missing_count = number_of_clips - len(selected_indices)

    if missing_count:
        remaining_movies = matching_movies[
            ~matching_movies.index.isin(selected_indices)
        ]
        extra_indices = rng.choice(
            remaining_movies.index.to_numpy(),
            size=missing_count,
            replace=False,
        )
        selected_indices.extend(extra_indices.tolist())

    return matching_movies.loc[selected_indices].sort_values(["year", "title"])


def pick_random_clip_for_each_movie(selected_movies, matching_clips, random_state=None, rng=None):
    if rng is None:
        rng = np.random.default_rng(random_state)

    selected_indices = []

    for _, movie in selected_movies.iterrows():
        movie_clips = matching_clips[matching_clips["imdb_id"] == movie["imdb_id"]]

        if movie_clips.empty:
            continue

        selected_indices.append(rng.choice(movie_clips.index.to_numpy()))

    return matching_clips.loc[selected_indices]


def get_audio_descriptions_for_time_window(matching_clips, imdb_id, start, end):
    relevant_descriptions = matching_clips[
        (matching_clips["imdb_id"] == imdb_id) &
        (matching_clips["start"] >= start) &
        (matching_clips["start"] < end)
    ]

    descriptions = []

    for _, row in relevant_descriptions.iterrows():
        if pd.notna(row["audio_description"]):
            descriptions.append(row["audio_description"])

    if descriptions:
        return " ".join(descriptions)

    return ""


def has_useful_audio_description(audio_description):
    if not audio_description:
        return False

    cleaned_description = " ".join(str(audio_description).split())

    return len(cleaned_description) >= 30 and len(cleaned_description.split()) >= 6


# Deze functie zet de geselecteerde pandas-rijen om naar gewone dictionaries.
# Dat formaat is makkelijker te printen, testen en later door Flask naar HTML te sturen.
def format_clips(selected_movies, clip_counts_per_movie, matching_clips):
    clips = []

    for _, row in selected_movies.iterrows():
        start = float(row["start"])
        original_end = float(row["end"])

        clip_end = min(start + 15, original_end)

        audio_description = get_audio_descriptions_for_time_window(
            matching_clips=matching_clips,
            imdb_id=row["imdb_id"],
            start=start,
            end=clip_end
        )

        if not has_useful_audio_description(audio_description):
            audio_description = ""

        clip = {
            "imdb_id": row["imdb_id"],
            "title": row["title"],
            "year": int(row["year"]),
            "genres": row["genres"],
            "director": row["director"],
            "countries": row["countries"],
            "rating": row["rating"],
            "movie_clip_count": int(clip_counts_per_movie[row["imdb_id"]]),
            "yt_id": row["yt_id"],
            "shot_id": int(row["shot_id"]),
            "start": start,
            "end": clip_end,
            "audio_description": audio_description,
            "youtube_url": row["youtube_url"],
            "youtube_embed_url": make_embed_url(row),
        }

        clips.append(clip)

    return clips


# Deze functie zorgt ervoor dat je het bestand direct vanuit de terminal kunt uitvoeren.
# De gekozen genres komen dan uit het commando dat je intypt.
def main():
    # ArgumentParser leest de commando-regel, bijvoorbeeld: python backend\clip_selector.py Comedy Romance.
    parser = argparse.ArgumentParser(description="Select movie clips by genre.")

    # Hier vertellen we dat de gebruiker een of meer genres mag meegeven.
    parser.add_argument("genres", nargs="+", help="One or more genres, like Comedy Romance")

    # parse_args haalt de ingevulde genres en opties uit het terminalcommando.
    args = parser.parse_args()

    # Hier gebruiken we de belangrijkste selectorfunctie met de genres uit de terminal.
    result = select_clips(args.genres)

    # We printen het resultaat in een makkelijk leesbare terminalvorm.
    print_result(result)


if __name__ == "__main__":
    main()
