# Dataset laden
# Homepage laten zien
# Lijst van genres naar de frontend sturen
# genres ontvangen van frontend
# 5 geselecteerde clips + beschrijving terugsturen naar frontend
from flask import Flask, render_template, request
from backend.clip_selector import get_available_genres, select_clips

app = Flask(__name__)
available_genres = get_available_genres()


@app.route("/", methods=["GET", "POST"])
def index():
    selected_genres = []
    randomize = False
    result = None

    if request.method == "POST":
        selected_genres = request.form.getlist("genres")
        randomize = request.form.get("randomize") == "on"

        if len(selected_genres) > 3:
            result = {
                "clips": [],
                "message": "Choose up to 3 genres so the app can keep the clip selection relevant.",
                "message_title": "Too many genres selected",
                "message_type": "warning",
            }
        else:
            result = select_clips(selected_genres, randomize=randomize)

    return render_template(
        "index.html",
        available_genres=available_genres,
        selected_genres=selected_genres,
        randomize=randomize,
        result=result,
    )


if __name__ == "__main__":
    app.run(debug=True)
