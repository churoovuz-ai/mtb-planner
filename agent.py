import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()

PLAN_PATH = Path("data/plan.json")
SUGGESTIONS_PATH = Path("data/suggestions.json")


# --- 1. Erweitertes Data Model für Structured Output ---
class TrailSuggestion(BaseModel):
    name: str = Field(description="Name des MTB-Gebiets, Bikeparks oder Trailcenters")
    region: str = Field(description="Region / Bundesland / Land")
    distanz_km: int = Field(description="Ungefähre Fahrtstrecke in km ab aktuellem Standort")
    schwierigkeit: str = Field(description="z.B. S1–S2, Flow bis leicht technisch")
    highlight: str = Field(description="Konkreter Trail-Tipp oder Besonderheit des Gebiets")
    saison_status: str = Field(description="Hinweis zur Öffnungszeit/Machbarkeit im jeweiligen Monat")
    wetter_check: str = Field(description="Worauf man bei Regen/Wetter hier achten sollte")
    estimated_like_pct: int = Field(
        ge=0,
        le=100,
        description="Geschätzte Wahrscheinlichkeit in %, wie gut das Gebiet dem Fahrer gefällt (0-100)",
    )
    like_reason: str = Field(
        description="Kurze Begründung (1 Satz), warum dieser Match-Score basierend auf bisherigen Bewertungen vergeben wurde"
    )


class WeeklyPlanOutput(BaseModel):
    generated_at: str
    based_on_location: str
    suggestions: List[TrailSuggestion]


# --- 2. Hilfsfunktionen ---
def load_plan() -> dict:
    if not PLAN_PATH.exists():
        raise FileNotFoundError(f"{PLAN_PATH} wurde nicht gefunden.")
    with PLAN_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_rating_context(weeks: list) -> str:
    rated = [w for w in weeks if w.get("selected_area") and w.get("rating") is not None]
    if not rated:
        return "Noch keine bisherigen Bewertungen vorhanden. Orientiere dich nur am Fahrerprofil."

    lines = []
    for w in rated:
        note = f" – Notiz: {w['rating_note']}" if w.get("rating_note") else ""
        lines.append(f"- {w['selected_area']}: {w['rating']}/5 Sterne{note}")
    return "\n".join(lines)


# --- 3. Hauptlogik ---
def run_agent() -> None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY fehlt!")

    plan = load_plan()
    location = plan.get("current_location", "Rhein-Neckar")
    max_hours = plan.get("max_drive_hours", 3)
    profile = plan.get("rider_profile", "Flowtrails und mittlere Trails")
    weeks = plan.get("weeks", [])

    open_weeks = [w for w in weeks if w.get("status") == "offen"]
    if not open_weeks:
        print("Keine offenen Wochen in plan.json gefunden.")
        return

    next_weeks_str = ", ".join(f"{w['kw']} ({w['label']})" for w in open_weeks[:3])
    rating_history = build_rating_context(weeks)

    prompt = f"""
    Du bist ein erfahrener Mountainbike-Guide und Empfehlungs-Agent.
    Aktuelle Region: {location}.
    Maximale Anfahrtszeit: ca. {max_hours} Stunden mit dem Auto.
    Allgemeines Fahrerprofil: {profile}.
    Nächste offene Planungswochen: {next_weeks_str}.

    Bisherige Bewertungen des Fahrers (1 = schlecht, 5 = top):
    {rating_history}

    Aufgabe:
    1. Schlage 3 bis 4 konkrete, unterschiedliche MTB-Gebiete in der Umgebung vor,
       die saisonal passend sind.
    2. Bevorzuge Gebiete, die den hoch bewerteten Gebieten (4-5 Sterne) ähnlich sind,
       und vermeide Charakteristiken aus niedrig bewerteten Gebieten (1-2 Sterne).
    3. Berechne für jeden Vorschlag einen realistischen 'estimated_like_pct' (0–100 %).
       Ohne viele Bewertungen halte die Werte eher konservativ (z. B. 60–85 %).
    4. Sortiere die Vorschläge absteigend nach 'estimated_like_pct'.
    """

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=WeeklyPlanOutput,
            temperature=0.4,
        ),
    )

    result = json.loads(response.text)
    result["generated_at"] = datetime.now(timezone.utc).isoformat()
    result["based_on_location"] = location

    # Sicherheitshalber auch im Code nochmal absteigend sortieren
    result["suggestions"].sort(key=lambda x: x["estimated_like_pct"], reverse=True)

    SUGGESTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SUGGESTIONS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Erfolgreich gespeichert in {SUGGESTIONS_PATH}.")


if __name__ == "__main__":
    run_agent()
