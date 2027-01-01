import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

# Lokale .env laden (in GitHub Actions kommt der Key aus den Secrets)
load_dotenv()

PLAN_PATH = Path("data/plan.json")
SUGGESTIONS_PATH = Path("data/suggestions.json")


# --- 1. Data Model für Structured Output ---
class TrailSuggestion(BaseModel):
    name: str = Field(description="Name des MTB-Gebiets, Bikeparks oder Trailcenters")
    region: str = Field(description="Region / Bundesland / Land")
    distanz_km: int = Field(description="Ungefähre Fahrtstrecke in km ab aktuellem Standort")
    schwierigkeit: str = Field(description="z.B. S1–S2, Flow bis leicht technisch")
    highlight: str = Field(description="Konkreter Trail-Tipp oder Besonderheit des Gebiets")
    saison_status: str = Field(description="Hinweis zur Öffnungszeit/Machbarkeit im jeweiligen Monat")
    wetter_check: str = Field(description="Worauf man bei Regen/Wetter hier achten sollte (z.B. lehmiger Boden)")


class WeeklyPlanOutput(BaseModel):
    generated_at: str
    based_on_location: str
    suggestions: List[TrailSuggestion]


# --- 2. Hauptlogik ---
def load_plan() -> dict:
    if not PLAN_PATH.exists():
        raise FileNotFoundError(f"{PLAN_PATH} wurde nicht gefunden.")
    with PLAN_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def run_agent() -> None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY fehlt! Lege ihn lokal in .env oder als GitHub Secret an.")

    plan = load_plan()
    location = plan.get("current_location", "Heidelberg")
    max_hours = plan.get("max_drive_hours", 3)
    profile = plan.get("rider_profile", "Flowtrails und mittlere Trails")

    open_weeks = [w for w in plan.get("weeks", []) if w.get("status") == "offen"]
    if not open_weeks:
        print("Keine offenen Wochen in plan.json gefunden. Nichts zu tun.")
        return

    next_weeks_str = ", ".join(f"{w['kw']} ({w['label']})" for w in open_weeks[:3])

    prompt = f"""
    Du bist ein erfahrener Mountainbike-Guide.
    Der Fahrer befindet sich aktuell in: {location}.
    Maximale Anfahrtszeit: ca. {max_hours} Stunden mit dem Auto.
    Fahrstil/Präferenz: {profile}.
    Die nächsten offenen Planungswochen sind: {next_weeks_str}.

    Schlage 3 bis 4 konkrete, unterschiedliche MTB-Gebiete oder Bikeparks in der Umgebung vor,
    die für diese Jahreszeit und das Fahrerprofil sinnvoll sind.
    Beachte reale Saisonöffnungszeiten (z. B. Liftbetrieb erst ab Frühjahr/Sommer).
    """

    client = genai.Client(api_key=api_key)

    print(f"Starte Agent für Standort '{location}' (Offene Wochen: {next_weeks_str})...")

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=WeeklyPlanOutput,
            temperature=0.4,
        ),
    )

    # Validierung & Timestamp ergänzen
    result = json.loads(response.text)
    result["generated_at"] = datetime.now(timezone.utc).isoformat()
    result["based_on_location"] = location

    SUGGESTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SUGGESTIONS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Erfolgreich gespeichert in {SUGGESTIONS_PATH} ({len(result['suggestions'])} Vorschläge).")


if __name__ == "__main__":
    run_agent()
