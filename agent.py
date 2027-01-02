import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Literal, Optional
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# ---------------------------------------------------------------------------
# 1. Pydantic-Schema für Structured Output (exakt passend zu suggestions.json)
# ---------------------------------------------------------------------------

class CruxSection(BaseModel):
    name: str = Field(description="Name oder kurze Bezeichnung der Schlüsselstelle")
    sts: str = Field(description="Singletrail-Skala, z. B. S1, S2 oder S3")
    description: str = Field(description="Kurze Beschreibung, warum die Stelle knifflig ist und ob sie umfahrbar ist")

class TrailSuggestion(BaseModel):
    id: str = Field(description="Eindeutige ID, z. B. sug-kw13-1")
    name: str = Field(description="Name des Bikeparks, Flowtrails oder der MTB-Tour")
    region: str = Field(description="Region, z. B. Odenwald, Pfälzerwald, Hunsrück")
    start_point: str = Field(description="Konkreter Parkplatz oder Startpunkt")
    drive_minutes: int = Field(description="Ungefähre Fahrzeit in Minuten ab dem Basis-Standort")
    distance_km: float = Field(description="Streckenlänge in km (bei Bikeparks typische Tagesrunden-Schätzung)")
    elevation_m: int = Field(description="Höhenmeter bergauf (selbst zu treten)")
    ascent_type: str = Field(description="z. B. 'selbst treten', 'Schlepplift', 'Gondel', 'Shuttle'")
    difficulty: str = Field(description="Lesbare Einstufung, z. B. 'Mittel (S1–S2)'")
    sts_max: str = Field(description="Maximale Singletrail-Skala, z. B. S2")
    trail_styles: List[str] = Field(description="Passende Tags aus: Flowtrails, Enduro, Bikepark, Sprünge, Alpin, Technisch")
    crux_sections: List[CruxSection] = Field(description="1 bis 2 kniffligste Stellen der Tour/des Gebiets")
    highlight: str = Field(description="Was die Tour/das Gebiet besonders macht (1-2 prägnante Sätze)")
    weather_check: str = Field(description="Kurzer saisonaler/wetterbezogener Hinweis für die Zielwoche")
    soil_condition: str = Field(description="Bodenbeschaffenheit und Verhalten bei Nässe")
    bike_recommendation: Literal["Bio-MTB", "E-MTB"] = Field(description="Empfohlenes Bike")
    time_fit: Literal["Halbtag", "Ganztag", "Wochenend-Trip"] = Field(description="Passender Zeitaufwand")
    match_reason: str = Field(description="Kurze Begründung, warum dieser Vorschlag zum rider_profile und der KW passt")

class SuggestionsPayload(BaseModel):
    generated_at: str
    target_kw: int
    base_location: str
    suggestions: List[TrailSuggestion]

# ---------------------------------------------------------------------------
# 2. Hilfsfunktionen zum Laden & Ermitteln der Zielwoche
# ---------------------------------------------------------------------------

PLAN_PATH = Path("plan.json")
SUGGESTIONS_PATH = Path("suggestions.json")

def load_plan() -> dict:
    if not PLAN_PATH.exists():
        raise FileNotFoundError(f"{PLAN_PATH} nicht gefunden. Bitte zuerst aus der Web-App exportieren.")
    return json.loads(PLAN_PATH.read_text(encoding="utf-8"))

def get_target_week(plan: dict) -> dict:
    """
    Prüft zuerst die Umgebungsvariable TARGET_KW (z. B. aus GitHub Actions workflow_dispatch).
    Andernfalls wird die erste offene, nicht archivierte Woche genommen.
    """
    env_kw = os.getenv("TARGET_KW")
    weeks = plan.get("weeks", [])

    if env_kw:
        for w in weeks:
            if str(w.get("kw")) == str(env_kw).strip():
                return w

    for w in weeks:
        if not w.get("archived", False) and w.get("status") == "offen":
            return w

    # Fallback: letzte Woche oder Dummy
    return {
        "kw": int(env_kw) if env_kw else datetime.now().isocalendar().week,
        "date_range": "Aktuelle Planung",
        "location": plan.get("meta", {}).get("home_location", "Schriesheim"),
        "bike": "Auto",
        "time_fit": "Ganztag",
    }

# ---------------------------------------------------------------------------
# 3. Agent-Lauf mit Gemini API
# ---------------------------------------------------------------------------

def run_agent():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY fehlt in den Umgebungsvariablen / .env")

    plan = load_plan()
    meta = plan.get("meta", {})
    profile = plan.get("rider_profile", {})
    target_week = get_target_week(plan)

    model_name = meta.get("agent_model", "gemini-2.5-flash")
    base_location = target_week.get("location") or meta.get("home_location", "Schriesheim")
    target_kw = int(target_week.get("kw", 0))
    bike_pref = target_week.get("bike", "Auto")
    if bike_pref == "Auto":
        bike_pref = profile.get("default_bike", "Beides")
    time_fit = target_week.get("time_fit", "Ganztag")
    base_location = os.getenv("OVERRIDE_LOCATION") or target_week.get("location") or meta.get("home_location", "Schriesheim")
    
    prompt = f"""
Du bist ein erfahrener MTB-Tourenplaner. Schlage genau 4 konkrete, realistische und unterschiedliche MTB-Gebiete, Bikeparks oder Trail-Touren vor.

ZIELWOCHE:
- Kalenderwoche: KW {target_kw} ({target_week.get("date_range", "")})
- Basis-Standort: {base_location}
- Gewünschtes Bike: {bike_pref}
- Verfügbare Zeit: {time_fit}

RIDER-PROFILE:
- Max. Fahrzeit ab Standort: {profile.get("max_drive_minutes", 90)} Minuten
- Max. Höhenmeter (selbst zu treten): {profile.get("max_elevation_m", 1200)} hm
- Bevorzugte Trail-Stile: {", ".join(profile.get("trail_styles", ["Flowtrails", "Enduro"]))}
- Zusätzlicher Kontext: {profile.get("extra_notes", "")}

VORGABEN:
- Halte die maximale Fahrzeit von {profile.get("max_drive_minutes", 90)} Minuten nach Möglichkeit ein (bei "Wochenend-Trip" darf sie etwas länger sein).
- Gib bei jeder Tour realistische Werte für `distance_km`, `elevation_m`, `ascent_type` und 1-2 echte `crux_sections` (kniffligste Stellen) an.
- `id` muss eindeutig sein (z. B. `sug-kw{target_kw}-1` bis `sug-kw{target_kw}-4`).
- `generated_at` auf den aktuellen ISO-Zeitstempel setzen: {datetime.now(timezone.utc).astimezone().isoformat()}
- `target_kw` = {target_kw}, `base_location` = "{base_location}".
- Schreibe alles auf Deutsch.
"""

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=SuggestionsPayload,
            temperature=0.7,
        ),
    )

    # Validiertes JSON parsen und sauber speichern
    data = json.loads(response.text)
    SUGGESTIONS_PATH.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Erfolgreich {len(data.get('suggestions', []))} Vorschläge für KW {target_kw} in {SUGGESTIONS_PATH} gespeichert.")

if __name__ == "__main__":
    run_agent()
