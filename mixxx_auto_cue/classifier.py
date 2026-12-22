"""Read-only Mixxx library classifier for EDM vs Hip-Hop auto-cue selection."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sqlite3
from typing import Any

MIN_DURATION_SEC = 90.0
MAX_DURATION_SEC = 540.0

_EXCLUDE_TITLE_ARTIST_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"#shorts\b", re.I), "short clip"),
    (re.compile(r"\bfingerstyle\b", re.I), "fingerstyle guitar"),
    (re.compile(r"\btabs?\b", re.I), "guitar tabs"),
    (re.compile(r"\bguitar\s+(?:cover|riff|lesson|tutorial|tab)\b", re.I), "guitar cover/tutorial"),
    (re.compile(r"\bplay\s+\d+\s+string\s+guitar\b", re.I), "guitar clip"),
    (re.compile(r"\bpiano\s+(?:tutorial|version|cover)\b", re.I), "piano tutorial/cover"),
    (re.compile(r"\bsynthesia\b", re.I), "piano tutorial"),
    (re.compile(r"\bsheet\s+music\b", re.I), "sheet music"),
    (re.compile(r"\btutorial\b", re.I), "tutorial"),
    (re.compile(r"\ben\s+vivo\b", re.I), "live session (en vivo)"),
    (re.compile(r"\bacoustic\b", re.I), "acoustic version"),
    (re.compile(r"\bcover\b", re.I), "cover version"),
    (re.compile(r"\bfull\s+album\b", re.I), "full album"),
    (re.compile(r"\bfull\s+set\b", re.I), "full DJ set"),
    (re.compile(r"\bcouch\s+set\b", re.I), "full DJ set"),
    (re.compile(r"\blive\s+at\b", re.I), "live set"),
    (re.compile(r"\btype\s+beat\b", re.I), "instrumental type beat"),
    (re.compile(r"\bfree\s+flp\b|\bflp\s+remake\b", re.I), "FL Studio remake"),
    (re.compile(r"\bhumming\s+for\b", re.I), "loop/meme clip"),
    (re.compile(r"\babba\b", re.I), "non-EDM/Hip-Hop artist (ABBA)"),
    (re.compile(r"\bthe\s+beatles\b|\bbeatles\b", re.I), "non-EDM/Hip-Hop artist (Beatles)"),
]

_EDM_GENRE_OR_KEYWORD_PATTERNS: list[tuple[re.Pattern[str], float, str]] = [
    (re.compile(r"\b(dubstep|riddim|brostep|bass\s*music|neurofunk|halftime)\b", re.I), 3.0, "edm genre kw"),
    (re.compile(r"\b(dnb|d&b|drum\s*(?:and|&|n)\s*bass|jungle|breakbeat)\b", re.I), 3.0, "dnb kw"),
    (re.compile(r"\b(house|tech\s*house|deep\s*house|bass\s*house|afro\s*house|melodic\s*house|disco\s*house)\b", re.I), 3.0, "house kw"),
    (re.compile(r"\b(techno|trance|psytrance|hardstyle|garage|ukg|uk\s*garage|future\s*bass|electro|electronic|edm|synthwave|idm)\b", re.I), 2.8, "edm genre kw"),
    (re.compile(r"\b(vip\s+remix|dnb\s+remix|extended\s+mix|extended\s+remix|club\s+mix|techno\s+edit|house\s+edit|disco\s+edit)\b", re.I), 3.2, "club remix kw"),
    (re.compile(r"\b(remix|flip|vip|bootleg|rework|mashup)\b", re.I), 2.2, "remix/flip kw"),
    (re.compile(r"\bbassline\b", re.I), 1.8, "bassline kw"),
]

_HIPHOP_GENRE_OR_KEYWORD_PATTERNS: list[tuple[re.Pattern[str], float, str]] = [
    (re.compile(r"\b(hip[\s-]?hop|rap|trap|drill|grime|boom\s*bap|phonk|reggaeton|dembow|freestyle|cypher)\b", re.I), 3.0, "hip-hop genre kw"),
]

_EDM_ARTISTS: tuple[str, ...] = (
    "lsdream",
    "inzo",
    "levity",
    "bunt.",
    "bicep",
    "tape b",
    "ahee",
    "of the trees",
    "bassnectar",
    "alison wonderland",
    "excision",
    "subtronics",
    "skrillex",
    "zeds dead",
    "odesza",
    "griz",
    "rezz",
    "fred again",
    "flume",
    "chris lake",
    "fisher",
    "disclosure",
    "dom dolla",
    "john summit",
    "mau p",
    "four tet",
    "jamie xx",
    "aphex twin",
    "burial",
    "justice",
    "avicii",
    "porter robinson",
    "madeon",
    "illenium",
    "seven lions",
    "slander",
    "wooli",
    "svdden death",
    "liquid stranger",
    "mersiv",
    "clozee",
    "daily bread",
    "ganja white night",
    "eazybaked",
    "distinct motive",
    "saturna",
    "chmura",
    "ashez",
    "effin",
    "ydg",
    "jauz",
    "marshmello",
    "tiesto",
    "deadmau5",
    "kaskade",
    "elderbrook",
    "le youth",
    "lane 8",
    "bob moses",
    "zhu",
    "big gigantic",
    "big wild",
    "droeloe",
    "mura masa",
    "kaytranada",
    "disco lines",
    "swimming paul",
    "angrybaby",
    "hairitage",
    "deathpact",
    "dimond saints",
    "golden features",
    "flight facilities",
    "basement jaxx",
    "ayybo",
    "avaion",
    "belters only",
    "chrystal",
    "notion",
    "knock2",
    "isoxo",
    "rl grime",
    "slumberjack",
    "rufus du sol",
    "tazu",
    "illoh",
    "the sponges",
    "slowymane",
    "votabias",
    "biicla",
    "lucian",
    "moon boots",
    "jarami",
    "hippie sabotage",
    "20syl",
    "spanish moss",
    "mashbit",
    "the chainsmokers",
    "funkin matt",
    "switch disco",
    "black coast",
)

_HIPHOP_ARTISTS: tuple[str, ...] = (
    "a$ap",
    "asaprocky",
    "asap rocky",
    "baby keem",
    "kendrick lamar",
    "kendrick",
    "2pac",
    "tupac",
    "notorious b.i.g",
    "biggie",
    "bad bunny",
    "travis scott",
    "drake",
    "future",
    "playboi carti",
    "metro boomin",
    "kanye west",
    "kanye",
    "aminé",
    "amine",
    "don toliver",
    "key glock",
    "young dolph",
    "juice wrld",
    "kodak black",
    "lil uzi vert",
    "lil baby",
    "lil wayne",
    "gunna",
    "xxxtentacion",
    "ski mask",
    "post malone",
    "mac miller",
    "bigxthaplug",
    "saint jhn",
    "jack harlow",
    "doechii",
    "cypress hill",
    "21 savage",
    "j. cole",
    "tyler, the creator",
    "frank ocean",
    "earl sweatshirt",
    "vince staples",
    "danny brown",
    "run the jewels",
    "pusha t",
    "nas",
    "jay-z",
    "eminem",
    "snoop dogg",
    "ice cube",
    "wu-tang",
    "mf doom",
    "outkast",
    "kid cudi",
    "denzel curry",
    "freddie gibbs",
    "westside gunn",
    "pop smoke",
    "chief keef",
    "young thug",
    "offset",
    "quavo",
    "takeoff",
    "migos",
    "50 cent",
    "missy elliott",
    "nicki minaj",
    "cardi b",
    "megan thee stallion",
    "brent faiyaz",
    "schoolboy q",
    "isaiah rashad",
    "joey bada$$",
    "bass santana",
    "they.",
)


def _compile_artist_pattern(name: str) -> re.Pattern[str]:
    escaped = re.escape(name)
    prefix = r"(?<![a-z0-9])" if name[0].isalnum() else ""
    suffix = r"(?![a-z0-9])" if name[-1].isalnum() else ""
    return re.compile(f"{prefix}{escaped}{suffix}", re.I)


_EDM_ARTIST_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (name, _compile_artist_pattern(name)) for name in _EDM_ARTISTS
]
_HIPHOP_ARTIST_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (name, _compile_artist_pattern(name)) for name in _HIPHOP_ARTISTS
]


def _classify_row(row: sqlite3.Row) -> dict[str, Any]:
    track_id = int(row["id"])
    artist = row["artist"]
    title = row["title"] or ""
    album = row["album"]
    genre = row["genre"] or ""
    duration = float(row["duration"] or 0.0)
    bpm = float(row["bpm"] or 0.0)
    samplerate = int(row["samplerate"] or 0)
    path = row["path"] or ""
    mixxx_deleted = int(row["mixxx_deleted"] or 0)

    def entry(category: str, score: float, reason: str) -> dict[str, Any]:
        return {
            "track_id": track_id,
            "artist": artist,
            "title": title,
            "album": album,
            "genre": genre or None,
            "duration": duration,
            "bpm": bpm,
            "samplerate": samplerate,
            "path": path,
            "category": category,
            "score": round(score, 3),
            "reason": reason,
        }

    if mixxx_deleted != 0:
        return entry("Excluded", 0.0, "mixxx_deleted")
    if not path or not os.path.exists(path):
        return entry("Excluded", 0.0, "missing file")
    if duration < MIN_DURATION_SEC:
        return entry("Excluded", 0.0, f"too short ({duration:.1f}s < {MIN_DURATION_SEC:.0f}s)")
    if duration > MAX_DURATION_SEC:
        return entry("Excluded", 0.0, f"too long / album or mix ({duration:.1f}s > {MAX_DURATION_SEC:.0f}s)")

    combined = f"{artist or ''} {title} {album or ''} {genre}"
    artist_str = artist or ""

    for pattern, reason in _EXCLUDE_TITLE_ARTIST_PATTERNS:
        if pattern.search(combined):
            return entry("Excluded", 0.0, reason)

    edm_score = 0.0
    edm_reasons: list[str] = []
    hiphop_score = 0.0
    hiphop_reasons: list[str] = []

    for pattern, weight, reason in _EDM_GENRE_OR_KEYWORD_PATTERNS:
        if pattern.search(combined):
            edm_score += weight
            edm_reasons.append(reason)

    for pattern, weight, reason in _HIPHOP_GENRE_OR_KEYWORD_PATTERNS:
        if pattern.search(combined):
            hiphop_score += weight
            hiphop_reasons.append(reason)

    for kw, pat in _EDM_ARTIST_PATTERNS:
        if pat.search(artist_str):
            edm_score += 2.5
            edm_reasons.append(f"artist:{kw}")
            break
        if pat.search(combined):
            edm_score += 2.0
            edm_reasons.append(f"mention:{kw}")
            break

    for kw, pat in _HIPHOP_ARTIST_PATTERNS:
        if pat.search(artist_str):
            hiphop_score += 2.5
            hiphop_reasons.append(f"artist:{kw}")
            break
        if pat.search(combined):
            hiphop_score += 2.0
            hiphop_reasons.append(f"mention:{kw}")
            break

    if edm_score == 0.0 and hiphop_score == 0.0:
        return entry("Excluded", 0.0, "no EDM/Hip-Hop match")

    # Club/DnB/VIP/flip remixes of Hip-Hop/Indie tracks should route to EDM.
    has_edm_edit = any(r in ("club remix kw", "dnb kw", "remix/flip kw") for r in edm_reasons)
    if has_edm_edit and edm_score >= hiphop_score - 0.5:
        return entry("EDM", edm_score, ", ".join(edm_reasons))

    if edm_score >= hiphop_score:
        return entry("EDM", edm_score, ", ".join(edm_reasons))
    return entry("Hip-Hop", hiphop_score, ", ".join(hiphop_reasons))


def classify_library(
    db_path: str | Path,
    out_manifest: str | Path | None = None,
) -> dict[str, Any]:
    """Classify Mixxx library tracks into EDM, Hip-Hop, or Excluded (read-only)."""
    resolved = Path(db_path).expanduser().resolve()
    conn = sqlite3.connect(f"file:{resolved}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT
                l.id,
                l.artist,
                l.title,
                l.album,
                l.genre,
                l.duration,
                l.bpm,
                l.samplerate,
                l.mixxx_deleted,
                tl.location AS path
            FROM library l
            JOIN track_locations tl ON l.location = tl.id
            ORDER BY l.id
            """
        ).fetchall()
    finally:
        conn.close()

    tracks = [_classify_row(r) for r in rows]
    edm_count = sum(1 for t in tracks if t["category"] == "EDM")
    hiphop_count = sum(1 for t in tracks if t["category"] == "Hip-Hop")
    excluded_count = sum(1 for t in tracks if t["category"] == "Excluded")

    manifest: dict[str, Any] = {
        "db_path": str(resolved),
        "summary": {
            "total": len(tracks),
            "selected": edm_count + hiphop_count,
            "edm": edm_count,
            "hip_hop": hiphop_count,
            "excluded": excluded_count,
        },
        "tracks": tracks,
    }

    if out_manifest is not None:
        out_path = Path(out_manifest).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    return manifest
