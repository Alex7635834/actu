#!/usr/bin/env python3
"""Digest quotidien : collecte RSS -> sélection IA -> lecture des articles -> rédaction IA
-> site statique dans _site/."""
from __future__ import annotations

import calendar
import html
import json
import os
import re
import sys
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from zoneinfo import ZoneInfo

import feedparser

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUT = ROOT / "_site"
TZ = ZoneInfo("America/Toronto")  # fuseau de la date et de l'heure affichées
MAX_AGE_H = 36          # on ignore les articles plus vieux
PER_FEED = 8            # articles max lus par flux
PER_CATEGORY = 40       # candidats max envoyés à l'IA par catégorie
SEEN_DAYS = 3           # un article déjà publié ces N derniers jours n'est pas repris
# Modèles Gemini essayés dans l'ordre (tous disponibles dans l'offre gratuite).
MODELS = (os.environ.get("ACTU_MODELS") or "gemini-4-hydrogen,gemini-3.8-flash,gemini-3.5-flash-lite").split(",")
API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
UA = "Mozilla/5.0 (compatible; actu-digest/1.0)"
AI_TIMEOUT = 180        # secondes d'attente max d'une réponse Gemini
AI_ROUNDS = 3           # tours complets de MODELS quand tous les modèles sont saturés (503)…
AI_ROUND_WAIT = 300     # …séparés par cette pause (secondes)
# Sans IA, on ne publie pas avant cette heure (Toronto) : le déclenchement suivant réessaie.
# Passé cette heure, on publie un digest dégradé (extraits RSS) plutôt que rien.
NO_AI_DEADLINE_H = 11

JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
        "septembre", "octobre", "novembre", "décembre"]


# ---------- collecte ----------

def clean(text: str, limit: int = 0) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", " ", text or ""))
    text = re.sub(r"\s+", " ", text).strip()
    if limit and len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0] + "…"
    return text


def norm_link(link: str) -> str:
    u = urllib.parse.urlsplit(link)
    query = [(k, v) for k, v in urllib.parse.parse_qsl(u.query) if not k.startswith("utm_")]
    return urllib.parse.urlunsplit((u.scheme, u.netloc.lower(), u.path.rstrip("/"),
                                    urllib.parse.urlencode(query), ""))


def fetch(feed: dict) -> list[dict]:
    """Lit un flux. Une source en panne renvoie [] sans faire échouer le reste."""
    try:
        req = urllib.request.Request(feed["url"], headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=20) as resp:
            parsed = feedparser.parse(resp.read())
    except Exception as exc:  # réseau, HTTP, flux invalide : on continue sans cette source
        print(f"  ! {feed['name']}: {exc}", file=sys.stderr)
        return []
    now, items = time.time(), []
    for entry in parsed.entries[:30]:
        link, title = entry.get("link"), clean(entry.get("title", ""))
        if not link or not link.startswith("http") or not title:
            continue
        stamp = entry.get("published_parsed") or entry.get("updated_parsed")
        if stamp and now - calendar.timegm(stamp) > MAX_AGE_H * 3600:
            continue
        desc = clean(entry.get("summary", ""), 400)
        if desc.startswith("Article URL:"):  # Hacker News : pas d'extrait, juste des liens
            desc = ""
        items.append({"title": title, "link": link, "source": feed["name"], "desc": desc})
        if len(items) >= PER_FEED:
            break
    if not items:
        print(f"  ! {feed['name']}: aucun article récent", file=sys.stderr)
    return items


def seen_links(today: str) -> set[str]:
    seen = set()
    previous = [p for p in sorted(DATA.glob("*.json")) if p.stem < today]
    for path in previous[-SEEN_DAYS:]:
        for cat in json.loads(path.read_text())["categories"]:
            seen.update(norm_link(i["link"]) for i in cat["items"])
    return seen


def collect(categories: list[dict], today: str) -> dict[str, list[dict]]:
    feeds = [f for c in categories for f in c["feeds"]]
    with ThreadPoolExecutor(max_workers=12) as pool:
        results = dict(zip((f["url"] for f in feeds), pool.map(fetch, feeds)))
    seen, seen_titles, next_id = seen_links(today), set(), 1
    out = {}
    for cat in categories:
        per_feed = [results[f["url"]] for f in cat["feeds"]]
        cands = []
        for rank in range(PER_FEED):  # round-robin : on alterne les sources
            for items in per_feed:
                if rank >= len(items) or len(cands) >= PER_CATEGORY:
                    continue
                item = items[rank]
                key, tkey = norm_link(item["link"]), item["title"].lower()
                if key in seen or tkey in seen_titles:
                    continue
                seen.add(key)
                seen_titles.add(tkey)
                cands.append({**item, "id": next_id})
                next_id += 1
        out[cat["id"]] = cands
        print(f"  {cat['name']}: {len(cands)} candidats")
    return out


# ---------- appel à Gemini ----------

def call_gemini(key: str, model: str, system: str, prompt: str, schema: dict) -> dict:
    body = json.dumps({
        "system_instruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "responseSchema": schema},
    }).encode()
    req = urllib.request.Request(API_URL.format(model=model), data=body, headers={
        "x-goog-api-key": key, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=AI_TIMEOUT) as resp:
        data = json.loads(resp.read())
    parts = data["candidates"][0]["content"]["parts"]
    result = json.loads("".join(p.get("text", "") for p in parts if not p.get("thought")))
    if not isinstance(result, dict):
        raise ValueError("réponse JSON inattendue")
    usage = data.get("usageMetadata", {})
    print(f"  IA ({model}) : {usage.get('promptTokenCount')} tokens lus, "
          f"{usage.get('totalTokenCount')} au total")
    return result


def ask_gemini(key: str, system: str, prompt: str, schema: dict) -> dict | None:
    """Essaie chaque modèle de MODELS dans l'ordre, deux fois chacun. Si tous sont saturés,
    recommence après une pause (jusqu'à AI_ROUNDS tours). None si tout échoue."""
    for rnd in range(AI_ROUNDS):
        if rnd:
            print(f"  Tous les modèles ont échoué : nouvel essai dans {AI_ROUND_WAIT // 60} min",
                  file=sys.stderr)
            time.sleep(AI_ROUND_WAIT)
        for model in MODELS:
            for attempt in range(2):
                try:
                    return call_gemini(key, model, system, prompt, schema)
                except urllib.error.HTTPError as exc:
                    detail = exc.read().decode(errors="replace")[:300]
                    print(f"  ! IA ({model}) : HTTP {exc.code} {detail}", file=sys.stderr)
                    if exc.code in (401, 403):
                        return None  # clé invalide : aucun modèle ne marchera
                    if exc.code != 429 and exc.code < 500:
                        break        # requête refusée par ce modèle : on passe au suivant
                except (urllib.error.URLError, TimeoutError, ValueError, KeyError, IndexError) as exc:
                    print(f"  ! IA ({model}) : {type(exc).__name__} {exc}", file=sys.stderr)
                if attempt == 0:
                    time.sleep(30)
    return None


# ---------- étape 1 : sélection ----------

SOURCE_CAP = 2        # articles max d'une même source dans une catégorie
UNE_TOPICS = 3        # sujets « à la une »
UNE_SOURCES = 4       # articles max rattachés à un sujet à la une

SYSTEM_SELECT = f"""Tu es le rédacteur en chef d'une veille d'actualité quotidienne pour un
ingénieur francophone. On te fournit des articles candidats (identifiant, source, titre, extrait
du flux RSS) classés par catégorie, puis une liste « Art et culture ».

1. « picks » : pour chaque catégorie, les identifiants des articles à publier, du plus important
   au moins important. Donnes-en 3 de plus que le nombre demandé (ils servent de réserve).
   - Privilégie ce qui est important et instructif ; écarte promotions, bons plans, tests de
     produits mineurs et contenus sans information.
   - RÈGLE STRICTE : un seul article par sujet. Si plusieurs sources couvrent le même événement
     (par exemple une même panne, une même démission, une même annonce), n'en garde qu'UN, le
     plus complet, et choisis les autres articles sur des sujets différents.
   - Varie les sources : pas plus de {SOURCE_CAP} articles d'une même source par catégorie.
   - Un même événement ne doit apparaître que dans une seule catégorie, la plus pertinente,
     sauf si un autre article l'aborde sous un angle réellement différent.
   - L'intelligence artificielle a sa propre catégorie : dans les autres, ne retiens un sujet lié
     à l'IA que s'il est vraiment majeur, et varie les thèmes (matériel, logiciel, spatial,
     énergie, science, industrie, régulation…).
2. « une » : les {UNE_TOPICS} sujets majeurs du jour, toutes catégories confondues, choisis pour
   leur importance réelle et sur des thèmes différents (au plus un sujet centré sur l'IA). Un
   sujet couvert par plusieurs sources est un signal d'importance. Pour chaque sujet, donne dans
   « ids » les identifiants des articles candidats qui en parlent (1 à {UNE_SOURCES}, de sources
   différentes, toutes catégories confondues, qu'ils soient ou non dans « picks »).
3. « art » : l'identifiant d'UN article de la liste « Art et culture ». Choisis en priorité un
   film qui fait parler de lui en ce moment (sortie, succès en salles, événement) ; à défaut une
   série, un événement sportif marquant, un livre ou une actualité d'Hollywood. Écarte les
   contenus promotionnels, les directs et les programmes télé.
4. « pays » : un pays au cœur de l'actualité internationale du jour, hors France, États-Unis et
   Canada, et hors de la liste « pays déjà présentés ». Donne « nom » (son nom français, tel que
   le titre de sa page Wikipédia en français) et « id » (un article candidat qui en parle)."""

SCHEMA_SELECT = {
    "type": "object",
    "properties": {
        "picks": {"type": "array", "items": {"type": "integer"}},
        "une": {"type": "array", "items": {
            "type": "object",
            "properties": {"ids": {"type": "array", "items": {"type": "integer"}}},
            "required": ["ids"]}},
        "art": {"type": "integer"},
        "pays": {"type": "object",
                 "properties": {"nom": {"type": "string"}, "id": {"type": "integer"}},
                 "required": ["nom", "id"]},
    },
    "required": ["picks", "une", "art", "pays"],
}


def cap_sources(items: list[dict], limit: int) -> list[dict]:
    """Garde l'ordre, mais au plus SOURCE_CAP articles par source."""
    kept, count = [], {}
    for item in items:
        if count.get(item["source"], 0) < SOURCE_CAP and len(kept) < limit:
            kept.append(item)
            count[item["source"]] = count.get(item["source"], 0) + 1
    return kept


def fallback_picks(categories, cands):
    """Sans IA : premiers articles en alternant les sources."""
    return {c["id"]: cap_sources(cands[c["id"]], c["picks"]) for c in categories}


def recent(today: str, block: str, field: str, days: int = 21) -> list[str]:
    """Valeurs récentes d'un bloc (concepts, pays…) pour éviter les répétitions."""
    previous = [p for p in sorted(DATA.glob("*.json")) if p.stem < today][-days:]
    values = [(json.loads(p.read_text()).get(block) or {}).get(field) for p in previous]
    return [v for v in values if v]


def select(key, categories, cands, past_countries):
    """Renvoie un dict (picks, groups, art, pays) ou None si l'IA est indisponible."""
    parts = []
    for cat in categories:
        parts.append(f"## {cat['name']} : publier {cat['picks']} articles")
        parts += [f"[{i['id']}] {i['source']} | {i['title']} | {i['desc'] or '(pas d extrait)'}"
                  for i in cands[cat["id"]]]
    parts.append("## Art et culture (bloc à part) : choisir 1 article")
    parts += [f"[{i['id']}] {i['source']} | {i['title']} | {i['desc'] or '(pas d extrait)'}"
              for i in cands["art"]]
    parts.append("## Pays déjà présentés : " + (", ".join(past_countries) or "(aucun)"))
    answer = ask_gemini(key, SYSTEM_SELECT, "\n".join(parts), SCHEMA_SELECT)
    if not answer or not isinstance(answer.get("picks"), list):
        return None
    by_id = {i["id"]: (cid, i) for cid, items in cands.items() for i in items}
    ranked, used = {c["id"]: [] for c in categories}, set()
    for pid in answer["picks"]:
        if pid in by_id and pid not in used and by_id[pid][0] in ranked:
            used.add(pid)  # identifiant inventé, en double ou hors catégorie : ignoré
            ranked[by_id[pid][0]].append(by_id[pid][1])
    backup = fallback_picks(categories, cands)
    picks = {c["id"]: cap_sources(ranked[c["id"]], c["picks"]) or backup[c["id"]]
             for c in categories}
    groups = []
    for topic in answer.get("une") or []:
        ids = topic.get("ids") if isinstance(topic, dict) else None
        items, sources = [], set()
        for pid in ids if isinstance(ids, list) else []:
            if pid in by_id and by_id[pid][0] != "art" and by_id[pid][1]["source"] not in sources:
                items.append(by_id[pid][1])
                sources.add(by_id[pid][1]["source"])
        if items and len(groups) < UNE_TOPICS:
            groups.append(items[:UNE_SOURCES])
    art = by_id.get(answer.get("art"))
    country, raw = None, answer.get("pays")
    if isinstance(raw, dict) and raw.get("nom") and raw.get("id") in by_id:
        country = {"nom": clean(str(raw["nom"])), "item": by_id[raw["id"]][1]}
    return {"picks": picks, "groups": groups,
            "art": art[1] if art and art[0] == "art" else None, "pays": country}


# ---------- étape 2 : lecture des articles et des sources des blocs ----------

ARTICLE_CHARS = 4000  # longueur max du texte d'article envoyé à l'IA
BROWSER_UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/130.0 Safari/537.36")


class _Paragraphs(HTMLParser):
    """Récupère le texte des <p>, de préférence ceux situés dans <article>."""
    SKIP = {"script", "style", "nav", "footer", "aside", "form", "figure", "noscript", "svg",
            "button", "select"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.skip = self.in_article = 0
        self.buf = None
        self.everywhere, self.in_articles = [], []

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag == "article":
            self.in_article += 1
        elif tag == "p":
            self.buf = []

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self.skip = max(0, self.skip - 1)
        elif tag == "article":
            self.in_article = max(0, self.in_article - 1)
        elif tag == "p" and self.buf is not None:
            text = " ".join("".join(self.buf).split())
            self.buf = None
            if len(text) >= 50:
                self.everywhere.append(text)
                if self.in_article:
                    self.in_articles.append(text)

    def handle_data(self, data):
        if self.buf is not None and not self.skip:
            self.buf.append(data)


def fetch_text(item: dict) -> str:
    """Texte principal de l'article, ou "" s'il est inaccessible (paywall, blocage, erreur)."""
    try:
        req = urllib.request.Request(item["link"], headers={
            "User-Agent": BROWSER_UA, "Accept": "text/html", "Accept-Language": "fr,en;q=0.8"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            if "html" not in resp.headers.get_content_type():
                return ""
            raw = resp.read(2_000_000)
            charset = resp.headers.get_content_charset() or "utf-8"
        parser = _Paragraphs()
        parser.feed(raw.decode(charset, errors="replace"))
    except Exception:  # réseau, HTTP, encodage, HTML cassé : on se rabat sur l'extrait RSS
        return ""
    in_article = "\n".join(parser.in_articles)
    text = in_article if len(in_article) >= 600 else "\n".join(parser.everywhere)
    if len(text) < 400:
        return ""
    return text[:ARTICLE_CHARS]


def read_articles(items: list[dict]) -> None:
    with ThreadPoolExecutor(max_workers=10) as pool:
        for item, text in zip(items, pool.map(fetch_text, items)):
            item["text"] = text
    full = sum(1 for i in items if i["text"])
    print(f"  {full}/{len(items)} articles lus en entier (les autres : extrait RSS)")


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read())


def on_this_day(now: datetime) -> list[dict]:
    """Événements du jour d'après Wikipédia en français ([] si l'API ne répond pas)."""
    events = []
    for kind in ("selected", "events"):
        try:
            data = fetch_json("https://api.wikimedia.org/feed/v1/wikipedia/fr/onthisday/"
                              f"{kind}/{now:%m/%d}")
        except Exception as exc:
            print(f"  ! Wikipédia ({kind}) : {exc}", file=sys.stderr)
            continue
        for event in data.get(kind) or []:
            page = (event.get("pages") or [{}])[0]
            url = ((page.get("content_urls") or {}).get("desktop") or {}).get("page", "")
            if event.get("year") and event.get("text") and url.startswith("https://"):
                events.append({"annee": event["year"], "texte": clean(event["text"]),
                               "extrait": clean(page.get("extract", ""), 500), "link": url})
    return events[:18]


def country_page(name: str) -> dict | None:
    """Introduction de la page Wikipédia du pays, ou None si elle est introuvable."""
    try:
        data = fetch_json("https://fr.wikipedia.org/api/rest_v1/page/summary/"
                          + urllib.parse.quote(name.replace(" ", "_"), safe=""))
    except Exception as exc:
        print(f"  ! Wikipédia (pays « {name} ») : {exc}", file=sys.stderr)
        return None
    url = ((data.get("content_urls") or {}).get("desktop") or {}).get("page", "")
    if data.get("type") != "standard" or not data.get("extract") or not url.startswith("https://"):
        return None
    image = (data.get("thumbnail") or {}).get("source", "")
    return {"nom": clean(data.get("title", name)), "extrait": clean(data["extract"], 1500),
            "link": url, "image": image if image.startswith("https://") else ""}


# ---------- étape 3 : rédaction ----------

SYSTEM_WRITE = """Tu es le rédacteur d'une veille d'actualité quotidienne pour un ingénieur
francophone. On te fournit les articles retenus aujourd'hui, regroupés par catégorie :
identifiant, source, titre original, puis le texte de l'article (ou seulement l'extrait RSS quand
le texte est inaccessible). On te fournit aussi les sujets « à la une » et de quoi rédiger des
blocs annexes.

1. « articles » : pour CHAQUE article fourni dans les catégories, une entrée avec :
   - « titre » : le titre en français. S'il est en anglais, traduis-le fidèlement, sans
     l'embellir ni le dramatiser ; s'il est déjà en français, reprends-le tel quel. Garde les
     noms propres, noms de produits et sigles dans leur forme d'origine.
   - « resume » : 2 phrases en français, 45 mots maximum : les faits essentiels (qui, quoi,
     chiffres clés), puis ce que cela change. Ne répète pas le titre.
2. « une » : pour chaque sujet à la une, « sujet » (son numéro), « titre » (titre court en
   français) et « resume » (3 à 4 phrases, 80 mots maximum) : une synthèse de ce que rapportent
   les articles rattachés, en signalant ce qui reste incertain ou ce sur quoi ils divergent.
3. « bref » : pour chaque catégorie, « categorie » (son identifiant entre parenthèses) et
   « texte » : 2 à 3 phrases, 50 mots maximum, qui donnent l'essentiel de la catégorie à
   quelqu'un qui ne lira pas les articles. Relie les sujets entre eux plutôt que de les énumérer,
   et ne répète pas ce qui est déjà dit dans « à la une ».
4. « concept » : choisis UN terme ou mécanisme technique (informatique, IA, cybersécurité ou
   finance) qui apparaît dans les articles du jour et qu'un ingénieur gagne à comprendre. Évite
   les termes de la liste « déjà expliqués ». Donne « terme », « id » (l'article où il apparaît)
   et « explication » : 4 phrases en français, 90 mots maximum, soit ce que c'est, comment ça
   fonctionne, et pourquoi on en parle aujourd'hui.
5. « art » : à partir de l'article « Art et culture », donne « rubrique » (Cinéma, Série, Sport,
   Livre ou Culture), « titre » (court, en français) et « texte » (3 phrases, 70 mots maximum) :
   de quoi il s'agit et pourquoi on en parle.
6. « histoire » : choisis UN événement de la liste « Ce jour-là », le plus marquant ou le plus
   instructif. Donne « evenement » (son numéro), « titre » (court, sans l'année) et « texte »
   (3 phrases, 70 mots maximum) : ce qui s'est passé et pourquoi cela a compté.
7. « pays » : à partir de la fiche Wikipédia du pays et de l'article d'actualité associé, donne
   « capitale » (en français) et « texte » (3 à 4 phrases, 80 mots maximum) : où il se situe et
   quelques repères utiles (voisins, population, régime ou économie), puis pourquoi il est dans
   l'actualité aujourd'hui.

Règles de fiabilité :
- Tout s'appuie uniquement sur les textes fournis : n'ajoute aucun fait, chiffre, date, nom ou
  citation qui n'y figure pas. Si seul un extrait est disponible, reste bref.
- Seule exception : pour l'explication du concept, tu peux t'appuyer sur tes connaissances
  générales, mais n'affirme que ce dont tu es sûr ; en cas de doute sur un détail, omets-le.
- Écris directement, sans formule comme « selon cet extrait » ou « l'article indique » ; ne
  commente jamais le fait que le texte fourni est partiel.
- Si un bloc annexe n'a pas de matière fournie, renvoie des chaînes vides pour ce bloc."""


def _obj(**fields) -> dict:
    return {"type": "object", "properties": fields, "required": list(fields)}


_STR, _INT = {"type": "string"}, {"type": "integer"}
SCHEMA_WRITE = _obj(
    articles={"type": "array", "items": _obj(id=_INT, titre=_STR, resume=_STR)},
    une={"type": "array", "items": _obj(sujet=_INT, titre=_STR, resume=_STR)},
    bref={"type": "array", "items": _obj(categorie=_STR, texte=_STR)},
    concept=_obj(terme=_STR, explication=_STR, id=_INT),
    art=_obj(rubrique=_STR, titre=_STR, texte=_STR),
    histoire=_obj(evenement=_INT, titre=_STR, texte=_STR),
    pays=_obj(capitale=_STR, texte=_STR),
)


def article_block(item: dict) -> str:
    body = (f"Texte : {item['text']}" if item.get("text")
            else f"Extrait seulement : {item['desc'] or '(aucun)'}")
    return f"\n[{item['id']}] {item['source']} | {item['title']}\n{body}"


def text_of(raw, *fields) -> list[str] | None:
    """Champs texte nettoyés d'un objet renvoyé par l'IA, ou None s'il en manque un."""
    if not isinstance(raw, dict):
        return None
    values = [clean(str(raw.get(f) or "")) for f in fields]
    return values if all(values) else None


def write(key, categories, sel, events, country, already):
    """Renvoie un dict de textes rédigés, ou None si l'IA est indisponible."""
    picks, groups = sel["picks"], sel["groups"]
    parts = ["### SUJETS À LA UNE"]
    parts += [f"Sujet {n} : articles " + ", ".join(f"[{i['id']}]" for i in group)
              for n, group in enumerate(groups, 1)]
    parts.append("\n### CONCEPTS DÉJÀ EXPLIQUÉS\n" + (", ".join(already) or "(aucun)"))
    in_cats = set()
    for cat in categories:
        parts.append(f"\n### CATÉGORIE {cat['name']} ({cat['id']})")
        for item in picks[cat["id"]]:
            in_cats.add(item["id"])
            parts.append(article_block(item))
    extra = [i for group in groups for i in group if i["id"] not in in_cats]
    if extra:
        parts.append("\n### AUTRES ARTICLES DES SUJETS À LA UNE (sans entrée dans « articles »)")
        parts += [article_block(i) for i in {i["id"]: i for i in extra}.values()]
    parts.append("\n### ART ET CULTURE")
    parts.append(article_block(sel["art"]) if sel["art"] else "(rien)")
    parts.append("\n### CE JOUR-LÀ (source : Wikipédia)")
    parts += [f"Événement {n} : {e['annee']} — {e['texte']} | {e['extrait']}"
              for n, e in enumerate(events, 1)] or ["(rien)"]
    parts.append("\n### PAYS DU JOUR")
    if country:
        parts.append(f"{country['nom']} — fiche Wikipédia : {country['extrait']}\n"
                     f"Article d'actualité associé : [{country['item']['id']}] "
                     f"{country['item']['title']} | "
                     f"{country['item'].get('text') or country['item']['desc']}")
    else:
        parts.append("(rien)")
    answer = ask_gemini(key, SYSTEM_WRITE, "\n".join(parts), SCHEMA_WRITE)
    if not answer or not isinstance(answer.get("articles"), list):
        return None

    by_id = {i["id"]: i for items in picks.values() for i in items}
    out = {"articles": {}, "une": {}, "bref": {}, "concept": None, "art": None,
           "histoire": None, "pays": None}
    for entry in answer["articles"]:
        got = text_of(entry, "titre", "resume")
        if got and entry.get("id") in by_id:
            out["articles"][entry["id"]] = got
    for entry in answer.get("une") or []:
        got = text_of(entry, "titre", "resume")
        if got:
            out["une"][entry.get("sujet")] = got
    for entry in answer.get("bref") or []:
        got = text_of(entry, "categorie", "texte")
        if got:
            out["bref"][got[0]] = got[1]
    got = text_of(answer.get("concept"), "terme", "explication")
    if got:
        linked = by_id.get(answer["concept"].get("id"))
        out["concept"] = {"terme": got[0], "explication": got[1],
                          "link": linked["link"] if linked else "",
                          "source": linked["source"] if linked else ""}
    got = text_of(answer.get("art"), "rubrique", "titre", "texte")
    if got and sel["art"]:
        out["art"] = {"rubrique": got[0], "titre": got[1], "texte": got[2],
                      "link": sel["art"]["link"], "source": sel["art"]["source"]}
    got = text_of(answer.get("histoire"), "titre", "texte")
    number = (answer.get("histoire") or {}).get("evenement")
    if got and isinstance(number, int) and 1 <= number <= len(events):
        event = events[number - 1]
        out["histoire"] = {"annee": event["annee"], "titre": got[0], "texte": got[1],
                           "link": event["link"], "source": "Wikipédia"}
    got = text_of(answer.get("pays"), "capitale", "texte")
    if got and country:
        out["pays"] = {"nom": country["nom"], "capitale": got[0], "texte": got[1],
                       "image": country["image"], "wiki": country["link"],
                       "link": country["item"]["link"], "source": country["item"]["source"]}
    return out


# ---------- rendu ----------

FONTS = ROOT / "fonts"  # polices hébergées avec le site (licence SIL OFL)

CSS = """
@font-face{font-family:"Source Serif 4";src:url(fonts/source-serif-4.woff2) format("woff2");font-weight:200 900;font-style:normal;font-display:swap}
@font-face{font-family:"Source Serif 4";src:url(fonts/source-serif-4-italic.woff2) format("woff2");font-weight:200 900;font-style:italic;font-display:swap}
@font-face{font-family:"Archivo";src:url(fonts/archivo.woff2) format("woff2");font-weight:100 900;font-stretch:62% 125%;font-display:swap}
:root{
  --papier:#fff;--encre:#1a1c20;--gris:#5e6268;--filet:#d9dbde;--bleu:#1d4e89;--rouge:#b5121b;--encadre:#f2f4f7;
  --serif:"Source Serif 4",Georgia,"Times New Roman",serif;
  --sans:"Archivo","Arial Narrow",Arial,sans-serif;
}
@media(prefers-color-scheme:dark){:root{
  --papier:#16181c;--encre:#e6e4df;--gris:#9ba0a8;--filet:#2e3238;--bleu:#93b6e6;--rouge:#e0565e;--encadre:#1e2126;
}}
*{box-sizing:border-box}
@media(prefers-reduced-motion:no-preference){html{scroll-behavior:smooth}}
html{scroll-padding-top:64px;-webkit-text-size-adjust:100%}
body{margin:0;background:var(--papier);color:var(--encre);font:400 1.0625rem/1.6 var(--serif);font-optical-sizing:auto;text-rendering:optimizeLegibility}
a{color:inherit}
a:focus-visible{outline:2px solid var(--bleu);outline-offset:2px;border-radius:1px}
.skip{position:absolute;left:-999px;top:8px;background:var(--encre);color:var(--papier);padding:8px 14px;font:600 .95rem var(--sans);z-index:9}
.skip:focus{left:8px}

/* Manchette */
.manchette{max-width:1240px;margin:0 auto;padding:28px 20px 0;text-align:center}
.manchette h1{margin:0;font:800 clamp(2.5rem,7vw,4.5rem)/1 var(--serif);font-variation-settings:"opsz" 60;letter-spacing:-.025em}
.manchette h1 a{text-decoration:none}
.manchette .date{margin:0;padding:10px 0 12px;border-top:3px solid var(--rouge);margin-top:16px;font:500 1rem/1.3 var(--sans);font-stretch:85%;color:var(--gris)}
.manchette .date::first-letter{text-transform:uppercase}
.manchette .date a{color:var(--bleu);font-weight:600;text-decoration:none}

/* Rubriques */
nav{position:sticky;top:0;z-index:5;background:var(--papier);border-top:1px solid var(--encre);border-bottom:1px solid var(--filet)}
nav div{max-width:1240px;margin:0 auto;padding:0 12px;display:flex;overflow-x:auto;scrollbar-width:none}
/* centré quand tout tient, mais sans couper le premier lien quand ça déborde */
nav a:first-child{margin-left:auto}nav a:last-child{margin-right:auto}
nav div::-webkit-scrollbar{display:none}
nav a{flex:none;padding:12px 10px;font:600 .95rem/1 var(--sans);font-stretch:80%;text-decoration:none;color:var(--encre)}
nav a:hover{color:var(--bleu);text-decoration:underline;text-underline-offset:4px}

/* Téléphone : une colonne, les encadrés s'intercalent dans le flux grâce à « order ». */
.wrap{max-width:680px;margin:0 auto;padding:0 20px;display:flex;flex-direction:column}
.wrap>aside,.wrap>main{display:contents}

/* À la une */
.une{padding:24px 0 8px}
.une>h2{font:700 1.05rem/1 var(--sans);font-stretch:80%;color:var(--rouge);margin:0 0 14px}
.une article{padding:0 0 18px}
.une article+article{border-top:1px solid var(--filet);padding-top:16px}
.une h3{margin:0 0 8px;font:700 1.35rem/1.2 var(--serif);letter-spacing:-.01em}
.une .tete h3{font-size:clamp(1.75rem,4.6vw,2.6rem);line-height:1.08;font-weight:750;font-variation-settings:"opsz" 60;letter-spacing:-.02em}
.une .tete p{font-size:1.125rem}
.une p{margin:0}
.refs{margin-top:8px;font:400 .875rem/1.45 var(--sans);font-stretch:90%;color:var(--gris)}
.refs a{color:var(--bleu);font-weight:600;text-decoration:none}
.refs a:hover{text-decoration:underline}

/* Encadrés (concept, art, ce jour-là, pays) */
.encadre{background:var(--encadre);padding:16px 18px;margin:18px 0 6px;font-size:.98rem;line-height:1.55}
.encadre h2{margin:0 0 6px;font:700 .98rem/1.2 var(--sans);font-stretch:80%;color:var(--bleu)}
.encadre h3{margin:0 0 6px;font:700 1.2rem/1.25 var(--serif)}
.encadre p{margin:0}
.encadre .annee{font:300 2.4rem/1 var(--serif);font-variation-settings:"opsz" 60;margin:2px 0 6px;color:var(--encre)}
.encadre .capitale{font:500 .9rem/1.3 var(--sans);font-stretch:90%;color:var(--gris);margin-bottom:6px}
.encadre img{float:right;width:88px;height:auto;margin:2px 0 8px 12px;border:1px solid var(--filet);background:#fff}
.encadre ul{margin:0;padding-left:18px}.encadre li{margin:6px 0}
.encadre .refs{clear:both}

/* Rubriques d'articles */
.rubrique h2{margin:34px 0 0;padding-top:8px;border-top:3px solid var(--encre);font:700 1.6rem/1.1 var(--sans);font-stretch:78%;letter-spacing:-.005em}
.chapo{margin:10px 0 4px;font-style:italic;font-size:1.1rem;line-height:1.5;color:var(--encre)}
.rubrique article{padding:14px 0 15px;border-bottom:1px solid var(--filet)}
.rubrique article:last-child{border-bottom:0}
.rubrique h3{margin:0;font:650 1.2rem/1.25 var(--serif);letter-spacing:-.005em}
.rubrique article:first-of-type h3{font-size:1.45rem;line-height:1.18;font-weight:700}
.rubrique h3 a,.une h3 a{text-decoration:none}
.rubrique h3 a:hover{color:var(--bleu);text-decoration:underline;text-decoration-thickness:1px;text-underline-offset:3px}
.rubrique article p{margin:6px 0 0}
.src{margin:0 0 4px;font:600 .82rem/1.3 var(--sans);font-stretch:85%;color:var(--gris)}
.src em{font-weight:400}

/* Pied de page et archives */
footer{max-width:1240px;margin:40px auto 0;padding:18px 20px 44px;border-top:1px solid var(--encre);font:400 .9rem/1.5 var(--sans);font-stretch:90%;color:var(--gris)}
footer p{max-width:68ch;margin:0 0 8px}
footer a{color:var(--bleu);font-weight:600}
.jours{list-style:none;padding:0;margin:24px 0}
.jours li{border-bottom:1px solid var(--filet)}
.jours a{display:block;padding:12px 0;font:600 1.15rem var(--serif);text-decoration:none}
.jours a:hover{color:var(--bleu)}
.jours a::first-letter{text-transform:uppercase}

/* Tablette : sujet principal en pleine largeur, les deux autres côte à côte dessous */
@media(min-width:760px){
.wrap{max-width:820px}
.une{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);column-gap:32px;align-content:start}
.une>h2,.une .tete{grid-column:1/-1}
.une .tete{border-bottom:1px solid var(--filet);margin-bottom:16px}
.une .tete p{max-width:64ch}
.une article+article{border-top:0;padding-top:0}
.une .tete~article+article{border-left:1px solid var(--filet);padding-left:32px;margin-left:-1px}
}

/* Ordinateur : la une sur toute la largeur, puis le flux au centre et deux encadrés de chaque côté. */
@media(min-width:1180px){
.wrap{display:grid;grid-template-columns:240px minmax(0,680px) 240px;column-gap:40px;max-width:1240px;justify-content:center;align-items:start}
.wrap>aside,.wrap>main{display:block}
.une{grid-column:1/-1;grid-row:1;grid-template-columns:minmax(0,1.75fr) minmax(0,1fr) minmax(0,1fr);border-bottom:1px solid var(--encre);margin-bottom:6px;padding-bottom:20px}
.une .tete{grid-column:1;border-bottom:0;margin:0;padding-right:32px;border-right:1px solid var(--filet)}
.une .tete~article+article{margin-left:0}
.une .tete h3{font-size:2.6rem}
.une .tete p{font-size:1.15rem;line-height:1.55}
.wrap>.gauche{grid-column:1;grid-row:2;border-right:1px solid var(--filet);padding-right:24px;margin-right:-16px}
.wrap>main{grid-column:2;grid-row:2}
.wrap>.droite{grid-column:3;grid-row:2;border-left:1px solid var(--filet);padding-left:24px;margin-left:-16px}
.encadre{background:none;padding:0 0 18px;margin:26px 0 0;border-bottom:1px solid var(--filet);font-size:.95rem}
.encadre:last-child{border-bottom:0}
}
"""

ICON = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><rect width="512" height="512" '
        'fill="#1d4e89"/><rect y="440" width="512" height="28" fill="#b5121b"/><text x="256" y="360" '
        'font-family="Georgia,serif" font-size="320" font-weight="700" text-anchor="middle" '
        'fill="#fff">A</text></svg>')

MANIFEST = {"name": "Actu du jour", "short_name": "Actu", "start_url": ".", "display": "standalone",
            "background_color": "#ffffff", "theme_color": "#1d4e89",
            "icons": [{"src": "icon.svg", "sizes": "any", "type": "image/svg+xml"}]}

esc = html.escape


def date_fr(iso: str) -> str:
    d = datetime.strptime(iso, "%Y-%m-%d")
    jour = "1er" if d.day == 1 else d.day
    return f"{JOURS[d.weekday()]} {jour} {MOIS[d.month - 1]} {d.year}"


def footnote(day: dict) -> str:
    if not day["ai"]:
        return "Résumés IA indisponibles ce jour : extraits bruts des flux RSS."
    if "une" not in day:
        return ("Sélection et résumés générés par IA à partir des titres et extraits des flux RSS : "
                "ouvrez l'article pour le détail.")
    return ("Sélection, titres français et résumés générés par IA à partir du texte des articles ; "
            "« d'après l'extrait » signale un article qui n'a pas pu être lu en entier. "
            "Le lien mène toujours à l'article original.")


def page(title: str, body: str, nav: str = "") -> str:
    return f"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="theme-color" content="#ffffff" media="(prefers-color-scheme: light)">
<meta name="theme-color" content="#16181c" media="(prefers-color-scheme: dark)">
<meta name="color-scheme" content="light dark">
<title>{esc(title)}</title>
<link rel="manifest" href="manifest.webmanifest"><link rel="icon" href="icon.svg">
<link rel="apple-touch-icon" href="icon.svg">
<link rel="preload" href="fonts/source-serif-4.woff2" as="font" type="font/woff2" crossorigin>
<style>{CSS}</style></head><body>
<a class="skip" href="#contenu">Aller aux articles</a>
{body.replace("<!--nav-->", nav)}
</body></html>"""


def link(href: str, text: str) -> str:
    return f'<a href="{esc(href)}" target="_blank" rel="noopener">{esc(text)}</a>'


def masthead(day_iso: str | None, title: str = "Actu du jour", sub: str = "") -> str:
    date = f'<p class="date">{date_fr(day_iso) if day_iso else sub}</p>'
    return (f'<header class="manchette"><h1><a href="index.html">{esc(title)}</a></h1>'
            f'{date}</header><!--nav-->')


def side_blocks(day: dict) -> dict[str, str]:
    """HTML des encadrés présents ce jour-là, par nom."""
    def box(name, heading, title, text, ref, order, before="", after=""):
        return (f'<section class="encadre" id="{name}" style="order:{order}" '
                f'aria-labelledby="{name}-t"><h2 id="{name}-t">{heading}</h2>{before}'
                f'<h3>{esc(title)}</h3>{after}<p>{esc(text)}</p>'
                f'<p class="refs">{ref}</p></section>')
    out = {}
    c = day.get("concept")
    if c:
        ref = f'Vu dans {link(c["link"], c["source"])}' if c.get("link") else ""
        out["concept"] = box("concept", "Concept du jour", c["terme"], c["explication"], ref, 20)
    a = day.get("art")
    if a:
        out["art"] = box("art", esc(a["rubrique"]), a["titre"], a["texte"],
                         f'Source : {link(a["link"], a["source"])}', 21)
    h = day.get("histoire")
    if h:
        out["histoire"] = box("histoire", "Ce jour-là", h["titre"], h["texte"],
                              f'Source : {link(h["link"], h["source"])}', 40,
                              f'<p class="annee">{esc(str(h["annee"]))}</p>')
    p = day.get("pays")
    if p:
        img = f'<img src="{esc(p["image"])}" alt="" loading="lazy">' if p.get("image") else ""
        ref = f'{link(p["wiki"], "Wikipédia")}, actualité : {link(p["link"], p["source"])}'
        out["pays"] = box("pays", "Le pays du jour", p["nom"], p["texte"], ref, 41,
                          img, f'<p class="capitale">Capitale : {esc(p["capitale"])}</p>')
    return out


def render_day(day: dict, prev: str | None) -> str:
    cats = [c for c in day["categories"] if c["items"]]
    une, blocks = day.get("une") or [], side_blocks(day)
    chips = ([("une", "À la une")] if une else []) + [(c["id"], c["name"]) for c in cats]
    nav = ('<nav aria-label="Rubriques"><div>'
           + "".join(f'<a href="#{i}">{esc(n)}</a>' for i, n in chips) + "</div></nav>")
    top = []
    if une:
        top.append('<section class="une" id="une" style="order:10" aria-labelledby="une-t">'
                   '<h2 id="une-t">À la une</h2>')
        for n, topic in enumerate(une):
            refs = ", ".join(link(s["link"], s["source"]) for s in topic["sources"])
            cls = ' class="tete"' if n == 0 else ""
            top.append(f'<article{cls}><h3>{esc(topic["titre"])}</h3>'
                       f'<p>{esc(topic["resume"])}</p><p class="refs">Sources : {refs}</p></article>')
        top.append("</section>")
    main = []
    if day.get("essentiel"):  # ancien format, conservé pour les archives
        main.append('<section class="encadre" style="order:11"><h2>L\'essentiel</h2><ul>'
                    + "".join(f"<li>{esc(s)}</li>" for s in day["essentiel"]) + "</ul></section>")
    for rank, cat in enumerate(cats):
        # Sur téléphone, les trois premières rubriques passent avant les encadrés histoire et pays.
        order = 30 + rank if rank < 3 else 50 + rank
        main.append(f'<section class="rubrique" id="{cat["id"]}" style="order:{order}">'
                    f'<h2>{esc(cat["name"])}</h2>')
        if cat.get("bref"):
            main.append(f'<p class="chapo">{esc(cat["bref"])}</p>')
        for item in cat["items"]:
            resume = f"<p>{esc(item['resume'])}</p>" if item["resume"] else ""
            partial = ", <em>d'après l'extrait</em>" if item.get("full") is False else ""
            main.append(f'<article><p class="src">{esc(item["source"])}{partial}</p>'
                        f'<h3>{link(item["link"], item.get("titre") or item["title"])}</h3>'
                        f'{resume}</article>')
        main.append("</section>")
    left = "".join(blocks.get(k, "") for k in ("histoire", "pays"))
    right = "".join(blocks.get(k, "") for k in ("concept", "art"))
    links = (f'<a href="{prev}.html">← Jour précédent</a> · ' if prev else "") \
        + '<a href="archives.html">Archives</a>'
    body = (masthead(day["date"])
            + f'<div class="wrap" id="contenu">{"".join(top)}'
              f'<aside class="gauche">{left}</aside><main>{"".join(main)}</main>'
              f'<aside class="droite">{right}</aside></div>'
              f'<footer><p>{footnote(day)}</p><p>{links} · Mis à jour à {day["generated_at"]}</p>'
              f'</footer>')
    return page(f"Actu du {date_fr(day['date'])}", body, nav)


def render_site() -> None:
    OUT.mkdir(exist_ok=True)
    days = [json.loads(p.read_text()) for p in sorted(DATA.glob("*.json"))]
    for idx, day in enumerate(days):
        prev = days[idx - 1]["date"] if idx else None
        doc = render_day(day, prev)
        (OUT / f"{day['date']}.html").write_text(doc)
        if idx == len(days) - 1:
            (OUT / "index.html").write_text(doc)
    rows = "".join(f'<li><a href="{d["date"]}.html">{date_fr(d["date"])}</a></li>'
                   for d in reversed(days))
    (OUT / "archives.html").write_text(page(
        "Archives", masthead(None, "Archives", '<a href="index.html">← Aujourd\'hui</a>')
        + f'<div class="wrap" id="contenu"><ul class="jours">{rows}</ul></div>'))
    (OUT / "icon.svg").write_text(ICON)
    (OUT / "manifest.webmanifest").write_text(json.dumps(MANIFEST))
    (OUT / "fonts").mkdir(exist_ok=True)
    for font in FONTS.glob("*.woff2"):
        (OUT / "fonts" / font.name).write_bytes(font.read_bytes())


# ---------- main ----------

def gh_output(name: str, value: str) -> None:
    """Transmet une valeur aux étapes suivantes du workflow GitHub Actions (sans effet en local)."""
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a") as fh:
            fh.write(f"{name}={value}\n")


def main() -> None:
    config = tomllib.loads((ROOT / "sources.toml").read_text())
    categories = config["category"]
    art = {"id": "art", "name": "Art et culture", "picks": 1,
           "feeds": (config.get("art") or {}).get("feeds", [])}
    now = datetime.now(TZ)
    today = now.strftime("%Y-%m-%d")
    DATA.mkdir(exist_ok=True)

    print("Collecte des flux…")
    cands = collect(categories + [art], today)
    if sum(len(cands[c["id"]]) for c in categories) == 0:
        sys.exit("Aucun article collecté (réseau coupé ?) : on ne publie rien.")

    key = os.environ.get("GEMINI_API_KEY")
    picks, groups, written = fallback_picks(categories, cands), [], None
    if not key:
        print("GEMINI_API_KEY absente : digest sans IA")
    else:
        print("Sélection…")
        sel = select(key, categories, cands, recent(today, "pays", "nom"))
        if sel:
            picks, groups = sel["picks"], sel["groups"]
            wanted = {i["id"]: i for items in picks.values() for i in items}
            wanted.update({i["id"]: i for group in groups for i in group})
            if sel["art"]:
                wanted[sel["art"]["id"]] = sel["art"]
            country = None
            if sel["pays"]:
                wanted[sel["pays"]["item"]["id"]] = sel["pays"]["item"]
                country = country_page(sel["pays"]["nom"])
                if country:
                    country["item"] = sel["pays"]["item"]
            print("Lecture des articles…")
            read_articles(list(wanted.values()))
            events = on_this_day(now)
            print(f"  blocs : {len(events)} événements historiques, "
                  f"pays = {country['nom'] if country else 'aucun'}, "
                  f"art = {'oui' if sel['art'] else 'non'}")
            print("Rédaction…")
            written = write(key, categories, sel, events, country,
                            recent(today, "concept", "terme"))
    if key and not written and now.hour < NO_AI_DEADLINE_H:
        # IA indisponible (souvent Gemini saturé vers 6 h) : on ne publie rien plutôt qu'un digest
        # dégradé, pour que le prochain déclenchement réessaie.
        print(f"IA indisponible avant {NO_AI_DEADLINE_H} h : rien n'est publié, "
              "le prochain déclenchement réessaiera.")
        gh_output("publie", "false")
        return
    w = written or {"articles": {}, "une": {}, "bref": {}}

    def entry(item: dict) -> dict:
        titre, resume = w["articles"].get(item["id"], ("", ""))
        return {"title": item["title"], "titre": titre or item["title"], "link": item["link"],
                "source": item["source"], "resume": resume or clean(item["desc"], 220),
                "full": bool(item.get("text")) if written else None}

    day = {"date": today, "generated_at": now.strftime("%H:%M"), "ai": bool(written),
           "une": [{"titre": w["une"][n][0], "resume": w["une"][n][1],
                    "sources": [{"source": i["source"], "link": i["link"]} for i in group]}
                   for n, group in enumerate(groups, 1) if n in w["une"]],
           "concept": w.get("concept"), "art": w.get("art"),
           "histoire": w.get("histoire"), "pays": w.get("pays"),
           "categories": [{"id": c["id"], "name": c["name"], "bref": w["bref"].get(c["id"], ""),
                           "items": [entry(i) for i in picks[c["id"]]]} for c in categories]}
    (DATA / f"{today}.json").write_text(json.dumps(day, ensure_ascii=False, indent=1))
    render_site()
    gh_output("publie", "true")
    blocks = [b for b in ("concept", "art", "histoire", "pays") if day[b]]
    print(f"OK : {sum(len(c['items']) for c in day['categories'])} articles, "
          f"{len(day['une'])} sujets à la une, blocs : {', '.join(blocks) or 'aucun'} "
          f"-> {OUT}/index.html")


if __name__ == "__main__":
    main()
