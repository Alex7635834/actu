#!/usr/bin/env python3
"""Envoie le digest du jour par mail via l'API Resend (HTTPS).

Variables d'environnement : RESEND_API_KEY, MAIL_TO (destinataire), MAIL_FROM (facultatif :
expéditeur sur un domaine vérifié chez Resend), SITE_URL (facultatif).
Usage : python sendmail.py            -> envoie
        python sendmail.py apercu.html -> écrit seulement le HTML dans ce fichier
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from html import escape as esc
from pathlib import Path

from build import DATA, date_fr, footnote

# Mêmes couleurs que le site (build.py) ; styles en ligne car les messageries ignorent <style>.
ENCRE, GRIS, FILET, BLEU, ROUGE, ENCADRE = "#1a1c20", "#5e6268", "#d9dbde", "#1d4e89", "#b5121b", "#f2f4f7"
SERIF = "'Source Serif 4',Georgia,'Times New Roman',serif"
SANS = "'Archivo','Arial Narrow',Arial,Helvetica,sans-serif"


def a(href: str, text: str, style: str) -> str:
    return f'<a href="{esc(href)}" style="{style}">{esc(text)}</a>'


def render(day: dict, site_url: str) -> tuple[str, str]:
    """Renvoie (html, texte brut)."""
    rubrique = f"font-family:{SANS};font-size:14px;font-weight:bold;color:{BLEU};margin:0 0 4px"
    ref_style = f"color:{BLEU};text-decoration:none;font-weight:bold"
    refs_box = f"font-family:{SANS};font-size:13px;color:{GRIS};margin-top:6px"
    h = [f'<div style="max-width:640px;margin:0 auto;padding:0 12px;font-family:{SERIF};'
         f'color:{ENCRE};font-size:16px;line-height:1.55;background:#ffffff">'
         f'<div style="text-align:center;padding-top:8px">'
         f'<div style="font-family:{SERIF};font-size:38px;font-weight:bold;line-height:1.05;'
         f'letter-spacing:-0.5px">Actu du jour</div>'
         f'<div style="border-top:3px solid {ROUGE};margin-top:12px;padding:8px 0 10px;'
         f'font-family:{SANS};font-size:14px;color:{GRIS}">{date_fr(day["date"]).capitalize()}</div>'
         f'</div><div style="border-top:1px solid {ENCRE};margin-bottom:18px"></div>']
    t = [f"ACTU DU JOUR - {date_fr(day['date'])}", ""]
    if day.get("une"):
        h.append(f'<div style="font-family:{SANS};font-size:15px;font-weight:bold;color:{ROUGE};'
                 f'margin-bottom:8px">À la une</div>')
        t += ["À LA UNE", ""]
        for n, topic in enumerate(day["une"]):
            refs = ", ".join(a(s["link"], s["source"], ref_style) for s in topic["sources"])
            size, sep = ("28px", "") if n == 0 else ("20px", f"border-top:1px solid {FILET};padding-top:14px;")
            h.append(f'<div style="{sep}padding-bottom:16px"><div style="font-size:{size};'
                     f'font-weight:bold;line-height:1.15">{esc(topic["titre"])}</div>'
                     f'<div style="margin-top:6px">{esc(topic["resume"])}</div>'
                     f'<div style="{refs_box}">Sources : {refs}</div></div>')
            t += [topic["titre"], topic["resume"]] + [s["link"] for s in topic["sources"]] + [""]
        h.append(f'<div style="border-top:1px solid {ENCRE}"></div>')
    if day.get("essentiel"):  # ancien format
        h.append(f'<div style="background:{ENCADRE};padding:14px 16px;margin-top:16px">'
                 f'<div style="{rubrique}">L\'essentiel</div><ul style="margin:6px 0 0;padding-left:18px">'
                 + "".join(f'<li style="margin:5px 0">{esc(s)}</li>' for s in day["essentiel"])
                 + "</ul></div>")
        t += ["L'ESSENTIEL"] + [f"- {s}" for s in day["essentiel"]] + [""]

    def side(heading: str, title: str, text: str, refs: str, extra: str = "") -> None:
        h.append(f'<div style="background:{ENCADRE};padding:14px 16px;margin-top:18px;font-size:15px">'
                 f'<div style="{rubrique}">{esc(heading)}</div>{extra}'
                 f'<div style="font-size:18px;font-weight:bold;line-height:1.25;margin:2px 0 6px">'
                 f'{esc(title)}</div><div>{esc(text)}</div><div style="{refs_box}">{refs}</div></div>')
        t.extend([f"{heading.upper()} : {title}", text, ""])

    concept = day.get("concept")
    if concept:
        ref = ("Vu dans " + a(concept["link"], concept["source"], ref_style)) if concept.get("link") else ""
        side("Concept du jour", concept["terme"], concept["explication"], ref)
    art = day.get("art")
    if art:
        side(art["rubrique"], art["titre"], art["texte"],
             "Source : " + a(art["link"], art["source"], ref_style))
    for cat in day["categories"]:
        if not cat["items"]:
            continue
        h.append(f'<div style="border-top:3px solid {ENCRE};margin-top:30px;padding-top:6px;'
                 f'font-family:{SANS};font-size:22px;font-weight:bold">{esc(cat["name"])}</div>')
        t += [cat["name"].upper(), ""]
        if cat.get("bref"):
            h.append(f'<div style="font-style:italic;font-size:17px;margin:8px 0 2px">{esc(cat["bref"])}</div>')
            t += [cat["bref"], ""]
        for n, item in enumerate(cat["items"]):
            titre = item.get("titre") or item["title"]
            partial = ", <i>d'après l'extrait</i>" if item.get("full") is False else ""
            border = "" if n == len(cat["items"]) - 1 else f"border-bottom:1px solid {FILET};"
            h.append(f'<div style="padding:12px 0;{border}">'
                     f'<div style="font-family:{SANS};font-size:12px;font-weight:bold;color:{GRIS}">'
                     f'{esc(item["source"])}{partial}</div>'
                     + a(item["link"], titre, f"color:{ENCRE};font-weight:bold;font-size:"
                                              f"{'19px' if n == 0 else '17px'};line-height:1.25;"
                                              "text-decoration:none")
                     + f'<div style="margin-top:4px">{esc(item["resume"])}</div></div>')
            t += [f"{titre} ({item['source']})", item["resume"], item["link"], ""]
    hist, pays = day.get("histoire"), day.get("pays")
    if hist:
        side("Ce jour-là", hist["titre"], hist["texte"],
             "Source : " + a(hist["link"], hist["source"], ref_style),
             f'<div style="font-size:30px;font-weight:300;line-height:1">{esc(str(hist["annee"]))}</div>')
    if pays:
        side("Le pays du jour", f"{pays['nom']} (capitale : {pays['capitale']})", pays["texte"],
             a(pays["wiki"], "Wikipédia", ref_style) + ", actualité : "
             + a(pays["link"], pays["source"], ref_style))
    note = footnote(day)
    more = (" " + a(site_url, "Voir sur le site", ref_style)) if site_url else ""
    h.append(f'<p style="border-top:1px solid {ENCRE};margin-top:28px;padding-top:12px;'
             f'font-family:{SANS};color:{GRIS};font-size:12px">{esc(note)}{more}</p></div>')
    t.append(note)
    return "".join(h), "\n".join(t)


def main() -> None:
    files = sorted(DATA.glob("*.json"))
    if not files:
        sys.exit("Aucun digest dans data/ : lancer build.py d'abord.")
    day = json.loads(files[-1].read_text())
    html_body, text_body = render(day, os.environ.get("SITE_URL", ""))

    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(f'<!doctype html><meta charset="utf-8">{html_body}')
        print(f"Aperçu écrit dans {sys.argv[1]}")
        return

    key, to = os.environ.get("RESEND_API_KEY"), os.environ.get("MAIL_TO")
    if not key or not to:
        print("RESEND_API_KEY ou MAIL_TO absent : pas d'envoi de mail.")
        return
    body = json.dumps({
        "from": os.environ.get("MAIL_FROM") or "Actu du jour <onboarding@resend.dev>",
        "to": [to],
        "subject": f"Actu du {date_fr(day['date'])}",
        "html": html_body,
        "text": text_body,
    }).encode()
    for attempt in range(3):
        req = urllib.request.Request("https://api.resend.com/emails", data=body, headers={
            "Authorization": f"Bearer {key}", "Content-Type": "application/json",
            "User-Agent": "actu-digest/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                print(f"Mail envoyé (id {json.loads(resp.read()).get('id')}).")
                return
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:300]
            if exc.code != 429 and exc.code < 500:
                sys.exit(f"Resend refuse l'envoi : HTTP {exc.code} {detail}")
            print(f"  ! tentative {attempt + 1} : HTTP {exc.code} {detail}", file=sys.stderr)
        except (urllib.error.URLError, TimeoutError) as exc:
            print(f"  ! tentative {attempt + 1} : {exc}", file=sys.stderr)
        time.sleep(15)
    sys.exit("Envoi impossible après 3 tentatives.")

if __name__ == "__main__":
    main()
