# SPDX-License-Identifier: MIT
"""A small multilingual lexicon: product words and units in their English form.

Product lists are rarely in one language. The same hard drive is listed as
``Disque Dur ... 6 To``, ``Festplatte ... 6TB`` and ``6TB ... hard drive``, and
character n-grams cannot see that ``To`` (téraoctet) is ``TB`` or that
``disque dur`` is ``hard drive``. :func:`canonical` rewrites a value so that those
meet:

- **capacities in octets** (French and others): ``6 To``, ``500 Go``, ``64Mo`` read
  as ``6TB``, ``500GB``, ``64MB``. Only after a number, and when written apart only
  in the usual capitalisation (``To``, ``Go``), so English "2 to 4" is left alone;
- **inches**: a ``"`` or ``''`` mark, or ``Zoll``, ``pouces``, ``pulgadas``,
  ``polegadas`` after a number, read as ``inch``;
- **common product words, colours and part names** in French, German, Spanish,
  Portuguese, Italian and Romanian, replaced whole-word by their English term.

The table is deliberately small and general: words that name a kind of product or a
property any catalogue has, never a brand or a benchmark's own vocabulary. It is
applied after :func:`~joinless.engine.text.normalize`, so its keys are written
case-folded and without accents.
"""

from __future__ import annotations

import re

from joinless.engine.text import normalize

_TERMS: dict[str, str] = {
    # storage and memory
    "disque dur": "hard drive",
    "disco duro": "hard drive",
    "disco rigido": "hard drive",
    "festplatte": "hard drive",
    "carte memoire": "memory card",
    "speicherkarte": "memory card",
    "tarjeta de memoria": "memory card",
    "scheda di memoria": "memory card",
    "memoire": "memory",
    "memoria": "memory",
    "arbeitsspeicher": "memory",
    "speicher": "memory",
    # computer parts
    "carte graphique": "graphics card",
    "grafikkarte": "graphics card",
    "tarjeta grafica": "graphics card",
    "placa de video": "graphics card",
    "placa video": "graphics card",
    "scheda video": "graphics card",
    "carte mere": "motherboard",
    "mainboard": "motherboard",
    "placa base": "motherboard",
    "placa mae": "motherboard",
    "scheda madre": "motherboard",
    "processeur": "processor",
    "prozessor": "processor",
    "procesador": "processor",
    "processore": "processor",
    "boitier": "case",
    "gehause": "case",
    "ventilateur": "fan",
    "lufter": "fan",
    "ventilador": "fan",
    "ventola": "fan",
    "alimentation": "power supply",
    "netzteil": "power supply",
    "fuente de alimentacion": "power supply",
    "fonte de alimentacao": "power supply",
    "alimentatore": "power supply",
    "souris": "mouse",
    "maus": "mouse",
    "raton": "mouse",
    "clavier": "keyboard",
    "tastatur": "keyboard",
    "teclado": "keyboard",
    "tastiera": "keyboard",
    "ecran": "monitor",
    "bildschirm": "monitor",
    "cable": "cable",
    "kabel": "cable",
    "cavo": "cable",
    # printing
    "imprimante": "printer",
    "drucker": "printer",
    "impresora": "printer",
    "impressora": "printer",
    "stampante": "printer",
    "encre": "ink",
    "tinte": "ink",
    "tinta": "ink",
    "cerneala": "ink",
    "inchiostro": "ink",
    "cartouche": "cartridge",
    "patrone": "cartridge",
    "cartucho": "cartridge",
    "cartus": "cartridge",
    "cartuccia": "cartridge",
    # audio, photo, other goods
    "casque": "headset",
    "auricular": "headset",
    "auriculares": "headset",
    "cuffie": "headset",
    "kopfhorer": "headphones",
    "objectif": "lens",
    "objektiv": "lens",
    "objetivo": "lens",
    "obiettivo": "lens",
    "montre": "watch",
    "reloj": "watch",
    "relogio": "watch",
    "orologio": "watch",
    "uhr": "watch",
    "pneu": "tire",
    "reifen": "tire",
    "neumatico": "tire",
    "copertone": "tire",
    "tyre": "tire",
    "sac": "bag",
    "tasche": "bag",
    "bolsa": "bag",
    "borsa": "bag",
    "chargeur": "charger",
    "ladegerat": "charger",
    "cargador": "charger",
    "carregador": "charger",
    "batterie": "battery",
    "bateria": "battery",
    "batteria": "battery",
    "akku": "battery",
    # colours
    "noir": "black",
    "schwarz": "black",
    "negro": "black",
    "preto": "black",
    "nero": "black",
    "negru": "black",
    "blanc": "white",
    "weiss": "white",
    "blanco": "white",
    "branco": "white",
    "bianco": "white",
    "bleu": "blue",
    "blau": "blue",
    "azul": "blue",
    "rouge": "red",
    "rot": "red",
    "rojo": "red",
    "vermelho": "red",
    "rosso": "red",
    "gris": "grey",
    "grau": "grey",
    "gray": "grey",
    "grigio": "grey",
    "jaune": "yellow",
    "gelb": "yellow",
    "amarillo": "yellow",
    "amarelo": "yellow",
    "giallo": "yellow",
    "colour": "color",
    "couleur": "color",
    "farbe": "color",
}
_TERM = re.compile(
    r"\b("
    + "|".join(re.escape(t) for t in sorted(_TERMS, key=len, reverse=True))
    + r")\b"
)
# "6To", "6TO", "500go" attached to the number; "6 To", "500 Go" apart.
_OCTET = re.compile(r"(\d)(?:([TGMK])[oO]|([tgmk])o|\s([TGMK])o)\b")
_INCH = re.compile(
    r"(\d)\s?(?:\"|''|(?:zoll|pouces?|pulgadas?|polegadas?)\b)", re.IGNORECASE
)


def _bytes(match: re.Match[str]) -> str:
    unit = match.group(2) or match.group(3) or match.group(4)
    return match.group(1) + unit.upper() + "B"


def canonical(value: str) -> str:
    """``value`` normalised, with foreign units and product words in English."""
    text = _INCH.sub(lambda m: m.group(1) + " inch ", _OCTET.sub(_bytes, value))
    return _TERM.sub(lambda m: _TERMS[m.group(1)], normalize(text))
