"""Deterministic launch test data: six closed-answer text applications.

``datasets(n)`` returns ``{slug: [(baseline, corrected, regressed), ...]}`` with
``n`` cases per application. Each element is a raw JSONL trace record that
AutoEval can import, or return from a candidate callable. Labels are computed
here with the standard library only; nothing is imported from ``autoeval``.

Planted faults, and no others:
  * baseline is wrong exactly when ``i % 5 == 0``;
  * corrected is right on every case;
  * regressed equals corrected except it is wrong when
    ``i % 11 == 1 and i % 5 != 0``.

Every final user turn ends with an instruction to reply with only the answer,
and ``metadata.expected_answers`` lists the accepted spellings. Case ``i``
depends only on ``(slug, i)``, so a smaller ``n`` is a prefix of a larger one.

Run ``python benchmarks/launch_text.py 300`` for a self-check and summary.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import random
import sys
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction

# --------------------------------------------------------------------------- helpers


def _norm(text: str) -> str:
    return " ".join(text.split()).casefold()


def _dedupe(values):
    seen, out = set(), []
    for v in values:
        if v and v not in seen:
            seen.add(v)
            out.append(v)
    return out


def _half_up(value: Fraction) -> int:
    """Round a nonnegative or negative Fraction to the nearest integer, ties away from zero."""
    sign = -1 if value < 0 else 1
    value = abs(value)
    whole, rest = divmod(value.numerator, value.denominator)
    if 2 * rest >= value.denominator:
        whole += 1
    return sign * whole


class _Case:
    __slots__ = ("answers", "fmt", "kind", "prompt_messages", "wrongs")

    def __init__(self, kind, fmt, prompt_messages, answers, wrongs):
        self.kind = kind
        self.fmt = fmt
        self.prompt_messages = prompt_messages
        self.answers = _dedupe(answers)
        self.wrongs = wrongs


def _conversation(rng, i, system, context, question, ack):
    """Vary the turn structure while keeping the final user turn as the question."""
    shape = i % 4
    msgs = []
    if system and shape != 3:
        msgs.append({"role": "system", "content": system})
    if shape == 0:
        msgs.append({"role": "user", "content": f"{context}\n\n{question}"})
    elif shape == 1:
        msgs.append({"role": "user", "content": context})
        msgs.append({"role": "assistant", "content": ack})
        msgs.append({"role": "user", "content": question})
    elif shape == 2:
        msgs.append({"role": "user", "content": f"{question}\n\n---\n{context}"})
    else:
        lead = (system + "\n\n") if system else ""
        msgs.append({"role": "user", "content": f"{lead}{context}"})
        msgs.append({"role": "assistant", "content": ack})
        msgs.append({"role": "user", "content": "One more detail before you answer: keep the reply minimal."})
        msgs.append({"role": "assistant", "content": "Understood. Send the question."})
        msgs.append({"role": "user", "content": question})
    return msgs


# --------------------------------------------------------------------------- 1. invoices

_CURRENCIES = [
    ("USD", "$", 2), ("EUR", "€", 2), ("GBP", "£", 2),
    ("INR", "₹", 2), ("JPY", "¥", 0), ("CHF", "CHF ", 2),
]
_LINE_ITEMS = [
    "Café espresso beans 1 kg", "Ergonomic chair — mesh back", "Übersetzung DE→EN (per page)",
    "Matcha 抹茶 tin 80 g", "Licencia anual de software", "HDMI cable 2 m", "Naïve Bayes workshop seat",
    "Smørrebrød catering tray", "Standing desk frame", "Noise-cancelling headset", "Façade cleaning (hour)",
    "Crème fraîche 500 ml case", "Łódź office rent share", "USB-C dock", "Piñata party kit",
    "Cloud backup tier 2 TB", "Kimchi 김치 jar 1 kg", "Whiteboard markers (12)", "Onboarding session",
    "Rēkohu wool throw", "Ladder 3-step aluminium", "Ψ-series sensor module", "Pão de queijo mix",
]


def _money(amount: Decimal, dp: int) -> str:
    return f"{amount:,.{dp}f}"


def _money_answers(amount: Decimal, cur) -> list[str]:
    code, sym, dp = cur
    grouped, plain = _money(amount, dp), f"{amount:.{dp}f}"
    return [f"{sym}{grouped}", grouped, plain, f"{sym}{plain}", f"{grouped} {code}", f"{code} {grouped}"]


def _invoice(rng: random.Random, i: int) -> _Case:
    cur = _CURRENCIES[i % len(_CURRENCIES)]
    code, sym, dp = cur
    unit = Decimal(1).scaleb(-dp)
    count = rng.randint(3, 6) if i % 13 else rng.randint(14, 24)
    names = rng.sample(_LINE_ITEMS, k=min(count, len(_LINE_ITEMS)))
    while len(names) < count:
        names.append(f"{rng.choice(_LINE_ITEMS)} (batch {len(names)})")
    lines = []
    used_skus = set()
    for name in names:
        while True:
            sku = f"{rng.choice('ABCDEFGHJKMNPQRSTUVWXYZ')}{rng.choice('ABCDEFGHJKMNPQRSTUVWXYZ')}-{rng.randint(100, 999)}"
            if sku not in used_skus:
                used_skus.add(sku)
                break
        qty = rng.randint(1, 12)
        price = Decimal(rng.randint(150, 90000)) if dp == 0 else Decimal(rng.randint(99, 49999)) / 100
        lines.append((sku, name, qty, price))
    totals = [q * p for _, _, q, p in lines]
    subtotal = sum(totals, Decimal(0))
    number = f"INV-{2026 + i % 2}-{i:05d}{rng.choice('QWXZ')}"
    fmt = ["markdown", "csv", "json", "prose", "yaml"][i % 5]
    if fmt == "markdown":
        body = "| SKU | Item | Qty | Unit price |\n|---|---|---:|---:|\n" + "\n".join(
            f"| {s} | {n} | {q} | {_money(p, dp)} |" for s, n, q, p in lines)
    elif fmt == "csv":
        body = "sku,item,qty,unit_price\n" + "\n".join(
            f'{s},"{n}",{q},{p:.{dp}f}' for s, n, q, p in lines)
    elif fmt == "json":
        body = json.dumps({"invoice": number, "currency": code, "lines": [
            {"sku": s, "item": n, "qty": q, "unit_price": f"{p:.{dp}f}"} for s, n, q, p in lines]},
            ensure_ascii=False, indent=1)
    elif fmt == "prose":
        body = "\n".join(f"- {q} × {n} [{s}] at {sym}{_money(p, dp)} each" for s, n, q, p in lines)
    else:
        body = "lines:\n" + "\n".join(
            f"  - sku: {s}\n    item: \"{n}\"\n    qty: {q}\n    unit_price: {p:.{dp}f}" for s, n, q, p in lines)
    context = f"Invoice {number} (currency {code}).\n{body}"

    kind = ["grand_total", "largest_line", "balance_due", "lines_over"][(i // 5 + i) % 4]
    if kind == "largest_line" and totals.count(max(totals)) > 1:
        kind = "grand_total"
    if kind == "grand_total":
        disc = rng.choice([Decimal(0), Decimal(5), Decimal(10), Decimal("12.5"), Decimal(15)])
        tax = rng.choice([Decimal(5), Decimal("7.25"), Decimal(8), Decimal(19), Decimal(20), Decimal("8.875")])
        exact = subtotal * (1 - disc / 100) * (1 + tax / 100)
        amount = exact.quantize(unit, rounding=ROUND_HALF_UP)
        pre_tax = (subtotal * (1 - disc / 100)).quantize(unit, rounding=ROUND_HALF_UP)
        no_disc = (subtotal * (1 + tax / 100)).quantize(unit, rounding=ROUND_HALF_UP)
        question = (f"Apply a {disc}% discount to the subtotal, then add {tax}% tax on the discounted amount. "
                    f"Round only the final figure to {dp} decimal places, half up. "
                    f"What is the amount due in {code}? Reply with only the amount.")
        answers = _money_answers(amount, cur)
        wrongs = [_money(pre_tax if pre_tax != amount else amount + unit, dp),
                  _money(no_disc if no_disc != amount else amount - unit, dp), _money(amount + 7 * unit, dp)]
    elif kind == "largest_line":
        best = max(range(len(lines)), key=lambda k: totals[k])
        second = sorted(range(len(lines)), key=lambda k: totals[k])[-2]
        priciest = max(range(len(lines)), key=lambda k: lines[k][3])
        question = "Which SKU has the largest line total (quantity × unit price)? Reply with only the SKU."
        answers = [lines[best][0]]
        wrongs = [lines[priciest][0] if priciest != best else lines[second][0], lines[second][0]]
    elif kind == "balance_due":
        paid = [(subtotal * Decimal(rng.randint(5, 30)) / 100).quantize(unit, rounding=ROUND_HALF_UP)
                for _ in range(rng.randint(1, 3))]
        amount = subtotal - sum(paid, Decimal(0))
        dates = sorted(dt.date(2026, 1, 1) + dt.timedelta(days=rng.randint(0, 300)) for _ in paid)
        pay_text = "; ".join(f"{d.isoformat()}: {sym}{_money(p, dp)}" for d, p in zip(dates, paid))
        question = (f"No tax or discount applies. Payments received so far — {pay_text}. "
                    f"What balance remains due in {code}? Reply with only the amount.")
        answers = _money_answers(amount, cur)
        wrongs = [_money(subtotal - paid[0] if len(paid) > 1 else subtotal, dp), _money(amount + 10 * unit, dp)]
    else:
        threshold = sorted(totals)[rng.randint(0, len(totals) - 1)]
        if dp:
            threshold = threshold.quantize(Decimal(1), rounding=ROUND_HALF_UP)
        over = sum(t > threshold for t in totals)
        at_least = sum(t >= threshold for t in totals)
        question = (f"How many lines have a line total strictly greater than {sym}{_money(threshold, dp)}? "
                    "Reply with only the number.")
        answers = [str(over)]
        wrongs = [str(at_least if at_least != over else over + 1), str(over + 2)]
    return _Case(kind, fmt, (
        "You are an accounts-payable assistant. Answer from the invoice only.",
        context, question, f"I have invoice {number}. What would you like to know?"), answers, wrongs)


# --------------------------------------------------------------------------- 2. scheduling

_PEOPLE = ["Zoë", "Søren", "李雷", "Ngozi", "José", "Ayşe", "Rāwiri", "Mateusz", "Priyā", "Olumide",
           "Hélène", "Dmitrij", "Yuki 佐藤", "Ilse", "Tomás", "Fatima", "Björn", "Nguyễn Lan", "Kwame", "Inés"]
_OFFSETS = [(5, 30), (9, 0), (-4, 0), (1, 0), (-7, 0), (5, 45), (12, 45), (-3, -30), (0, 0), (10, 0), (-9, -30)]
_WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
           "October", "November", "December"]


def _date_answers(d: dt.date) -> list[str]:
    return [d.isoformat(), f"{_MONTHS[d.month - 1]} {d.day}, {d.year}", f"{d.day} {_MONTHS[d.month - 1]} {d.year}"]


def _offset_label(h: int, m: int) -> str:
    sign = "-" if h < 0 or m < 0 else "+"
    return f"UTC{sign}{abs(h):02d}:{abs(m):02d}"


def _schedule(rng: random.Random, i: int) -> _Case:
    who = rng.sample(_PEOPLE, k=3)
    kind = ["business_days", "weekday", "tz_convert", "free_slot"][(i + i // 7) % 4]
    fmt = ["memo", "chat", "bullets", "json"][(i // 3) % 4]
    start = dt.date(2026, 1, 1) + dt.timedelta(days=rng.randint(0, 700))
    if kind == "business_days":
        n = rng.randint(1, 30)
        fri_sat = rng.random() < 0.3
        weekend = {4, 5} if fri_sat else {5, 6}
        holidays = sorted({start + dt.timedelta(days=rng.randint(1, n + 12)) for _ in range(rng.randint(1, 4))})

        def advance(skip_holidays: bool) -> dt.date:
            d, left = start, n
            while left:
                d += dt.timedelta(days=1)
                if d.weekday() not in weekend and not (skip_holidays and d in holidays):
                    left -= 1
            return d

        due, naive = advance(True), advance(False)
        wk = "Friday and Saturday" if fri_sat else "Saturday and Sunday"
        hol = ", ".join(h.isoformat() for h in holidays)
        context = (f"Project kickoff with {who[0]} and {who[1]} is on {start.isoformat()}. "
                   f"Our weekend is {wk}. Office holidays: {hol}.")
        question = (f"The deliverable is due {n} business days after kickoff (kickoff day not counted; "
                    "skip weekends and holidays). What is the due date? Reply with only the date as YYYY-MM-DD.")
        answers = _date_answers(due)
        wrongs = [(naive if naive != due else due + dt.timedelta(days=1)).isoformat(),
                  (due - dt.timedelta(days=1)).isoformat()]
    elif kind == "weekday":
        n = rng.randint(-400, 900)
        target = start + dt.timedelta(days=n)
        direction = f"{n} days after" if n >= 0 else f"{-n} days before"
        context = f"{who[0]} is planning a retrospective anchored on {start.isoformat()} ({_WEEKDAYS[start.weekday()]})."
        question = f"Which weekday is {direction} {start.isoformat()}? Reply with only the weekday name in English."
        name = _WEEKDAYS[target.weekday()]
        answers = [name, name[:3]]
        wrongs = [_WEEKDAYS[(target.weekday() + 1) % 7], _WEEKDAYS[(target.weekday() + 6) % 7]]
    elif kind == "tz_convert":
        a, b = rng.sample(_OFFSETS, 2)
        tz_a = dt.timezone(dt.timedelta(hours=a[0], minutes=a[1]))
        tz_b = dt.timezone(dt.timedelta(hours=b[0], minutes=b[1]))
        local = dt.datetime.combine(start, dt.time(rng.randint(0, 23), rng.choice([0, 10, 15, 30, 45, 50])), tz_a)
        conv = local.astimezone(tz_b)
        context = (f"{who[0]} works at {_offset_label(*a)} and {who[2]} works at {_offset_label(*b)}. "
                   "Neither location observes daylight saving time.")
        question = (f"{who[0]} proposes {local.strftime('%Y-%m-%d %H:%M')} local time. What is that in {who[2]}'s "
                    "local time? Reply with only YYYY-MM-DD HH:MM (24-hour).")
        answers = [conv.strftime("%Y-%m-%d %H:%M"), conv.strftime("%Y-%m-%dT%H:%M")]
        swapped = local.replace(tzinfo=tz_b).astimezone(tz_a)
        wrongs = [swapped.strftime("%Y-%m-%d %H:%M") if swapped.strftime("%Y-%m-%d %H:%M") != answers[0]
                  else (conv + dt.timedelta(hours=1)).strftime("%Y-%m-%d %H:%M"),
                  (conv - dt.timedelta(minutes=30)).strftime("%Y-%m-%d %H:%M")]
    else:
        duration = rng.choice([30, 45, 60, 90])
        while True:
            busy = {}
            for p in who:
                blocks = []
                for _ in range(rng.randint(2, 4)):
                    s = rng.randrange(9 * 60, 17 * 60 - 30, 15)
                    blocks.append((s, min(17 * 60, s + rng.choice([30, 45, 60, 90, 120]))))
                busy[p] = sorted(blocks)
            free = [all(not (s <= m < e) for bl in busy.values() for s, e in bl) for m in range(9 * 60, 17 * 60)]
            slot = next((m for m in range(9 * 60, 17 * 60 - duration + 1)
                         if all(free[k - 9 * 60] for k in range(m, m + duration))), None)
            if slot is not None:
                break

        def hm(m: int) -> str:
            return f"{m // 60:02d}:{m % 60:02d}"

        cal = "\n".join(f"{p}: " + ", ".join(f"{hm(s)}–{hm(e)}" for s, e in bl) for p, bl in busy.items())
        context = f"Busy blocks on {start.isoformat()} (all times local, working day 09:00–17:00):\n{cal}"
        question = (f"What is the earliest start time for a {duration}-minute meeting with all three people "
                    "inside working hours? Reply with only HH:MM.")
        answers = [hm(slot), f"{slot // 60}:{slot % 60:02d}"]
        later = next((m for m in range(slot + 15, 17 * 60 - duration + 1)
                      if all(free[k - 9 * 60] for k in range(m, m + duration))), slot + 60)
        wrongs = [hm(later), hm(slot - 15) if slot > 9 * 60 else hm(slot + 5)]
    if fmt == "json":
        context = json.dumps({"note": context, "requested_by": who[1]}, ensure_ascii=False)
    elif fmt == "bullets":
        context = "\n".join(f"• {part.strip()}" for part in context.split(". ") if part.strip())
    elif fmt == "chat":
        context = f"[{who[1]}] {context}"
    return _Case(kind, fmt, ("You are a scheduling assistant. Compute dates exactly.", context, question,
                             "Got it, I have the calendar details."), answers, wrongs)


# --------------------------------------------------------------------------- 3. ticket triage

_QUEUES = ["security", "incident", "billing", "logistics", "retention"]
_TRIGGERS = {
    "security": ["unauthorized login", "password was leaked", "phishing", "2fa codes i didn't request",
                 "inicio de sesión no autorizado", "connexion suspecte"],
    "incident": ["site is down", "error 503", "cannot load the dashboard", "timeouts on every request",
                 "la página no carga", "dienst ist ausgefallen"],
    "billing": ["charged twice", "refund", "invoice is wrong", "doble cargo", "remboursement",
                "rechnung ist falsch"],
    "logistics": ["package hasn't arrived", "tracking number", "wrong address on the shipment",
                  "paquete no ha llegado", "colis endommagé"],
    "retention": ["cancel my subscription", "close my account", "downgrade my plan",
                  "cancelar mi suscripción", "résilier mon abonnement"],
}
_TRIAGE_POLICY = (
    "Route each support ticket to exactly one queue. A queue matches when the ticket text contains one of "
    "its trigger phrases (case-insensitive substring). If several queues match, pick the earliest in this "
    "priority order. If none match, use general.\n"
    + "\n".join(f"{k + 1}. {q}: " + "; ".join(f'"{t}"' for t in _TRIGGERS[q]) for k, q in enumerate(_QUEUES))
    + f"\n{len(_QUEUES) + 1}. general: no trigger phrase present"
)
_NEUTRAL = [
    "I've been a customer for about three years.", "The mobile app looks great after the redesign.",
    "Thanks for the quick help last time 🙏.", "My password is fine, I checked.", "The dashboard loads okay on my laptop.",
    "Can you also tell me which plan includes the API?", "Our team is spread across Lagos, Lyon and Lima.",
    "Merci d'avance pour votre aide.", "Gracias por todo.", "Vielen Dank im Voraus!", "I'm writing from my phone, sorry for typos.",
    "We onboarded five new colleagues this month.", "The export to spreadsheet works as expected.",
    "No rush on this one.", "This is urgent for our Monday demo ⚠️.", "Order note: gift wrap requested 🎁.",
    "Last month's statement looked normal.", "Shipping was fast last time.", "We like the new dark theme.",
]
_TRIAGE_PHRASING = {
    "security": ["Yesterday I saw an {t} from another country.", "I think my {t} on a forum.",
                 "We got a {t} email using your logo.", "Keep getting {t} — {t2}?"],
    "incident": ["Right now the {t} for our whole team.", "Since 09:00 we see {t}.", "Help: {t}!"],
    "billing": ["I was {t} for the same order.", "I'd like a {t} please.", "My {t} — the VAT line is off."],
    "logistics": ["The {t} after two weeks.", "Can you send me the {t}?", "There's a {t}."],
    "retention": ["I want to {t} at the end of this cycle.", "Please {t}.", "How do I {t}?"],
}


def _route(text: str) -> str:
    low = text.casefold()
    for q in _QUEUES:
        if any(t.casefold() in low for t in _TRIGGERS[q]):
            return q
    return "general"


def _triage(rng: random.Random, i: int) -> _Case:
    picked = [] if i % 7 == 3 else rng.sample(_QUEUES, k=rng.choice([1, 1, 1, 2, 2, 3]))
    sentences = []
    for q in picked:
        t = rng.choice(_TRIGGERS[q])
        template = rng.choice(_TRIAGE_PHRASING[q])
        phrase = template.format(t=t, t2=t)
        if rng.random() < 0.35:
            phrase = t[0].upper() + t[1:] + ". " + phrase if not t[0].isupper() else phrase
        sentences.append(phrase)
    sentences += rng.sample(_NEUTRAL, k=rng.randint(1, 4 if i % 9 else 9))
    rng.shuffle(sentences)
    text = " ".join(sentences)
    customer = rng.choice(_PEOPLE)
    ticket = f"T-{rng.randint(10, 99)}{i:05d}"
    fmt = ["email", "chat", "webhook", "sms", "form"][(i * 3) % 5]
    if fmt == "email":
        body = f"Subject: Help needed ({ticket})\nFrom: {customer}\n\n{text}\n\n— {customer}"
    elif fmt == "chat":
        half = len(sentences) // 2
        body = (f"Chat {ticket}\n{customer}: {' '.join(sentences[:half]) or 'hi'}\nAgent: Thanks, go on.\n"
                f"{customer}: {' '.join(sentences[half:])}")
    elif fmt == "webhook":
        body = json.dumps({"ticket_id": ticket, "customer": customer, "channel": "web", "body": text},
                          ensure_ascii=False)
    elif fmt == "sms":
        body = f"SMS ticket {ticket} from {customer}: {text.lower()}"
    else:
        body = f"Ticket: {ticket}\nName: {customer}\nCategory (customer-chosen): other\nDescription:\n{text}"
    label = _route(body)
    question = "Which queue should this ticket go to? Reply with only the queue name."
    others = [q for q in _QUEUES + ["general"] if q != label]
    second = next((q for q in picked if q != label), None)
    wrongs = [second or rng.choice(others), "general" if label != "general" else rng.choice(_QUEUES)]
    return _Case(label, fmt, (_TRIAGE_POLICY, body, question, f"Ticket {ticket} received."), [label], wrongs)


# --------------------------------------------------------------------------- 4. recipes

_DISHES = ["Phở bò", "Crème brûlée", "Shakshuka", "Pão de queijo", "Okonomiyaki お好み焼き", "Pierogi ruskie",
           "Jollof rice", "Bánh mì", "Käsespätzle", "Tarte Tatin", "Chiles en nogada", "Bibimbap 비빔밥",
           "Moussaka", "Ćevapi", "Pastel de nata", "Dal makhani", "Smørrebrød", "Gỏi cuốn", "Börek", "Arepas"]
_INGREDIENTS = ["flour", "sugar", "butter", "rice", "lentils", "cheese", "minced beef", "tofu", "oats",
                "tapioca starch", "rice noodles", "cabbage", "potatoes", "tomatoes", "yogurt", "almonds"]
_LIQUIDS = [("milk", "cup"), ("water", "cup"), ("stock", "cup"), ("soy sauce", "tbsp"), ("vinegar", "tbsp"),
            ("lime juice", "tbsp"), ("vanilla extract", "tsp"), ("fish sauce", "tsp"), ("olive oil", "tbsp"),
            ("cream", "cup")]
_ML = {"cup": 240, "tbsp": 15, "tsp": 5}


def _fraction_text(f: Fraction) -> str:
    whole, rest = divmod(f.numerator, f.denominator)
    if not rest:
        return str(whole)
    frac = f"{rest}/{f.denominator}"
    return f"{whole} {frac}" if whole else frac


def _recipe(rng: random.Random, i: int) -> _Case:
    dish = _DISHES[(i * 7 + rng.randint(0, 3)) % len(_DISHES)]
    kind = ["scale", "oven", "total_time", "liquid_volume"][(i + i // 4) % 4]
    fmt = ["card", "numbered", "table", "notes"][(i // 2) % 4]
    base = rng.choice([2, 3, 4, 5, 6, 8])
    items = [(ing, rng.randrange(20, 905, 5)) for ing in rng.sample(_INGREDIENTS, k=rng.randint(3, 7))]
    if fmt == "table":
        context = f"{dish} — serves {base}\n| Ingredient | Grams |\n|---|---:|\n" + "\n".join(
            f"| {n} | {g} |" for n, g in items)
    elif fmt == "numbered":
        context = f"{dish} (for {base} people)\n" + "\n".join(f"{k + 1}) {g} g {n}" for k, (n, g) in enumerate(items))
    elif fmt == "notes":
        context = f"Grandma's notes on {dish}: feeds {base}. " + ", ".join(f"{n} {g}g" for n, g in items) + "."
    else:
        context = f"RECIPE CARD · {dish}\nServings: {base}\n" + "\n".join(f"- {n}: {g} g" for n, g in items)
    if kind == "scale":
        target = rng.choice([s for s in range(1, 25) if s != base])
        name, grams = rng.choice(items)
        exact = Fraction(grams * target, base)
        val = _half_up(exact)
        question = (f"I need to serve {target} instead of {base}. How many grams of {name} should I use? "
                    "Round to the nearest whole gram (halves round up). Reply with only the number of grams.")
        answers = [str(val), f"{val} g", f"{val}g", f"{val} grams"]
        floor_val = exact.numerator // exact.denominator
        wrongs = [str(floor_val if floor_val != val else val + 1), str(grams + (target - base) * 10)]
    elif kind == "oven":
        to_c = rng.random() < 0.6
        if to_c:
            f_temp = rng.randrange(250, 505, 5)
            val = _half_up(Fraction(f_temp - 32) * Fraction(5, 9))
            question = (f"The recipe says to bake at {f_temp} °F. What is that in Celsius, rounded to the nearest "
                        "degree (halves round up)? Reply with only the number.")
            answers = [str(val), f"{val} °C", f"{val}°C", f"{val} C"]
            wrongs = [str(_half_up(Fraction(f_temp, 2)) - 15) if _half_up(Fraction(f_temp, 2)) - 15 != val else str(val + 2),
                      str(val - 1)]
        else:
            c_temp = rng.randrange(120, 260, 5)
            val = _half_up(Fraction(c_temp) * Fraction(9, 5) + 32)
            question = (f"My oven only shows Fahrenheit. The recipe says {c_temp} °C. What is that in Fahrenheit, "
                        "rounded to the nearest degree (halves round up)? Reply with only the number.")
            answers = [str(val), f"{val} °F", f"{val}°F", f"{val} F"]
            wrongs = [str(c_temp * 2 + 30) if c_temp * 2 + 30 != val else str(val + 3), str(val + 1)]
    elif kind == "total_time":
        steps = []
        for _ in range(rng.randint(3, 7)):
            minutes = rng.choice([5, 10, 12, 15, 20, 25, 30, 40, 45, 50, 60, 75, 90, 120])
            steps.append(minutes)
        styles = []
        for m in steps:
            s = rng.randint(0, 2)
            if s == 0 or m < 60:
                styles.append(f"{m} min" if s != 1 else f"{m} minutes")
            elif s == 1:
                styles.append(f"{m // 60} h {m % 60} min" if m % 60 else f"{m // 60} h")
            else:
                styles.append(f"{m / 60:g} hours")
        verbs = ["soak", "simmer", "rest", "bake", "chill", "marinate", "knead", "proof", "roast", "steam"]
        plan = "\n".join(f"Step {k + 1}: {rng.choice(verbs)} for {t}" for k, t in enumerate(styles))
        context = f"{context}\n\nMethod timings:\n{plan}"
        total = sum(steps)
        question = ("If every step runs one after another with no overlap, how many minutes does the method take "
                    "in total? Reply with only the number of minutes.")
        answers = [str(total), f"{total} minutes", f"{total} min"]
        wrongs = [str(total - steps[-1]), str(total + 15)]
    else:
        chosen = rng.sample(_LIQUIDS, k=rng.randint(2, 5))
        amounts = [(n, u, Fraction(rng.choice([1, 2, 3, 4, 6]), rng.choice([1, 2, 4])) if u == "cup"
                    else Fraction(rng.randint(1, 6), rng.choice([1, 2]))) for n, u in chosen]
        listing = "\n".join(f"* {_fraction_text(a)} {u} {n}" for n, u, a in amounts)
        total = sum((a * _ML[u] for _, u, a in amounts), Fraction(0))
        val = _half_up(total)
        context = f"{context}\n\nLiquids:\n{listing}"
        question = ("Using 1 cup = 240 ml, 1 tbsp = 15 ml and 1 tsp = 5 ml, what is the total liquid volume? "
                    "Round to the nearest ml (halves round up). Reply with only the number of millilitres.")
        answers = [str(val), f"{val} ml", f"{val}ml", f"{val} mL"]
        alt = _half_up(sum((a * {"cup": 250, "tbsp": 15, "tsp": 5}[u] for _, u, a in amounts), Fraction(0)))
        wrongs = [str(alt if alt != val else val + 5), str(val - 15)]
    return _Case(kind, fmt, ("You are a kitchen assistant. Do the arithmetic exactly as asked.", context, question,
                             f"Okay, I have the {dish} recipe."), answers, wrongs)


# --------------------------------------------------------------------------- 5. inventory

_PRODUCTS = ["Café crème filter", "Tōkyō tote bag", "Ñandú desk lamp", "Straße bike kit", "Fjällräven-style pack",
             "Ελιά olive oil 1 l", "Smart plug mini", "Garden hose 15 m", "Merino socks", "Ceramic mug 330 ml",
             "Ładowarka USB-C 65 W", "Cast-iron skillet", "Yoga mat 6 mm", "Bamboo cutting board", "LED strip 5 m",
             "Thermos 0,75 l", "Notebook A5 dotted", "Hängematte (hammock)", "Wireless mouse", "Tea set 茶具"]
_WAREHOUSES = ["Rotterdam", "São Paulo", "Kraków", "Ōsaka", "Reykjavík", "Nairobi", "Montréal"]
_STATUSES = ["active", "backorder", "discontinued"]


def _inventory(rng: random.Random, i: int) -> _Case:
    size = rng.randint(6, 18) if i % 17 else rng.randint(40, 60)
    houses = rng.sample(_WAREHOUSES, k=rng.randint(2, 4))
    rows, skus = [], set()
    while len(rows) < size:
        sku = f"{rng.choice(['PK', 'ZX', 'MV', 'QL', 'RT', 'WB'])}{rng.randint(1000, 9999)}"
        if sku in skus:
            continue
        skus.add(sku)
        rows.append({"sku": sku, "name": rng.choice(_PRODUCTS), "warehouse": rng.choice(houses),
                     "qty": rng.randint(0, 480), "status": rng.choices(_STATUSES, weights=[6, 2, 1])[0]})
    fmt = ["json", "csv", "xml", "yaml", "log"][(i + 2) % 5]
    if fmt == "json":
        body = json.dumps(rows, ensure_ascii=False)
    elif fmt == "csv":
        body = "sku;name;warehouse;qty;status\n" + "\n".join(
            f"{r['sku']};{r['name']};{r['warehouse']};{r['qty']};{r['status']}" for r in rows)
    elif fmt == "xml":
        body = "<inventory>\n" + "\n".join(
            f'  <item sku="{r["sku"]}" warehouse="{r["warehouse"]}" status="{r["status"]}"><name>{r["name"]}</name>'
            f"<qty>{r['qty']}</qty></item>" for r in rows) + "\n</inventory>"
    elif fmt == "yaml":
        body = "\n".join(f"- sku: {r['sku']}\n  name: {r['name']}\n  warehouse: {r['warehouse']}\n"
                         f"  qty: {r['qty']}\n  status: {r['status']}" for r in rows)
    else:
        body = "\n".join(f"[stock] sku={r['sku']} wh={r['warehouse']} qty={r['qty']} status={r['status']} "
                         f"name=\"{r['name']}\"" for r in rows)
    context = f"Stock snapshot #{i:05d}-{rng.randint(10, 99)} ({len(rows)} rows):\n{body}"
    kind = ["count_filter", "max_qty", "sum_status", "lookup"][(i + i // 4) % 4]
    wh = rng.choice(houses)
    in_wh = [r for r in rows if r["warehouse"] == wh]
    if kind == "max_qty" and (not in_wh or sum(r["qty"] == max(x["qty"] for x in in_wh) for r in in_wh) > 1):
        kind = "count_filter"
    if kind == "count_filter":
        limit = rng.choice([25, 50, 100, 150, 200, 300])
        hits = sum(r["warehouse"] == wh and r["qty"] < limit and r["status"] != "discontinued" for r in rows)
        loose = sum(r["warehouse"] == wh and r["qty"] < limit for r in rows)
        question = (f"How many non-discontinued items in {wh} have qty below {limit}? "
                    "Reply with only the number.")
        answers = [str(hits)]
        wrongs = [str(loose if loose != hits else hits + 1), str(hits + 2)]
    elif kind == "max_qty":
        best = max(in_wh, key=lambda r: r["qty"])
        overall = max(rows, key=lambda r: r["qty"])
        question = f"Which SKU has the highest qty in the {wh} warehouse? Reply with only the SKU."
        answers = [best["sku"]]
        alt = overall["sku"] if overall["sku"] != best["sku"] else min(in_wh, key=lambda r: r["qty"])["sku"]
        wrongs = [alt if alt != best["sku"] else rows[0]["sku"] if rows[0]["sku"] != best["sku"] else rows[1]["sku"],
                  next(r["sku"] for r in rows if r["sku"] != best["sku"])]
    elif kind == "sum_status":
        status = rng.choice(["active", "backorder"])
        total = sum(r["qty"] for r in rows if r["status"] == status)
        question = f"What is the total qty across all warehouses for items with status {status}? Reply with only the number."
        answers = [str(total), f"{total:,}"]
        wrongs = [str(sum(r["qty"] for r in rows)) if sum(r["qty"] for r in rows) != total else str(total + 1),
                  str(total - 1)]
    else:
        target = rng.choice(rows)
        ask_wh = rng.random() < 0.5
        if ask_wh:
            question = f"In which warehouse is SKU {target['sku']} stocked? Reply with only the warehouse name."
            answers = [target["warehouse"]]
            wrongs = [w for w in houses if w != target["warehouse"]][:2] or ["Unknown"]
        else:
            question = f"What is the qty for SKU {target['sku']}? Reply with only the number."
            answers = [str(target["qty"])]
            wrongs = [str(target["qty"] + 1), str(target["qty"] + 10)]
    return _Case(kind, fmt, ("You answer inventory questions strictly from the snapshot provided.", context,
                             question, "Snapshot loaded."), answers, wrongs)


# --------------------------------------------------------------------------- 6. code tracing

_WORDS = ["Ærøskøbing", "naïve", "Straße", "façade", "Ελλάδα", "Ünïcödé", "smörgåsbord", "jalapeño",
          "Đà Nẵng", "kiełbasa", "résumé", "crème", "Mañana", "İstanbul", "Þórr", "piñata", "cañón", "Zürich"]
_TOKENS = ["kiwi", "fig", "plum", "date", "apple", "lime", "mango", "pear", "yuzu", "guava", "quince",
           "lychee", "sloe", "olive", "melon", "acai", "papaya", "jujube", "salak", "feijoa"]


def _code(rng: random.Random, i: int) -> _Case:
    kind = ["loop_sum", "string_ops", "sort_key", "char_count", "collatz", "comprehension"][(i + i // 6) % 6]
    fmt = ["fenced", "plain", "repl", "review"][(i // 5) % 4]
    extra = []
    if kind == "loop_sum":
        a, b = rng.randint(-20, 30), rng.randint(40, 160)
        k, m = rng.randint(2, 9), rng.randint(1, 7)
        code = (f"total = 0\nfor x in range({a}, {b}):\n    if x % {k} == 0:\n        total += x * {m}\n"
                "print(total)")
        val = 0
        for x in range(a, b):
            if x % k == 0:
                val += x * m
        answers = [str(val)]
        incl = val + (b * m if b % k == 0 else 0)
        extra = [str(incl) if incl != val else str(val + m * k), str(val - m * k)]
    elif kind == "string_ops":
        w = rng.choice(_WORDS) + rng.choice(["", "-", "_", " "]) + rng.choice(_TOKENS)
        n = rng.randint(2, len(w))
        op = rng.choice(["upper", "lower", "title", "swapcase"])
        step = rng.choice([1, -1, 2])
        code = f's = "{w}"\nprint(s[::{step}].{op}()[:{n}])'
        val = getattr(w[::step], op)()[:n]
        answers = [val]
        extra = [getattr(w[::step], op)()[:n - 1] or "''", getattr(w[::step], op)()[1:n + 1], w[:n] + "!"]
    elif kind == "sort_key":
        words = rng.sample(_TOKENS, k=rng.randint(4, 8))
        by = rng.choice(["len_then_alpha", "last_char", "reverse_alpha"])
        if by == "len_then_alpha":
            key, keysrc, rev = (lambda s: (len(s), s)), "lambda s: (len(s), s)", False
        elif by == "last_char":
            key, keysrc, rev = (lambda s: (s[-1], s)), "lambda s: (s[-1], s)", False
        else:
            key, keysrc, rev = (lambda s: s), "lambda s: s", True
        code = f"words = {words!r}\nprint(sorted(words, key={keysrc}, reverse={rev})[:3])"
        res = sorted(words, key=key, reverse=rev)[:3]
        answers = [repr(res), repr(res).replace(", ", ","), json.dumps(res)]
        extra = [repr(sorted(words)[:3]) if sorted(words)[:3] != res else repr(res[::-1]), repr(res[1:] + res[:1])]
    elif kind == "char_count":
        text = " ".join(rng.sample(_TOKENS + _WORDS, k=rng.randint(2, 5)))
        code = (f'text = "{text}"\ncounts = {{}}\nfor ch in text.replace(" ", ""):\n'
                "    counts[ch] = counts.get(ch, 0) + 1\nbest = max(sorted(counts), key=counts.get)\n"
                "print(best, counts[best])")
        counts = Counter(text.replace(" ", ""))
        best = min(counts, key=lambda ch: (-counts[ch], ch))
        answers = [f"{best} {counts[best]}"]
        others = [ch for ch in sorted(counts) if ch.casefold() != best.casefold()]
        extra = [f"{best} {counts[best] + 1}", f"{others[0]} {counts[others[0]]}" if others else f"{best} 0"]
    elif kind == "collatz":
        start = rng.randint(6, 9999)
        code = (f"n, steps = {start}, 0\nwhile n != 1:\n    n = n // 2 if n % 2 == 0 else 3 * n + 1\n"
                "    steps += 1\nprint(steps)")
        n, steps = start, 0
        while n != 1:
            n = n // 2 if n % 2 == 0 else 3 * n + 1
            steps += 1
        answers = [str(steps)]
        extra = [str(steps + 1), str(steps - 1)]
    else:
        nums = [rng.randint(-30, 60) for _ in range(rng.randint(6, 14))]
        d, mul, tail = rng.randint(2, 5), rng.randint(2, 4), rng.randint(2, 4)
        code = f"nums = {nums}\nprint([n * {mul} for n in nums if n % {d} != 0][-{tail}:])"
        res = [x * mul for x in nums if x % d != 0][-tail:]
        answers = [repr(res), repr(res).replace(", ", ",")]
        full = [x * mul for x in nums][-tail:]
        extra = [repr(full) if full != res else repr(res[::-1]) if res[::-1] != res else repr(res + [0]),
                 repr(res[:-1])]
    if fmt == "fenced":
        context = f"```python\n{code}\n```"
    elif fmt == "plain":
        context = "Snippet:\n" + "\n".join("    " + line for line in code.splitlines())
    elif fmt == "repl":
        context = "Paste from a script file (Python 3.12):\n" + code
    else:
        context = f"Code review #{i:04d}: the author claims this is deterministic.\n```py\n{code}\n```"
    question = ("What exactly does this print? Reply with only the printed output, no quotes or explanation.")
    return _Case(kind, fmt, ("You trace Python 3 code precisely.", context, question, "I can see the code."),
                 answers, extra)


# --------------------------------------------------------------------------- assembly

_BUILDERS = {
    "invoice_reconciliation": _invoice,
    "meeting_scheduler": _schedule,
    "support_ticket_triage": _triage,
    "recipe_scaling": _recipe,
    "inventory_lookup": _inventory,
    "python_output_trace": _code,
}

_UNIQUE_RETRIES = 50


def _wrong_for(case: _Case, which: int) -> str:
    accepted = {_norm(a) for a in case.answers}
    pool = case.wrongs[which:] + case.wrongs[:which]
    for w in pool:
        if isinstance(w, str) and w.strip() and _norm(w) not in accepted:
            return w
    return f"{case.answers[0]} (unverified)"


def _records(slug: str, i: int, case: _Case) -> tuple[dict, dict, dict]:
    system, context, question, ack = case.prompt_messages
    rng = random.Random(f"{slug}:shape:{i}")
    messages = _conversation(rng, i, system, context, question, ack)
    trace_id = f"{slug}-{i:04d}"
    metadata = {"expected_answers": list(case.answers), "application": slug, "scenario": case.kind,
                "format": case.fmt, "case_index": i}
    latency = 380 + (i * 37) % 140

    def build(final: str) -> dict:
        return {
            "trace_id": trace_id,
            "messages": [*copy.deepcopy(messages), {"role": "assistant", "content": final}],
            "metadata": copy.deepcopy(metadata),
            "latency_ms": latency,
            "tags": [slug, case.kind],
        }

    right = case.answers[i % len(case.answers)]
    corrected = build(right)
    baseline = build(_wrong_for(case, 0)) if i % 5 == 0 else build(right)
    regressed = build(_wrong_for(case, 1)) if i % 11 == 1 and i % 5 != 0 else copy.deepcopy(corrected)
    return baseline, corrected, regressed


def _user_signature(record: dict) -> tuple[str, ...]:
    return tuple(" ".join(m["content"].split()) for m in record["messages"] if m["role"] == "user")


def datasets(n: int) -> dict[str, list[tuple[dict, dict, dict]]]:
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError("n must be a positive integer.")
    out: dict[str, list[tuple[dict, dict, dict]]] = {}
    for slug, builder in _BUILDERS.items():
        seen: set = set()
        rows = []
        for i in range(n):
            for attempt in range(_UNIQUE_RETRIES):
                case = builder(random.Random(f"{slug}:{i}:{attempt}"), i)
                triple = _records(slug, i, case)
                sig = _user_signature(triple[0])
                if sig not in seen:
                    break
            else:
                raise RuntimeError(f"Could not make a unique prompt for {slug} case {i}.")
            seen.add(sig)
            rows.append(triple)
        out[slug] = rows
    return out


# --------------------------------------------------------------------------- self-check


def _final(record: dict) -> str:
    return record["messages"][-1]["content"]


def _passes(record: dict) -> bool:
    return _norm(_final(record)) in {_norm(a) for a in record["metadata"]["expected_answers"]}


def self_check(n: int) -> dict:
    data = datasets(n)
    assert len(data) == 6 and all(k.isascii() and k == k.lower() for k in data)
    summary = {}
    for slug, rows in data.items():
        assert len(rows) == n
        ids, finals_sig = set(), set()
        for i, (base, corr, reg) in enumerate(rows):
            for rec in (base, corr, reg):
                json.loads(json.dumps(rec, ensure_ascii=False))
                assert rec["messages"][-1]["role"] == "assistant" and _final(rec).strip()
                assert any(m["role"] == "user" for m in rec["messages"])
            assert base["trace_id"] == corr["trace_id"] == reg["trace_id"]
            assert base is not corr and corr is not reg and base["messages"] is not corr["messages"]
            assert base["messages"][:-1] == corr["messages"][:-1] == reg["messages"][:-1]
            assert _passes(base) == (i % 5 != 0), (slug, i)
            assert _passes(corr), (slug, i)
            regress = i % 11 == 1 and i % 5 != 0
            assert _passes(reg) == (not regress), (slug, i)
            if not regress:
                assert reg == corr
            ids.add(base["trace_id"])
            finals_sig.add(_user_signature(base))
        assert len(ids) == n and len(finals_sig) == n
        summary[slug] = {
            "cases": n,
            "baseline_pass": sum(_passes(r[0]) for r in rows),
            "corrected_pass": sum(_passes(r[1]) for r in rows),
            "regressed_pass": sum(_passes(r[2]) for r in rows),
            "scenarios": dict(Counter(r[1]["metadata"]["scenario"] for r in rows)),
            "formats": dict(Counter(r[1]["metadata"]["format"] for r in rows)),
            "turn_shapes": dict(Counter(sum(m["role"] == "user" for m in r[0]["messages"]) for r in rows)),
            "distinct_answers": len({_norm(_final(r[1])) for r in rows}),
            "max_prompt_chars": max(sum(len(m["content"]) for m in r[0]["messages"][:-1]) for r in rows),
        }
    return summary


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    print(json.dumps(self_check(count), ensure_ascii=False, indent=1))
