"""Dialogue agent: turns a free-text message into a structured `Parsed` object.

Two understanding paths share one output schema:

* `rule_parse`  - deterministic regex/keyword parser. Always available, free,
                  and used as the fallback when the LLM is down or returns junk.
* `llm_parse`   - LLM extraction with strict validation. Better at paraphrase.

Safety rules that the LLM can never override:
  1. Order confirmation / cancellation is decided by the rule parser only
     (a vague "sounds good, but spicier" must never place an order).
  2. Any allergy the rules detect is always applied, even if the LLM missed it.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from ..filters import canonicalize_allergens
from ..llm import LLMClient, LLMError
from ..schemas import Dish, Parsed, Session, Update

INTENTS = {
    "greet", "thanks", "recommend", "more", "update_context", "reset", "select_dish", "confirm",
    "decline", "favorite", "feedback", "show_favorites", "show_history", "weather_query", "other",
}
FIELDS = {"city", "diet", "allergies", "dislikes", "budget", "max_spice", "cuisines", "needs",
          "address", "payment"}
NEED_TAGS = ["hot_served", "cold_served", "light", "healthy", "comfort", "spicy", "filling", "sweet",
             "soup", "snack", "quick", "protein"]
CUISINES = {"chinese": "Chinese", "italian": "Italian", "indian": "Indian", "continental": "Continental",
            "desi": "Indian", "thai": "Thai", "japanese": "Japanese", "mexican": "Mexican",
            "mediterranean": "Mediterranean", "south indian": "South Indian", "street food": "Street Food",
            "dessert": "Dessert", "desserts": "Dessert", "beverage": "Beverage", "beverages": "Beverage"}
_CUISINE_RE = (r"\b(south indian|street food|chinese|italian|indian|continental|desi|thai|japanese|mexican|"
               r"mediterranean|desserts?|beverages?)\b")

CONFIRM_WORDS = {"yes", "yeah", "yep", "yup", "ok", "okay", "sure", "confirm", "confirmed", "please",
                 "go", "ahead", "place", "it", "proceed", "absolutely", "definitely", "do"}
DECLINE_WORDS = {"no", "nope", "nah", "cancel", "stop", "never", "mind", "nevermind", "dont", "don't",
                 "not", "now", "leave", "it", "forget", "abort", "skip", "the", "order", "this", "please",
                 "thanks", "thank", "you"}

DECLINE_TRIGGERS = {"no", "nope", "nah", "cancel", "stop", "never", "nevermind", "dont", "don't", "not",
                    "forget", "abort", "skip", "leave"}

WANT_PATTERN = (r"\b(chicken|mutton|prawns?|lamb|fish|paneer|pasta|pizza|noodles?|biryani|rice|khichdi|"
                r"oats|salad|lassi|rolls?|momos?|manchow)\b")

SESSION_RE = re.compile(
    r"\b(today|tonight|for now|this time|right now|this once|for this meal|at the moment|"
    r"for lunch|for dinner|for breakfast)\b")
IDENTITY_RE = re.compile(
    r"\b(i am|i'm|im|i eat|i follow|i'm a|i am a|as a|my diet is|strictly|i only eat|i always eat)\b")
_STOP_ITEMS = {"any", "the", "some", "of", "a", "an", "all", "food", "foods", "things", "stuff"}
_BOUNDARY = re.compile(r"[.;!?]|\bbut\b|\bhowever\b|,\s*and i\b|\band i\b|,\s*i\b|\bso\b|\bbecause\b|\bwhile\b")


# ------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------
def _items(chunk: str) -> List[str]:
    """'peanuts, shellfish and onions please' -> ['peanuts','shellfish','onions']"""
    chunk = _BOUNDARY.split(chunk)[0]
    chunk = re.sub(r"\b(please|too|at all|in it|in my food|thanks)\b", " ", chunk)
    out = []
    for raw in re.split(r",|/|&|\band\b|\bor\b", chunk):
        words = [w for w in re.findall(r"[a-z'-]+", raw) if w not in _STOP_ITEMS]
        if words and len(words) <= 3:
            out.append(" ".join(words))
    return out


def _span(m: "re.Match", group: int) -> str:
    """Exact text a match really consumed: the trigger words plus only the items before a boundary."""
    head = _BOUNDARY.split(m.group(group))[0]
    return m.string[m.start(): m.start(group)] + head


_CITY_TRAIL = {"and", "but", "it", "its", "so", "i", "my", "with", "want", "need", "feeling", "feel",
               "today", "now", "right", "since", "where", "because", "please", "though", "tonight"}


def _extract_city(text: str) -> Optional[str]:
    pat = re.compile(
        r"\b(?:i(?:'m| am)\s+(?:now\s+|currently\s+)?(?:in|at|from)|im in|i live in|living in|located in|"
        r"currently in|now in|weather in|moved to|shifted to|travel(?:l)?ing to|visiting|staying in|"
        r"based in|city is|city:)\s+"
        r"([A-Za-z][A-Za-z\-]*(?:\s[A-Za-z][A-Za-z\-]*){0,2})"
        r"(?=[,.!?;:]|\s+(?:and|but|it|its|it's|so|i|my|feeling|feel|want|need|with|today|now|right|since|"
        r"where|because|please|though|tonight)\b|$)",
        re.I,
    )
    block = {"the", "a", "an", "mood", "love", "need", "want", "hurry", "rush", "bed", "no", "not", "so",
             "very", "really", "office", "home", "work", "class", "meeting", "too", "just", "feeling"}
    for m in pat.finditer(text):
        words = m.group(1).split()
        while words and words[-1].lower() in _CITY_TRAIL:  # drop trailing connector words
            words.pop()
        if not words or words[0].lower() in block:
            continue
        return " ".join(words).title()
    return None


def _extract_budget(low: str) -> Tuple[Optional[str], Optional[int]]:
    """Returns ('clear', None), ('set', amount) or (None, None)."""
    if re.search(r"\b(no budget|any budget|forget (about )?(the )?budget|ignore (the )?budget|"
                 r"budget (doesn'?t|does not) matter|don'?t care about (the )?budget|remove (the )?budget|"
                 r"without (a )?budget|no price limit|no limit)\b", low):
        return "clear", None
    unit_guard = r"(?!\s*(?:min|mins|minutes|hour|hours|hrs|kcal|cal|calories|g\b|gm|%|°|degrees|c\b))"
    pats = [
        r"(?:budget|under|below|within|upto|up to|max(?:imum)?|less than|at most|not more than|around|"
        r"about|roughly|approx(?:imately)?)\D{0,15}?(?:₹|rs\.?|inr)?\s?(\d{2,5})\b" + unit_guard,
        r"(?:₹|rs\.?|inr)\s?(\d{2,5})\b",
        r"\b(\d{2,5})\s?(?:rs|rupees|inr|₹)",
        r"\bmake it (\d{2,5})\b" + unit_guard,
    ]
    for p in pats:
        m = re.search(p, low)
        if m and int(m.group(1)) >= 30:
            return "set", int(m.group(1))
    return None, None


# ------------------------------------------------------------------------------
# context update extraction
# ------------------------------------------------------------------------------
def extract_updates(text: str) -> List[Update]:
    low = text.lower()
    ups: List[Update] = []
    session_scope = bool(SESSION_RE.search(low))
    scope_default = "session" if session_scope else "saved"
    rest = low

    # --- city (case-sensitive-ish, uses original text)
    city = _extract_city(text)
    if city:
        ups.append(Update("city", "set", city, "saved"))

    # --- allergies: removals first, then additions
    for m in re.finditer(r"(?:no longer|not|isn'?t|am not|i'?m not)\s+allergic to\s+([a-z ,/&'-]{2,60})", rest):
        for it in _items(m.group(1)):
            for canon in canonicalize_allergens(it):
                ups.append(Update("allergies", "remove", canon, scope_default))
        rest = rest.replace(_span(m, 1), " ")
    if re.search(r"lactose[\s-]*intoleran", rest):
        ups.append(Update("allergies", "add", "dairy", "saved"))
        rest = re.sub(r"lactose[\s-]*intoleran\w*", " ", rest)
    if re.search(r"gluten[\s-]*intoleran|celiac|coeliac", rest):
        ups.append(Update("allergies", "add", "gluten", "saved"))
        rest = re.sub(r"gluten[\s-]*intoleran\w*|celiac|coeliac", " ", rest)
    for m in re.finditer(
        r"(?:allergic to|allergy to|allergies to|allergies:?|allergy:?|intoleran(?:t|ce) to|"
        r"can'?t eat|cannot eat|can'?t have|cannot have)\s*([a-z ,/&'-]{2,60})", rest):
        for it in _items(m.group(1)):
            for canon in canonicalize_allergens(it):
                ups.append(Update("allergies", "add", canon, "saved"))
        rest = rest.replace(_span(m, 1), " ")
    for m in re.finditer(r"\b(dairy|gluten|nut|peanut|egg|soy|shellfish)[\s-]free\b", rest):
        ups.append(Update("allergies", "add", canonicalize_allergens(m.group(1))[0], "session"))
        rest = rest.replace(m.group(0), " ")

    # --- dislikes / spice dislikes
    for m in re.finditer(
        r"(don'?t like|do not like|dislike|hate|can'?t stand|cannot stand|not a fan of|avoid|skip|without)"
        r"\s+([a-z ,/&'-]{2,40})", rest):
        verb = m.group(1)
        saved = verb in ("don't like", "dont like", "do not like", "dislike", "hate", "can't stand",
                         "cant stand", "cannot stand", "not a fan of") and not session_scope
        for it in _items(m.group(2)):
            if re.search(r"\b(spicy|spice|chilli|chili)\b", it):
                ups.append(Update("max_spice", "set", 0, "saved" if saved else "session"))
            elif it in ("it", "this", "that", "these", "those", "them", "any of these", "any"):
                continue
            else:
                ups.append(Update("dislikes", "add", it, "saved" if saved else "session"))
        rest = rest.replace(_span(m, 2), " ")

    # --- diet
    ups.extend(_diet_updates(rest))
    rest = re.sub(r"\bnon[\s-]?veg(?:etarian)?\b|\bvegetarian\b|\bvegan\b|\beggetarian\b|\bveggie\b", " ", rest)

    # --- budget
    kind, amount = _extract_budget(rest)
    if kind == "clear":
        ups.append(Update("budget", "clear", None, "session"))
    elif kind == "set":
        ups.append(Update("budget", "set", amount, "session"))

    # --- spice level
    spice_scope = "session" if session_scope else "saved"
    if re.search(r"\b(not too spicy|less spicy|mildly spicy|low spice|light spice|mild spice|mild food)\b", rest):
        ups.append(Update("max_spice", "set", 1, spice_scope if IDENTITY_RE.search(rest) else "session"))
        rest = re.sub(r"\b(not too spicy|less spicy|mildly spicy|low spice|light spice|mild spice|mild food)\b", " ", rest)
    elif re.search(r"\b(not spicy|no spice|non[\s-]?spicy|without spice|zero spice|no chilli|no chili|no spicy)\b", rest):
        ups.append(Update("max_spice", "set", 0, "session"))
        rest = re.sub(r"\b(not spicy|no spice|non[\s-]?spicy|without spice|zero spice|no chilli|no chili|no spicy)\b", " ", rest)
    elif re.search(r"\bmedium[\s-]spic", rest):
        ups.append(Update("max_spice", "set", 2, "session"))
    elif re.search(r"\b(very spicy|extra spicy|fiery|extremely spicy|bring the heat|as spicy as)\b", rest):
        ups.append(Update("max_spice", "clear", None, "session"))

    # --- cuisines
    if re.search(r"\b(any cuisine|any kind|anything is fine|all cuisines|surprise me|no preference)\b", rest):
        ups.append(Update("cuisines", "clear", None, "session"))
    else:
        wanted = [CUISINES[w] for w in re.findall(_CUISINE_RE, rest)]
        if wanted:
            ups.append(Update("cuisines", "set", sorted(set(wanted)), "session"))

    # --- specific foods asked for (soft preference, boosts ranking)
    wants = sorted({w for w in re.findall(WANT_PATTERN, rest)})
    if wants:
        ups.append(Update("wants", "set", wants, "session"))

    # --- needs (what the user feels like eating)
    needs = _extract_needs(rest)
    if needs:
        ups.append(Update("needs", "set", needs, "session"))

    # --- delivery details
    m = re.search(r"(?:deliver(?:y)?(?: it)? (?:to|at)|my address is|ship to)\s+(.+?)(?:[.!?]|$)", text, re.I)
    if m:
        ups.append(Update("address", "set", m.group(1).strip(), "saved"))
    m = re.search(r"\bpay(?:ing)?(?: (?:by|with|via|using))?\s+(upi|cash on delivery|cod|cash)\b", low)
    if m:
        label = "UPI (Simulated)" if m.group(1) == "upi" else "Cash on Delivery (Simulated)"
        ups.append(Update("payment", "set", label, "saved"))
    return ups


def _diet_updates(rest: str) -> List[Update]:
    ups: List[Update] = []
    session_scope = bool(SESSION_RE.search(rest))
    identity = bool(IDENTITY_RE.search(rest))
    scope = "saved" if (identity and not session_scope) else "session"
    txt = re.sub(r"\b(?:vegeterian|vegitarian)\b", "vegetarian", rest)
    m = re.search(r"\b(?:not|no longer|isn'?t|aren'?t|am not|i'?m not|im not)\s+(?:a\s+|strictly\s+|strict\s+|pure\s+)?"
                  r"(?:vegetarian|vegan|veg)\b", txt)
    if m:
        ups.append(Update("diet", "clear", None, scope))
        txt = txt.replace(m.group(0), " ")
    if re.search(r"\bnon[\s-]?veg(?:etarian)?\b", txt):
        ups.append(Update("diet", "set", "non_veg", scope))
        return ups
    # Mentioning egg in a complaint or exclusion is not permission to serve it.
    allows_egg = re.search(
        r"\beggetarian\b|\b(?:vegetarian|veg)\s*(?:\+|with|and)\s+eggs?\b|"
        r"\b(?:i\s+)?(?:eat|allow|include)\s+eggs?\b|\beggs?\s+(?:is|are)\s+(?:ok|okay|fine|allowed)\b", txt)
    excludes_egg = re.search(
        r"\b(?:no|not|without|avoid|skip|exclude|never|don'?t(?:\s+\w+)?|do not(?:\s+\w+)?)\s+eggs?\b|\begg[- ]free\b", txt)
    if allows_egg and not excludes_egg and "vegan" not in txt:
        ups.append(Update("diet", "set", "eggetarian", scope))
        return ups
    if re.search(r"\bvegan\b", txt):
        ups.append(Update("diet", "set", "vegan", scope))
        return ups
    if re.search(r"\bvegetarian\b|\bpure veg\b|\bveg food\b|\bveggie\b|\bi don'?t eat (meat|non[\s-]?veg)\b|"
                 r"\b(?:i am|i'm|im|only|just|strictly|strict)\s+(?:a\s+)?veg\b", txt):
        ups.append(Update("diet", "set", "vegetarian", scope))
        return ups
    neg_meat = re.search(r"(?:\bno|\bnot|without|avoid|skip|never|don'?t (?:eat|want|like)|hate)\s+(?:any\s+)?"
                         r"(?:chicken|mutton|meat|prawns?|lamb|fish)\b", txt)
    if not neg_meat and re.search(r"\b(chicken|mutton|meat|prawns?|lamb)\b", txt):
        ups.append(Update("diet", "set", "non_veg", scope if identity else "session"))
    return ups


def _extract_needs(rest: str) -> List[str]:
    needs: List[str] = []
    txt = rest
    if re.search(r"\b(freezing|chilly|shivering|cold outside|it'?s (?:so |very |really |too )?cold|"
                 r"cold weather|winter)\b", txt):
        needs.append("hot_served")
        txt = re.sub(r"\b(freezing|chilly|shivering|cold outside|it'?s (?:so |very |really |too )?cold|"
                     r"cold weather|winter)\b", " ", txt)
    if re.search(r"\b(sweating|boiling|heat ?wave|so hot|too hot|very hot|really hot|hot outside|"
                 r"hot weather|summer|scorching)\b", txt):
        needs.append("cold_served")
        txt = re.sub(r"\b(sweating|boiling|heat ?wave|so hot|too hot|very hot|really hot|hot outside|"
                     r"hot weather|summer|scorching)\b", " ", txt)
    table = [
        ("hot_served", r"\b(hot|warm|steaming|piping)\b"),
        ("cold_served", r"\b(cold|chilled|chill|cool|cooling|refreshing|icy)\b"),
        ("light", r"\blight\b|\bnot heavy\b"),
        ("healthy", r"\bhealth(?:y|ier)\b|\bdiet\b|\blow[\s-]cal(?:orie)?s?\b"),
        ("comfort", r"\bcomfort(?:ing)?\b|\bcozy\b|\bcosy\b|\bhomely\b|\bsoul food\b|\b(?:sad|stressed|tired|"
                    r"gloomy|homesick|low|down)\b"),
        ("filling", r"\bfilling\b|\bheavy\b|\bhungry\b|\bstarving\b|\bhearty\b|\bbig meal\b"),
        ("soup", r"\bsoups?\b"),
        ("snack", r"\bsnacks?\b|\bquick bite\b"),
        ("quick", r"\bquick(?:ly)?\b|\bfast\b|\bin a hurry\b"),
        ("protein", r"\bprotein\b"),
        ("sweet", r"\bsweet\b|\bdessert\b"),
        ("spicy", r"\bspicy\b|\bspice\b|\bchatpata\b"),
    ]
    for tag, pat in table:
        if tag not in needs and re.search(pat, txt):
            needs.append(tag)
    return needs


# ------------------------------------------------------------------------------
# dish references ("the second one", "paneer bowl")
# ------------------------------------------------------------------------------
_ORD = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2, "last": -1}
_NAME_STOP = {"and", "with", "the", "a", "of", "veg"}


def resolve_dish_ref(
    text: Optional[str], last_shown: List[str], catalog: Dict[str, Dish]
) -> Tuple[Optional[str], List[str], Optional[str]]:
    """Returns (dish_id, ambiguous_ids, problem). `problem` explains a failed ordinal."""
    low = (text or "").lower()
    m = re.search(r"\b(first|1st|second|2nd|third|3rd|last)\b", low) or None
    num = re.search(r"\b(?:option|number|no\.?|#)\s*([1-9])\b", low)
    if m or num:
        idx = _ORD[m.group(1)] if m else int(num.group(1)) - 1
        if not last_shown:
            return None, [], "I haven't shown any options yet."
        try:
            return last_shown[idx], [], None
        except IndexError:
            return None, [], f"I only showed {len(last_shown)} option(s)."
    best_hit, best = 0, []
    for d in catalog.values():
        toks = [t for t in re.findall(r"[a-z]+", d.name.lower()) if t not in _NAME_STOP]
        hit = sum(1 for t in toks if re.search(rf"\b{t}s?\b", low))
        if hit > best_hit:
            best_hit, best = hit, [d.id]
        elif hit == best_hit and hit > 0:
            best.append(d.id)
    if best_hit == 0:
        if len(last_shown) == 1:
            return last_shown[0], [], None
        return None, [], None
    if len(best) == 1:
        return best[0], [], None
    shown = [b for b in best if b in last_shown]
    if len(shown) == 1:
        return shown[0], [], None
    return None, (shown or best), None


# ------------------------------------------------------------------------------
# rule-based intent parser
# ------------------------------------------------------------------------------
_RECOMMEND_RE = re.compile(
    r"\b(recommend|suggest|suggestion|what (?:should|can|shall) i (?:eat|have|order)|what to eat|something|"
    r"mood for|show me|give me|what about|how about|can i get|i'd love|want|need|"
    r"anything|hungry|craving|feel like|feeling like|i want|i need|i'd like|looking for|options|ideas|"
    r"lunch|dinner|breakfast|snack|meal|food|eat|dish)\b")


def rule_parse(text: str) -> Parsed:
    t = text.strip()
    low = t.lower()
    words = re.findall(r"[a-z']+", low)
    p = Parsed(source="rules", dish_ref=t)

    if words and len(words) <= 6 and all(w in CONFIRM_WORDS for w in words):
        p.intent = "confirm"
        return p
    if words and len(words) <= 6 and all(w in DECLINE_WORDS for w in words) and \
            set(words) & DECLINE_TRIGGERS:
        p.intent = "decline"
        return p
    if re.fullmatch(r"(thanks|thank you|thx|ty|thank you so much)[.! ]*", low):
        p.intent = "thanks"
        return p
    if len(words) <= 3 and re.match(r"(hi|hello|hey|namaste|hii|good (morning|evening|afternoon))\b", low):
        p.intent = "greet"
        return p
    if re.search(r"\b(reset|start over|start afresh|new session|clear (everything|my session)|forget everything)\b", low):
        p.intent = "reset"
        return p
    if re.search(r"order history|my orders|past orders|previous orders|what did i order", low):
        p.intent = "show_history"
        return p
    if re.search(r"\b(show|list|see|view|what are|what're|my)\b.*\bfavou?rites?\b", low) and not \
            re.search(r"\b(add|save|mark|put)\b", low):
        p.intent = "show_favorites"
        return p
    if re.search(r"\b(add|save|mark|put)\b.*\bfavou?rites?\b|\bfavou?rite (it|this|that)\b", low):
        p.intent = "favorite"
        return p
    m = re.search(r"(\d)\s*(?:/\s*5|out of 5|stars?)\b", low) or re.search(r"\brate\b.*?\b([1-5])\b", low)
    if m:
        p.intent, p.rating, p.comment = "feedback", max(1, min(5, int(m.group(1)))), t
        return p
    if re.search(r"\b(loved|enjoyed|really liked|was great|was delicious|was amazing|was yummy)\b", low):
        p.intent, p.rating, p.comment = "feedback", 5, t
        return p
    if re.search(r"\b(hated|was awful|was terrible|was bad|didn'?t enjoy|was disappointing|didn'?t like (?:it|the))\b", low):
        p.intent, p.rating, p.comment = "feedback", 1, t
        return p
    if re.search(r"\b(order|i'?ll take|i will take|i'?ll have|i will have|let'?s go with|lets go with|"
                 r"go with|go for|get me|buy|place an order)\b", low) and not \
            re.search(r"\b(don'?t|do not|cancel)\b.*\border\b", low):
        p.intent = "select_dish"
        return p
    if re.search(r"something else|show more|more options|other options|another (one|option)|different (one|option)|"
                 r"anything else|none of (these|them)|not (these|those)|don'?t like (these|any of these)|"
                 r"try again|something different", low):
        p.intent = "more"
        p.updates = extract_updates(t)
        return p

    p.updates = extract_updates(t)
    if re.search(r"\bweather\b", low) and not re.search(r"\b(recommend|suggest|eat|food|meal|hungry)\b", low):
        p.intent = "weather_query"
    elif _RECOMMEND_RE.search(low) or any(u.field in ("needs", "cuisines", "wants") for u in p.updates):
        p.intent = "recommend"
    elif p.updates:
        p.intent = "update_context"
    else:
        p.intent = "other"
    return p


# ------------------------------------------------------------------------------
# LLM parser
# ------------------------------------------------------------------------------
_SYSTEM = f"""You are the Dialogue agent of MoodMunch, a food recommendation assistant.
Read the user's latest message and return ONLY a JSON object:
{{"intent": one of {sorted(INTENTS)},
 "updates": [{{"field": one of {sorted(FIELDS)}, "op": "set"|"add"|"remove"|"clear", "value": ..., "scope": "saved"|"session"}}],
 "dish_ref": string or null,   // how the user refers to a dish ("the second one", "paneer bowl")
 "rating": integer 1-5 or null}}
Rules:
- "recommend": user wants meal suggestions. "update_context": only changes constraints. "more": wants different options.
- Allergies/diet/dislikes stated as lasting facts -> scope "saved". Words like "today", "for now", "this time" -> "session".
- budget/cuisines/needs/max_spice are session scope. budget is an integer in rupees; max_spice is 0-3.
- diet values: vegan | vegetarian | eggetarian | non_veg. allergies are single words like peanut, dairy, gluten, shellfish.
- needs values from: {NEED_TAGS}. hot_served = wants a hot dish, cold_served = wants a cold/cooling dish.
- cuisines are capitalised names such as Chinese, Italian, Indian.
- If the user says yes/no to an order, intent is "confirm" or "decline". Never invent updates the user did not state.
"""


def _validate_llm(d: Dict) -> Parsed:
    intent = d.get("intent") if d.get("intent") in INTENTS else "other"
    ups: List[Update] = []
    for u in d.get("updates") or []:
        if not isinstance(u, dict) or u.get("field") not in FIELDS or u.get("op") not in ("set", "add", "remove", "clear"):
            continue
        f, op, val = u["field"], u["op"], u.get("value")
        scope = u.get("scope") if u.get("scope") in ("saved", "session") else "session"
        if f == "budget" and op == "set":
            try:
                val = int(float(str(val).replace("₹", "").replace(",", "")))
            except ValueError:
                continue
        elif f == "max_spice" and op == "set":
            try:
                val = max(0, min(3, int(val)))
            except (TypeError, ValueError):
                continue
        elif f == "diet" and op == "set":
            if val not in ("vegan", "vegetarian", "eggetarian", "non_veg"):
                continue
        elif f == "needs" and op == "set":
            val = [v for v in (val if isinstance(val, list) else [val]) if v in NEED_TAGS]
            if not val:
                continue
        elif f == "cuisines" and op == "set":
            val = [CUISINES.get(str(v).lower(), str(v).title()) for v in (val if isinstance(val, list) else [val])]
        elif f == "allergies" and op in ("add", "remove"):
            vals = [val] if not isinstance(val, list) else val
            for v in vals:
                for canon in canonicalize_allergens(str(v)):
                    ups.append(Update(f, op, canon, "saved" if op == "add" else scope))
            continue
        elif f in ("dislikes",) and op in ("add", "remove"):
            vals = [val] if not isinstance(val, list) else val
            for v in vals:
                ups.append(Update(f, op, str(v).lower().strip(), scope))
            continue
        ups.append(Update(f, op, val, scope))
    rating = d.get("rating")
    rating = max(1, min(5, int(rating))) if isinstance(rating, (int, float)) else None
    return Parsed(intent=intent, updates=ups, dish_ref=d.get("dish_ref"), rating=rating, source="llm")


def llm_parse(text: str, session: Session, last_shown_names: List[str], llm: LLMClient) -> Parsed:
    shown = "; ".join(f"{i + 1}. {n}" for i, n in enumerate(last_shown_names)) or "none"
    user = (f"Current context: {session.ctx.summary()}\nPending order: {bool(session.pending_order)}\n"
            f"Options last shown: {shown}\nUser message: {text}")
    return _validate_llm(llm.complete_json(_SYSTEM, user, max_tokens=350, temperature=0.0))


def parse_message(text: str, session: Session, catalog: Dict[str, Dish], llm: Optional[LLMClient]) -> Parsed:
    rules = rule_parse(text)
    if llm is None or not llm.enabled:
        return rules
    # Deterministic gates: never delegated to the LLM.
    if rules.intent in ("confirm", "decline", "reset"):
        return rules
    try:
        names = [catalog[i].name for i in session.last_shown if i in catalog]
        parsed = llm_parse(text, session, names, llm)
    except (LLMError, ValueError, TypeError, KeyError):
        return rules
    if parsed.intent in ("confirm", "decline"):  # only the strict rule parser may confirm an order
        parsed.intent = rules.intent if rules.intent not in ("confirm", "decline") else "other"
    # Explicit dietary rules take precedence over an LLM's interpretation.
    diet_updates = [u for u in rules.updates if u.field == "diet"]
    if diet_updates:
        parsed.updates = [u for u in parsed.updates if u.field != "diet"] + diet_updates
        parsed.source = "llm+rules"
        if rules.intent in ("recommend", "update_context") and parsed.intent == "other":
            parsed.intent = rules.intent
    # Safety net: allergies found by the rules are always applied.
    have = {(u.field, u.op, u.value) for u in parsed.updates}
    for u in rules.updates:
        if u.field == "allergies" and (u.field, u.op, u.value) not in have:
            parsed.updates.append(u)
            parsed.source = "llm+rules"
    if parsed.dish_ref is None:
        parsed.dish_ref = text
    return parsed
