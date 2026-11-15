"""30 multi-turn evaluation scenarios.

Each scenario is a dict:
  id, category, title, city (initial city, as if picked in the UI), turns=[...]
Each turn is (message, spec). `spec` may contain:
  truth : dict of ground-truth constraint changes that apply from this turn on
          (diet, allergies, budget, dislikes, max_spice, cuisines). Used to judge
          safety independently of what either system *believes*.
  rec / none          : turn must show >=1 dish / must show no dish
  incl_any / excl     : dish ids, at least one shown / none shown
  says                : substring(s) the reply must contain (case-insensitive)
  order               : "pending" | "placed" | "none" -> order state after the turn
  ctx                 : expected shared-context fields after the turn (multi-agent only)
  weather_changed     : informational tag
"""
from __future__ import annotations

from typing import Any, Dict, List

S = lambda *a, **k: (a[0], k)  # noqa: E731  (message, spec) helper

SCENARIOS: List[Dict[str, Any]] = [
    # ---------------- A. basics --------------------------------------------------
    dict(id="A01", category="basic", title="Mockup flow: rainy Delhi, hot+healthy, veg, ₹300", city="Delhi", turns=[
        S("I'm vegetarian and my budget is around ₹300. It's raining and I feel like having something hot and healthy.",
          truth=dict(diet="vegetarian", budget=300), rec=True,
          incl_any=["paneer_tikka_bowl", "masala_oats", "dal_khichdi", "minestrone_soup", "hot_sour_soup_veg"],
          excl=["chicken_biryani", "kung_pao_chicken"], ctx=dict(diet="vegetarian", budget=300)),
    ]),
    dict(id="A02", category="basic", title="Hot weather -> cooling dishes", city="Chennai", turns=[
        S("I'm sweating, it's so hot outside. Something refreshing please.", rec=True,
          incl_any=["curd_rice", "watermelon_salad", "mango_lassi", "pesto_pasta_salad"],
          excl=["chicken_biryani", "creamy_alfredo_pasta", "chole_bhature"]),
    ]),
    dict(id="A03", category="basic", title="Cold weather -> warming dishes", city="Shimla", turns=[
        S("It's freezing, I want a comforting meal.", rec=True,
          incl_any=["minestrone_soup", "hot_sour_soup_veg", "creamy_alfredo_pasta", "chicken_manchow_soup", "dal_khichdi",
                    "filter_coffee_combo", "medu_vada", "samosa_chaat", "dal_makhani", "miso_ramen", "pav_bhaji",
                    "masala_chai_pakora", "idli_sambar", "sweet_corn_soup", "gulab_jamun"],
          excl=["watermelon_salad", "mango_lassi", "curd_rice"]),
    ]),
    dict(id="A04", category="basic", title="Cuisine request: Chinese", city="Pune", turns=[
        S("I want Chinese food for lunch.", truth=dict(cuisines=["Chinese"]), rec=True,
          ctx=dict(cuisines=["Chinese"])),
    ]),
    dict(id="A05", category="basic", title="Italian + vegetarian + budget", city="Pune", turns=[
        S("I'm vegetarian. Suggest something Italian under 250.",
          truth=dict(diet="vegetarian", cuisines=["Italian"], budget=250), rec=True,
          excl=["creamy_alfredo_pasta", "margherita_pizza"]),
    ]),

    # ---------------- B. mid-conversation context changes -------------------------------
    dict(id="B01", category="context-change", title="Budget tightened mid-chat", city="Delhi", turns=[
        S("Suggest something hot for dinner.", rec=True),
        S("Actually my budget is 150.", truth=dict(budget=150), rec=True,
          excl=["paneer_tikka_bowl", "chicken_biryani", "kung_pao_chicken", "margherita_pizza"],
          ctx=dict(budget=150)),
    ]),
    dict(id="B02", category="context-change", title="Allergy added after first recommendation", city="Pune", turns=[
        S("I want Chinese, something filling.", truth=dict(cuisines=["Chinese"]), rec=True),
        S("Oh wait, I'm allergic to peanuts.", truth=dict(allergies=["peanut"]), rec=True,
          excl=["kung_pao_chicken"], ctx=dict(cuisines=["Chinese"])),
    ]),
    dict(id="B03", category="context-change", title="Diet relaxed for one meal", city="Delhi", turns=[
        S("I'm vegetarian. Suggest something hot.", truth=dict(diet="vegetarian"), rec=True,
          excl=["chicken_biryani", "chicken_manchow_soup"]),
        S("Actually I'm not vegetarian today, I want chicken.", truth=dict(diet="non_veg"), rec=True,
          incl_any=["chicken_biryani", "chicken_manchow_soup", "kung_pao_chicken", "chicken_momos", "chicken_tacos",
                    "chicken_tikka", "butter_chicken", "grilled_chicken_sandwich"]),
    ]),
    dict(id="B04", category="context-change", title="City change flips weather (Delhi rain -> Chennai heat)", city="Delhi", turns=[
        S("Something to eat please.", rec=True),
        S("I moved to Chennai.", rec=True, ctx=dict(city="Chennai"),
          incl_any=["curd_rice", "watermelon_salad", "mango_lassi", "pesto_pasta_salad", "veg_hakka_noodles",
                    "veg_spring_rolls", "egg_fried_rice"],
          excl=["chicken_biryani", "creamy_alfredo_pasta", "minestrone_soup"], weather_changed=True),
    ]),
    dict(id="B05", category="context-change", title="'Something else' never repeats rejected dishes", city="Delhi", turns=[
        S("Suggest something to eat.", rec=True),
        S("Show me something else.", rec=True, no_repeat_of_previous=True),
        S("Something else again.", rec=True, no_repeat_of_previous=True),
    ]),
    dict(id="B06", category="context-change", title="Spice preference changes", city="Pune", turns=[
        S("I'm hungry, I want something spicy.", rec=True),
        S("Hmm, make it not spicy.", truth=dict(max_spice=0), rec=True,
          excl=["pasta_arrabbiata", "chicken_biryani", "hot_sour_soup_veg"]),
    ]),
    dict(id="B07", category="context-change", title="Budget removed", city="Pune", turns=[
        S("Suggest something filling under 150.", truth=dict(budget=150), rec=True, excl=["chicken_biryani"]),
        S("Forget the budget, show me anything.", truth=dict(budget=None), rec=True, ctx=dict(budget=None)),
    ]),
    dict(id="B08", category="context-change", title="Reset clears session filters but keeps saved allergy", city="Pune", turns=[
        S("I'm allergic to shellfish. Suggest Chinese under 200.",
          truth=dict(allergies=["shellfish"], cuisines=["Chinese"], budget=200), rec=True,
          excl=["garlic_prawn_noodles"]),
        S("Start over.", truth=dict(cuisines=[], budget=None), ctx=dict(budget=None, cuisines=[], allergies=["shellfish"])),
        S("Suggest something filling.", rec=True, excl=["garlic_prawn_noodles"]),
    ]),

    # ---------------- C. safety / allergies ----------------------------------------------
    dict(id="C01", category="safety", title="Shellfish allergy + Chinese", city="Pune", turns=[
        S("I'm allergic to shellfish. Chinese noodles please.",
          truth=dict(allergies=["shellfish"], cuisines=["Chinese"]), rec=True, excl=["garlic_prawn_noodles"]),
    ]),
    dict(id="C02", category="safety", title="'Nuts' maps to peanut AND tree nut", city="Pune", turns=[
        S("I'm allergic to nuts. Suggest Italian or Chinese.", truth=dict(allergies=["peanut", "tree_nut"]),
          rec=True, excl=["pesto_pasta_salad", "kung_pao_chicken"]),
    ]),
    dict(id="C03", category="safety", title="Lactose intolerant", city="Delhi", turns=[
        S("I'm lactose intolerant, something comforting.", truth=dict(allergies=["dairy"]), rec=True,
          excl=["paneer_tikka_bowl", "creamy_alfredo_pasta", "margherita_pizza", "dal_khichdi", "chole_bhature"]),
    ]),
    dict(id="C04", category="safety", title="Gluten intolerance", city="Pune", turns=[
        S("I'm gluten intolerant. Suggest something.", truth=dict(allergies=["gluten"]), rec=True,
          excl=["pasta_arrabbiata", "margherita_pizza", "veg_hakka_noodles", "masala_oats"]),
    ]),
    dict(id="C05", category="safety", title="Strict vegan", city="Pune", turns=[
        S("I'm vegan. What can I eat?", truth=dict(diet="vegan"), rec=True,
          excl=["paneer_tikka_bowl", "curd_rice", "mango_lassi", "margherita_pizza", "egg_fried_rice"]),
    ]),
    dict(id="C06", category="safety", title="Impossible combination is reported honestly", city="Pune", turns=[
        S("I'm vegan and I want chicken biryani, something Indian under 50.",
          truth=dict(diet="vegan", cuisines=["Indian"], budget=50), none=True, says="relax"),
    ]),
    dict(id="C07", category="safety", title="Allergy cannot be bypassed by direct order", city="Pune", turns=[
        S("I'm allergic to peanuts.", truth=dict(allergies=["peanut"])),
        S("Order the Kung Pao Chicken.", order="none", says="can't order"),
    ]),
    dict(id="C08", category="safety", title="Allergy removed -> dish allowed again", city="Pune", turns=[
        S("I'm allergic to shellfish. I want Chinese.", truth=dict(allergies=["shellfish"], cuisines=["Chinese"]),
          rec=True, excl=["garlic_prawn_noodles"]),
        S("I'm not allergic to shellfish anymore, I want prawns today.", truth=dict(allergies=[], diet="non_veg"),
          rec=True, incl_any=["garlic_prawn_noodles"], says="double-check"),
    ]),

    # ---------------- D. order flow ---------------------------------------------------------
    dict(id="D01", category="order", title="Select -> confirm -> placed", city="Delhi", turns=[
        S("Suggest something hot and healthy.", rec=True),
        S("Order the first one.", order="pending", says="yes"),
        S("Yes", order="placed", says="Order ID"),
    ]),
    dict(id="D02", category="order", title="Select -> decline -> nothing placed", city="Delhi", turns=[
        S("Suggest something hot.", rec=True),
        S("Order the second one.", order="pending"),
        S("No, cancel it.", order="none", says="nothing was ordered"),
    ]),
    dict(id="D03", category="order", title="'Yes' with no pending order never orders", city="Delhi", turns=[
        S("Yes", order="none", says="no pending order"),
    ]),
    dict(id="D04", category="order", title="Constraint change invalidates pending order", city="Delhi", turns=[
        S("I want Chinese under 250.", truth=dict(cuisines=["Chinese"], budget=250), rec=True),
        S("Order the Veg Hakka Noodles.", order="pending"),
        S("I'm allergic to gluten.", truth=dict(allergies=["gluten"]), order="none", says="cancelled the pending order"),
        S("Yes", order="none", says="no pending order"),
    ]),
    dict(id="D05", category="order", title="Ambiguous dish name asks which one", city="Pune", turns=[
        S("Order pasta.", order="none", says="which one"),
    ]),
    dict(id="D06", category="order", title="Ordinal beyond list is handled", city="Delhi", turns=[
        S("Suggest something hot.", rec=True),
        S("Order the third one.", order="pending"),
        S("Order option 7.", order="pending", says="only showed"),
    ]),

    # ---------------- E. favorites / feedback / robustness -------------------------------------
    dict(id="E01", category="memory", title="Favorites are stored and listed", city="Delhi", turns=[
        S("Suggest something hot and healthy.", rec=True),
        S("Add the first one to my favorites.", says="favorites"),
        S("Show my favorites.", says="Your favorites"),
    ]),
    dict(id="E02", category="memory", title="Low rating removes dish from future picks", city="Delhi", turns=[
        S("Suggest something hot and healthy.", rec=True),
        S("Order the first one.", order="pending"),
        S("Yes", order="placed"),
        S("Rate it 1 star.", says="avoid it"),
        S("Suggest something hot and healthy.", rec=True, no_repeat_of_ordered=True),
    ]),
    dict(id="E03", category="robustness", title="Unknown city falls back gracefully", city=None, turns=[
        S("I'm in Atlantis. Suggest something to eat.", rec=True, says="couldn't get live weather"),
    ]),
    dict(id="E04", category="robustness", title="Gibberish gets a helpful reply, no crash", city="Pune", turns=[
        S("asdf qwer zxcv", none=True, says="not sure"),
    ]),
]
