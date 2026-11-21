"""Orders consume the validated LLM intent and exact catalog ID."""
import unittest
from moodmunch.agents.order import handle
from moodmunch.catalog import load_catalog
from moodmunch.db import Database
from moodmunch.schemas import Parsed, Session, UserContext

class TestLLMOrder(unittest.TestCase):
    def test_select_confirm_and_repeat(self):
        db = Database(":memory:")
        cat = load_catalog()
        session = Session("s", "u", UserContext())
        parsed = Parsed(intent="select_dish", dish_ref="masala_oats", source="llm")
        self.assertEqual(handle(parsed, "the second one", parsed.intent, session, cat, db)["outcome"], "order_pending")
        self.assertEqual(db.count_orders("u"), 0)
        confirm = Parsed(intent="confirm", source="llm")
        self.assertEqual(handle(confirm, "go ahead", "confirm", session, cat, db)["outcome"], "order_placed")
        self.assertEqual(handle(confirm, "go ahead", "confirm", session, cat, db)["outcome"], "nothing_to_confirm")
        self.assertEqual(db.count_orders("u"), 1)

    def test_changed_allergy_blocks_confirmation(self):
        db = Database(":memory:")
        session = Session("s", "u", UserContext(allergies=["peanut"]),
                          pending_order={"dish_id": "kung_pao_chicken"})
        result = handle(Parsed(source="llm"), "yes", "confirm", session, load_catalog(), db)
        self.assertEqual(result["outcome"], "order_refused")
        self.assertEqual(db.count_orders("u"), 0)

    def test_order_everything_requires_confirmation_and_places_all(self):
        db = Database(":memory:")
        cat = load_catalog()
        ids = ["masala_oats", "dal_khichdi"]
        session = Session("s", "u", UserContext(), last_shown=ids)
        parsed = Parsed(intent="select_dish", dish_refs=ids, source="llm")
        result = handle(parsed, "order everything", parsed.intent, session, cat, db)
        self.assertEqual(result["data"]["dish_ids"], ids)
        self.assertEqual(db.count_orders("u"), 0)
        result = handle(Parsed(intent="confirm", source="llm"), "yes", "confirm", session, cat, db)
        self.assertEqual([o["dish_id"] for o in result["data"]["orders"]], ids)
        self.assertEqual(db.count_orders("u"), 2)
        handle(Parsed(source="llm"), "yes", "confirm", session, cat, db)
        self.assertEqual(db.count_orders("u"), 2)

    def test_one_blocked_item_prevents_whole_basket(self):
        db = Database(":memory:")
        session = Session("s", "u", UserContext(allergies=["peanut"]),
                          pending_order={"dish_id": "masala_oats", "dish_ids": ["masala_oats", "kung_pao_chicken"]})
        result = handle(Parsed(source="llm"), "yes", "confirm", session, load_catalog(), db)
        self.assertEqual(result["outcome"], "order_refused")
        self.assertEqual(db.count_orders("u"), 0)
        self.assertIsNone(session.pending_order)

    def test_cancel_entire_basket(self):
        db = Database(":memory:")
        session = Session("s", "u", UserContext(), pending_order={"dish_id": "masala_oats",
                          "dish_ids": ["masala_oats", "dal_khichdi"]})
        result = handle(Parsed(source="llm"), "cancel", "decline", session, load_catalog(), db)
        self.assertEqual(result["outcome"], "order_cancelled")
        self.assertIn("Masala", result["data"]["dish"])
        self.assertIsNone(session.pending_order)
        self.assertEqual(db.count_orders("u"), 0)

    def test_favorite_accepts_one_id_from_model_selection_list(self):
        db=Database(':memory:')
        session=Session('s','u',UserContext())
        parsed=Parsed(intent='favorite',dish_refs=['mango_lassi'],source='llm')
        result=handle(parsed,'Save the lassi','favorite',session,load_catalog(),db)
        self.assertEqual(result['outcome'],'favorite_added')
        self.assertEqual(db.list_favorites('u'),['mango_lassi'])
