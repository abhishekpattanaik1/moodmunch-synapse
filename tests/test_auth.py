import unittest
from moodmunch.auth import (authenticate, create_account, generate_recovery_code,
                           issue_email_reset_code, reset_password, save_account_email,
                           session_is_current)
from moodmunch.db import Database


class TestAccounts(unittest.TestCase):
    def setUp(self):
        self.db=Database(':memory:')

    def tearDown(self):
        if self.db._memory_conn:
            self.db._memory_conn.close()

    def test_signup_login_and_password_storage(self):
        user=create_account(self.db,'Chef.One','a long secret password')
        self.assertEqual(authenticate(self.db,' CHEF.ONE ','a long secret password'),user)
        self.assertIsNone(authenticate(self.db,'chef.one','wrong password'))
        self.assertIsNone(authenticate(self.db,'missing','a long secret password'))
        row=self.db._memory_conn.execute('SELECT password_hash,salt FROM users').fetchone()
        self.assertNotEqual(row[0],'a long secret password')
        self.assertEqual(len(row[1]),64)

    def test_validation_and_duplicate_names(self):
        for name,password in [('x','a long secret password'),('chef','short'),('bad name','a long secret password')]:
            with self.assertRaises(ValueError):
                create_account(self.db,name,password)
        create_account(self.db,'chef','a long secret password')
        with self.assertRaises(ValueError):
            create_account(self.db,'CHEF','another long password')

    def test_lockout_and_expiry(self):
        create_account(self.db,'chef','a long secret password')
        for _ in range(5):
            self.assertIsNone(authenticate(self.db,'chef','wrong'))
        with self.assertRaises(ValueError):
            authenticate(self.db,'chef','a long secret password')
        self.db._memory_conn.execute('UPDATE login_attempts SET locked_until=1')
        self.assertIsNone(authenticate(self.db,'chef','wrong'))
        self.assertEqual(self.db._memory_conn.execute('SELECT failures FROM login_attempts').fetchone()[0],1)
        self.assertIsNotNone(authenticate(self.db,'chef','a long secret password'))

    def test_profiles_are_separate(self):
        one=create_account(self.db,'chef1','a long secret password')
        two=create_account(self.db,'chef2','a long secret password')
        self.db.save_pref(one['id'],'city','Pune')
        self.assertEqual(self.db.load_profile(two['id']),{})

    def test_reset_uses_one_code_and_invalidates_older_sessions(self):
        original = 'a long secret password'
        new = 'a different secret password'
        account = create_account(self.db, 'chef', original)
        code = generate_recovery_code(self.db, account, original)
        self.db.save_pref(account['id'], 'city', 'Pune')
        self.assertTrue(reset_password(self.db, ' CHEF ', code, new))
        self.assertFalse(reset_password(self.db, 'chef', code, original))
        self.assertFalse(session_is_current(self.db, account))
        self.assertIsNone(authenticate(self.db, 'chef', original))
        self.assertEqual(authenticate(self.db, 'chef', new)['id'], account['id'])
        self.assertEqual(self.db.load_profile(account['id']), {'city': 'Pune'})

    def test_email_code_expires_and_email_changes_invalidate_it(self):
        original = 'a long secret password'
        new = 'a different secret password'
        account = create_account(self.db, 'chef', original, 'chef@example.com')
        self.assertIsNone(issue_email_reset_code(self.db, 'chef', 'other@example.com'))
        recipient, code = issue_email_reset_code(self.db, 'chef', 'CHEF@example.com')
        self.assertEqual(recipient, 'chef@example.com')
        self.assertIsNone(issue_email_reset_code(self.db, 'chef', recipient))
        with self.db._conn() as connection:
            connection.execute('UPDATE email_reset_codes SET issued_at=0')
        self.assertFalse(reset_password(self.db, 'chef', code, new))
        _, code = issue_email_reset_code(self.db, 'chef', recipient)
        save_account_email(self.db, account, original, 'new@example.com')
        self.assertFalse(reset_password(self.db, 'chef', code, new))
        _, code = issue_email_reset_code(self.db, 'chef', 'new@example.com')
        self.assertTrue(reset_password(self.db, 'chef', code, new))
