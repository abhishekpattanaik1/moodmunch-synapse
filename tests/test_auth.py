import unittest
from moodmunch.auth import authenticate, create_account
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
