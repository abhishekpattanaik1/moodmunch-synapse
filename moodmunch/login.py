"""Streamlit account gate shown before any personal application content."""
import logging

import streamlit as st

from . import ui
from .auth import (account_email, authenticate, create_account, generate_recovery_code,
                   issue_email_reset_code, reset_password, save_account_email, session_is_current)
from .recovery_mail import send_reset_code

logger = logging.getLogger(__name__)


def require_login(db, settings):
    account = st.session_state.get('account')
    if account:
        if session_is_current(db, account):
            return account
        st.session_state.clear()
    _, center, _ = st.columns([1, 1.3, 1])
    with center:
        st.markdown(ui.logo(), unsafe_allow_html=True)
        st.title('Good food. Better moods.')
        st.write('Welcome to MoodMunch. Sign in to find your next favourite meal.')
        login, signup, recovery = st.tabs(['Log in', 'Create account', 'Reset password'])
        with login:
            with st.form('login_form'):
                username = st.text_input('Username', key='login_username')
                password = st.text_input('Password', type='password', key='login_password')
                submitted = st.form_submit_button('Log in', type='primary', use_container_width=True)
            if submitted:
                try:
                    account = authenticate(db, username, password)
                    if account:
                        st.session_state.clear()
                        st.session_state.account = account
                        st.rerun()
                    st.error('The username or password is incorrect.')
                except ValueError as exc:
                    st.error(str(exc))
        with signup:
            with st.form('signup_form'):
                name = st.text_input('Choose a username', key='signup_username')
                email = st.text_input('Recovery email (optional)', key='signup_email')
                secret = st.text_input('Choose a password', type='password', help='At least 12 characters.', key='signup_password')
                confirm = st.text_input('Confirm password', type='password', key='signup_confirm')
                submitted = st.form_submit_button('Create account', type='primary', use_container_width=True)
            if submitted:
                if secret != confirm:
                    st.error('Your passwords do not match.')
                else:
                    try:
                        account = create_account(db, name, secret, email)
                        st.session_state.clear()
                        st.session_state.account = account
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))
        with recovery:
            if settings.smtp_host and settings.smtp_from:
                with st.form('email_reset_form', clear_on_submit=True):
                    email_user = st.text_input('Username', key='email_reset_username')
                    email = st.text_input('Recovery email', key='email_reset_address')
                    send = st.form_submit_button('Email a reset code')
                if send:
                    delivery = issue_email_reset_code(db, email_user, email)
                    if delivery:
                        try:
                            send_reset_code(settings, *delivery)
                        except (OSError, ValueError) as exc:
                            logger.warning('Password reset email delivery failed (%s)', type(exc).__name__)
                    st.info('If the details match an account, check your email for a reset code.')
            st.write('Enter the code from your email or the one-time code you saved from Preferences.')
            with st.form('reset_password_form', clear_on_submit=True):
                username = st.text_input('Username', key='reset_username')
                code = st.text_input('Recovery code', type='password', key='reset_code')
                password = st.text_input('New password', type='password', key='reset_password')
                confirm = st.text_input('Confirm new password', type='password', key='reset_confirm')
                submitted = st.form_submit_button('Reset password', type='primary', use_container_width=True)
            if submitted:
                if password != confirm:
                    st.error('Your passwords do not match.')
                else:
                    try:
                        if reset_password(db, username, code, password):
                            st.success('Password reset. Use your new password to log in.')
                        else:
                            st.error('The username or recovery code is incorrect or the code has been used.')
                    except ValueError as exc:
                        st.error(str(exc))
    st.stop()


def show_recovery_settings(db, account):
    with st.expander('Password recovery'):
        with st.form('recovery_email_form', clear_on_submit=True):
            email = st.text_input('Recovery email', value=account_email(db, account['id']), key='account_recovery_email')
            email_password = st.text_input('Current password', type='password', key='recovery_email_password')
            save = st.form_submit_button('Save recovery email')
        if save:
            try:
                save_account_email(db, account, email_password, email)
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.success('Recovery email saved.')
        st.write('Save a one-time recovery code in case you forget your password. Generating a new code replaces the previous one.')
        with st.form('generate_recovery_form', clear_on_submit=True):
            password = st.text_input('Current password', type='password', key='recovery_current_password')
            submitted = st.form_submit_button('Generate recovery code')
        if submitted:
            try:
                code = generate_recovery_code(db, account, password)
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.code(code, language=None)
                st.caption('Save this code now. It is shown only once.')
