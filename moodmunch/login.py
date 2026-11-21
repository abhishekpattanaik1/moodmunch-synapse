"""Streamlit account gate shown before any personal application content."""
import streamlit as st

from . import ui
from .auth import authenticate, create_account


def require_login(db):
    if st.session_state.get('account'):
        return st.session_state.account
    _, center, _ = st.columns([1, 1.3, 1])
    with center:
        st.markdown(ui.logo(), unsafe_allow_html=True)
        st.title('Good food. Better moods.')
        st.write('Welcome to MoodMunch. Sign in to find your next favourite meal.')
        login, signup = st.tabs(['Log in', 'Create account'])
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
                secret = st.text_input('Choose a password', type='password', help='At least 12 characters.', key='signup_password')
                confirm = st.text_input('Confirm password', type='password', key='signup_confirm')
                submitted = st.form_submit_button('Create account', type='primary', use_container_width=True)
            if submitted:
                if secret != confirm:
                    st.error('Your passwords do not match.')
                else:
                    try:
                        account = create_account(db, name, secret)
                        st.session_state.clear()
                        st.session_state.account = account
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))
    st.stop()
