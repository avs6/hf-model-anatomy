from __future__ import annotations

import bcrypt
import streamlit as st

from app.auth_store import has_any_user, get_user, create_user
from app.auth_cookies import (
    get_auth_cookie,
    set_auth_cookie,
    clear_auth_cookie,
)


def _set_authed(username: str) -> None:
    st.session_state["authenticated"] = True
    st.session_state["auth_user"] = username
    set_auth_cookie({"username": username})


def require_login() -> None:
    """
    First run: create an admin user.
    Subsequent runs: login.
    Cookie restores session automatically.
    """
    st.session_state.setdefault("authenticated", False)
    st.session_state.setdefault("auth_user", None)

    # ---- Restore from cookie (FIRST) ----
    if not st.session_state["authenticated"]:
        cookie = get_auth_cookie()
        if cookie and "username" in cookie:
            st.session_state["authenticated"] = True
            st.session_state["auth_user"] = cookie["username"]
            return

    if st.session_state["authenticated"]:
        return

    st.title("hf-model-anatomy 🔒")

    # ---- First-time setup ----
    if not has_any_user():
        st.subheader("First-time setup")
        st.caption("Create the first admin account (stored locally).")

        with st.form("setup_form"):
            u = st.text_input("Admin username (email ok)", key="setup_user")
            p1 = st.text_input("Password", type="password", key="setup_pass1")
            p2 = st.text_input("Confirm password", type="password", key="setup_pass2")
            ok = st.form_submit_button("Create admin")

        if ok:
            if not u.strip():
                st.error("Username is required.")
                st.stop()
            if len(p1) < 8:
                st.error("Password must be at least 8 characters.")
                st.stop()
            if p1 != p2:
                st.error("Passwords do not match.")
                st.stop()

            pw_hash = bcrypt.hashpw(p1.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
            create_user(u.strip(), pw_hash)

            _set_authed(u.strip())
            st.success("Admin created. You are signed in.")
            st.rerun()

        st.stop()

    # ---- Normal login ----
    st.subheader("Sign in")

    with st.form("login_form"):
        u = st.text_input("Username", key="login_user")
        p = st.text_input("Password", type="password", key="login_pass")
        ok = st.form_submit_button("Sign in")

    if ok:
        rec = get_user(u.strip())
        if rec and bcrypt.checkpw(p.encode("utf-8"), rec.password_hash.encode("utf-8")):
            _set_authed(rec.username)
            st.success("Signed in.")
            st.rerun()
        else:
            st.error("Invalid username or password.")
            st.stop()
    else:
        st.stop()


def logout_button() -> None:
    if st.sidebar.button("Logout", width="stretch"):
        st.session_state["authenticated"] = False
        st.session_state["auth_user"] = None
        clear_auth_cookie()
        st.rerun()
