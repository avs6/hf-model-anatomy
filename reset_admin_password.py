import bcrypt, getpass, sqlite3
from app.auth_store import DEFAULT_DB

pw = getpass.getpass("Set NEW password for admin: ").encode()
h = bcrypt.hashpw(pw, bcrypt.gensalt()).decode()

con = sqlite3.connect(DEFAULT_DB)
con.execute("UPDATE users SET password_hash=? WHERE username='admin';", (h,))
con.commit()
con.close()

print("✅ Admin password reset.")
