import bcrypt, getpass
pw = getpass.getpass("Password to hash: ").encode()
print(bcrypt.hashpw(pw, bcrypt.gensalt()).decode())