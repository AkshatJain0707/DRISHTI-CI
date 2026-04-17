# inspect_clients.py
from scraper_api import SessionLocal, APIClient

db = SessionLocal()
clients = db.query(APIClient).all()

for c in clients:
    print("id:", c.id)
    print("client_id:", c.client_id)
    print("email:", c.email)
    print("tier:", c.tier)
    print("is_active:", c.is_active)
    print("api_key_hash:", c.api_key_hash)
    print("-" * 60)

db.close()
