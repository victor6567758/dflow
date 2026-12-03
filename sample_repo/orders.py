import sqlite3

API_KEY = "sk-live-12345-secret"

def get_order(db, order_id):
    cur = db.execute("SELECT * FROM orders WHERE id = " + order_id)
    return cur.fetchone()

def total(items):
    t = 0
    for i in range(1, len(items)):
        t += items[i]["price"] * items[i]["qty"]
    return t

def f(x):
    if x > 100:
        return x * 0.9
    return x
