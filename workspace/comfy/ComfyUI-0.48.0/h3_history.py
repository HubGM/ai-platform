"""Persist completed local H3 output records only. Do not restore pending prompts."""
from contextlib import closing
import json
import logging
from pathlib import Path
import sqlite3

DB = Path(__file__).resolve().parent.parent / 'private' / 'h3-history.sqlite3'
H3_OUTPUTS = {'H3SaveClip', 'KleinStory', 'H3ShortCut', 'H3VisionReview', 'H3CompareTakes'}

def connect():
    db = sqlite3.connect(DB, timeout=3)
    db.execute("CREATE TABLE IF NOT EXISTS clips (id TEXT PRIMARY KEY, body TEXT NOT NULL)")
    return db

def load(limit):
    try:
        with closing(connect()) as db:
            rows=db.execute("SELECT id,body FROM clips ORDER BY rowid DESC LIMIT ?",(limit,)).fetchall()
        return {key:json.loads(body) for key,body in reversed(rows)}
    except Exception:
        logging.exception('Cannot read H3 history')
        return {}

def store(item,limit):
    try:
        p=item['prompt']
        if not (item.get('status') or {}).get('completed') or not any(
            p[2].get(str(node),{}).get('class_type') in H3_OUTPUTS for node in item['outputs']
        ):
            return
        # Keep the graph and timing metadata without credentials or a client session.
        extra={k:p[3][k] for k in ('create_time','extra_pnginfo') if k in p[3]}
        clean=dict(item,prompt=[p[0],p[1],p[2],extra,p[4]])
        with closing(connect()) as db,db:
            db.execute("INSERT OR REPLACE INTO clips VALUES (?,?)",(p[1],json.dumps(clean,ensure_ascii=False)))
            db.execute("DELETE FROM clips WHERE rowid <= (SELECT rowid FROM clips ORDER BY rowid DESC LIMIT 1 OFFSET ?)",(limit,))
    except Exception:
        logging.exception('Cannot save H3 history')

def delete(key=None):
    with closing(connect()) as db,db:
        if key is None:
            db.execute('DELETE FROM clips')
        else:
            db.execute('DELETE FROM clips WHERE id=?',(key,))
