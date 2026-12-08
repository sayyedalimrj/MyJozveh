import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from db_migration import initialize_database

class MigrationTests(unittest.TestCase):
    def test_new_and_repeat(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "library.sqlite3"
            initialize_database(p)
            initialize_database(p)
            with closing(sqlite3.connect(p)) as c, c:
                self.assertEqual(c.execute("SELECT COUNT(*) FROM sessions").fetchone()[0], 1)
                self.assertIn("session_id", [r[1] for r in c.execute("PRAGMA table_info(jobs)")])
                self.assertEqual(c.execute("PRAGMA user_version").fetchone()[0], 2)

    def test_legacy_database_and_partial_upgrade(self):
        for partial in (False, True):
            with self.subTest(partial=partial), tempfile.TemporaryDirectory() as folder:
                p = Path(folder) / "library.sqlite3"
                segments = [{"start":1.25,"end":2.5,"text":"سلام","words":[{"start":1.25,"end":2.5,"text":"سلام"}]}]
                with closing(sqlite3.connect(p)) as c, c:
                    c.execute("""CREATE TABLE jobs(id INTEGER PRIMARY KEY,session TEXT,path TEXT,status TEXT DEFAULT 'queued',progress REAL DEFAULT 0,transcript TEXT DEFAULT '',segments TEXT DEFAULT '[]',error TEXT DEFAULT '',updated TEXT)""")
                    c.execute("INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?,?)", (7,"درس اول","a.m4a","done",1,"سلام",json.dumps(segments),"","2026-12-07"))
                    c.execute("INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?,?)", (8,"درس دوم","b.m4a","processing",0.4,"متن ناقص","[]","","2026-12-07"))
                    if partial:
                        c.execute("CREATE TABLE sessions(id INTEGER PRIMARY KEY AUTOINCREMENT,name TEXT NOT NULL UNIQUE,created_at TEXT NOT NULL)")
                        c.execute("INSERT INTO sessions(name,created_at) VALUES('جلسات من','2026-12-07')")
                initialize_database(p)
                initialize_database(p)
                with closing(sqlite3.connect(p)) as c, c:
                    rows = c.execute("SELECT jobs.id,sessions.name,status,transcript,words_json,segments_json FROM jobs JOIN sessions ON sessions.id=jobs.session_id ORDER BY jobs.id").fetchall()
                    self.assertEqual(len(rows),2)
                    self.assertEqual(rows[0][:4],(7,"درس اول","done","سلام"))
                    self.assertEqual(json.loads(rows[0][4]),segments[0]["words"])
                    self.assertEqual(json.loads(rows[0][5]),segments)
                    self.assertEqual(rows[1][:4],(8,"درس دوم","paused","متن ناقص"))
                    self.assertEqual(c.execute("PRAGMA integrity_check").fetchone()[0],"ok")
                    c.execute("INSERT INTO jobs(session_id,path,created_at,updated_at) VALUES(?,?,?,?)", (1,"new.m4a","now","now"))
                backups = list(Path(folder).glob("*.bak"))
                self.assertEqual(len(backups),1)
                with closing(sqlite3.connect(backups[0])) as c, c:
                    self.assertIn("session", [r[1] for r in c.execute("PRAGMA table_info(jobs)")])
                    self.assertEqual(c.execute("SELECT COUNT(*) FROM jobs").fetchone()[0],2)

if __name__ == "__main__":
    unittest.main()
