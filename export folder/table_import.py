import json
import sqlite3
from pathlib import Path

export_dir = Path('leaderboard-anz-2026-08-27/leaderboard')
db_path = export_dir / 'leaderboard.sqlite'

tables = [
    'LeaderboardSeries',
    'LeaderboardSeriesPlayers',
    'LeaderboardGames',
    'LeaderboardGamePlayers',
    'MatchKillMatrix',
]

if db_path.exists():
    db_path.unlink()

connection = sqlite3.connect(db_path)
try:
    connection.executescript((export_dir / 'schema-leaderboard.sql').read_text())

    for table in tables:
        jsonl_path = export_dir / f'{table}.jsonl'
        with jsonl_path.open('r', encoding='utf-8') as handle:
            rows = [json.loads(line) for line in handle if line.strip()]

        if not rows:
            continue

        columns = list(rows[0].keys())
        placeholders = ', '.join(['?'] * len(columns))
        quoted_columns = ', '.join([f'"{column}"' for column in columns])
        sql = f'INSERT INTO "{table}" ({quoted_columns}) VALUES ({placeholders})'
        values = [[row.get(column) for column in columns] for row in rows]
        connection.executemany(sql, values)
        print(f'{table}: inserted {len(rows)} rows')

    connection.commit()
finally:
    connection.close()

print(f'Created {db_path}')