"""
Basic queries over your saved session library (sessions/*.json).

Examples:
    python3 query_sessions.py --exercise burpee
    python3 query_sessions.py --list
    python3 query_sessions.py --trend burpee
"""
import argparse
import glob
import json
import os

SESSIONS_DIR = os.path.join(os.path.dirname(__file__), "sessions")


def load_all_sessions():
    sessions = []
    for path in sorted(glob.glob(os.path.join(SESSIONS_DIR, "*.json"))):
        with open(path) as f:
            sessions.append(json.load(f))
    return sessions


def list_sessions(sessions):
    for s in sessions:
        breakdown = s["summary"]["exercise_breakdown"]
        top = ", ".join(list(breakdown.keys())[:5])
        print(f"{s['session_id']:30s}  {s['total_duration_sec']/60:5.1f} min  "
              f"{s['summary']['unique_exercises']} exercises  [{top}]")


def find_sessions_with_exercise(sessions, exercise_name):
    matches = []
    for s in sessions:
        if exercise_name in s["summary"]["exercise_breakdown"]:
            matches.append(s)
    return matches


def trend_for_exercise(sessions, exercise_name):
    print(f"Trend for '{exercise_name}':")
    for s in sessions:
        stats = s["summary"]["exercise_breakdown"].get(exercise_name)
        if stats:
            print(f"  {s['session_id']:30s}  sets={stats['total_sets']:2d}  "
                  f"reps={stats['total_reps']:4d}  time={stats['total_sec']:5.1f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--exercise", type=str, help="find sessions containing this exercise")
    ap.add_argument("--trend", type=str, help="show reps/time trend for this exercise over time")
    args = ap.parse_args()

    sessions = load_all_sessions()
    if not sessions:
        print(f"No sessions found in {SESSIONS_DIR}. Run build_session.py first.")
        exit()

    if args.list:
        list_sessions(sessions)
    elif args.exercise:
        matches = find_sessions_with_exercise(sessions, args.exercise)
        print(f"{len(matches)} session(s) contain '{args.exercise}':")
        for s in matches:
            print(f"  {s['session_id']}")
    elif args.trend:
        trend_for_exercise(sessions, args.trend)
    else:
        list_sessions(sessions)
