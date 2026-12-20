"""Repeat the next-block controls in a fresh process using exactly the original checkpoint."""

import sys
import origami

if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("activation_clamp.py MODEL CAPTURE")
    result = origami.load_evidence(sys.argv[2])
    with origami.autonomous(sys.argv[1]) as bot:
        print(bot.replay_audit(result))
