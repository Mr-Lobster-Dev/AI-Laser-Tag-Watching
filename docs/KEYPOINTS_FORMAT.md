# Keypoints for pruned replays

On 2026-12-02 the replay folder was pruned. Full replays are kept only for **match 1 and every
1000th match** (164 files). For every other saved match (1,466 of them) the full replay was
deleted after its keypoints were extracted and checked.

Keypoints live in `/mnt/project-files/laser-tag/keypoints/`:

- `index.json`: `{step_stride, count, arena, matches: [{match, chunk, green, pink, winner, tags, shots, trained_matches}]}`
  for all 1,630 saved matches (kept ones included). `arena` is shared by every match.
- `keypoints_<from>-<to>.json.gz`: one file per 10,000 matches, `{format, version, step_stride, notes, matches: [...]}`.

Each match record:

| Key | Meaning |
|-----|---------|
| `match`, `trained_matches`, `aim_rewards`, `duel_hints`, `steps`, `dt`, `agents`, `final_scores` | Copied from the replay. |
| `n_shots`, `n_tags` | Shot and tag counts. |
| `keysteps` | Simulation steps that were sampled: every 5th step (2 per second) plus the last step. |
| `pos_cm` | Flat `[keystep * 8 + agent] * 3`: x, y, feet height in centimetres (integers). |
| `yaw_deg` | Flat `[keystep * 8 + agent]`: facing in whole degrees, 0-359. |
| `down`, `crouch` | Flat `[keystep * 8 + agent]`: 0 or 1. |
| `radio` | Flat `[keystep * 8 + agent]`: four-digit radio code as an integer (pad to 4 digits). |
| `team_scores` | Flat `[keystep * 2]`: running green, pink score. |
| `shots` | Every shot, rows of `shots_fields` = step, shooter, target (-1 = miss), tag (0/1), end x, y, z (m, 2 decimals). |

Not kept: pitch, gun cooldown (rebuilt from shots), 60 FPS motion and the network activations
(so the inspector panel shows nothing for keypoint matches).

`scripts/extract_keypoints.py` builds the files; `scripts/verify_keypoints.py` checked all 1,630 replays
against them before anything was deleted (0 problems: scores, agents, every shot, and every
sampled position, facing, down, crouch, radio and score matched).

## In the viewer

Index entries for pruned matches use `"file": "kp:<match>", "keypoints": true`.
`web/js/keypoints.js` turns a keypoint record into a normal replay object (positions interpolated
to 60 FPS, respawns not interpolated, down and gun cooldown rebuilt from tags and shots), so the
3D view, scoreboard, timeline tag marks and radio chart all work.
