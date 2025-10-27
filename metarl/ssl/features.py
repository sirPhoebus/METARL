from typing import Dict, List, Tuple


def _in_bounds(size: int, x: int, y: int) -> Tuple[int, int]:
    return max(0, min(size - 1, x)), max(0, min(size - 1, y))


def features_from_obs(obs: Dict) -> List[float]:
    feats: List[float] = [1.0]
    pos = obs.get("pos", (0, 0))
    size = float(obs.get("size", 5))  # Default to 5 if not specified
    size = max(size, 1.0)  # Avoid division by zero
    
    gx, gy = 0.0, 0.0
    if "goal" in obs:
        g = obs.get("goal")
        gx, gy = float(g[0]), float(g[1])
    px, py = float(pos[0]), float(pos[1])
    
    # Use NORMALIZED relative distances instead of absolute positions
    # This makes features position-invariant and scale-invariant
    feats += [
        (gx - px) / size,  # Normalized x distance to goal (-1 to +1)
        (gy - py) / size,  # Normalized y distance to goal
        px / size,         # Normalized current x position (0 to 1)
        py / size,         # Normalized current y position
    ]
    
    has_key = 1.0 if obs.get("has_key", False) else 0.0
    feats += [has_key]
    
    # Add key and door NORMALIZED relative positions
    key_pos = obs.get("key_pos")
    door_pos = obs.get("door_pos")
    if key_pos is not None:
        kx, ky = float(key_pos[0]), float(key_pos[1])
        feats += [
            (kx - px) / size,  # Normalized x distance to key
            (ky - py) / size,  # Normalized y distance to key
        ]
    else:
        feats += [0.0, 0.0]
    
    if door_pos is not None:
        dx_pos, dy_pos = float(door_pos[0]), float(door_pos[1])
        feats += [
            (dx_pos - px) / size,  # Normalized x distance to door
            (dy_pos - py) / size,  # Normalized y distance to door
        ]
    else:
        feats += [0.0, 0.0]
    # Always add local window features for consistent dimensionality across tasks
    local = obs.get("local")
    key_vis = door_vis = goal_vis = 0.0
    if isinstance(local, list):
        for row in local:
            for cell in row:
                if cell.get("key"):
                    key_vis = 1.0
                if cell.get("door"):
                    door_vis = 1.0
                if cell.get("goal"):
                    goal_vis = 1.0
    feats += [key_vis, door_vis, goal_vis]

    # Wall-adjacency features: indicate whether moving in each direction is free (no wall/closed-door/boundary)
    # Order: right, down, left, up to align with env action mapping 0..3
    try:
        px, py = int(pos[0]), int(pos[1])
        grid_n = int(obs.get("size", int(size)))
        walls_list = obs.get("walls", []) or []
        walls = set(tuple(w) if isinstance(w, (list, tuple)) else w for w in walls_list)
        door_pos = obs.get("door_pos")
        has_key = bool(obs.get("has_key", False))
        # Candidate moves: Right, Down, Left, Up (dx, dy)
        cand = [(0, 1), (1, 0), (0, -1), (-1, 0)]
        free_bits: List[float] = []
        for dx, dy in cand:
            nx, ny = _in_bounds(grid_n, px + dx, py + dy)
            # If clamped, treat as blocked because move is a no-op
            if (nx, ny) == (px, py):
                free_bits.append(0.0)
                continue
            # Walls always block
            if (nx, ny) in walls:
                free_bits.append(0.0)
                continue
            # Door blocks unless we have the key
            if door_pos is not None and (nx, ny) == tuple(door_pos) and not has_key:
                free_bits.append(0.0)
                continue
            free_bits.append(1.0)
    except Exception:
        free_bits = [0.0, 0.0, 0.0, 0.0]
    feats += free_bits
    return feats
