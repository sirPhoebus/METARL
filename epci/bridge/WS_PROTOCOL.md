WebSocket Protocol for Unity ↔ Python Agent Bridge

Overview
- Unity is the world authority. It sends observations; the Python server replies with actions.
- Transport: a single WebSocket connection. Messages are JSON objects (UTF-8 text frames).

Actions and Observation
- Actions (indices): 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT, 4=WAIT, 5=INTERACT
- Observation: single flat vector with layers in this exact order (lengths shown in terms of N and K):
  1) agent_one_hot          (N*N)
  2) door_one_hot           (N*N)
  3) key_0_one_hot          (N*N)
  4) key_1_one_hot          (N*N)
     ... for all K keys
  5) walls_mask             (N*N)
  6) hazards_mask           (N*N)
  7) blocks_mask            (N*N)
  8) keys_collected_flags   (K)
  9) visibility_mask        (N*N)  [only when fog-of-war is enabled]

Message Types

1) hello (Unity → Python)
{
  "type": "hello",
  "grid_size": 20,            // N
  "num_keys": 4,              // K
  "fog_of_war": true,         // whether visibility_mask is appended
  "session_id": "optional"   // free-form label
}

Response: hello_ack (Python → Unity)
{
  "type": "hello_ack",
  "actions": ["UP","DOWN","LEFT","RIGHT","WAIT","INTERACT"],
  "ok": true
}

2) reset (Unity → Python)
{
  "type": "reset"
}

Response: reset_ack (Python → Unity)
{
  "type": "reset_ack",
  "ok": true
}

3) observe_step (Unity → Python)
{
  "type": "observe_step",
  "obs": [ ... floats ... ],  // flat vector as above
  "t": 37,                    // optional step index
  "reward": 0.0,              // optional last-step reward
  "done": false               // if true, server resets its session state after replying
}

Response: act (Python → Unity)
{
  "type": "act",
  "action": 3,                // action index
  "action_name": "RIGHT",
  "explain": {
    "objective": "key|door|frontier|fallback",
    "notes": "optional brief string"
  }
}

4) goodbye (Unity → Python)
{
  "type": "goodbye"
}

Response: goodbye_ack (Python → Unity)
{
  "type": "goodbye_ack"
}

Notes
- The server maintains a simple belief map across steps (to remember what was seen under fog-of-war) and uses a map-based planner to choose actions.
- If Unity changes N or K mid-run, send a new "hello" first and then "reset".

