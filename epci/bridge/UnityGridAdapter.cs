// UnityGridAdapter: a fuller Unity-side adapter that builds the flat observation
// vector expected by the Python server, including fog-of-war masking.
//
// Usage:
// - Attach to a GameObject in your scene.
// - Configure N (grid size), K (num keys), and provide positions for Agent, Door,
//   Keys, and optional Walls/Hazards/Blocks/Turrets (lists in grid coordinates).
// - Call BuildObservationFlat() each step to get the protocol-aligned vector.
// - Optionally call ApplyAction(a) to update the world state (basic rules included).

using System;
using System.Collections.Generic;
using UnityEngine;

public class UnityGridAdapter : MonoBehaviour
{
    [Header("Grid & Rules")]
    public int N = 20;               // grid size (NxN)
    public int K = 4;                // number of keys
    public bool UseKeyDoor = true;   // require collecting all keys before door success
    public bool FogOfWar = true;     // whether to append visibility mask and zero hidden tiles
    public int VisionRadius = 4;     // Chebyshev radius (like Python env)

    [Header("Dynamics: Hazards ")]
    public bool HazardsMove = true;
    public int HazardsMoveEvery = 1; // move hazards every N agent steps

    [Header("Dynamics: Turrets ")]
    public int TurretPeriod = 6;     // steps per cycle
    public int TurretDuration = 2;   // active steps per cycle

    [Header("Layout (grid coordinates)")]
    public Vector2Int Agent;
    public Vector2Int Door;
    public List<Vector2Int> Keys = new List<Vector2Int>();
    public List<bool> CollectedFlags = new List<bool>();
    public List<Vector2Int> Walls = new List<Vector2Int>();
    public List<Vector2Int> Hazards = new List<Vector2Int>();
    public List<Vector2Int> Blocks = new List<Vector2Int>();
    public List<Vector2Int> Turrets = new List<Vector2Int>();
    public List<int> TurretPhase = new List<int>();

    // Internal step counter (for hazards/turrets cadence)
    public int StepCount { get; private set; } = 0;

    void OnValidate()
    {
        // Ensure collected list length matches K
        while (CollectedFlags.Count < K) CollectedFlags.Add(false);
        while (CollectedFlags.Count > K) CollectedFlags.RemoveAt(CollectedFlags.Count - 1);
        while (Keys.Count < K) Keys.Add(new Vector2Int(-1, -1));
        while (Keys.Count > K) Keys.RemoveAt(Keys.Count - 1);
        while (TurretPhase.Count < Turrets.Count) TurretPhase.Add(0);
        while (TurretPhase.Count > Turrets.Count) TurretPhase.RemoveAt(TurretPhase.Count - 1);
        ClampIntoBounds(ref Agent);
        ClampIntoBounds(ref Door);
        for (int i = 0; i < Keys.Count; i++) { var p = Keys[i]; ClampIntoBounds(ref p); Keys[i] = p; }
        for (int i = 0; i < Walls.Count; i++) { var p = Walls[i]; ClampIntoBounds(ref p); Walls[i] = p; }
        for (int i = 0; i < Hazards.Count; i++) { var p = Hazards[i]; ClampIntoBounds(ref p); Hazards[i] = p; }
        for (int i = 0; i < Blocks.Count; i++) { var p = Blocks[i]; ClampIntoBounds(ref p); Blocks[i] = p; }
        for (int i = 0; i < Turrets.Count; i++) { var p = Turrets[i]; ClampIntoBounds(ref p); Turrets[i] = p; }
    }

    private void ClampIntoBounds(ref Vector2Int p)
    {
        p.x = Mathf.Clamp(p.x, 0, Mathf.Max(0, N - 1));
        p.y = Mathf.Clamp(p.y, 0, Mathf.Max(0, N - 1));
    }

    public int ObsLength()
    {
        int NN = N * N;
        int baseLen = (2 + K + 3) * NN + K;
        return baseLen + (FogOfWar ? NN : 0);
    }

    public float[] BuildObservationFlat()
    {
        int NN = N * N;
        int length = ObsLength();
        float[] v = new float[length];
        int idx = 0;

        void AddOneHot(Vector2Int pos)
        {
            int p = pos.y * N + pos.x;
            v[idx + p] = 1f; idx += NN;
        }

        // 1) agent
        AddOneHot(Agent);
        // 2) door
        AddOneHot(Door);
        // 3) keys
        for (int i = 0; i < K; i++)
        {
            if (i < Keys.Count && i < CollectedFlags.Count && !CollectedFlags[i])
            {
                Vector2Int kp = Keys[i];
                if (kp.x >= 0 && kp.y >= 0)
                {
                    int p = kp.y * N + kp.x; v[idx + p] = 1f;
                }
            }
            idx += NN;
        }
        // 4) walls mask
        foreach (var w in Walls) { int p = w.y * N + w.x; v[idx + p] = 1f; } idx += NN;
        // 5) hazards mask
        foreach (var h in Hazards) { int p = h.y * N + h.x; v[idx + p] = 1f; } idx += NN;
        // 6) blocks mask
        foreach (var b in Blocks) { int p = b.y * N + b.x; v[idx + p] = 1f; } idx += NN;
        // 7) keys collected flags (K)
        for (int i = 0; i < K; i++) v[idx + i] = (i < CollectedFlags.Count && CollectedFlags[i]) ? 1f : 0f; idx += K;

        // 8) visibility (optional)
        float[] vis = null;
        if (FogOfWar)
        {
            vis = ComputeVisibilityMask();
            Array.Copy(vis, 0, v, idx, NN); idx += NN;
        }

        // Apply fog mask to grid-based layers only (not the flags)
        if (FogOfWar && vis != null)
        {
            int gridLen = (2 + K + 3) * NN; // all grid layers before flags
            for (int s = 0; s < gridLen; s += NN)
            {
                for (int i = 0; i < NN; i++) v[s + i] *= vis[i];
            }
        }
        return v;
    }

    public float[] ComputeVisibilityMask()
    {
        int NN = N * N;
        float[] vis = new float[NN];
        for (int y = 0; y < N; y++)
        for (int x = 0; x < N; x++)
        {
            int dx = Mathf.Abs(x - Agent.x);
            int dy = Mathf.Abs(y - Agent.y);
            int cheb = Mathf.Max(dx, dy);
            vis[y * N + x] = (cheb <= Mathf.Max(0, VisionRadius)) ? 1f : 0f;
        }
        return vis;
    }

    // ---------- Optional runtime world updates (basic parity with Python env) ----------

    public enum Action { UP = 0, DOWN = 1, LEFT = 2, RIGHT = 3, WAIT = 4, INTERACT = 5 }

    public struct StepOutcome
    {
        public float reward;
        public bool done;
        public string reason; // "success", "hazard_collision", "turret_hit", "max_steps", etc.
        public int pickedKeyIndex; // -1 if none
    }

    public StepOutcome ApplyAction(int actionIndex)
    {
        var outcome = new StepOutcome { reward = 0f, done = false, reason = "", pickedKeyIndex = -1 };
        Vector2Int next = Agent;
        if (actionIndex == (int)Action.UP && Agent.y > 0) next += new Vector2Int(0, -1);
        else if (actionIndex == (int)Action.DOWN && Agent.y < N - 1) next += new Vector2Int(0, 1);
        else if (actionIndex == (int)Action.LEFT && Agent.x > 0) next += new Vector2Int(-1, 0);
        else if (actionIndex == (int)Action.RIGHT && Agent.x < N - 1) next += new Vector2Int(1, 0);
        else if (actionIndex == (int)Action.WAIT) { /* no-op */ }
        else if (actionIndex == (int)Action.INTERACT) { /* handled below */ }

        // Move attempt (block by walls; push blocks if possible)
        if (actionIndex >= 0 && actionIndex <= 3)
        {
            if (!IsWall(next))
            {
                int bIndex = IndexOf(Blocks, next);
                if (bIndex >= 0)
                {
                    // Attempt push
                    Vector2Int dir = next - Agent;
                    Vector2Int target = next + dir;
                    if (InBounds(target) && !IsWall(target) && IndexOf(Blocks, target) < 0 && !IsHazard(target) && !IsKey(target) && target != Door)
                    {
                        // push block
                        Blocks[bIndex] = target;
                        Agent = next;
                    }
                }
                else
                {
                    Agent = next;
                }
            }
        }

        StepCount++;

        // Immediate hazard collision
        if (IsHazard(Agent))
        {
            outcome.reward = -1f; outcome.done = true; outcome.reason = "hazard_collision"; return outcome;
        }

        // Interaction: collect keys or open door
        if (actionIndex == (int)Action.INTERACT)
        {
            for (int i = 0; i < K; i++)
            {
                if (i < CollectedFlags.Count && !CollectedFlags[i] && i < Keys.Count && Keys[i] == Agent)
                {
                    CollectedFlags[i] = true; outcome.pickedKeyIndex = i; break;
                }
            }
            if ((!UseKeyDoor || AllKeysCollected()) && Agent == Door)
            {
                outcome.reward = 1f; outcome.done = true; outcome.reason = "success"; return outcome;
            }
        }

        // Hazards move (simple random move among free neighbors)
        if (HazardsMove && HazardsMoveEvery > 0 && (StepCount % HazardsMoveEvery == 0))
        {
            MoveHazards();
        }

        // Post-move hazard collision (hazard moved onto agent)
        if (IsHazard(Agent))
        {
            outcome.reward = -1f; outcome.done = true; outcome.reason = "hazard_collision"; return outcome;
        }

        // Turret beams
        if (AgentInActiveBeam(0))
        {
            outcome.reward = -1f; outcome.done = true; outcome.reason = "turret_hit"; return outcome;
        }

        return outcome;
    }

    private bool InBounds(Vector2Int p) => p.x >= 0 && p.y >= 0 && p.x < N && p.y < N;
    private bool IsWall(Vector2Int p) => IndexOf(Walls, p) >= 0;
    private bool IsHazard(Vector2Int p) => IndexOf(Hazards, p) >= 0;
    private bool IsKey(Vector2Int p)
    {
        for (int i = 0; i < K; i++) if (i < Keys.Count && i < CollectedFlags.Count && !CollectedFlags[i] && Keys[i] == p) return true; return false;
    }

    private int IndexOf(List<Vector2Int> list, Vector2Int p)
    {
        for (int i = 0; i < list.Count; i++) if (list[i] == p) return i; return -1;
    }

    private bool AllKeysCollected()
    {
        for (int i = 0; i < K; i++) if (!(i < CollectedFlags.Count && CollectedFlags[i])) return false; return true;
    }

    private static readonly Vector2Int[] NeighborDirs = new[]
    {
        new Vector2Int(0,-1), new Vector2Int(0,1), new Vector2Int(-1,0), new Vector2Int(1,0)
    };

    private void MoveHazards()
    {
        System.Random rng = new System.Random(12345 + StepCount);
        for (int i = 0; i < Hazards.Count; i++)
        {
            Vector2Int h = Hazards[i];
            List<Vector2Int> cand = new List<Vector2Int>();
            foreach (var d in NeighborDirs)
            {
                Vector2Int np = h + d;
                if (!InBounds(np)) continue;
                if (IsWall(np)) continue;
                if (IndexOf(Blocks, np) >= 0) continue;
                if (np == Door) continue;
                if (IsKey(np)) continue;
                cand.Add(np);
            }
            if (cand.Count > 0)
            {
                var np = cand[rng.Next(cand.Count)];
                Hazards[i] = np;
            }
        }
    }

    private bool TurretActive(int idx, int offset)
    {
        if (idx < 0 || idx >= Turrets.Count) return false;
        int per = Mathf.Max(1, TurretPeriod);
        int dur = Mathf.Max(1, TurretDuration);
        int phase = (idx < TurretPhase.Count ? TurretPhase[idx] : 0);
        int t = (StepCount + offset + phase) % per;
        return t < dur;
    }

    public List<Vector2Int> ActiveBeamCells(int offset)
    {
        var cells = new List<Vector2Int>();
        for (int i = 0; i < Turrets.Count; i++)
        {
            if (!TurretActive(i, offset)) continue;
            Vector2Int t = Turrets[i];
            // Shoot along 4 directions until wall or block
            // Up
            for (int y = t.y - 1; y >= 0; y--)
            {
                var p = new Vector2Int(t.x, y);
                if (IsWall(p) || IndexOf(Blocks, p) >= 0) break; cells.Add(p);
            }
            // Down
            for (int y = t.y + 1; y < N; y++)
            {
                var p = new Vector2Int(t.x, y);
                if (IsWall(p) || IndexOf(Blocks, p) >= 0) break; cells.Add(p);
            }
            // Left
            for (int x = t.x - 1; x >= 0; x--)
            {
                var p = new Vector2Int(x, t.y);
                if (IsWall(p) || IndexOf(Blocks, p) >= 0) break; cells.Add(p);
            }
            // Right
            for (int x = t.x + 1; x < N; x++)
            {
                var p = new Vector2Int(x, t.y);
                if (IsWall(p) || IndexOf(Blocks, p) >= 0) break; cells.Add(p);
            }
        }
        return cells;
    }

    public bool AgentInActiveBeam(int offset)
    {
        var cells = ActiveBeamCells(offset);
        for (int i = 0; i < cells.Count; i++) if (cells[i] == Agent) return true; return false;
    }

    // Optional: draw scene gizmos for quick visualization
    public bool DrawGizmos = true;
    public float CellSize = 0.5f;

    void OnDrawGizmos()
    {
        if (!DrawGizmos) return;
        Gizmos.matrix = transform.localToWorldMatrix;
        // Grid
        Gizmos.color = new Color(1, 1, 1, 0.1f);
        for (int y = 0; y < N; y++)
        for (int x = 0; x < N; x++)
        {
            Vector3 c = new Vector3(x * CellSize, y * CellSize, 0);
            Gizmos.DrawWireCube(c, new Vector3(CellSize, CellSize, 0));
        }

        // Visibility
        if (FogOfWar)
        {
            var vis = ComputeVisibilityMask();
            for (int y = 0; y < N; y++)
            for (int x = 0; x < N; x++)
            {
                if (vis[y * N + x] < 0.5f)
                {
                    Gizmos.color = new Color(0, 0, 0, 0.35f);
                    Vector3 c = new Vector3(x * CellSize, y * CellSize, 0);
                    Gizmos.DrawCube(c, new Vector3(CellSize, CellSize, 0));
                }
            }
        }

        // Walls
        Gizmos.color = Color.gray;
        foreach (var w in Walls) Gizmos.DrawCube(new Vector3(w.x * CellSize, w.y * CellSize, 0), new Vector3(CellSize * 0.95f, CellSize * 0.95f, 0));
        // Blocks
        Gizmos.color = new Color(0.6f, 0.3f, 0.1f);
        foreach (var b in Blocks) Gizmos.DrawCube(new Vector3(b.x * CellSize, b.y * CellSize, 0), new Vector3(CellSize * 0.8f, CellSize * 0.8f, 0));
        // Hazards
        Gizmos.color = Color.red;
        foreach (var h in Hazards) Gizmos.DrawCube(new Vector3(h.x * CellSize, h.y * CellSize, 0), new Vector3(CellSize * 0.8f, CellSize * 0.8f, 0));
        // Turrets
        Gizmos.color = Color.magenta;
        foreach (var t in Turrets) Gizmos.DrawCube(new Vector3(t.x * CellSize, t.y * CellSize, 0), new Vector3(CellSize * 0.7f, CellSize * 0.7f, 0));
        // Door
        Gizmos.color = Color.green;
        Gizmos.DrawCube(new Vector3(Door.x * CellSize, Door.y * CellSize, 0), new Vector3(CellSize * 0.9f, CellSize * 0.9f, 0));
        // Keys
        Gizmos.color = Color.yellow;
        for (int i = 0; i < K; i++)
        {
            if (i < CollectedFlags.Count && CollectedFlags[i]) continue;
            if (i < Keys.Count)
            {
                var k = Keys[i];
                if (k.x >= 0 && k.y >= 0)
                    Gizmos.DrawCube(new Vector3(k.x * CellSize, k.y * CellSize, 0), new Vector3(CellSize * 0.6f, CellSize * 0.6f, 0));
            }
        }
        // Agent
        Gizmos.color = Color.cyan;
        Gizmos.DrawCube(new Vector3(Agent.x * CellSize, Agent.y * CellSize, 0), new Vector3(CellSize * 0.8f, CellSize * 0.8f, 0));
    }
}

