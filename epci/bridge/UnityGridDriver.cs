// Minimal gridworld driver for Unity that talks to the Python WS server.
// Drop this and UnityWebSocketClient.cs on a GameObject. Press Play.
// It will simulate a tiny tile world (no walls/hazards/blocks by default),
// build the flat observation vector, send it to the server, receive an action,
// and apply it step-by-step.

using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using UnityEngine;

[RequireComponent(typeof(UnityWebSocketClient))]
public class UnityGridDriver : MonoBehaviour
{
    [Header("World Config")]
    public int N = 10;           // grid size
    public int K = 2;            // number of keys
    public bool FogOfWar = true; // append vis layer and mask hidden tiles
    public int VisionRadius = 4; // Chebyshev radius for visibility
    public float StepHz = 5f;    // steps per second
    public int Seed = 1234;      // RNG seed for reproducibility

    [Header("Draw")] public bool DrawGizmos = true;
    public float CellSize = 0.5f;

    private UnityWebSocketClient _client;
    private System.Random _rng;

    // State
    private Vector2Int _agent;
    private Vector2Int _door;
    private List<Vector2Int> _keys = new List<Vector2Int>();
    private bool[] _collected;
    private int _t;
    private bool _episodeDone;

    private async void Start()
    {
        _client = GetComponent<UnityWebSocketClient>();
        _rng = new System.Random(Seed);
        // Override client handshake parameters from driver (optional convenience)
        _client.GridSize = N;
        _client.NumKeys = K;
        _client.FogOfWar = FogOfWar;

        ResetWorld();

        // Give the client a moment to connect and send hello/reset
        await Task.Delay(500);
        _ = RunLoop();
    }

    private void ResetWorld()
    {
        _t = 0;
        _episodeDone = false;
        _keys.Clear();
        _collected = new bool[Mathf.Max(0, K)];

        // Place agent, door, keys randomly without overlap
        _agent = RandCell();
        _door = RandDistinct(_agent);
        for (int i = 0; i < K; i++)
        {
            Vector2Int k;
            do { k = RandCell(); } while (k == _agent || k == _door || _keys.Contains(k));
            _keys.Add(k);
        }
    }

    private Vector2Int RandCell()
    {
        return new Vector2Int(_rng.Next(N), _rng.Next(N));
    }

    private Vector2Int RandDistinct(Vector2Int avoid)
    {
        Vector2Int p;
        do { p = RandCell(); } while (p == avoid);
        return p;
    }

    private async Task RunLoop()
    {
        int delayMs = Mathf.Max(10, Mathf.RoundToInt(1000f / Mathf.Max(0.1f, StepHz)));
        while (true)
        {
            float reward = 0f;
            float[] obs = BuildObservation(out int obsLen);
            var reply = await _client.StepOnce(obs, _t, reward, _episodeDone);
            ApplyAction(reply.action);
            // Reward and termination: success when agent interacts on door with all keys collected
            // (reward is informational for now; server picks action from obs only)
            _t++;
            await Task.Delay(delayMs);
        }
    }

    private void ApplyAction(int action)
    {
        // 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT, 4=WAIT, 5=INTERACT
        Vector2Int next = _agent;
        if (action == 0 && _agent.y > 0) next += new Vector2Int(0, -1);
        else if (action == 1 && _agent.y < N - 1) next += new Vector2Int(0, 1);
        else if (action == 2 && _agent.x > 0) next += new Vector2Int(-1, 0);
        else if (action == 3 && _agent.x < N - 1) next += new Vector2Int(1, 0);
        else if (action == 4) { /* WAIT */ }
        else if (action == 5)
        {
            // INTERACT: collect key if standing on one; open door if all collected
            for (int i = 0; i < _keys.Count && i < _collected.Length; i++)
            {
                if (!_collected[i] && _keys[i] == _agent)
                {
                    _collected[i] = true;
                }
            }
            bool all = true;
            for (int i = 0; i < _collected.Length; i++) all &= _collected[i];
            if (all && _agent == _door)
            {
                _episodeDone = true;
                // Restart a new simple episode
                ResetWorld();
                return;
            }
        }

        _agent = next;
    }

    private float[] BuildObservation(out int length)
    {
        // Shapes per protocol: (2 + K + 3)*N*N + K [+ N*N if fog]
        int NN = N * N;
        int baseLen = (2 + K + 3) * NN + K;
        bool useVis = FogOfWar;
        length = baseLen + (useVis ? NN : 0);
        float[] v = new float[length];
        int idx = 0;

        void OneHot(Vector2Int pos)
        {
            int p = pos.y * N + pos.x;
            v[idx + p] = 1f; idx += NN;
        }

        // 1) agent
        OneHot(_agent);
        // 2) door
        OneHot(_door);
        // 3) keys (only uncollected)
        for (int i = 0; i < K; i++)
        {
            // Build an empty layer by advancing idx; set 1 if visible key
            if (i < _keys.Count && !_collected[i])
            {
                int p = _keys[i].y * N + _keys[i].x;
                v[idx + p] = 1f;
            }
            idx += NN;
        }
        // 4) walls (none in this minimal driver)
        idx += NN;
        // 5) hazards (none)
        idx += NN;
        // 6) blocks (none)
        idx += NN;
        // 7) keys_collected flags (K)
        for (int i = 0; i < K; i++) v[idx + i] = (i < _collected.Length && _collected[i]) ? 1f : 0f;
        idx += K;

        // Optional 8) visibility mask (fog-of-war)
        if (useVis)
        {
            var vis = ComputeVisibilityMask();
            Array.Copy(vis, 0, v, idx, NN);
            idx += NN;
        }

        // Apply masking to grid layers when fog-of-war is enabled (except keys_collected flags)
        if (useVis)
        {
            int gridLen = (2 + K + 3) * NN; // all grid layers before flags
            int start = 0;
            var vis = ComputeVisibilityMask();
            for (int s = 0; s < gridLen; s += NN)
            {
                for (int i = 0; i < NN; i++)
                {
                    v[s + i] *= vis[i];
                }
            }
        }
        return v;
    }

    private float[] ComputeVisibilityMask()
    {
        int NN = N * N;
        float[] vis = new float[NN];
        for (int y = 0; y < N; y++)
        for (int x = 0; x < N; x++)
        {
            int dx = Mathf.Abs(x - _agent.x);
            int dy = Mathf.Abs(y - _agent.y);
            int cheb = Mathf.Max(dx, dy);
            vis[y * N + x] = (cheb <= Mathf.Max(0, VisionRadius)) ? 1f : 0f;
        }
        return vis;
    }

    private void OnDrawGizmos()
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
            float[] vis = ComputeVisibilityMask();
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
        // Door
        Gizmos.color = Color.green;
        Gizmos.DrawCube(new Vector3(_door.x * CellSize, _door.y * CellSize, 0), new Vector3(CellSize * 0.9f, CellSize * 0.9f, 0));
        // Keys
        Gizmos.color = Color.yellow;
        for (int i = 0; i < _keys.Count; i++)
        {
            if (_collected != null && i < _collected.Length && _collected[i]) continue;
            Vector2Int k = _keys[i];
            Gizmos.DrawCube(new Vector3(k.x * CellSize, k.y * CellSize, 0), new Vector3(CellSize * 0.6f, CellSize * 0.6f, 0));
        }
        // Agent
        Gizmos.color = Color.cyan;
        Gizmos.DrawCube(new Vector3(_agent.x * CellSize, _agent.y * CellSize, 0), new Vector3(CellSize * 0.8f, CellSize * 0.8f, 0));
    }
}

