// Minimal example Unity-side WebSocket client to talk to bridge/ws_server.py
// Requires .NET 4.x in Player settings and using Unity 2019+ for ClientWebSocket support.
// For production, consider a robust JSON lib (e.g., Newtonsoft.Json) and better error handling.

using System;
using System.Collections.Generic;
using System.Net.WebSockets;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using UnityEngine;

public class UnityWebSocketClient : MonoBehaviour
{
    public string Host = "ws://127.0.0.1:8765";
    public int GridSize = 20; // N
    public int NumKeys = 4;   // K
    public bool FogOfWar = true;

    private ClientWebSocket _ws;
    private CancellationTokenSource _cts;

    async void Start()
    {
        Application.runInBackground = true;
        _cts = new CancellationTokenSource();
        await ConnectWithHandshake();
    }

    void OnDestroy()
    {
        try { _cts?.Cancel(); } catch { }
        try { _ws?.Abort(); } catch { }
        try { _ws?.Dispose(); } catch { }
    }

    private async Task ConnectWithHandshake(int retries = 3)
    {
        for (int attempt = 1; attempt <= retries; attempt++)
        {
            try
            {
                await EnsureConnected();
                await SendHello();
                // Immediately request a reset to clear server session state
                await SendJson("{\"type\":\"reset\"}");
                await ReceiveOnce(); // reset_ack
                Debug.Log("[WS] Handshake complete");
                return;
            }
            catch (Exception ex)
            {
                Debug.LogWarning($"[WS] Handshake failed (attempt {attempt}/{retries}): {ex.Message}");
                await Task.Delay(500);
                SafeAbort();
            }
        }
        Debug.LogError("[WS] Unable to connect after retries");
    }

    private async Task EnsureConnected()
    {
        if (_ws != null && _ws.State == WebSocketState.Open) return;
        SafeAbort();
        _ws = new ClientWebSocket();
        // Keep-alive helps some platforms keep the socket healthy
        _ws.Options.KeepAliveInterval = TimeSpan.FromSeconds(20);
        var uri = new Uri(Host);
        await _ws.ConnectAsync(uri, _cts.Token);
        if (_ws.State != WebSocketState.Open)
            throw new WebSocketException("Socket not open after ConnectAsync");
        Debug.Log($"[WS] Connected to {Host}");
    }

    private void SafeAbort()
    {
        try { _ws?.Abort(); } catch { }
        try { _ws?.Dispose(); } catch { }
        _ws = null;
    }

    public async Task SendHello()
    {
        string msg = $"{{\"type\":\"hello\",\"grid_size\":{GridSize},\"num_keys\":{NumKeys},\"fog_of_war\":{(FogOfWar?"true":"false")}}}";
        await SendJson(msg);
        await ReceiveOnce(); // hello_ack
    }

    public async Task<ActionReply> StepOnce(float[] obs, int t, float reward = 0f, bool done = false)
    {
        string obsJson = SerializeFloatArray(obs);
        string msg = $"{{\"type\":\"observe_step\",\"obs\":{obsJson},\"t\":{t},\"reward\":{reward},\"done\":{(done?"true":"false")}}}";
        await SendJson(msg);
        string resp = await ReceiveOnce();
        // Very minimal parse (for demo). For production, use JSON parsing.
        return ParseAction(resp);
    }

    private async Task SendJson(string json)
    {
        if (_ws == null || _ws.State != WebSocketState.Open)
            throw new WebSocketException($"Invalid socket state: {_ws?.State}");
        ArraySegment<byte> buf = new ArraySegment<byte>(Encoding.UTF8.GetBytes(json));
        await _ws.SendAsync(buf, WebSocketMessageType.Text, endOfMessage: true, cancellationToken: _cts.Token);
    }

    private async Task<string> ReceiveOnce()
    {
        if (_ws == null || _ws.State != WebSocketState.Open)
            throw new WebSocketException($"Invalid socket state: {_ws?.State}");
        var buffer = new ArraySegment<byte>(new byte[64 * 1024]);
        WebSocketReceiveResult res = await _ws.ReceiveAsync(buffer, _cts.Token);
        string text = Encoding.UTF8.GetString(buffer.Array, 0, res.Count);
        Debug.Log($"[WS] <- {text}");
        return text;
    }

    private static string SerializeFloatArray(float[] arr)
    {
        if (arr == null || arr.Length == 0) return "[]";
        StringBuilder sb = new StringBuilder(arr.Length * 6);
        sb.Append('[');
        for (int i = 0; i < arr.Length; i++)
        {
            if (i > 0) sb.Append(',');
            sb.Append(arr[i].ToString(System.Globalization.CultureInfo.InvariantCulture));
        }
        sb.Append(']');
        return sb.ToString();
    }

    // Minimal action reply struct
    public struct ActionReply
    {
        public int action;
        public string action_name;
        public string objective;
    }

    private static ActionReply ParseAction(string json)
    {
        // Naive string parse; replace with proper JSON parsing in production.
        ActionReply r = new ActionReply { action = 4, action_name = "WAIT", objective = "" };
        try
        {
            int ai = IndexOf(json, "\"action\":");
            if (ai >= 0)
            {
                int start = ai + 9;
                int end = json.IndexOfAny(new char[] { ',', '}' }, start);
                if (end > start)
                {
                    string num = json.Substring(start, end - start).Trim();
                    int.TryParse(num, out r.action);
                }
            }
            int an = IndexOf(json, "\"action_name\":\"");
            if (an >= 0)
            {
                int start = an + 15;
                int end = json.IndexOf('"', start);
                if (end > start) r.action_name = json.Substring(start, end - start);
            }
            int obj = IndexOf(json, "\"objective\":\"");
            if (obj >= 0)
            {
                int start = obj + 14;
                int end = json.IndexOf('"', start);
                if (end > start) r.objective = json.Substring(start, end - start);
            }
        }
        catch { }
        return r;
    }

    private static int IndexOf(string s, string needle)
    {
        return s.IndexOf(needle, StringComparison.Ordinal);
    }
}
